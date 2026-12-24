"""The search window and the engine process talking over pipes."""

import os
import sys
import threading
import time

import pytest

from bws.engine import Status
from bws.search import Result
from bws.service import STOP, EngineClient, EngineService, _read, _write


def _hit(fid, name, why="meaning"):
    return Result(fid, f"C:/docs/{name}", name, "C:/docs", "text", 10, 0.0, 0.7, why)


class FakeEngine:
    """Stands in for Engine: answers meaning searches slowly, like a real one."""

    def __init__(self):
        self.stopped = False
        self.paused = None
        self.semantic_ready = True
        self.query_model_error = None
        self.voice = None
        outer = self

        class _Searcher:
            def _by_meaning(self, q):
                time.sleep(0.2)
                return {7: _hit(7, f"{q.text}.txt")}

            def unindexed(self, raw, kinds):
                return [_hit(-9, "outside.txt", "name")]

        self.searcher = _Searcher()
        self.outer = outer

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def status(self):
        return Status("3 files ready", 3, 0, False, False, False)

    def set_paused(self, on):
        self.paused = on


class _Pipes:
    def __init__(self):
        a, b = os.pipe()
        c, d = os.pipe()
        self.server_in, self.client_out = os.fdopen(a, "rb"), os.fdopen(b, "wb")
        self.client_in, self.server_out = os.fdopen(c, "rb"), os.fdopen(d, "wb")
        self.lock = threading.Lock()

    def close(self):
        for f in (self.client_out, self.server_out, self.server_in, self.client_in):
            try:
                f.close()
            except OSError:
                pass

    def ask(self, rid, method, *args):
        _write(self.client_out, self.lock, (rid, method, args))


def test_engine_answers_requests_and_skips_superseded_searches():
    pipes = _Pipes()
    release = threading.Event()
    engine = FakeEngine()

    def make():
        release.wait(5)  # loading the index takes a while
        return engine

    svc = EngineService(make, pipes.server_in, pipes.server_out)
    t = threading.Thread(target=svc.run, daemon=True)
    t.start()

    pipes.ask(1, "status")
    rid, ok, value = _read(pipes.client_in)
    assert (rid, ok, value["ready"]) == (1, True, False)  # answered while still starting

    release.set()
    pipes.ask(2, "deep", "first", None)
    pipes.ask(3, "deep", "second", None)  # typed before the first finished
    pipes.ask(4, "set_paused", True)
    pipes.ask(5, "nonsense")
    replies = {}
    for _ in range(4):
        rid, ok, value = _read(pipes.client_in)
        replies[rid] = (ok, value)
    assert replies[2] == (True, None) or replies[2][1][0][7].name == "first.txt"
    meaning, outside = replies[3][1]
    assert meaning[7].name == "second.txt" and outside[0].name == "outside.txt"
    assert replies[4] == (True, None) and engine.paused is True
    assert replies[5][0] is False

    pipes.ask(6, STOP)
    t.join(5)
    assert not t.is_alive() and engine.stopped
    pipes.close()


FAKE_ENGINE_PROCESS = '''
import os, sys
sys.path.insert(0, {tests!r})
from test_service import FakeEngine
from bws.service import EngineService, run_engine

class Crashy(FakeEngine):
    def set_paused(self, on):
        if on == "crash":
            os._exit(3)
        super().set_paused(on)

run_engine(Crashy)
'''


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BWS_DATA_DIR", str(tmp_path))
    code = FAKE_ENGINE_PROCESS.format(tests=os.path.dirname(__file__))
    c = EngineClient(command=[sys.executable, "-c", code])
    c.POLL_S = 0.1
    c.start()
    yield c
    c.stop()


def _until(cond, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_window_gets_fast_matches_then_the_engines(client, tmp_path):
    assert _until(lambda: client.engine_ready)
    assert client.status().text == "3 files ready"
    q, local = client.local("garden plans")  # no index yet: nothing, but no error
    assert local == [] or all(not s for s in local)
    meaning, outside = client.deep("garden plans")
    found = client.merge(q, local + [meaning], outside)
    assert [r.name for r in found] == ["garden plans.txt", "outside.txt"]


def test_engine_that_dies_is_started_again(client):
    assert _until(lambda: client.engine_ready)
    first = client._proc.pid
    client.call_async("set_paused", "crash")
    assert _until(lambda: client._proc.pid != first and client.engine_ready)
    assert client.call("ping", timeout=10) == "pong"
