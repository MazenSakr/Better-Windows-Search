"""The app as two processes: the search window, and the engine behind it.

Python runs one thread at a time per process. Loading a model holds that lock for up
to half a second at a stretch (about 3 s in all per load), and the indexer reloads its
model whenever new files turn up after a quiet spell, so with everything in one
process the search window froze whenever that happened, or while PDFs were being
parsed. Now the window has a process of its own at normal priority. It reads name and
in-document matches straight from the database, which needs no model, so those show
at once; the engine process (scanning, indexing, both models, the vectors) answers
the slow part, meaning matches, and they join the list when they arrive.

The two talk over the engine's stdin and stdout: length-prefixed pickles, each request
tagged with an id so several can be in flight. The engine exits when its stdin closes,
so it never outlives the window.
"""

from __future__ import annotations

import itertools
import logging
import os
import pickle
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from bws import winutil
from bws.config import Settings, data_dir

log = logging.getLogger("bws.service")

_HEADER = struct.Struct("<I")
STOP = "stop"


class EngineError(RuntimeError):
    pass


def _write(f, lock: threading.Lock, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    with lock:
        f.write(_HEADER.pack(len(data)) + data)
        f.flush()


def _read_exact(f, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = f.read(n - len(buf))
        if not part:
            raise EOFError
        buf += part
    return bytes(buf)


def _read(f):
    (n,) = _HEADER.unpack(_read_exact(f, _HEADER.size))
    return pickle.loads(_read_exact(f, n))


# --- the engine process ---------------------------------------------------------


class EngineService:
    """Runs in the engine process and answers the window's requests."""

    def __init__(self, make_engine, rfile, wfile):
        self._make = make_engine
        self._r, self._w = rfile, wfile
        self._wlock = threading.Lock()
        self.engine = None
        self.error: str | None = None
        self._ready = threading.Event()
        self._done = threading.Event()
        self._pool = ThreadPoolExecutor(4, thread_name_prefix="bws-rpc")
        # Meaning searches one at a time, newest first: a query the user has already
        # typed past is skipped rather than searched.
        self._deep = ThreadPoolExecutor(1, thread_name_prefix="bws-rpc-deep")
        self._latest_deep = 0

    def run(self) -> None:
        threading.Thread(target=self._read_loop, name="bws-rpc-read", daemon=True).start()
        try:
            self.engine = self._make()
            self.engine.start()
        except Exception as e:
            log.exception("the engine could not start")
            self.error = f"{type(e).__name__}: {e}"
        self._ready.set()
        self._done.wait()
        if self.engine is not None:
            self.engine.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._deep.shutdown(wait=False, cancel_futures=True)

    def _read_loop(self) -> None:
        try:
            while True:
                rid, method, args = _read(self._r)
                if method == STOP:
                    break
                if method == "deep":
                    self._latest_deep = rid
                    self._deep.submit(self._answer, rid, method, args)
                else:
                    self._pool.submit(self._answer, rid, method, args)
        except (EOFError, OSError, pickle.UnpicklingError):
            pass  # the window has gone
        finally:
            self._done.set()

    def _answer(self, rid: int, method: str, args: tuple) -> None:
        try:
            if method == "deep" and rid != self._latest_deep:
                reply = (rid, True, None)
            else:
                reply = (rid, True, getattr(self, "do_" + method)(*args))
        except Exception as e:
            log.exception("request %s failed", method)
            reply = (rid, False, f"{type(e).__name__}: {e}")
        try:
            _write(self._w, self._wlock, reply)
        except (OSError, ValueError):
            self._done.set()

    def _engine(self):
        self._ready.wait()
        if self.engine is None:
            raise EngineError(self.error or "the engine is not running")
        return self.engine

    # -- requests -------------------------------------------------------------

    def do_ping(self) -> str:
        return "pong"

    def do_status(self) -> dict:
        from bws.engine import Status

        if not self._ready.is_set() or self.engine is None:
            text = "Search engine failed to start (see bws.log)" if self.error else "Starting the search engine…"
            return {"ready": False, "status": Status(text, 0, 0, True, False, True), "semantic": False, "error": self.error}
        e = self.engine
        return {"ready": True, "status": e.status(), "semantic": e.semantic_ready, "error": e.query_model_error}

    def do_deep(self, raw: str, kinds):
        """Meaning matches, and files outside the index that match by name."""
        from bws.search import parse_query

        e = self._engine()
        q = parse_query(raw, kinds)
        meaning = e.searcher._by_meaning(q) if e.semantic_ready and q.tokens else {}
        return meaning, e.searcher.unindexed(raw, kinds)

    def do_set_paused(self, on: bool) -> None:
        self._engine().set_paused(on)

    def do_rescan(self) -> None:
        self._engine().rescan()

    def do_refresh_all_files(self) -> None:
        self._engine().all_files.refresh_now()

    def do_set_meta(self, key: str, value: str) -> None:
        self._engine().store.set_meta(key, value)

    def do_voice_load(self) -> None:
        self._voice().load()

    def do_voice_transcribe(self, audio):
        return self._voice().transcribe(audio)

    def _voice(self):
        v = self._engine().voice
        if v is None:
            raise EngineError("voice search is turned off")
        return v


def run_engine(make_engine=None) -> int:
    """Entry point of the engine process (`bws engine`, started by the window)."""
    from bws.engine import Engine, setup_logging

    # Keep the real stdin/stdout for requests, and point fds 0 and 1 elsewhere so a
    # library that prints can't corrupt the stream.
    rfd, wfd = os.dup(0), os.dup(1)
    if winutil.IS_WINDOWS:
        import msvcrt

        msvcrt.setmode(rfd, os.O_BINARY)
        msvcrt.setmode(wfd, os.O_BINARY)
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    sys.stdin = open(os.devnull, encoding="utf-8")
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    rfile = os.fdopen(rfd, "rb", buffering=1 << 16)
    wfile = os.fdopen(wfd, "wb", buffering=1 << 16)

    setup_logging()
    winutil.lower_process_priority()
    log.info("engine process started (pid %d)", os.getpid())
    EngineService(make_engine or Engine, rfile, wfile).run()
    log.info("engine process stopped")
    return 0


# --- the window's side ----------------------------------------------------------


class _Voice:
    """Speech to text, done by the engine process."""

    def __init__(self, client: EngineClient):
        self._c = client
        self.loaded = False

    def load(self) -> None:
        self._c.call("voice_load")
        self.loaded = True

    def transcribe(self, audio):
        out = self._c.call("voice_transcribe", audio)
        self.loaded = True
        return out


class EngineClient:
    """What the search window holds instead of an Engine: its own read-only view of the
    index for the fast matches, and the engine process for everything else."""

    POLL_S = 2.0
    MAX_RESTARTS = 3  # within RESTART_WINDOW_S, before giving up
    RESTART_WINDOW_S = 300

    def __init__(self, settings: Settings | None = None, command: list[str] | None = None):
        from bws.apps import Launcher
        from bws.engine import Status
        from bws.search import Searcher
        from bws.store import Reader

        self.s = settings or Settings.load()
        d = data_dir()
        self.store = Reader(d / "index.db")
        self.launcher = Launcher(d, follow_cache=True) if self.s.launch_apps else None
        self.searcher = Searcher(self.store, None, winutil.known_folders())
        self.searcher.launcher = self.launcher
        self.voice = _Voice(self) if self.s.voice_search else None
        self._command = command or winutil.python_command(windowed=False) + ["engine"]

        self._status = Status("Starting the search engine…", 0, 0, True, False, True)
        self.engine_ready = False
        self.semantic_ready = False
        self.query_model_error: str | None = None
        self._paused = False

        self._proc: subprocess.Popen | None = None
        self._wlock = threading.Lock()
        self._plock = threading.Lock()
        self._pending: dict[int, Future] = {}
        self._ids = itertools.count(1)
        self._stopping = threading.Event()
        self._restarts: list[float] = []

    # -- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        self._spawn()
        threading.Thread(target=self._poll, name="bws-status", daemon=True).start()

    def stop(self) -> None:
        self._stopping.set()
        proc = self._proc
        if proc is None:
            return
        try:
            _write(proc.stdin, self._wlock, (0, STOP, ()))
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            log.warning("the engine did not stop in time; ending it")
            proc.kill()

    def _spawn(self) -> None:
        errors = data_dir() / "engine-errors.log"
        try:
            mode = "wb" if errors.stat().st_size > 1_000_000 else "ab"
        except OSError:
            mode = "ab"
        with open(errors, mode) as err:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                creationflags=0x08000000 if winutil.IS_WINDOWS else 0,  # no console window
            )
        log.info("engine process %d started", self._proc.pid)
        threading.Thread(target=self._read_loop, args=(self._proc,), name="bws-engine-read", daemon=True).start()
        if self._paused:
            self.call_async("set_paused", True)

    def _read_loop(self, proc: subprocess.Popen) -> None:
        try:
            while True:
                rid, ok, value = _read(proc.stdout)
                with self._plock:
                    fut = self._pending.pop(rid, None)
                if fut is not None:
                    if ok:
                        fut.set_result(value)
                    else:
                        fut.set_exception(EngineError(value))
        except (EOFError, OSError, pickle.UnpicklingError):
            pass
        with self._plock:
            pending, self._pending = self._pending, {}
        for fut in pending.values():
            fut.set_exception(EngineError("the search engine stopped"))
        try:
            proc.stdin.close()
        except OSError:
            pass  # already broken: the process is gone
        if self._stopping.is_set() or proc is not self._proc:
            return
        try:
            code = proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = "unknown"
        self.engine_ready = self.semantic_ready = False
        now = time.monotonic()
        self._restarts = [t for t in self._restarts if now - t < self.RESTART_WINDOW_S] + [now]
        if len(self._restarts) > self.MAX_RESTARTS:
            log.error("the engine process keeps exiting (last code %s); not restarting it", code)
            self._set_status("Search engine stopped working (see engine-errors.log)")
            return
        log.error("the engine process exited with code %s; restarting it", code)
        self._set_status("Search engine stopped; restarting it…")
        if not self._stopping.wait(2):
            self._spawn()

    def _set_status(self, text: str) -> None:
        from bws.engine import Status

        self._status = Status(text, self._status.files, self._status.pending, False, False, False)

    # -- requests -------------------------------------------------------------

    def call_async(self, method: str, *args) -> Future:
        fut: Future = Future()
        rid = next(self._ids)
        with self._plock:
            self._pending[rid] = fut
        proc = self._proc
        try:
            if proc is None:
                raise OSError("not started")
            _write(proc.stdin, self._wlock, (rid, method, args))
        except (OSError, ValueError) as e:
            with self._plock:
                self._pending.pop(rid, None)
            fut.set_exception(EngineError(f"the search engine is not reachable ({e})"))
        return fut

    def call(self, method: str, *args, timeout: float | None = None):
        return self.call_async(method, *args).result(timeout)

    def _poll(self) -> None:
        while True:
            try:
                st = self.call("status", timeout=60)
                self._status = st["status"]
                self.engine_ready = st["ready"]
                self.semantic_ready = st["semantic"]
                self.query_model_error = st["error"]
            except Exception:
                pass
            if self._stopping.wait(self.POLL_S):
                return

    # -- what the window uses -------------------------------------------------

    def status(self):
        """The latest known status; never waits."""
        return self._status

    def names(self, query: str, kinds: set[str] | None = None) -> list:
        try:
            return self.searcher.names(query, kinds, self.s.max_results)
        except sqlite3.Error:
            return []  # the index is still being created

    def local(self, query: str, kinds: set[str] | None = None):
        """Name and in-document matches, read here: (parsed query, signals)."""
        from bws.search import parse_query

        q = parse_query(query, kinds)
        if not q.tokens:
            return q, []
        try:
            return q, [self.searcher._by_name(q), self.searcher._by_text(q)]
        except sqlite3.Error:
            return q, []

    def deep(self, query: str, kinds: set[str] | None = None):
        """(meaning matches, unindexed name matches) from the engine, or None when a
        newer query has replaced this one or the engine can't answer."""
        if not self.engine_ready:
            return None
        try:
            return self.call("deep", query, kinds, timeout=120)
        except Exception as e:
            log.warning("meaning search failed: %s", e)
            return None

    def merge(self, q, signals: list, unindexed: list) -> list:
        return self.searcher.merge(q, signals, unindexed, self.s.max_results)

    def search(self, query: str, kinds: set[str] | None = None) -> list:
        """Everything at once, waiting for the engine. For callers that want one list."""
        q, signals = self.local(query, kinds)
        if not q.tokens:
            return []
        more = self.deep(query, kinds)
        if more:
            signals = signals + [more[0]]
        return self.merge(q, signals, more[1] if more else [])

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.call_async("set_paused", paused)

    @property
    def paused(self) -> bool:
        return self._paused

    def rescan(self) -> None:
        self.call_async("rescan")

    def refresh_all_files(self) -> None:
        self.call_async("refresh_all_files")

    def set_meta(self, key: str, value: str) -> None:
        self.call_async("set_meta", key, value)
