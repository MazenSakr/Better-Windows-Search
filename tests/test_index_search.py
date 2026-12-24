import os
import threading

import pytest
from conftest import DIM, write

from bws.classify import Classifier, clear_cache
from bws.config import Settings
from bws.indexer import EmbedWorker, Planner, Scanner
from bws.search import Searcher, make_snippet, parse_query
from bws.store import DONE, NAME_ONLY, PENDING, Store


class Rig:
    def __init__(self, root, embedder, db):
        clear_cache()
        self.root = str(root)
        self.settings = Settings()
        self.store = Store(db, DIM, "fake")
        self.clf = Classifier(protected=[self.root])
        self.planner = Planner(self.settings, [self.root])
        self.scanner = Scanner(self.store, self.clf, self.planner)
        self.worker = EmbedWorker(self.store, embedder, self.settings)
        self.searcher = Searcher(self.store, embedder.embed_query, [self.root])
        self.stop = threading.Event()

    def scan(self):
        clear_cache()
        self.scanner.full_scan([self.root], [], self.stop)

    def embed_all(self):
        while True:
            batch = self.store.next_pending(64)
            if not batch:
                return
            self.worker._process("text", batch)

    def sync(self):
        self.scan()
        self.embed_all()

    def names(self, q, **kw):
        return [r.name for r in self.searcher.search(q, **kw)]


@pytest.fixture
def rig(tmp_path, fake_embedder):
    root = tmp_path / "home"
    write(root / "recipes" / "sourdough.md", "Feed the starter with flour and water every morning before baking bread.")
    write(root / "recipes" / "curry.txt", "Toast cumin and coriander, then simmer chickpeas in coconut milk.")
    write(root / "work" / "Q3 budget review.txt", "Marketing overspent; engineering headcount is flat for the quarter.")
    write(root / "work" / "meeting notes.md", "Discussed the kubernetes migration timeline and on-call rotation.")
    write(root / "work" / "archive.zip", b"PK\x03\x04")
    write(root / "proj" / ".git" / "HEAD", "x")
    write(root / "proj" / "app.py", "def parse_invoice(pdf):\n    return extract_totals(pdf)\n")
    write(root / "proj" / "node_modules" / "junk" / "index.js", "module.exports = 'flour water bread'")
    r = Rig(root, fake_embedder, tmp_path / "index.db")
    r.sync()
    return r


def test_scan_lists_files_and_skips_junk(rig):
    names = {r[0] for r in rig.store.r.execute("SELECT name FROM files")}
    assert {"sourdough.md", "curry.txt", "archive.zip", "app.py", "recipes", "work", "proj"} <= names
    assert "index.js" not in names and "HEAD" not in names and "node_modules" not in names


def test_states(rig):
    states = dict(rig.store.r.execute("SELECT name, state FROM files"))
    assert states["sourdough.md"] == DONE
    assert states["archive.zip"] == NAME_ONLY
    assert states["recipes"] == NAME_ONLY
    assert rig.store.stats()["pending"] == 0
    assert rig.store.stats()["chunks"] >= 5


def test_filename_search(rig):
    assert rig.names("sourdough")[0] == "sourdough.md"
    assert rig.names("budget")[0] == "Q3 budget review.txt"
    assert rig.names("archive")[0] == "archive.zip"  # no content, found by name
    assert rig.names("recipes")[0] == "recipes"  # folders are results too


def test_substring_and_multiword_names(rig):
    assert "Q3 budget review.txt" in rig.names("udget")
    assert rig.names("review q3")[0] == "Q3 budget review.txt"
    assert rig.names("work notes")[0] == "meeting notes.md"  # one word from the folder


def test_content_search_finds_words_inside_files(rig):
    assert rig.names("kubernetes migration", semantic=False)[0] == "meeting notes.md"
    assert rig.names("chickpeas", semantic=False) == ["curry.txt"]
    hit = rig.searcher.search("coconut", semantic=False)[0]
    assert hit.why == "text" and "coconut milk" in hit.snippet


def test_semantic_search(rig):
    # No filename or exact phrase match: only the embedding can find this.
    top = rig.searcher.search("flour water bread baking")[0]
    assert top.name == "sourdough.md"


def test_exact_name_beats_content_mention(rig, tmp_path):
    write(tmp_path / "home" / "work" / "plan.txt", "sourdough sourdough sourdough is mentioned here a lot, sourdough.")
    rig.sync()
    assert rig.names("sourdough")[0] == "sourdough.md"


def test_filters(rig):
    assert rig.names("ext:md notes") == ["meeting notes.md"]
    assert all(n.endswith((".md", ".txt")) for n in rig.names("the", kinds={"text"}))
    assert rig.names("recipes", kinds={"folder"}) == ["recipes"]
    q = parse_query("budget ext:pdf,docx kind:doc")
    assert q.tokens == ["budget"] and q.exts == {"pdf", "docx"} and q.kinds == {"doc"}


def test_edit_is_picked_up(rig, tmp_path):
    p = tmp_path / "home" / "recipes" / "curry.txt"
    p.write_text("Now it is a recipe for lasagne with bechamel.", encoding="utf-8")
    os.utime(p, (p.stat().st_atime, p.stat().st_mtime + 10))
    rig.scan()
    assert rig.store.stats()["pending"] == 1
    rig.embed_all()
    assert rig.names("bechamel", semantic=False) == ["curry.txt"]
    assert rig.names("chickpeas", semantic=False) == []


def test_delete_file_and_folder(rig, tmp_path):
    before = len(rig.store.vectors)
    (tmp_path / "home" / "recipes" / "curry.txt").unlink()
    rig.scan()
    assert rig.names("curry") == []
    assert len(rig.store.vectors) == before - 1

    import shutil

    shutil.rmtree(tmp_path / "home" / "work")
    rig.scan()
    assert rig.names("budget") == []
    assert rig.names("kubernetes", semantic=False) == []
    left = {r[0] for r in rig.store.r.execute("SELECT name FROM files")}
    assert "meeting notes.md" not in left and "work" not in left


def test_folder_that_becomes_an_install_is_dropped(rig, tmp_path):
    d = tmp_path / "home" / "tools"
    write(d / "manual.txt", "How to calibrate the spectrometer.")
    rig.sync()
    assert rig.names("spectrometer", semantic=False) == ["manual.txt"]
    for n in ("tool.exe", "a.dll", "b.dll"):
        write(d / n, "x")
    rig.sync()
    assert rig.names("spectrometer", semantic=False) == []
    assert rig.names("tools") == ["tools"]  # the folder itself is still findable


def test_index_survives_reopen(rig, tmp_path, fake_embedder):
    n = len(rig.store.vectors)
    rig.store.close()
    again = Store(tmp_path / "index.db", DIM, "fake")
    assert len(again.vectors) == n
    s = Searcher(again, fake_embedder.embed_query)
    assert s.search("flour water bread baking")[0].name == "sourdough.md"


def test_changing_model_requeues_everything(rig, tmp_path):
    rig.store.close()
    again = Store(tmp_path / "index.db", DIM, "another-model")
    assert len(again.vectors) == 0
    assert again.stats()["pending"] >= 5
    assert again.stats()["files"] >= 8  # the file list is kept


def test_bad_file_does_not_block_the_queue(rig, tmp_path):
    write(tmp_path / "home" / "broken.docx", b"this is not a zip file")
    write(tmp_path / "home" / "fine.txt", "A perfectly readable note about gardening.")
    rig.sync()
    states = dict(rig.store.r.execute("SELECT name, state FROM files"))
    assert states["fine.txt"] == DONE
    assert states["broken.docx"] not in (PENDING, DONE)
    assert rig.names("broken")[0] == "broken.docx"


def test_snippet_centres_on_match():
    text = "lorem ipsum " * 60 + "the quarterly forecast looks strong " + "dolor sit " * 60
    s = make_snippet(text, ["forecast"])
    assert "forecast" in s and s.startswith("…") and s.endswith("…") and len(s) < 280


def test_turning_a_content_type_off_forgets_its_content(rig):
    assert rig.names("parse_invoice", semantic=False) == ["app.py"]
    rig.settings.index_code = False
    rig.scan()
    assert rig.names("parse_invoice", semantic=False) == []
    assert rig.names("app.py")[0] == "app.py"  # still listed by name
    rig.settings.index_code = True
    rig.sync()
    assert rig.names("parse_invoice", semantic=False) == ["app.py"]


def test_sound_and_video_wait_for_all_text_and_images(tmp_path):
    from bws.indexer import priority

    order = sorted(
        [("video", True), ("text", False), ("audio", True), ("image", False), ("doc", True), ("code", False)],
        key=lambda k: priority(*k),
    )
    assert [k for k, _ in order[:4]] == ["doc", "text", "image", "code"]
    assert {k for k, _ in order[4:]} == {"audio", "video"}

    # An index queued under the old order is moved to the new one when opened.
    s = Store(tmp_path / "old.db", DIM, "fake")
    with s.tx() as con:
        s.insert_files(con, [
            ("C:/Users/me/Videos", "a.mp4", "mp4", "video", 10**7, 1.0, 0, 4),
            ("D:/work", "b.mp4", "mp4", "video", 10**7, 1.0, 0, 14),
            ("D:/work", "c.txt", "txt", "text", 100, 1.0, 0, 10),
            ("D:/work", "d.mp3", "mp3", "audio", 10**6, 1.0, 99, 99),
        ])
        con.execute("DELETE FROM meta WHERE key='queue_order'")
    s.close()
    s = Store(tmp_path / "old.db", DIM, "fake")
    prio = dict(s.r.execute("SELECT name, prio FROM files").fetchall())
    assert prio == {"a.mp4": 21, "b.mp4": 31, "c.txt": 10, "d.mp3": 99}
    assert [f.name for f in s.next_pending(10)][0] == "c.txt"


def test_results_are_saved_as_they_come_not_once_per_batch(rig, tmp_path, monkeypatch):
    # On a processor-only laptop a batch of long PDFs takes most of an hour; closing
    # the app part-way must keep what was already embedded.
    from bws import indexer

    for i in range(5):
        write(tmp_path / "home" / "notes" / f"n{i}.txt", f"Note number {i} about the garden shed.")
    rig.scan()
    monkeypatch.setattr(indexer, "_GROUP_ITEMS", {**indexer._GROUP_ITEMS, "text": 2})
    real = rig.worker.embedder.embed_documents
    calls = []

    def embed_then_close(items):
        calls.append(len(items))
        if len(calls) == 2:
            rig.worker._stop.set()  # the app is closed during the second call; the fifth file waits
        return real(items)

    monkeypatch.setattr(rig.worker.embedder, "embed_documents", embed_then_close)
    rig.worker._process("text", rig.store.next_pending(64))
    states = dict(rig.store.r.execute("SELECT name, state FROM files WHERE name LIKE 'n_.txt'"))
    assert calls == [2, 2]
    assert sorted(states.values()) == [PENDING, DONE, DONE, DONE, DONE]  # what was embedded is kept


def test_merging_again_gives_the_same_scores(rig):
    # The window merges once with fast matches and again when meaning matches arrive.
    from bws.search import parse_query

    q = parse_query("recipes")
    signals = [rig.searcher._by_name(q), rig.searcher._by_text(q), rig.searcher._by_meaning(q)]
    first = [(r.name, r.score) for r in rig.searcher.merge(q, signals, [])]
    again = [(r.name, r.score) for r in rig.searcher.merge(q, signals, [])]
    assert first and first == again
    assert first == [(r.name, r.score) for r in rig.searcher.search("recipes")]
