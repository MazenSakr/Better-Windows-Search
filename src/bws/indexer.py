"""Keeps the index in step with the disk.

Three workers:

* Scanner  - walks the drives, applies the classifier, and reconciles the file list
             with the database. Runs at startup and every few hours.
* Watcher  - listens for file-system changes so new and edited files show up within
             seconds, without waiting for the next scan.
* Embedder - works through files whose content has not been embedded yet, the most
             useful first (documents in personal folders, newest first), and backs off
             when the machine is busy with something that matters more.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from bws import extract, media, winutil
from bws.classify import Classifier, Context, clear_cache, skip_file
from bws.config import Settings
from bws.kinds import AUDIO, CODE, DOC, EMBEDDABLE, FOLDER, IMAGE, TEXT, VIDEO, ext_of, kind_of
from bws.store import DONE, FAILED, M_AUDIO, M_IMAGE, M_TEXT, M_VIDEO, NAME_ONLY, PENDING, FileRow, Piece, Store, join

log = logging.getLogger("bws.indexer")

# Queue order (lower first). Text, images and code in personal folders, then the same
# everywhere else; sound and video only after all of that, because on a processor-only
# machine they take seconds to tens of seconds a file (a laptop does 2 text chunks or
# 0.4 images a second, but one 8-frame video segment takes 18 s) and would otherwise
# hold up the documents people search for most.
_PRIO_BASE = {DOC: 0, TEXT: 0, IMAGE: 1, CODE: 2, AUDIO: 20, VIDEO: 21}


def priority(kind: str, favoured: bool) -> int:
    return _PRIO_BASE[kind] + (0 if favoured else 10)
_GROUP = {DOC: "text", TEXT: "text", CODE: "text", IMAGE: "image", AUDIO: "audio", VIDEO: "video"}
_GROUP_FILES = {"text": 48, "image": 32, "audio": 6, "video": 1}
# Pieces embedded per call before the results are saved. A few model batches' worth keeps
# a graphics card busy, while a processor-only laptop (2 text chunks a second) still
# saves every minute or so instead of once per 48 long PDFs, which could take an hour
# and would all be lost if the app were closed first.
_GROUP_ITEMS = {"text": 144, "image": 32, "audio": 12, "video": 8}
_DECODE_AHEAD = 12


def _norm(path: str) -> str:
    return os.path.normpath(path).lower()


class Planner:
    """Decides, per file, whether its content is worth embedding and how soon."""

    def __init__(self, settings: Settings, favoured: list[str], name_only_roots: list[str] | None = None):
        self.s = settings
        self._favoured = tuple(_norm(d).rstrip("\\") + "\\" for d in favoured)
        # Cloud-streaming drives: listed by name, never opened.
        self._name_only = tuple(_norm(d).rstrip("\\") + "\\" for d in (name_only_roots or []))

    def favoured(self, dir_: str) -> bool:
        return bool(self._favoured) and (dir_.lower().rstrip("\\") + "\\").startswith(self._favoured)

    def plan(self, dir_: str, ext: str, size: int, attrs: int) -> tuple[str, int, int]:
        """-> (kind, state, priority)"""
        kind = kind_of(ext)
        if ext == "ts" and size > 2_000_000:
            kind = VIDEO  # MPEG transport stream, not TypeScript
        if kind not in EMBEDDABLE:
            return kind, NAME_ONLY, 99
        skip = (
            size == 0
            or (self._name_only and (dir_.lower().rstrip("\\") + "\\").startswith(self._name_only))
            or attrs & winutil.CLOUD_ATTRS  # reading would download it from the cloud
            or (kind == IMAGE and (not self.s.index_images or size < 4_000))
            or (kind == AUDIO and (not self.s.index_audio or size < 20_000))
            or (kind == VIDEO and (not self.s.index_video or size < 100_000))
            or (kind == CODE and not self.s.index_code)
            or (kind == DOC and size > 300_000_000)
        )
        if skip:
            return kind, NAME_ONLY, 99
        return kind, PENDING, priority(kind, self.favoured(dir_))


@dataclass
class ScanProgress:
    running: bool = False
    dirs: int = 0
    files: int = 0
    current: str = ""
    last_finished: float = 0.0
    last_duration: float = 0.0


class Scanner:
    def __init__(self, store: Store, clf: Classifier, planner: Planner, on_work=None):
        self.store = store
        self.clf = clf
        self.planner = planner
        self.progress = ScanProgress()
        self._on_work = on_work or (lambda: None)

    # -- one directory --------------------------------------------------------

    def scan_dir(self, con, path: str, ctx: Context) -> tuple[list[tuple[str, Context]], list[tuple[str, Context]]]:
        """Reconciles one folder with the database (not recursive).
        Returns (all subfolders to descend into, the ones that are new)."""
        files, dirs = [], []
        try:
            with os.scandir(path) as it:
                for e in it:
                    try:
                        is_dir = e.is_dir(follow_symlinks=False)
                        st = e.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    (dirs if is_dir else files).append((e.name, st))
        except OSError:
            return [], []  # unreadable right now: leave what we know about it alone

        verdict, child_ctx = self.clf.inspect(path, [f[0] for f in files], [d[0] for d in dirs], ctx)
        if verdict.skip:
            # The folder keeps its own entry, so an installed program or game can
            # still be found by name; only its contents are left out.
            self.store.delete_subtree(con, path)
            return [], []

        existing = self.store.dir_entries(path)
        seen: set[str] = set()
        inserts, updates, dropped = [], [], []
        queued = False

        for name, st in files:
            attrs = getattr(st, "st_file_attributes", 0)
            if skip_file(name, attrs) or self.clf.gitignored(join(path, name), False, child_ctx):
                continue
            seen.add(name)
            ext = ext_of(name)
            kind, state, prio = self.planner.plan(path, ext, st.st_size, attrs)
            old = existing.get(name)
            if old is None:
                inserts.append((path, name, ext, kind, st.st_size, st.st_mtime, state, prio))
                queued |= state == PENDING
            else:
                oid, osize, omtime, okind, ostate = old
                changed = osize != st.st_size or omtime != st.st_mtime or okind != kind
                replanned = (ostate == NAME_ONLY) != (state == NAME_ONLY)
                if changed or replanned:
                    updates.append((st.st_size, st.st_mtime, kind, state, prio, oid))
                    queued |= state == PENDING
                    if state == NAME_ONLY and ostate != NAME_ONLY:
                        dropped.append(oid)  # no longer read: forget what was read before

        descend, fresh = [], []
        for name, st in dirs:
            attrs = getattr(st, "st_file_attributes", 0)
            if self.clf.judge_name(path, name, attrs, child_ctx).skip:
                continue
            seen.add(name)
            child = (join(path, name), child_ctx)
            descend.append(child)
            if name not in existing:
                inserts.append((path, name, "", FOLDER, 0, st.st_mtime, NAME_ONLY, 99))
                fresh.append(child)

        gone_ids = []
        for name, (oid, _s, _m, okind, _st) in existing.items():
            if name not in seen:
                gone_ids.append(oid)
                if okind == FOLDER:
                    self.store.delete_subtree(con, join(path, name))
        if inserts:
            self.store.insert_files(con, inserts)
        if updates:
            self.store.update_files(con, updates)
        if dropped:
            self.store.clear_chunks(con, dropped)
        if gone_ids:
            self.store.delete_files(con, gone_ids)
        if queued:
            self._on_work()
        self.progress.files += len(files)
        return descend, fresh

    # -- recursive walk -------------------------------------------------------

    def walk(self, start: list[tuple[str, Context]], stop: threading.Event, skip: set[str] | None = None) -> None:
        """Depth-first walk from `start`, committing in batches so other writers
        are never locked out for long."""
        stack = list(reversed(start))
        skip = skip or set()
        while stack and not stop.is_set():
            deadline = time.monotonic() + 0.25
            with self.store.tx() as con:
                n = 0
                while stack and n < 300 and time.monotonic() < deadline:
                    path, ctx = stack.pop()
                    if _norm(path) in skip:
                        continue
                    self.progress.current = path
                    self.progress.dirs += 1
                    children, _ = self.scan_dir(con, path, ctx)
                    stack.extend(reversed(children))
                    n += 1

    def full_scan(self, roots: list[str], first: list[str], stop: threading.Event) -> None:
        """Scans `first` (the user's personal folders) and then everything else."""
        p = self.progress = ScanProgress(running=True)
        t0 = time.monotonic()
        clear_cache()
        self._purge_removed_roots(roots)
        done: set[str] = set()
        for folder in first:
            if stop.is_set():
                break
            verdict, _, ctx = self.clf.resolve(folder)
            if verdict.skip or not any(_norm(folder).startswith(_norm(r)) for r in roots):
                continue
            self.walk([(folder, ctx)], stop, skip=done)
            done.add(_norm(folder))
        for root in roots:
            if stop.is_set():
                break
            verdict, _, ctx = self.clf.resolve(root)
            if not verdict.skip:
                self.walk([(root, ctx)], stop, skip=done)
        p.running = False
        p.current = ""
        p.last_finished = time.time()
        p.last_duration = time.monotonic() - t0
        log.info("scan finished: %d folders, %d files in %.1fs", p.dirs, p.files, p.last_duration)

    def _purge_removed_roots(self, roots: list[str]) -> None:
        sig = "|".join(sorted(_norm(r) for r in roots))
        if self.store.get_meta("roots") == sig:
            return
        keep = tuple(_norm(r).rstrip("\\") + "\\" for r in roots)
        with self.store.tx() as con:
            stale = [
                d
                for (d,) in con.execute("SELECT DISTINCT dir FROM files")
                if not (d.lower().rstrip("\\") + "\\").startswith(keep)
            ]
            for d in stale:
                ids = [r[0] for r in con.execute("SELECT id FROM files WHERE dir=?", (d,))]
                self.store.delete_files(con, ids)
        self.store.set_meta("roots", sig)


class Watcher:
    """Turns raw file-system events into rescans of the folders they touched."""

    SETTLE_S = 1.5

    def __init__(self, scanner: Scanner, clf: Classifier, roots: list[str]):
        self.scanner = scanner
        self.clf = clf
        self.roots = roots
        self._dirty: dict[str, float] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._observer = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer

        outer = self

        class Handler(FileSystemEventHandler):
            def on_any_event(self, event):
                if event.event_type in ("opened", "closed", "closed_no_write"):
                    return
                if event.is_directory and event.event_type == "modified":
                    return
                for p in (event.src_path, getattr(event, "dest_path", "")):
                    if p:
                        outer._touch(os.fsdecode(p))

        self._observer = Observer()
        for root in self.roots:
            try:
                self._observer.schedule(Handler(), root, recursive=True)
            except OSError as e:
                log.warning("cannot watch %s: %s", root, e)
        self._observer.daemon = True
        self._observer.start()
        self._thread = threading.Thread(target=self._run, name="bws-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._observer:
            self._observer.stop()

    def _touch(self, path: str) -> None:
        if self.clf.quick_reject(path):
            return
        parent = os.path.dirname(path)
        with self._lock:
            self._dirty[parent] = time.monotonic()

    def _run(self) -> None:
        while not self._stop.wait(0.7):
            cutoff = time.monotonic() - self.SETTLE_S
            with self._lock:
                ready = [d for d, t in self._dirty.items() if t <= cutoff]
                for d in ready:
                    del self._dirty[d]
            for d in ready[:500]:
                try:
                    self._rescan(d)
                except Exception:
                    log.exception("rescan of %s failed", d)

    def _rescan(self, dir_: str) -> None:
        if not os.path.isdir(dir_):
            # The folder itself went away: its parent's rescan removes it.
            parent = os.path.dirname(dir_)
            if parent != dir_ and os.path.isdir(parent):
                self._rescan(parent)
            return
        clear_cache()
        verdict, _, ctx = self.clf.resolve(dir_)
        if verdict.skip:
            return
        with self.scanner.store.tx() as con:
            _, fresh = self.scanner.scan_dir(con, dir_, ctx)
        if fresh:
            self.scanner.walk(fresh, self._stop)


@dataclass
class Draft:
    """A file's content, decoded and waiting to be embedded."""

    file: FileRow
    items: list[tuple[int, object, str | None, int | None, float | None]] = field(default_factory=list)
    # (modality, payload, stored text, page, t0)
    error: str | None = None
    empty_reason: str | None = None


class EmbedWorker:
    IDLE_UNLOAD_S = 90

    def __init__(self, store: Store, embedder, settings: Settings):
        self.store = store
        self.embedder = embedder
        self.s = settings
        self.status = "starting"
        self.paused_by_user = False
        self.work = threading.Event()
        self.work.set()
        self._stop = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="bws-extract")
        self._thread: threading.Thread | None = None
        self.processed = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="bws-embed", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.work.set()

    def _pause_reason(self) -> str | None:
        if self.paused_by_user:
            return "paused"
        if self.s.pause_when_fullscreen and winutil.fullscreen_app_running():
            return "paused while a fullscreen app is running"
        if self.s.pause_on_battery and winutil.on_battery():
            return "paused on battery"
        return None

    def _run(self) -> None:
        idle_since = time.monotonic()
        while not self._stop.is_set():
            try:
                reason = self._pause_reason()
                if reason:
                    self.status = reason
                    if self.embedder.loaded and time.monotonic() - idle_since > 20:
                        self.embedder.unload()  # give the GPU back to whatever needs it
                    self._stop.wait(3)
                    continue
                batch = self.store.next_pending(64)
                if not batch:
                    self.status = "idle"
                    if self.embedder.loaded and time.monotonic() - idle_since > self.IDLE_UNLOAD_S:
                        self.embedder.unload()
                    self.work.clear()
                    self.work.wait(10)
                    continue
                self.status = "indexing"
                group = _GROUP[batch[0].kind]
                files = [f for f in batch if _GROUP[f.kind] == group][: _GROUP_FILES[group]]
                self._process(group, files)
                self.processed += len(files)
                idle_since = time.monotonic()
            except Exception:
                log.exception("embed loop error")
                self._stop.wait(5)

    # -- decoding -------------------------------------------------------------

    @staticmethod
    def _draft(f: FileRow) -> Draft:
        d = Draft(f)
        path = f.path
        try:
            if f.kind in (TEXT, CODE, DOC):
                try:
                    for c in extract.extract_chunks(path, f.ext):
                        d.items.append((M_TEXT, (f.name, c.text), c.text, c.page, None))
                except extract.NoText as e:
                    if f.ext == "pdf":
                        # A scan: no words to read, but it can still be found by sight.
                        for page, img in extract.pdf_page_images(path):
                            d.items.append((M_IMAGE, img, None, page, None))
                    if not d.items:
                        d.empty_reason = str(e)
            elif f.kind == IMAGE:
                d.items.append((M_IMAGE, media.load_image(path), None, None, None))
            elif f.kind == AUDIO:
                audio = media.load_audio(path)
                if audio.tags:
                    d.items.append((M_TEXT, (f.name, audio.tags), audio.tags, None, None))
                for w in audio.windows:
                    d.items.append((M_AUDIO, w.samples, None, None, w.t0))
            elif f.kind == VIDEO:
                segments, _ = media.load_video(path)
                for seg in segments:
                    d.items.append((M_VIDEO, seg.frames, None, None, seg.t0))
        except media.Unusable as e:
            d.empty_reason = str(e)
        except FileNotFoundError:
            d.empty_reason = "file disappeared"
        except Exception as e:  # corrupt or unsupported file: record it and move on
            d.error = f"{type(e).__name__}: {e}"[:300]
        return d

    # -- embedding ------------------------------------------------------------

    def _decoded(self, files: list[FileRow]):
        """Decodes files on the pool, in order, a few ahead of the one being handed out,
        so a batch of scanned PDFs is never held in memory all at once."""
        futures = [self._pool.submit(self._draft, f) for f in files[:_DECODE_AHEAD]]
        nxt = len(futures)
        for i in range(len(files)):
            d = futures[i].result()
            futures[i] = None
            if nxt < len(files):
                futures.append(self._pool.submit(self._draft, files[nxt]))
                nxt += 1
            yield d

    def _process(self, group: str, files: list[FileRow]) -> None:
        t0 = time.monotonic()
        embed_s = 0.0
        pieces = 0
        ready: list[Draft] = []
        waiting = 0

        def flush() -> None:
            nonlocal embed_s, pieces, ready, waiting
            t = time.monotonic()
            self._embed(ready)
            embed_s += time.monotonic() - t
            pieces += waiting
            ready, waiting = [], 0

        for d in self._decoded(files):
            if self._stop.is_set():
                return
            if d.error:
                self.store.finish_file(d.file, [], FAILED, d.error)
            elif not d.items:
                self.store.finish_file(d.file, [], NAME_ONLY, d.empty_reason)
            else:
                ready.append(d)
                waiting += len(d.items)
                if waiting >= _GROUP_ITEMS[group]:
                    flush()
        flush()
        log.info(
            "%s: %d files, %d pieces, decode %.1fs, embed %.1fs",
            group, len(files), pieces, time.monotonic() - t0 - embed_s, embed_s,
        )

    def _embed(self, drafts: list[Draft]) -> None:
        if not drafts or self._stop.is_set():
            return
        try:
            vecs = self._embed_items([it for d in drafts for it in d.items])
        except Exception as e:
            if len(drafts) > 1:
                # One bad file should not sink the batch: retry them one by one.
                for d in drafts:
                    self._embed([d])
            else:
                log.warning("embedding failed for %s: %s", drafts[0].file.path, e)
                self.store.finish_file(drafts[0].file, [], FAILED, f"{type(e).__name__}: {e}"[:300])
            return
        i = 0
        for d in drafts:
            pieces = [
                Piece(mod, vecs[i + k], text, page, t0) for k, (mod, _payload, text, page, t0) in enumerate(d.items)
            ]
            i += len(d.items)
            self.store.finish_file(d.file, pieces, DONE)

    def _embed_items(self, items: list) -> list:
        out: list = [None] * len(items)
        by_mod: dict[int, list[int]] = {}
        for idx, it in enumerate(items):
            by_mod.setdefault(it[0], []).append(idx)
        fns = {
            M_TEXT: self.embedder.embed_documents,
            M_IMAGE: self.embedder.embed_images,
            M_AUDIO: self.embedder.embed_audio,
            M_VIDEO: self.embedder.embed_video,
        }
        for mod, idxs in by_mod.items():
            vecs = fns[mod]([items[i][1] for i in idxs])
            for i, v in zip(idxs, vecs):
                out[i] = v
        return out
