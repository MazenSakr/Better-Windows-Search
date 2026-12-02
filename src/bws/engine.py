"""Ties the pieces together: one object the UI and the CLI both talk to."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler

from bws import winutil
from bws.allfiles import NameIndex
from bws.apps import Launcher
from bws.classify import Classifier
from bws.config import Settings, data_dir
from bws.embedder import QueryCache, create_embedder
from bws.indexer import EmbedWorker, Planner, Scanner, Watcher
from bws.search import BACKGROUND_QUERIES, Result, Searcher
from bws.store import Store

log = logging.getLogger("bws")


def setup_logging(console: bool = False, name: str = "bws.log") -> None:
    """`name`: the search window logs to its own file, since two processes rotating
    one file would trip over each other."""
    root = logging.getLogger("bws")
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = RotatingFileHandler(data_dir() / name, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if console:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)


@dataclass
class Status:
    text: str
    files: int
    pending: int
    scanning: bool
    paused: bool
    busy: bool  # True while there is still work to do


class Engine:
    def __init__(self, settings: Settings | None = None, index_embedder=None, query_embedder=None):
        self.s = settings or Settings.load()
        self.roots = [os.path.normpath(r) for r in self.s.roots if os.path.isdir(r)] or winutil.fixed_drives()
        self.favoured = winutil.known_folders()
        self.clf = Classifier(protected=self.favoured + self.roots, exclude=self.s.exclude, include=self.s.include)
        self.store = Store(data_dir() / "index.db", self.s.dim, self.s.model)
        # Real disks first; streaming cloud drives are slow to list, so they go last.
        self.cloud_roots = [r for r in self.roots if winutil.is_virtual_drive(r)]
        self.roots.sort(key=lambda r: r in self.cloud_roots)
        name_only = [] if self.s.index_cloud_drive_contents else self.cloud_roots
        self.planner = Planner(self.s, self.favoured, name_only)

        self.index_embedder = index_embedder or create_embedder(
            self.s.model, self.s.dim, self.s.device, towers="all", image_detail=self.s.image_detail
        )
        self.query_embedder = query_embedder or create_embedder(self.s.model, self.s.dim, self.s.device, towers="text")
        self.worker = EmbedWorker(self.store, self.index_embedder, self.s)
        self.scanner = Scanner(self.store, self.clf, self.planner, on_work=self.worker.work.set)
        # Streaming drives do not report changes reliably; the periodic scan covers them.
        self.watcher = Watcher(self.scanner, self.clf, [r for r in self.roots if r not in self.cloud_roots])
        self.searcher = Searcher(self.store, QueryCache(self.query_embedder.embed_query), self.favoured)
        self.launcher = Launcher(data_dir()) if self.s.launch_apps else None
        self.all_files = NameIndex(data_dir(), enabled=self.s.all_files)
        self.voice = None
        if self.s.voice_search:
            from bws.voice import Transcriber

            self.voice = Transcriber(self.s.voice_model, self.s.voice_language)
        self.searcher.launcher = self.launcher
        self.searcher.all_files = self.all_files

        self._stop = threading.Event()
        self._rescan = threading.Event()
        self._threads: list[threading.Thread] = []
        self.query_model_error: str | None = None

    # -- lifecycle ------------------------------------------------------------

    def start(self, watch: bool = True, embed: bool = True, warm: bool = True, extras: bool = True) -> None:
        self.scanner.progress.running = True  # a scan is about to begin
        if extras:
            if self.launcher:
                self.launcher.start()
            self.all_files.start()
        self._spawn(self._scan_loop, "bws-scan")
        if warm:
            self._spawn(self._warm_query_model, "bws-warm")
        if watch:
            try:
                self.watcher.start()
            except Exception:
                log.exception("file watcher failed to start; relying on periodic scans")
        if embed:
            self.worker.start()

    def stop(self) -> None:
        self._stop.set()
        self._rescan.set()
        self.worker.stop()
        self.watcher.stop()
        self.all_files.stop()
        if self.launcher:
            self.launcher.stop()

    def _spawn(self, fn, name: str) -> None:
        t = threading.Thread(target=fn, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def _scan_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.scanner.full_scan(self.roots, self.favoured, self._stop)
            except Exception:
                log.exception("scan failed")
            self._rescan.wait(max(0.25, self.s.rescan_hours) * 3600)
            self._rescan.clear()

    def load_search_model(self) -> None:
        """Loads the query model and the background reference used to score matches."""
        self.query_embedder.load()
        if self.searcher.hub is None:
            self.searcher.hub = self.query_embedder.embed_queries(BACKGROUND_QUERIES).mean(axis=0)

    def _warm_query_model(self) -> None:
        try:
            self.load_search_model()
        except Exception as e:
            self.query_model_error = f"{type(e).__name__}: {e}"
            log.exception("could not load the search model")

    # -- controls -------------------------------------------------------------

    def rescan(self) -> None:
        self._rescan.set()

    def set_paused(self, paused: bool) -> None:
        self.worker.paused_by_user = paused
        self.worker.work.set()

    @property
    def paused(self) -> bool:
        return self.worker.paused_by_user

    # -- queries --------------------------------------------------------------

    @property
    def semantic_ready(self) -> bool:
        return self.query_embedder.loaded and self.searcher.hub is not None

    def search(self, query: str, kinds: set[str] | None = None, semantic: bool = True) -> list[Result]:
        return self.searcher.search(query, kinds, self.s.max_results, semantic=semantic)

    def names(self, query: str, kinds: set[str] | None = None) -> list[Result]:
        return self.searcher.names(query, kinds, self.s.max_results)

    def status(self) -> Status:
        st = self.store.stats()
        scanning = self.scanner.progress.running
        pending = st["pending"]
        worker = self.worker.status
        paused = worker.startswith("paused")
        if scanning and not pending:
            text = f"Looking through your files · {self.scanner.progress.files:,} seen"
        elif pending and paused:
            text = f"Indexing {worker} · {pending:,} files left"
        elif pending:
            text = f"Learning your files · {pending:,} left" + (" · still scanning" if scanning else "")
        else:
            text = f"{st['files']:,} files ready"
        return Status(text, st["files"], pending, scanning, paused, bool(scanning or pending))
