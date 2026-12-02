"""The index: one SQLite database plus an in-memory matrix of embeddings.

SQLite holds everything durable (file list, filename trigram index, text chunks, a
full-text index over them, and each chunk's embedding as a blob). On startup the
embeddings are loaded into a single float32 matrix that is searched by brute force,
which is exact and takes a few milliseconds for a few hundred thousand chunks.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bws.kinds import KIND_CODES

SCHEMA_VERSION = 1

PENDING, DONE, NAME_ONLY, FAILED = 0, 1, 2, 3

# Chunk modalities: what the embedding was computed from.
M_TEXT, M_IMAGE, M_AUDIO, M_VIDEO = 0, 1, 2, 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS files(
    id INTEGER PRIMARY KEY,
    dir TEXT NOT NULL,
    name TEXT NOT NULL,
    ext TEXT NOT NULL,
    kind TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    state INTEGER NOT NULL,
    prio INTEGER NOT NULL DEFAULT 99,
    err TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS files_dir_name ON files(dir, name);
CREATE INDEX IF NOT EXISTS files_name ON files(name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS files_pending ON files(prio, mtime DESC) WHERE state = 0;
-- Status counts read only this, instead of every row of a large table.
CREATE INDEX IF NOT EXISTS files_state ON files(state, kind);

CREATE VIRTUAL TABLE IF NOT EXISTS names_fts USING fts5(
    name, content='files', content_rowid='id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
    INSERT INTO names_fts(rowid, name) VALUES (new.id, new.name);
END;
CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
    INSERT INTO names_fts(names_fts, rowid, name) VALUES ('delete', old.id, old.name);
END;

CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    modality INTEGER NOT NULL,
    text BLOB,
    page INTEGER,
    t0 REAL,
    vec BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    text, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 2'
);
"""


@dataclass
class FileRow:
    id: int
    dir: str
    name: str
    ext: str
    kind: str
    size: int
    mtime: float
    state: int

    @property
    def path(self) -> str:
        return join(self.dir, self.name)


@dataclass
class Piece:
    """One embedded unit of a file, ready to store."""

    modality: int
    vec: np.ndarray
    text: str | None = None
    page: int | None = None
    t0: float | None = None


def join(dir_: str, name: str) -> str:
    return dir_ + name if dir_.endswith("\\") or dir_.endswith("/") else dir_ + "\\" + name


def _subtree_range(path: str) -> tuple[str, str]:
    """Half-open range of `dir` values strictly inside `path`."""
    base = path.rstrip("\\") + "\\"
    return base, base[:-1] + "]"  # ']' is the character after '\'


class VectorIndex:
    """Growable matrix of unit vectors with exact top-k search."""

    def __init__(self, dim: int):
        self.dim = dim
        self._lock = threading.RLock()
        self._cap = 1024
        self.n = 0
        self.mat = np.zeros((self._cap, dim), dtype=np.float32)
        self.chunk_ids = np.zeros(self._cap, dtype=np.int64)
        self.file_ids = np.zeros(self._cap, dtype=np.int64)
        self.modality = np.zeros(self._cap, dtype=np.uint8)
        self.fkind = np.zeros(self._cap, dtype=np.uint8)
        self.alive = np.zeros(self._cap, dtype=bool)
        self._rows_of_file: dict[int, list[int]] = {}
        self._dead = 0

    def _grow(self, need: int) -> None:
        if self.n + need <= self._cap:
            return
        cap = max(self._cap * 2, self.n + need)
        for attr in ("mat", "chunk_ids", "file_ids", "modality", "fkind", "alive"):
            old = getattr(self, attr)
            new = np.zeros((cap,) + old.shape[1:], dtype=old.dtype)
            new[: self.n] = old[: self.n]
            setattr(self, attr, new)
        self._cap = cap

    def add(self, chunk_ids, file_ids, modality, fkind, vecs: np.ndarray) -> None:
        k = len(chunk_ids)
        if not k:
            return
        with self._lock:
            self._grow(k)
            s = slice(self.n, self.n + k)
            self.mat[s] = vecs
            self.chunk_ids[s] = chunk_ids
            self.file_ids[s] = file_ids
            self.modality[s] = modality
            self.fkind[s] = fkind
            self.alive[s] = True
            for row, fid in zip(range(self.n, self.n + k), file_ids):
                self._rows_of_file.setdefault(int(fid), []).append(row)
            self.n += k

    def remove_files(self, file_ids) -> None:
        with self._lock:
            for fid in file_ids:
                rows = self._rows_of_file.pop(int(fid), None)
                if rows:
                    self.alive[rows] = False
                    self.mat[rows] = 0.0
                    self._dead += len(rows)
            if self._dead > 4096 and self._dead > self.n // 3:
                self._compact()

    def _compact(self) -> None:
        keep = np.flatnonzero(self.alive[: self.n])
        for attr in ("mat", "chunk_ids", "file_ids", "modality", "fkind", "alive"):
            arr = getattr(self, attr)
            arr[: len(keep)] = arr[keep]
        self.n = len(keep)
        self.alive[self.n :] = False
        self._dead = 0
        self._rows_of_file = {}
        for row, fid in enumerate(self.file_ids[: self.n]):
            self._rows_of_file.setdefault(int(fid), []).append(row)

    def scores(self, q: np.ndarray, hub: np.ndarray | None = None):
        """Cosine similarity of `q` against every chunk, minus each chunk's similarity
        to `hub` when given. Returns a snapshot:
        (scores, chunk_ids, file_ids, modality, fkind, alive)."""
        with self._lock:
            n = self.n
            ref = q.astype(np.float32) if hub is None else (q - hub).astype(np.float32)
            sims = self.mat[:n] @ ref
            return (
                sims,
                self.chunk_ids[:n].copy(),
                self.file_ids[:n].copy(),
                self.modality[:n].copy(),
                self.fkind[:n].copy(),
                self.alive[:n].copy(),
            )

    def __len__(self) -> int:
        return self.n - self._dead


class Reader:
    """Read-only access to the index. The search window uses this on its own, in a
    different process from the indexer, so it never waits for the indexer's work."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        self._local = threading.local()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, check_same_thread=False, timeout=60)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA temp_store=MEMORY")
        con.execute("PRAGMA cache_size=-65536")
        return con

    @property
    def r(self) -> sqlite3.Connection:
        """A read connection owned by the calling thread."""
        con = getattr(self._local, "con", None)
        if con is None:
            con = self._local.con = self._connect()
        return con

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        try:
            row = self.r.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        except sqlite3.OperationalError:  # not created yet
            return default
        return row[0] if row else default

    # -- search helpers -------------------------------------------------------

    def files_by_ids(self, ids) -> dict[int, FileRow]:
        out: dict[int, FileRow] = {}
        ids = [int(i) for i in ids]
        for i in range(0, len(ids), 500):
            part = ids[i : i + 500]
            q = f"SELECT id, dir, name, ext, kind, size, mtime, state FROM files WHERE id IN ({','.join('?' * len(part))})"
            for row in self.r.execute(q, part):
                out[row[0]] = FileRow(*row)
        return out

    def chunks_by_ids(self, ids) -> dict[int, tuple[int, int, str | None, int | None, float | None]]:
        """chunk id -> (file_id, modality, text, page, t0)"""
        out = {}
        ids = [int(i) for i in ids]
        for i in range(0, len(ids), 500):
            part = ids[i : i + 500]
            q = f"SELECT id, file_id, modality, text, page, t0 FROM chunks WHERE id IN ({','.join('?' * len(part))})"
            for cid, fid, mod, blob, page, t0 in self.r.execute(q, part):
                text = zlib.decompress(blob).decode("utf-8", "replace") if blob else None
                out[cid] = (fid, mod, text, page, t0)
        return out

    def name_matches(self, fts_query: str, limit: int) -> list[int]:
        try:
            return [
                r[0]
                for r in self.r.execute(
                    "SELECT rowid FROM names_fts WHERE names_fts MATCH ? ORDER BY rank LIMIT ?", (fts_query, limit)
                )
            ]
        except sqlite3.OperationalError:
            return []

    def name_prefix(self, prefix: str, limit: int) -> list[int]:
        """Fallback for queries too short for the trigram index."""
        like = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        return [
            r[0]
            for r in self.r.execute("SELECT id FROM files WHERE name LIKE ? ESCAPE '\\' LIMIT ?", (like, limit))
        ]

    def content_matches(self, fts_query: str, limit: int) -> list[tuple[int, float]]:
        """(chunk id, bm25 rank) for chunks containing the query words. Lower rank is better."""
        try:
            return self.r.execute(
                "SELECT rowid, rank FROM chunk_fts WHERE chunk_fts MATCH ? ORDER BY rank LIMIT ?", (fts_query, limit)
            ).fetchall()
        except sqlite3.OperationalError:
            return []


class Store(Reader):
    def __init__(self, path: Path | str, dim: int, model: str = ""):
        super().__init__(path)
        self.dim = dim
        self.wlock = threading.RLock()
        self._w = self._connect()
        with self.wlock:
            self._w.executescript(_SCHEMA)
            self._w.commit()
            self._check_compat(model)
            self._update_queue_order()
        self.vectors = VectorIndex(dim)
        self._load_vectors()

    # -- connections ----------------------------------------------------------

    @contextmanager
    def tx(self):
        with self.wlock:
            try:
                yield self._w
                self._w.commit()
            except BaseException:
                self._w.rollback()
                raise

    def close(self) -> None:
        with self.wlock:
            self._w.close()

    # -- meta -----------------------------------------------------------------

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._w.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self.tx() as con:
            con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))

    def _check_compat(self, model: str) -> None:
        """Embeddings from a different model or size can't be compared, so drop them
        and queue every file for re-embedding. The file list is kept."""
        sig = json.dumps({"v": SCHEMA_VERSION, "dim": self.dim, "model": model})
        old = self.get_meta("signature")
        if old == sig:
            return
        if old is not None:
            with self.tx() as con:
                con.execute("DELETE FROM chunks")
                con.execute("DELETE FROM chunk_fts")
                con.execute(f"UPDATE files SET state={PENDING}, err=NULL WHERE state IN ({DONE},{FAILED})")
        self.set_meta("signature", sig)

    def _update_queue_order(self) -> None:
        """Files queued under the old order (sound and video straight after the other
        kinds in the same folders) move behind all text and images. Priority 99 is
        "name only" and stays."""
        if self.get_meta("queue_order") == "2":
            return
        with self.tx() as con:
            con.execute(
                "UPDATE files SET prio = CASE kind WHEN 'audio' THEN 20 ELSE 21 END + (CASE WHEN prio < 10 THEN 0 ELSE 10 END) "
                "WHERE kind IN ('audio', 'video') AND prio < 20"
            )
        self.set_meta("queue_order", "2")

    def _load_vectors(self) -> None:
        cur = self.r.execute(
            "SELECT c.id, c.file_id, c.modality, f.kind, c.vec FROM chunks c JOIN files f ON f.id = c.file_id"
        )
        while True:
            rows = cur.fetchmany(20000)
            if not rows:
                break
            vecs = np.frombuffer(b"".join(r[4] for r in rows), dtype=np.float16).reshape(len(rows), self.dim)
            self.vectors.add(
                [r[0] for r in rows],
                [r[1] for r in rows],
                [r[2] for r in rows],
                [KIND_CODES.get(r[3], 7) for r in rows],
                vecs.astype(np.float32),
            )

    # -- scanning -------------------------------------------------------------

    def dir_entries(self, dir_: str) -> dict[str, tuple[int, int, float, str, int]]:
        """name -> (id, size, mtime, kind, state) for everything directly in `dir_`."""
        rows = self.r.execute("SELECT name, id, size, mtime, kind, state FROM files WHERE dir=?", (dir_,))
        return {r[0]: (r[1], r[2], r[3], r[4], r[5]) for r in rows}

    def insert_files(self, con, rows: list[tuple]) -> None:
        """rows: (dir, name, ext, kind, size, mtime, state, prio)"""
        con.executemany(
            "INSERT OR IGNORE INTO files(dir, name, ext, kind, size, mtime, state, prio) VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )

    def update_files(self, con, rows: list[tuple]) -> None:
        """rows: (size, mtime, kind, state, prio, id). Old chunks stay searchable until
        the file is re-embedded."""
        con.executemany("UPDATE files SET size=?, mtime=?, kind=?, state=?, prio=?, err=NULL WHERE id=?", rows)

    def delete_files(self, con, ids: list[int]) -> None:
        if not ids:
            return
        for i in range(0, len(ids), 500):
            part = ids[i : i + 500]
            marks = ",".join("?" * len(part))
            chunk_ids = [r[0] for r in con.execute(f"SELECT id FROM chunks WHERE file_id IN ({marks})", part)]
            for j in range(0, len(chunk_ids), 500):
                cp = chunk_ids[j : j + 500]
                cm = ",".join("?" * len(cp))
                con.execute(f"DELETE FROM chunk_fts WHERE rowid IN ({cm})", cp)
            con.execute(f"DELETE FROM chunks WHERE file_id IN ({marks})", part)
            con.execute(f"DELETE FROM files WHERE id IN ({marks})", part)
        self.vectors.remove_files(ids)

    def clear_chunks(self, con, ids: list[int]) -> None:
        """Drops the embedded content of files that stay listed by name."""
        for i in range(0, len(ids), 500):
            part = ids[i : i + 500]
            marks = ",".join("?" * len(part))
            chunk_ids = [r[0] for r in con.execute(f"SELECT id FROM chunks WHERE file_id IN ({marks})", part)]
            for j in range(0, len(chunk_ids), 500):
                cp = chunk_ids[j : j + 500]
                con.execute(f"DELETE FROM chunk_fts WHERE rowid IN ({','.join('?' * len(cp))})", cp)
            con.execute(f"DELETE FROM chunks WHERE file_id IN ({marks})", part)
        self.vectors.remove_files(ids)

    def delete_subtree(self, con, path: str) -> int:
        """Removes everything below folder `path` (not the folder's own row)."""
        lo, hi = _subtree_range(path)
        ids = [r[0] for r in con.execute("SELECT id FROM files WHERE dir=? OR (dir>=? AND dir<?)", (path, lo, hi))]
        self.delete_files(con, ids)
        return len(ids)

    def has_subtree(self, path: str) -> bool:
        lo, hi = _subtree_range(path)
        row = self.r.execute(
            "SELECT 1 FROM files WHERE dir=? OR (dir>=? AND dir<?) LIMIT 1", (path, lo, hi)
        ).fetchone()
        return row is not None

    def top_dirs(self) -> list[str]:
        return [r[0] for r in self.r.execute("SELECT DISTINCT substr(dir, 1, 3) FROM files")]

    def file_by_path(self, dir_: str, name: str) -> FileRow | None:
        row = self.r.execute(
            "SELECT id, dir, name, ext, kind, size, mtime, state FROM files WHERE dir=? AND name=?", (dir_, name)
        ).fetchone()
        return FileRow(*row) if row else None

    # -- embedding queue ------------------------------------------------------

    def next_pending(self, limit: int) -> list[FileRow]:
        rows = self.r.execute(
            "SELECT id, dir, name, ext, kind, size, mtime, state FROM files "
            "WHERE state=0 ORDER BY prio, mtime DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [FileRow(*r) for r in rows]

    def finish_file(self, f: FileRow, pieces: list[Piece], state: int = DONE, err: str | None = None) -> None:
        """Replaces a file's chunks and records the outcome, unless the file changed
        on disk while we were working on it (then it stays queued)."""
        with self.tx() as con:
            cur = con.execute("SELECT size, mtime, kind FROM files WHERE id=?", (f.id,)).fetchone()
            if cur is None:
                return
            old = [r[0] for r in con.execute("SELECT id FROM chunks WHERE file_id=?", (f.id,))]
            for j in range(0, len(old), 500):
                cp = old[j : j + 500]
                con.execute(f"DELETE FROM chunk_fts WHERE rowid IN ({','.join('?' * len(cp))})", cp)
            con.execute("DELETE FROM chunks WHERE file_id=?", (f.id,))
            new_ids = []
            for seq, p in enumerate(pieces):
                blob = zlib.compress(p.text.encode("utf-8"), 3) if p.text else None
                c = con.execute(
                    "INSERT INTO chunks(file_id, seq, modality, text, page, t0, vec) VALUES (?,?,?,?,?,?,?)",
                    (f.id, seq, p.modality, blob, p.page, p.t0, p.vec.astype(np.float16).tobytes()),
                )
                new_ids.append(c.lastrowid)
                if p.text:
                    con.execute("INSERT INTO chunk_fts(rowid, text) VALUES (?,?)", (c.lastrowid, p.text))
            changed = (cur[0], cur[1]) != (f.size, f.mtime)
            if not changed:
                con.execute("UPDATE files SET state=?, err=? WHERE id=?", (state, err, f.id))
            self.vectors.remove_files([f.id])
            if pieces:
                self.vectors.add(
                    new_ids,
                    [f.id] * len(pieces),
                    [p.modality for p in pieces],
                    [KIND_CODES.get(cur[2], 7)] * len(pieces),
                    np.stack([p.vec for p in pieces]).astype(np.float16).astype(np.float32),
                )

    def retry_failed(self) -> None:
        with self.tx() as con:
            con.execute(f"UPDATE files SET state={PENDING}, err=NULL WHERE state={FAILED}")

    # -- stats ----------------------------------------------------------------

    def stats(self) -> dict:
        by_state = dict(self.r.execute("SELECT state, count(*) FROM files GROUP BY state").fetchall())
        pending_kinds = dict(self.r.execute("SELECT kind, count(*) FROM files WHERE state=0 GROUP BY kind").fetchall())
        return {
            "files": sum(by_state.values()),
            "pending": by_state.get(PENDING, 0),
            "done": by_state.get(DONE, 0),
            "failed": by_state.get(FAILED, 0),
            "chunks": len(self.vectors),
            "pending_kinds": pending_kinds,
        }
