"""Hybrid search: filenames, words inside documents, and meaning, in one ranked list.

Three signals are computed per query and merged per file:

* name     - the query appears in the file or folder name (trigram index, instant)
* text     - the query's words appear inside a document (full-text index)
* meaning  - the query is semantically close to a chunk of text, an image, an audio
             window or a video segment (embedding similarity)

Two optional extras join the list: installed apps and settings pages (`launcher`),
and filename matches among the files that were never indexed (`all_files`).

Each signal produces a score in 0..1 on a shared scale, built so that an exact
filename hit outranks everything, a strong semantic match outranks a loose substring
hit, and agreement between signals pushes a file up.
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from bws.kinds import KIND_CODES, ext_of, kind_of
from bws.store import M_AUDIO, M_IMAGE, M_TEXT, M_VIDEO, FileRow, Store

# --- semantic calibration ----------------------------------------------------
# This model's cosine similarities sit in a narrow band (about 0.55 to 0.80) whose
# centre moves with the query, the modality and the item, so raw values mean little.
# Two corrections turn them into something that can be thresholded:
#
# 1. Hub correction. Some items are a little similar to every query. Subtracting each
#    item's similarity to the average of a set of unrelated "background" queries
#    removes that, so an item has to match this query in particular.
# 2. Robust z-score per modality. A match is measured in standard deviations above
#    the bulk of its modality, where the bulk is estimated from the lower tail only
#    (2.5th and 25th percentiles). Estimating it from the mean would fail exactly when
#    a query is good: if a tenth of your photos match, they drag the mean up and
#    nothing stands out.
#
# The best of n unrelated items is already about sqrt(2 ln n) deviations out, so the
# bar rises with the size of the index. Measured on a real index (36k text chunks,
# 730 video segments): gibberish tops out between 0.9 and 1.15 times that, real
# matches score 1.4 to 3 times it.
Z_NOISE_FACTOR = 1.15
Z_FLOOR = 4.0
Z_SPAN = 3.0  # deviations above the bar that take a match most of the way to certain
MIN_ROWS_FOR_Z = 40
SD_FLOOR, SD_PRIOR = 0.015, 0.022
SEM_BASE, SEM_RANGE = 0.42, 0.45

# Unrelated everyday queries whose average embedding defines "similar to anything".
BACKGROUND_QUERIES = [
    "weather forecast for tomorrow", "how to bake bread", "football match highlights", "tax return form",
    "birthday party photos", "python function to sort a list", "love song with guitar",
    "history of the roman empire", "car engine repair manual", "meeting notes from monday",
    "a cat sleeping on a sofa", "stock market news", "holiday in the mountains", "chemistry homework",
    "job application letter", "city skyline at night", "children playing in a park", "recipe for chicken soup",
    "wedding ceremony", "computer network diagram", "a man giving a speech", "hospital waiting room",
    "piano music", "invoice for services", "shopping list", "a dog running on grass", "science fiction story",
    "bank statement", "user manual for a printer", "people dancing at a concert", "sunset over the ocean",
    "a busy street market",
]


def robust_z(scores: np.ndarray) -> tuple[np.ndarray, float]:
    """z-scores against the bulk of `scores`, plus the bar a real match must clear."""
    n = len(scores)
    if n >= MIN_ROWS_FOR_Z:
        p2, p25 = np.percentile(scores, [2.5, 25])
        sd = max(SD_FLOOR, float(p25 - p2) / 1.286)  # normal: p25 - p2.5 = 1.286 sd
        mu = float(p25) + 0.674 * sd
        bar = max(Z_FLOOR, Z_NOISE_FACTOR * math.sqrt(2 * math.log(n)))
    else:
        mu, sd, bar = float(np.median(scores)), SD_PRIOR, Z_FLOOR
    return (scores - mu) / sd, bar


STOPWORDS = frozenset(
    "a an and are as at be but by for from how i in is it my of on or that the this to was "
    "what when where which who why with about into me our your".split()
)

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_FILTER = re.compile(r"\b(ext|kind):(\S+)", re.I)


# Files outside the index that match by name: a few, below the indexed ones.
UNINDEXED_SHOWN = 12
UNINDEXED_FETCH = 40


@dataclass
class Result:
    file_id: int
    path: str
    name: str
    dir: str
    kind: str
    size: int
    mtime: float
    score: float
    why: str  # name | text | meaning | app | setting
    snippet: str = ""
    page: int | None = None
    t0: float | None = None


@dataclass
class Query:
    raw: str
    text: str  # with filters removed
    tokens: list[str]
    exts: set[str]
    kinds: set[str] | None


def parse_query(raw: str, kinds: set[str] | None = None) -> Query:
    exts: set[str] = set()
    kset = set(kinds) if kinds else None
    for key, val in _FILTER.findall(raw):
        if key.lower() == "ext":
            exts.update(v.strip(".").lower() for v in val.split(",") if v.strip("."))
        elif val.lower() in KIND_CODES:
            kset = (kset or set()) | {val.lower()}
    text = _FILTER.sub(" ", raw).strip()
    tokens = [t for t in text.lower().split() if t]
    return Query(raw, text, tokens, exts, kset)


def _fts_quote(tok: str) -> str:
    return '"' + tok.replace('"', '""') + '"'


def _boundary(hay: str, idx: int) -> bool:
    return idx == 0 or not hay[idx - 1].isalnum()


def name_score(q: Query, name: str, dir_: str, is_folder: bool, mtime: float, favoured: bool, now: float) -> float:
    low = name.lower()
    stem = low if is_folder else low.rsplit(".", 1)[0]
    phrase = " ".join(q.tokens)
    if not phrase:
        return 0.0

    if stem == phrase or low == phrase:
        base = 1.0
    elif low.startswith(phrase):
        base = 0.92
    else:
        idx = low.find(phrase)
        if idx >= 0:
            base = 0.85 if _boundary(low, idx) else 0.76
        else:
            dlow = dir_.lower()
            in_name = 0
            bounded = 0
            for t in q.tokens:
                i = low.find(t)
                if i >= 0:
                    in_name += 1
                    bounded += _boundary(low, i)
                elif t not in dlow:
                    return 0.0
            if not in_name:
                return 0.0
            base = 0.52 + 0.2 * in_name / len(q.tokens) + 0.06 * bounded / len(q.tokens)

    base += 0.04 * min(1.0, len(phrase) / max(len(stem), 1))
    age_days = (now - mtime) / 86400
    if age_days < 7:
        base += 0.03
    elif age_days < 90:
        base += 0.015
    if favoured:
        base += 0.03
    base -= min(0.04, 0.004 * dir_.count("\\"))
    return max(0.05, min(base, 1.0))


def make_snippet(text: str, tokens: list[str], width: int = 260) -> str:
    """The part of a chunk around the first query word it contains."""
    flat = " ".join(text.split())
    if len(flat) <= width:
        return flat
    low = flat.lower()
    pos = min((p for p in (low.find(t) for t in tokens if len(t) > 2) if p >= 0), default=0)
    start = max(0, pos - width // 3)
    if start:
        sp = flat.find(" ", start)
        start = sp + 1 if 0 <= sp < start + 30 else start
    end = min(len(flat), start + width)
    return ("…" if start else "") + flat[start:end].rstrip() + ("…" if end < len(flat) else "")


class Searcher:
    def __init__(
        self,
        store: Store,
        embed_query: Callable[[str], np.ndarray] | None = None,
        favoured_dirs: list[str] | None = None,
    ):
        self.store = store
        self.embed_query = embed_query
        self._favoured = tuple(d.lower().rstrip("\\") + "\\" for d in (favoured_dirs or []))
        # Mean embedding of BACKGROUND_QUERIES; set once the query model has loaded.
        self.hub: np.ndarray | None = None
        self.launcher = None  # bws.apps.Launcher
        self.all_files = None  # bws.allfiles.NameIndex

    # -- helpers --------------------------------------------------------------

    def _is_favoured(self, dir_: str) -> bool:
        d = dir_.lower().rstrip("\\") + "\\"
        return d.startswith(self._favoured) if self._favoured else False

    @staticmethod
    def _passes(q: Query, f: FileRow) -> bool:
        if q.kinds and f.kind not in q.kinds:
            return False
        if q.exts and f.ext not in q.exts:
            return False
        return True

    def _result(self, f: FileRow, score: float, why: str, **kw) -> Result:
        return Result(f.id, f.path, f.name, f.dir, f.kind, f.size, f.mtime, score, why, **kw)

    # -- the three signals ----------------------------------------------------

    def _by_name(self, q: Query) -> dict[int, Result]:
        if not q.tokens:
            return {}
        long = [t for t in q.tokens if len(t) >= 3]
        ids: list[int] = []
        if long:
            ids = self.store.name_matches(" AND ".join(_fts_quote(t) for t in long), 400)
            if len(long) > 1 and len(ids) < 400:
                seen = set(ids)
                ids += [i for i in self.store.name_matches(" OR ".join(_fts_quote(t) for t in long), 600) if i not in seen]
        else:
            ids = self.store.name_prefix(q.tokens[0], 300)
        now = time.time()
        out: dict[int, Result] = {}
        for f in self.store.files_by_ids(ids).values():
            if not self._passes(q, f):
                continue
            s = name_score(q, f.name, f.dir, f.kind == "folder", f.mtime, self._is_favoured(f.dir), now)
            if s > 0:
                out[f.id] = self._result(f, s, "name")
        return out

    def _by_text(self, q: Query) -> dict[int, Result]:
        words = [w for t in q.tokens for w in _WORD.findall(t)]
        words = [w for w in words if len(w) >= 2]
        # Filler words match half of everything; keep them only if they are all there is.
        words = [w for w in words if w not in STOPWORDS] or words
        if not words:
            return {}
        parts = [_fts_quote(w) for w in words]
        parts[-1] += "*"  # the last word is probably still being typed
        hits = self.store.content_matches(" ".join(parts), 120)
        if not hits:
            return {}
        chunks = self.store.chunks_by_ids([h[0] for h in hits])
        best: dict[int, int] = {}  # file id -> best chunk id, in rank order
        for cid, _rank in hits:
            c = chunks.get(cid)
            if c and c[0] not in best:
                best[c[0]] = cid
        files = self.store.files_by_ids(best.keys())
        bonus = 0.04 * (min(len(words), 4) - 1)
        out: dict[int, Result] = {}
        pos = 0
        for fid, cid in best.items():
            f = files.get(fid)
            if f is None or not self._passes(q, f):
                continue
            _, _, text, page, t0 = chunks[cid]
            score = max(0.40, 0.64 - 0.012 * pos) + bonus
            out[fid] = self._result(f, score, "text", snippet=make_snippet(text or "", q.tokens), page=page, t0=t0)
            pos += 1
        return out

    def _by_meaning(self, q: Query) -> dict[int, Result]:
        if self.embed_query is None or len(q.text) < 3 or not len(self.store.vectors):
            return {}
        qv = self.embed_query(q.text)
        if qv is None:
            return {}
        sims, chunk_ids, file_ids, modality, fkind, alive = self.store.vectors.scores(qv, self.hub)
        if q.kinds:
            codes = [KIND_CODES[k] for k in q.kinds if k in KIND_CODES]
            eligible = alive & np.isin(fkind, codes)
        else:
            eligible = alive

        strength = np.zeros_like(sims)
        for m in (M_TEXT, M_IMAGE, M_AUDIO, M_VIDEO):
            rows = alive & (modality == m)
            if not rows.any():
                continue
            z, bar = robust_z(sims[rows])
            # Saturates smoothly, so two strong matches never tie and lose their order.
            strength[rows] = np.where(z >= bar, 1.0 - np.exp(-np.maximum(z - bar, 0.0) / Z_SPAN) + 1e-3, 0.0)
        strength[~eligible] = 0.0

        k = min(80, int((strength > 0).sum()))
        if k == 0:
            return {}
        top = np.argpartition(-strength, k - 1)[:k]
        top = top[np.argsort(-strength[top])]

        best: dict[int, int] = {}
        for row in top:
            fid = int(file_ids[row])
            if fid not in best:
                best[fid] = int(row)
        files = self.store.files_by_ids(best.keys())
        chunks = self.store.chunks_by_ids([int(chunk_ids[r]) for r in best.values()])
        out: dict[int, Result] = {}
        for fid, row in best.items():
            f = files.get(fid)
            c = chunks.get(int(chunk_ids[row]))
            if f is None or c is None or not self._passes(q, f):
                continue
            _, _, text, page, t0 = c
            score = SEM_BASE + SEM_RANGE * float(strength[row])
            out[fid] = self._result(
                f, score, "meaning", snippet=make_snippet(text, q.tokens) if text else "", page=page, t0=t0
            )
        return out

    def _apps(self, q: Query) -> list[Result]:
        if self.launcher is None or q.exts or not q.text:
            return []
        out = []
        for score, e in self.launcher.find(q.text, q.kinds):
            fid = -1 - (hash(e.target) & 0x3FFFFFFF)
            where = "App" if e.kind == "app" else (e.place or "Windows settings")
            out.append(Result(fid, e.target, e.name, where, e.kind, 0, 0.0, score, e.kind))
        return out

    def _unindexed(self, q: Query, have: set[str], limit: int) -> list[Result]:
        """Filename matches among files the classifier left out of the index."""
        if self.all_files is None:
            return []
        out = []
        for h in self.all_files.search(q, limit):
            if h.path.lower() in have:
                continue
            fid = -0x40000000 - (hash(h.path.lower()) & 0x3FFFFFFF)
            kind = "folder" if h.is_dir else kind_of(ext_of(h.name))
            out.append(Result(fid, h.path, h.name, h.dir, kind, h.size, h.mtime, h.score, "name"))
        return out

    # -- public ---------------------------------------------------------------

    def names(self, raw: str, kinds: set[str] | None = None, limit: int = 40) -> list[Result]:
        """Filename matches only. Fast enough to run on every keystroke."""
        q = parse_query(raw, kinds)
        found = list(self._by_name(q).values()) + self._apps(q)
        return sorted(found, key=lambda r: -r.score)[:limit]

    def search(self, raw: str, kinds: set[str] | None = None, limit: int = 40, semantic: bool = True) -> list[Result]:
        q = parse_query(raw, kinds)
        if not q.tokens:
            return []
        signals = [self._by_name(q), self._by_text(q)]
        if semantic:
            signals.append(self._by_meaning(q))
        return self.merge(q, signals, self._unindexed(q, set(), UNINDEXED_FETCH), limit)

    def unindexed(self, raw: str, kinds: set[str] | None = None) -> list[Result]:
        return self._unindexed(parse_query(raw, kinds), set(), UNINDEXED_FETCH)

    def merge(self, q: Query, signals: list[dict[int, Result]], unindexed: list[Result], limit: int = 40) -> list[Result]:
        """One ranked list from the per-signal matches. Leaves its inputs untouched, so
        the search window can merge again when slower signals arrive."""
        per_file: dict[int, list[Result]] = {}
        for sig in signals:
            for fid, r in sig.items():
                per_file.setdefault(fid, []).append(r)

        merged: dict[int, Result] = {}
        for fid, hits in per_file.items():
            hits = sorted(hits, key=lambda r: -r.score)
            top = replace(hits[0])
            # Agreement between signals lifts a file, but never above an exact
            # filename match unless it is one itself.
            score = top.score + sum(0.15 * h.score for h in hits[1:])
            exact_name = any(h.why == "name" and h.score >= 0.999 for h in hits)
            top.score = score if exact_name else min(score, 0.99)
            for h in hits[1:]:
                if not top.snippet and h.snippet:
                    top.snippet, top.page, top.t0 = h.snippet, h.page, h.t0
            merged[fid] = top
        found = list(merged.values()) + self._apps(q)
        have = {r.path.lower() for r in found}
        found += [r for r in unindexed if r.path.lower() not in have][:UNINDEXED_SHOWN]
        return sorted(found, key=lambda r: (-r.score, r.name.lower()))[:limit]


def format_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def describe(r: Result) -> str:
    """Short location hint for a hit inside a file."""
    if r.t0 is not None and r.kind in ("audio", "video") and r.t0 > 0:
        return f"at {format_time(r.t0)}"
    if r.page:
        return f"slide {r.page}" if r.path.lower().endswith((".pptx", ".pptm")) else f"page {r.page}"
    return ""


def pretty_dir(dir_: str) -> str:
    home = os.path.expanduser("~")
    return "~" + dir_[len(home) :] if dir_.lower().startswith(home.lower()) else dir_
