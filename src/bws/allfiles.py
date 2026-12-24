"""The name of every file on every disk, for instant filename search.

The main index only holds what the classifier thinks is worth understanding. This
module keeps a second, much cheaper list: just names and parent folders for
everything, including program files and build output, so a filename search never
comes back empty because a folder was judged uninteresting.

Two ways to build the list:

* MFT   - read the NTFS file table through the USN interface, as the "Everything"
          tool does. Takes seconds per million files but needs administrator
          rights, so it runs in a small elevated helper started by a scheduled task
          the user opts into once.
* walk  - list every folder the normal way. Needs no rights, takes minutes, and is
          repeated once a day. This is the default.

Both produce the same on-disk snapshot per drive, which the app memory-maps:

    fold.bin    b"\\n" + lowercase names joined by b"\\n" (searched with find())
    orig.bin    the same with original case, byte-for-byte aligned with fold.bin
    off.npy     start offset of each name, plus one final entry
    parent.npy  index of each entry's parent folder (-1 = drive root, -2 = unknown)
    isdir.npy   1 for folders
    meta.json   drive, count, source, and the USN journal position it reflects
"""

from __future__ import annotations

import ctypes
import json
import logging
import mmap
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from array import array
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator
from xml.sax.saxutils import escape

import numpy as np

from bws import winutil
from bws.kinds import FOLDER, ext_of, kind_of

log = logging.getLogger("bws.allfiles")

TASK_NAME = "Better Windows Search file list"
WALK_MAX_AGE = 24 * 3600
REFRESH_SECONDS = 15 * 60
ROOT, ORPHAN = -1, -2
UNINDEXED_PENALTY = 0.10  # files the classifier skipped rank just under indexed ones
_ENC = ("utf-8", "surrogatepass")

Record = tuple[int, int, bool, str]  # id, parent id, is folder, name


# --- snapshot format ---------------------------------------------------------


def _fold(name: str) -> tuple[bytes, bytes]:
    orig = name.replace("\n", "?").encode(*_ENC)
    low = name.replace("\n", "?").lower().encode(*_ENC)
    # The two blobs share one offset table, so a name whose lowercase form has a
    # different byte length (a handful of Unicode letters) is stored unfolded.
    return (low if len(low) == len(orig) else orig), orig


def write_snapshot(drive_dir: Path, records: Iterable[Record], root_id: int, meta: dict) -> Path:
    """Writes one snapshot under `drive_dir` and returns its folder."""
    drive_dir.mkdir(parents=True, exist_ok=True)
    final = drive_dir / str(int(time.time() * 1000))
    # Not tempfile.mkdtemp: it makes the folder private to its creator, and when the
    # creator is the elevated helper the app itself can no longer read the snapshot.
    tmp = drive_dir / f"tmp-{os.getpid()}-{final.name}"
    tmp.mkdir()
    ids, parents, off = array("Q"), array("Q"), array("Q")
    isdir = bytearray()
    size = 1
    with open(tmp / "fold.bin", "wb") as ff, open(tmp / "orig.bin", "wb") as fo:
        ff.write(b"\n")
        fo.write(b"\n")
        for rid, parent, is_dir, name in records:
            if rid == root_id or not name:
                continue
            low, orig = _fold(name)
            ids.append(rid)
            parents.append(parent)
            isdir.append(1 if is_dir else 0)
            off.append(size)
            ff.write(low + b"\n")
            fo.write(orig + b"\n")
            size += len(orig) + 1
    off.append(size)

    n = len(ids)
    ids_a = np.frombuffer(ids, dtype=np.uint64) if n else np.zeros(0, np.uint64)
    par_a = np.frombuffer(parents, dtype=np.uint64) if n else np.zeros(0, np.uint64)
    order = np.argsort(ids_a, kind="stable")
    sorted_ids = ids_a[order]
    pos = np.minimum(np.searchsorted(sorted_ids, par_a), max(n - 1, 0))
    found = (sorted_ids[pos] == par_a) if n else np.zeros(0, bool)
    parent_idx = np.where(found, order[pos], ORPHAN).astype(np.int32)
    parent_idx[par_a == root_id] = ROOT
    np.save(tmp / "parent.npy", parent_idx)
    np.save(tmp / "isdir.npy", np.frombuffer(bytes(isdir), dtype=np.uint8))
    np.save(tmp / "off.npy", np.frombuffer(off, dtype=np.uint64).astype(np.uint32 if size < 2**32 else np.uint64))
    meta = dict(meta, count=n, built=time.time(), checked=time.time())
    (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    os.rename(tmp, final)
    return final


def latest_snapshot(drive_dir: Path) -> Path | None:
    try:
        done = [p for p in drive_dir.iterdir() if p.name.isdigit()]
    except OSError:
        return None
    # Newest first, skipping any that cannot actually be read.
    for p in sorted(done, key=lambda p: int(p.name), reverse=True):
        if read_meta(p):
            return p
    return None


def read_meta(snapshot: Path | None) -> dict:
    if snapshot is None:
        return {}
    try:
        return json.loads((snapshot / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def touch_checked(snapshot: Path) -> None:
    meta = read_meta(snapshot)
    if meta:
        meta["checked"] = time.time()
        try:
            (snapshot / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        except OSError:
            pass


def drive_dir(data_dir: Path, root: str) -> Path:
    return data_dir / "names" / root[0].upper()


class Volume:
    """One drive's snapshot, memory-mapped."""

    def __init__(self, snapshot: Path):
        self.snapshot = snapshot
        self.meta = read_meta(snapshot)
        self.root = self.meta["root"]
        self.off = np.load(snapshot / "off.npy")
        self.parent = np.load(snapshot / "parent.npy")
        self.isdir = np.load(snapshot / "isdir.npy")
        self._files = [open(snapshot / "fold.bin", "rb"), open(snapshot / "orig.bin", "rb")]
        self.fold = mmap.mmap(self._files[0].fileno(), 0, access=mmap.ACCESS_READ)
        self.orig = mmap.mmap(self._files[1].fileno(), 0, access=mmap.ACCESS_READ)
        self.count = len(self.parent)

    def close(self) -> None:
        for m in (self.fold, self.orig):
            try:
                m.close()
            except (BufferError, ValueError):
                pass
        for f in self._files:
            f.close()

    def record_at(self, pos: int) -> int:
        """Index of the entry whose name covers byte `pos`."""
        # The needle must have the array's own type, or numpy converts the whole
        # table on every call.
        return int(np.searchsorted(self.off, self.off.dtype.type(pos), side="right")) - 1

    def _slice(self, blob, i: int) -> str:
        return blob[int(self.off[i]) : int(self.off[i + 1]) - 1].decode(*_ENC)

    def folded(self, i: int) -> str:
        return self._slice(self.fold, i)

    def name(self, i: int) -> str:
        return self._slice(self.orig, i)

    def dir_of(self, i: int) -> str | None:
        """Full path of the folder holding entry `i`, or None if it cannot be resolved."""
        parts: list[str] = []
        p = int(self.parent[i])
        for _ in range(128):
            if p == ROOT:
                tail = "\\".join(reversed(parts))
                return self.root + tail if tail else self.root.rstrip("\\") + "\\"
            if p < 0:
                return None
            parts.append(self.name(p))
            p = int(self.parent[p])
        return None

    def find(self, needle: bytes, cap: int, deadline: float, starts_name: bool = False) -> list[int]:
        """Entries whose folded name contains `needle`, in disk order, up to `cap`."""
        out: list[int] = []
        pos, last = 0, -1
        find = self.fold.find
        while len(out) < cap:
            pos = find(needle, pos)
            if pos < 0:
                break
            i = self.record_at(pos + 1 if starts_name else pos)
            if i != last and 0 <= i < self.count:
                out.append(i)
                last = i
            pos = int(self.off[i + 1]) if i >= 0 else pos + 1  # jump to the next name
            if len(out) % 256 == 0 and time.perf_counter() > deadline:
                break
        return out


# --- searching ---------------------------------------------------------------


@dataclass
class Hit:
    path: str
    dir: str
    name: str
    is_dir: bool
    score: float
    size: int = 0
    mtime: float = 0.0


def search_volumes(volumes: list[Volume], q, limit: int = 15, budget: float = 0.05) -> list[Hit]:
    """Best filename matches for a parsed query across all drives."""
    from bws.search import name_score

    tokens = [t for t in q.tokens if t]
    phrase = " ".join(tokens)
    if len(phrase) < 2 or not volumes:
        return []
    b_phrase = phrase.encode(*_ENC)
    longest = max(tokens, key=len).encode(*_ENC)
    now = time.time()

    scored: list[tuple[float, Volume, int, str]] = []
    for vol in volumes:
        deadline = time.perf_counter() + budget  # per drive, so the last one is not starved
        seen: set[int] = set()
        cands: list[int] = []
        # Names that start with the query first, so a cap on common substrings never
        # hides them. Each pass reads the whole list, so there are only two.
        for needle, cap, at_start in (
            (b"\n" + b_phrase, 1500, True),
            (longest, 4000 if len(longest) >= 3 else 0, False),
        ):
            if not cap:
                continue
            for i in vol.find(needle, cap, deadline, at_start):
                if i not in seen:
                    seen.add(i)
                    cands.append(i)
        slow = 0
        for i in cands:
            low = vol.folded(i)
            is_dir = bool(vol.isdir[i])
            if q.exts and (is_dir or ext_of(low) not in q.exts):
                continue
            if q.kinds and (FOLDER if is_dir else kind_of(ext_of(low))) not in q.kinds:
                continue
            dir_ = ""
            if any(t not in low for t in tokens):
                # A query word may be in a parent folder's name instead; costlier to check.
                slow += 1
                if slow > 400:
                    continue
                dir_ = vol.dir_of(i) or ""
            s = name_score(q, low, dir_, is_dir, 0.0, False, now)
            if s > 0:
                scored.append((s, vol, i, low))

    scored.sort(key=lambda h: (-h[0], len(h[3])))
    hits: list[Hit] = []
    for s, vol, i, low in scored[: limit * 6]:
        dir_ = vol.dir_of(i)
        if dir_ is None:
            continue
        name = vol.name(i)
        path = os.path.join(dir_, name)
        try:
            st = os.stat(path)
        except OSError:
            continue  # deleted since the snapshot, or not ours to see
        depth = min(0.04, 0.004 * dir_.count("\\"))
        hits.append(Hit(path, dir_.rstrip("\\") if len(dir_) > 3 else dir_, name, bool(vol.isdir[i]),
                        s - depth - UNINDEXED_PENALTY, st.st_size, st.st_mtime))
        if len(hits) >= limit * 2:
            break
    hits.sort(key=lambda h: -h.score)
    return hits[:limit]


# --- building by walking -----------------------------------------------------


def walk_records(root: str, stop: threading.Event | None = None) -> Iterator[Record]:
    """Lists a drive the ordinary way. Ids are made up; 0 is the drive root."""
    next_id = 1
    stack = [(root, 0)]
    while stack:
        if stop is not None and stop.is_set():
            raise InterruptedError
        path, pid = stack.pop()
        try:
            it = os.scandir(path)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    attrs = e.stat(follow_symlinks=False).st_file_attributes if winutil.IS_WINDOWS else 0
                    is_dir = e.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                rid = next_id
                next_id += 1
                yield rid, pid, is_dir, e.name
                # Junctions and symlinks would list the same files twice, or loop.
                if is_dir and not attrs & winutil.FILE_ATTRIBUTE_REPARSE_POINT and not e.is_symlink():
                    stack.append((e.path, rid))


def build_by_walking(data_dir: Path, root: str, stop: threading.Event | None = None) -> Path:
    return write_snapshot(drive_dir(data_dir, root), walk_records(root, stop), 0, {"root": root, "source": "walk"})


# --- building from the NTFS file table ---------------------------------------

FSCTL_QUERY_USN_JOURNAL = 0x000900F4
FSCTL_ENUM_USN_DATA = 0x000900B3
MFT_ROOT = 5
_REF_MASK = 0x0000FFFFFFFFFFFF  # low 48 bits are the record number; the rest is a reuse counter
_USN_HEADER = struct.Struct("<IHHQQqqIIIIHH")
FILE_ATTRIBUTE_DIRECTORY = 0x10


def parse_usn_buffer(buf: bytes, length: int) -> tuple[int, list[tuple[int, int, bool, str]]]:
    """Decodes one FSCTL_ENUM_USN_DATA reply: (where to continue, records)."""
    next_ref = struct.unpack_from("<Q", buf, 0)[0]
    out = []
    pos = 8
    while pos + _USN_HEADER.size <= length:
        rec_len, major, _minor, ref, parent, _usn, _ts, _reason, _src, _sec, attrs, name_len, name_off = (
            _USN_HEADER.unpack_from(buf, pos)
        )
        if rec_len == 0:
            break
        if major == 2:
            name = buf[pos + name_off : pos + name_off + name_len].decode("utf-16-le", "surrogatepass")
            out.append((ref & _REF_MASK, parent & _REF_MASK, bool(attrs & FILE_ATTRIBUTE_DIRECTORY), name))
        pos += rec_len
    return next_ref, out


def _open_volume(root: str):
    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE
    ]
    handle = k32.CreateFileW("\\\\.\\" + root[:2], 0x80000000, 0x3, None, 3, 0, None)  # GENERIC_READ, share r/w
    if handle in (None, wintypes.HANDLE(-1).value):
        raise ctypes.WinError(k32.GetLastError())
    return handle


def _ioctl(handle, code: int, inbuf: bytes | None, outbuf) -> int:
    k32 = ctypes.windll.kernel32
    k32.DeviceIoControl.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
    ]
    got = wintypes.DWORD()
    ok = k32.DeviceIoControl(handle, code, inbuf, len(inbuf) if inbuf else 0, outbuf, len(outbuf), ctypes.byref(got), None)
    if not ok:
        return -int(k32.GetLastError())
    return got.value


def filesystem_of(root: str) -> str:
    buf = ctypes.create_unicode_buffer(64)
    ok = ctypes.windll.kernel32.GetVolumeInformationW(root, None, 0, None, None, None, buf, 64)
    return buf.value if ok else ""


def journal_position(handle) -> tuple[int, int]:
    """(journal id, next USN); (0, 0) when the drive keeps no change journal."""
    out = ctypes.create_string_buffer(80)
    n = _ioctl(handle, FSCTL_QUERY_USN_JOURNAL, None, out)
    if n < 24:
        return 0, 0
    journal_id, _first, next_usn = struct.unpack_from("<Qqq", out.raw, 0)
    return journal_id, next_usn


def mft_records(handle) -> Iterator[Record]:
    out = ctypes.create_string_buffer(1 << 20)
    start = 0
    while True:
        n = _ioctl(handle, FSCTL_ENUM_USN_DATA, struct.pack("<Qqq", start, 0, 2**63 - 1), out)
        if n < 0:
            if -n == 38:  # ERROR_HANDLE_EOF: every record has been returned
                return
            raise OSError(f"reading the file table failed (Windows error {-n})")
        if n <= 8:
            return
        start, recs = parse_usn_buffer(out.raw[:n], n)
        yield from recs


def build_from_mft(data_dir: Path, root: str) -> str:
    """Rebuilds one drive's snapshot unless nothing changed. Returns what happened."""
    ddir = drive_dir(data_dir, root)
    handle = _open_volume(root)
    try:
        journal_id, next_usn = journal_position(handle)
        prev = latest_snapshot(ddir)
        meta = read_meta(prev)
        if prev and journal_id and meta.get("source") == "mft" and meta.get("journal_id") == journal_id \
                and meta.get("next_usn") == next_usn:
            touch_checked(prev)
            return "unchanged"
        snap = write_snapshot(
            ddir, mft_records(handle), MFT_ROOT,
            {"root": root, "source": "mft", "journal_id": journal_id, "next_usn": next_usn},
        )
        # Clear out what this replaces. The app cannot always do it: a snapshot written
        # by an earlier elevated run may not be its to delete. One it still has open
        # stays until the next pass.
        for old in ddir.iterdir():
            if old != snap and (old.name.isdigit() or old.name.startswith("tmp-")):
                shutil.rmtree(old, ignore_errors=True)
        return f"{read_meta(snap).get('count', 0):,} names"
    finally:
        ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(handle))


def real_drives() -> list[str]:
    return [r for r in winutil.fixed_drives() if not winutil.is_virtual_drive(r)]


def run_helper(data_dir: Path) -> int:
    """Entry point of the elevated helper: refresh every NTFS drive once, then exit."""
    winutil.lower_process_priority()
    failures = 0
    for root in real_drives():
        if filesystem_of(root).upper() != "NTFS":
            continue
        t0 = time.perf_counter()
        try:
            what = build_from_mft(data_dir, root)
            log.info("file table %s: %s in %.1fs", root, what, time.perf_counter() - t0)
        except Exception as e:
            failures += 1
            log.error("file table %s: %s", root, e)
    return 1 if failures else 0


# --- the scheduled task that runs the helper as administrator ----------------

_TASK_XML = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Reads the list of file names on each disk for Better Windows Search. Runs only when the app asks.</Description>
  </RegistrationInfo>
  <Principals>
    <Principal id="Author">
      <UserId>{user}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>HighestAvailable</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <ExecutionTimeLimit>PT30M</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{command}</Command>
      <Arguments>{arguments}</Arguments>
    </Exec>
  </Actions>
</Task>
"""

_NO_WINDOW = 0x08000000


def _schtasks(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["schtasks", *args], capture_output=True, creationflags=_NO_WINDOW, timeout=60)


def task_installed() -> bool:
    if not winutil.IS_WINDOWS:
        return False
    try:
        return _schtasks("/query", "/tn", TASK_NAME).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run_task() -> bool:
    try:
        return _schtasks("/run", "/tn", TASK_NAME).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def current_user() -> str:
    domain, user = os.environ.get("USERDOMAIN", ""), os.environ.get("USERNAME", "")
    return f"{domain}\\{user}" if domain else user


def install_task(data_dir: Path, user: str) -> bool:
    """Registers the helper task. Must be called from an elevated process."""
    cmd = winutil.python_command()
    xml = _TASK_XML.format(
        user=escape(user),
        command=escape(cmd[0]),
        arguments=escape(f'-m bws allfiles helper --data-dir "{data_dir}"'),
    )
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "task.xml"
        f.write_text(xml, encoding="utf-16")
        r = _schtasks("/create", "/tn", TASK_NAME, "/xml", str(f), "/f")
    if r.returncode != 0:
        log.error("could not register the helper task: %s", (r.stderr or r.stdout).decode(errors="replace").strip())
    return r.returncode == 0


def uninstall_task() -> bool:
    return _schtasks("/delete", "/tn", TASK_NAME, "/f").returncode == 0


def request_task(enable: bool, data_dir: Path) -> bool:
    """Asks Windows for administrator rights to add or remove the helper task."""
    cmd = winutil.python_command()
    verb = "install" if enable else "uninstall"
    args = f'-m bws allfiles {verb} --data-dir "{data_dir}" --user "{current_user()}"'
    return winutil.run_elevated(cmd[0], args)


# --- keeping it loaded and fresh ---------------------------------------------


class NameIndex:
    def __init__(self, data_dir: Path, enabled: bool = True):
        self.data_dir = data_dir
        self.enabled = enabled
        self.volumes: dict[str, Volume] = {}
        self.building = ""
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()

    # -- loading --------------------------------------------------------------

    def reload(self) -> None:
        base = self.data_dir / "names"
        if not base.is_dir():
            return
        with self._lock:
            for ddir in base.iterdir():
                snap = latest_snapshot(ddir) if ddir.is_dir() else None
                if snap is None:
                    continue
                cur = self.volumes.get(ddir.name)
                if cur is None or cur.snapshot != snap:
                    try:
                        self.volumes[ddir.name] = Volume(snap)
                    except Exception:
                        log.exception("could not load file list %s", snap)
                        continue
                # Older snapshots and half-written ones are dead weight. One still mapped
                # by a search in flight cannot be deleted yet; the next pass gets it.
                for old in ddir.iterdir():
                    if old != snap and (old.name.isdigit() or self._stale_tmp(old)):
                        shutil.rmtree(old, ignore_errors=True)

    @staticmethod
    def _stale_tmp(p: Path) -> bool:
        try:
            return p.name.startswith("tmp-") and time.time() - p.stat().st_mtime > 3600
        except OSError:
            return False

    @property
    def count(self) -> int:
        return sum(v.count for v in self.volumes.values())

    def search(self, q, limit: int = 15) -> list[Hit]:
        if not self.enabled:
            return []
        return search_volumes(list(self.volumes.values()), q, limit)

    # -- upkeep ---------------------------------------------------------------

    def start(self) -> None:
        if self.enabled:
            threading.Thread(target=self._loop, name="bws-allfiles", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def refresh_now(self) -> None:
        self._wake.set()

    def _age(self, root: str) -> float:
        meta = read_meta(latest_snapshot(drive_dir(self.data_dir, root)))
        return time.time() - meta.get("checked", 0) if meta else float("inf")

    def _loop(self) -> None:
        self.reload()
        while not self._stop.is_set():
            try:
                self._refresh()
            except Exception:
                log.exception("refreshing the file list failed")
            self._wake.wait(REFRESH_SECONDS)
            self._wake.clear()

    def _refresh(self) -> None:
        drives = real_drives()
        if task_installed() and run_task():
            # The helper writes new snapshots as it goes; pick them up as they land.
            self.building = "reading the file table"
            for _ in range(36):
                if self._stop.wait(5):
                    return
                self.reload()
                if all(self._age(r) < REFRESH_SECONDS for r in drives if filesystem_of(r).upper() == "NTFS"):
                    break
        for root in drives:
            if self._age(root) < WALK_MAX_AGE:
                continue
            self.building = f"listing {root}"
            t0 = time.perf_counter()
            try:
                snap = build_by_walking(self.data_dir, root, self._stop)
            except InterruptedError:
                return
            log.info("listed %s: %s names in %.0fs", root, f"{read_meta(snap).get('count', 0):,}", time.perf_counter() - t0)
            self.reload()
        self.building = ""
        self.reload()
