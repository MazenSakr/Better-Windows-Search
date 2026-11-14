"""Decides which folders hold things a person made or saved, and which are machinery.

The goal is that nobody has to configure anything: point it at whole drives and it
skips Windows itself, installed programs and games, package caches, build output and
version-control internals, while keeping documents, photos, music, video and source code.

Each folder is judged twice:

1. By name and attributes, before we open it (`judge_name`). Cheap, catches most junk.
2. By what is directly inside it (`inspect`). Catches installs and caches whatever
   they are called, by looking for tell-tale files and at the mix of file types.

A skipped folder takes its whole subtree with it. Every verdict carries the rule that
produced it so `bws why <path>` can explain itself.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

import pathspec

from bws import winutil
from bws.kinds import ext_of

# --- verdicts ----------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    skip: bool
    rule: str = ""
    detail: str = ""

    def __str__(self) -> str:
        if not self.skip:
            return "indexed"
        return f"skipped ({self.rule}: {self.detail})" if self.detail else f"skipped ({self.rule})"


KEEP = Verdict(False)


@dataclass(frozen=True)
class Context:
    """What a folder inherits from its ancestors."""

    in_project: bool = False
    # (base directory, compiled .gitignore) pairs from enclosing repositories.
    ignores: tuple[tuple[str, pathspec.PathSpec], ...] = field(default=(), compare=False)


ROOT_CONTEXT = Context()

# --- name rules --------------------------------------------------------------

# Only meaningful directly under a drive root.
SYSTEM_ROOT_DIRS = frozenset(
    s.lower()
    for s in (
        "Windows", "Windows.old", "Program Files", "Program Files (x86)", "ProgramData",
        "Recovery", "PerfLogs", "MSOCache", "System Volume Information", "Config.Msi",
        "Documents and Settings", "Intel", "AMD", "NVIDIA", "OneDriveTemp", "msys64",
        "cygwin64", "cygwin", "MinGW", "Drivers", "SWSetup", "inetpub", "Boot", "EFI",
        "found.000", "WindowsApps", "WpSystem", "WUDownloadCache", "DeliveryOptimization",
        "Xilinx", "Qt", "Android", "Symbols", "SymCache",
    )
)

# Skipped wherever they appear.
JUNK_DIRS = frozenset(
    s.lower()
    for s in (
        "node_modules", "__pycache__", "site-packages", "bower_components", "venv",
        "virtualenv", "Pods", "DerivedData", "AppData", "Application Data", "Local Settings",
        "steamapps", "SteamLibrary", "Epic Games", "EpicGames", "GOG Galaxy",
        "GOG Games", "XboxGames", "Riot Games", "Origin Games", "EA Games",
        "Ubisoft Game Launcher", "Battle.net", "Rockstar Games", "Amazon Games",
        "ModifiableWindowsApps", "WindowsApps", "Temp", "tmp", "Cache", "Caches",
        "CachedData", "Code Cache", "GPUCache", "ShaderCache", "DXCache", "GLCache",
        "Crashpad", "CrashDumps", "crash_reports", "lost+found", "$RECYCLE.BIN", "RECYCLER", "Recycled", "Package Cache", "Packages Cache",
        "WinSxS", "DriverStore", "MicrosoftEdgeBackups", "IndexedDB",
        "Service Worker", "Local Storage", "Session Storage", "blob_storage",
        "Saved Games", "My Games", "_Redist", "Redist", "_CommonRedist", "__Installer", "crash-reports",
        "resourcepacks", "shaderpacks",
    )
)

# Build output: only junk when it sits inside a software project.
PROJECT_BUILD_DIRS = frozenset(
    s.lower()
    for s in (
        "build", "dist", "out", "target", "bin", "obj", "Debug", "Release", "x64", "x86",
        "vendor", "coverage", "htmlcov", "Intermediate", "Binaries", "DerivedDataCache",
        "Temp", "cmake-build-debug", "cmake-build-release", "_build", "eggs", "wheels",
    )
)

# A folder containing any of these is the root of a software project.
PROJECT_MARKERS = frozenset(
    s.lower()
    for s in (
        ".git", "package.json", "pyproject.toml", "setup.py", "requirements.txt", "Cargo.toml",
        "go.mod", "pom.xml", "build.gradle", "build.gradle.kts", "CMakeLists.txt", "Makefile",
        "composer.json", "Gemfile", "pubspec.yaml", "mix.exs", "meson.build", "tsconfig.json",
        "deno.json", ".hg", ".svn",
    )
)
PROJECT_MARKER_EXTS = frozenset({"sln", "csproj", "vcxproj", "xcodeproj", "uproject", "gemspec", "fsproj"})

# --- content rules -----------------------------------------------------------

# One of these directly inside a folder marks the whole folder as machinery.
MARKER_FILES = {
    "pyvenv.cfg": "Python virtual environment",
    "cachedir.tag": "cache directory",
    "steam_appid.txt": "Steam game",
    "steam_api.dll": "Steam game",
    "steam_api64.dll": "Steam game",
    "libraryfolder.vdf": "Steam library",
    "unityplayer.dll": "Unity game",
    "unitycrashhandler64.exe": "Unity game",
    "unins000.exe": "installed program",
    "unins000.dat": "installed program",
    "uninstall.exe": "installed program",
    "uninst.exe": "installed program",
    "resources.pak": "Chromium/Electron app",
    "chrome_100_percent.pak": "Chromium/Electron app",
    "icudtl.dat": "Chromium/Electron app",
    "goggame.sdb": "GOG game",
    "installscript.vdf": "Steam game",
    "eossdk-win64-shipping.dll": "Epic game",
    "conda-meta": "Conda environment",
    ".egstore": "Epic game",
    "launcher_profiles.json": "Minecraft",
    "setup.exe": "installer",
    "set-up.exe": "installer",
    "autorun.inf": "installer",
}

# File types that are program parts or opaque data, never something a person reads.
BLOB_EXTS = frozenset(
    "dll sys pak pck bin dat so pyd pyc pyo o obj lib a pdb mui nls asar node wasm uasset "
    "umap ucas utoc uexp ubulk bundle assets ress vpk bsa ba2 esm esp arc big wad rpf forge "
    "cache idx pack jar class dex oat odex vdf acf manifest cat inf drv ocx cpl efi mun "
    "dylib ko rlib rmeta pch ilk exp tlog lastbuildstate nupkg whl egg blob db-wal db-shm "
    "ldb sst shadercache bnk wem fsb xnb tex dds ktx gcf ncf sig pk3 pk4 upk u xpak "
    "resource resources rdb sdb etl evtx dmp mdmp tmp temp lock journal".split()
)

_HASHY = re.compile(r"^[0-9a-f]{16,}(\.[a-z0-9]{1,5})?$|^[0-9a-f]{8}-[0-9a-f]{4}-", re.I)

SKIP_FILE_NAMES = frozenset({"desktop.ini", "thumbs.db", ".ds_store", "ntuser.dat", "iconcache.db"})
SKIP_FILE_EXTS = frozenset({"tmp", "crdownload", "part", "partial", "lnk~", "swp"})


def skip_file(name: str, attrs: int) -> bool:
    """Files that are never worth listing, even by name."""
    low = name.lower()
    if low in SKIP_FILE_NAMES or low.startswith("~$") or low.startswith("ntuser."):
        return True
    if attrs & winutil.FILE_ATTRIBUTE_SYSTEM:
        return True
    if attrs & winutil.FILE_ATTRIBUTE_HIDDEN:
        return True
    return ext_of(low) in SKIP_FILE_EXTS


def _norm(path: str) -> str:
    p = os.path.normpath(path)
    return p.lower().rstrip("\\/") if len(p) > 3 else p.lower()


def _is_drive_root(path: str) -> bool:
    return len(path) <= 3 and path[1:2] == ":"


class Classifier:
    def __init__(
        self,
        protected: list[str] | None = None,
        exclude: list[str] | None = None,
        include: list[str] | None = None,
    ):
        """
        protected: folders whose own contents are never judged as machinery (the user's
            Documents, Downloads and so on, plus every ancestor of them).
        exclude / include: explicit user overrides.
        """
        self._exclude = {_norm(p) for p in (exclude or [])}
        self._include = {_norm(p) for p in (include or [])}
        self._protected: set[str] = set()
        for p in list(protected or []) + list(include or []):
            cur = os.path.normpath(p)
            while True:
                self._protected.add(_norm(cur))
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent

    @classmethod
    def for_this_machine(cls, exclude: list[str] | None = None, include: list[str] | None = None):
        return cls(protected=winutil.known_folders(), exclude=exclude, include=include)

    def is_protected(self, path: str) -> bool:
        return _is_drive_root(os.path.normpath(path)) or _norm(path) in self._protected

    # -- stage 1: name and attributes ----------------------------------------

    def judge_name(self, parent: str, name: str, attrs: int, ctx: Context) -> Verdict:
        """Verdict for the folder `parent\\name` before looking inside it."""
        path = os.path.join(parent, name)
        key = _norm(path)
        if key in self._exclude:
            return Verdict(True, "excluded in settings")
        if key in self._protected:
            return KEEP
        low = name.lower()

        if attrs & winutil.FILE_ATTRIBUTE_REPARSE_POINT:
            return Verdict(True, "link", "junction or symlink, target is indexed where it lives")
        if low.startswith("$"):
            return Verdict(True, "system folder", name)
        if _is_drive_root(parent) and low in SYSTEM_ROOT_DIRS:
            return Verdict(True, "system folder", name)
        if low.startswith("."):
            return Verdict(True, "dot folder", "tool or app state")
        if attrs & winutil.FILE_ATTRIBUTE_HIDDEN:
            return Verdict(True, "hidden folder")
        if low in JUNK_DIRS:
            return Verdict(True, "known junk folder", name)
        if low.endswith(".app") or low.endswith(".egg-info") or low.endswith(".dist-info"):
            return Verdict(True, "known junk folder", name)
        if ctx.in_project and low in PROJECT_BUILD_DIRS:
            return Verdict(True, "build output", f"'{name}' inside a software project")
        if self.gitignored(path, True, ctx):
            return Verdict(True, "gitignored")
        return KEEP

    @staticmethod
    def gitignored(path: str, is_dir: bool, ctx: Context) -> bool:
        for base, spec in ctx.ignores:
            rel = path[len(base) :].lstrip("\\/").replace("\\", "/")
            if rel and spec.match_file(rel + "/" if is_dir else rel):
                return True
        return False

    # -- stage 2: contents ----------------------------------------------------

    def inspect(self, path: str, files: list[str], dirs: list[str], ctx: Context) -> tuple[Verdict, Context]:
        """Verdict for `path` given the names directly inside it, plus the context
        its children inherit."""
        lower_files = [f.lower() for f in files]
        lower_dirs = [d.lower() for d in dirs]
        file_set = set(lower_files)
        dir_set = set(lower_dirs)
        exts = [ext_of(f) for f in lower_files]

        is_project = bool(PROJECT_MARKERS & file_set or PROJECT_MARKERS & dir_set) or any(
            e in PROJECT_MARKER_EXTS for e in exts
        )
        child_ctx = ctx
        if is_project and not ctx.in_project:
            child_ctx = Context(True, ctx.ignores)
        if ".gitignore" in file_set and (child_ctx.in_project):
            spec = _load_gitignore(os.path.join(path, ".gitignore"))
            if spec is not None:
                child_ctx = Context(True, child_ctx.ignores + ((path, spec),))

        if self.is_protected(path):
            return KEEP, child_ctx

        for marker, what in MARKER_FILES.items():
            if marker in file_set or marker in dir_set:
                return Verdict(True, "program or game install", f"{what} ({marker})"), child_ctx
        if any(f.startswith("appmanifest_") and f.endswith(".acf") for f in lower_files):
            return Verdict(True, "program or game install", "Steam library"), child_ctx

        n = len(files)
        n_exe = sum(1 for e in exts if e == "exe")
        n_dll = sum(1 for e in exts if e == "dll")
        n_blob = sum(1 for e in exts if e in BLOB_EXTS)

        if not is_project:
            if n_exe and (n_dll >= 2 or (n_blob - n_dll) >= 2):
                return (
                    Verdict(True, "program or game install", f"{n_exe} exe alongside {n_blob} program data files"),
                    child_ctx,
                )
            engine_dirs = {"engine", "binaries", "locales", "redist", "_commonredist", "__installer", "directx"}
            if n_exe and (engine_dirs & dir_set or any(d.endswith("_data") for d in lower_dirs)):
                return Verdict(True, "program or game install", "exe with engine folders"), child_ctx
            if "bin" in dir_set and "lib" in dir_set and dir_set & {"share", "include", "etc", "libexec"}:
                return Verdict(True, "program or game install", "bin/lib/share software tree"), child_ctx
            if "usr" in dir_set and "etc" in dir_set and dir_set & {"var", "bin", "tmp", "home"}:
                return Verdict(True, "program or game install", "Unix-style root filesystem"), child_ctx

            if "saves" in dir_set and dir_set & {"mods", "versions", "resourcepacks", "lua", "multiplayer"}:
                return Verdict(True, "program or game install", "game data folder (saves and mods)"), child_ctx
            n_msi = sum(1 for e in exts if e in ("msi", "cab", "mst", "msp"))
            if n_msi >= 3:
                return Verdict(True, "program or game install", f"installer media ({n_msi} msi/cab files)"), child_ctx

        if n >= 6 and n_blob / n >= 0.7:
            return Verdict(True, "machine data", f"{n_blob} of {n} files are program data"), child_ctx
        if n >= 20:
            hashy = sum(1 for f in lower_files if _HASHY.match(f))
            if hashy / n >= 0.9:
                return Verdict(True, "machine data", f"{hashy} of {n} files have hash-like names"), child_ctx
        return KEEP, child_ctx

    # -- whole-path judgement (watcher and `bws why`) -------------------------

    def resolve(self, dir_: str) -> tuple[Verdict, str, Context]:
        """Judges every ancestor of folder `dir_`, and `dir_`'s own name, without
        looking inside `dir_` itself. Returns (verdict, the folder the verdict is
        about, the context `dir_` inherits)."""
        dir_ = os.path.normpath(os.path.abspath(dir_))
        parts = []
        cur = dir_
        while True:
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            parts.append(os.path.basename(cur))
            cur = parent
        parts.reverse()

        ctx = ROOT_CONTEXT
        for i, name in enumerate(parts):
            verdict, ctx = _inspect_dir(self, cur, ctx)
            if verdict.skip:
                return verdict, cur, ctx
            child = os.path.join(cur, name)
            verdict = self.judge_name(cur, name, _attrs(child), ctx)
            if verdict.skip:
                return verdict, child, ctx
            cur = child
        return KEEP, dir_, ctx

    def explain(self, path: str) -> tuple[Verdict, str]:
        """Why a file or folder is or is not indexed: the first rule that excludes
        it, and the folder that rule fired on."""
        path = os.path.normpath(os.path.abspath(path))
        is_dir = os.path.isdir(path)
        target_dir = path if is_dir else os.path.dirname(path)
        verdict, where, ctx = self.resolve(target_dir)
        if verdict.skip:
            return verdict, where
        verdict, ctx = _inspect_dir(self, target_dir, ctx)
        if verdict.skip:
            return verdict, target_dir
        if not is_dir:
            if self.gitignored(path, False, ctx):
                return Verdict(True, "gitignored"), path
            if skip_file(os.path.basename(path), _attrs(path)):
                return Verdict(True, "system, hidden or temporary file"), path
        return KEEP, path

    def quick_reject(self, path: str) -> bool:
        """True when a path is excluded by name alone. No disk access: used to drop
        the flood of file-change events from system and cache folders."""
        parts = os.path.normpath(path).split(os.sep)
        acc = parts[0] + os.sep
        for i, part in enumerate(parts[1:-1], start=1):
            low = part.lower()
            acc_child = os.path.join(acc, part)
            if _norm(acc_child) in self._protected:
                acc = acc_child
                continue
            if low.startswith(("$", ".")) or low in JUNK_DIRS or (i == 1 and low in SYSTEM_ROOT_DIRS):
                return True
            acc = acc_child
        return False


def _attrs(path: str) -> int:
    try:
        return os.stat(path, follow_symlinks=False).st_file_attributes
    except (OSError, AttributeError):
        return 0


@lru_cache(maxsize=4096)
def _inspect_dir(clf: Classifier, path: str, ctx: Context) -> tuple[Verdict, Context]:
    files, dirs = [], []
    try:
        with os.scandir(path) as it:
            for e in it:
                try:
                    (dirs if e.is_dir(follow_symlinks=False) else files).append(e.name)
                except OSError:
                    continue
    except OSError:
        return KEEP, ctx
    return clf.inspect(path, files, dirs, ctx)


def clear_cache() -> None:
    _inspect_dir.cache_clear()


def _load_gitignore(path: str) -> pathspec.PathSpec | None:
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            lines = f.read(256_000).splitlines()
        return pathspec.GitIgnoreSpec.from_lines(lines)
    except (OSError, ValueError):
        return None
