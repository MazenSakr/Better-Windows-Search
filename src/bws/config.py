"""Settings and on-disk locations."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from bws.web import DEFAULT_WEB_SEARCH

APP_NAME = "BetterWindowsSearch"


def data_dir() -> Path:
    override = os.environ.get("BWS_DATA_DIR")
    if override:
        base = Path(override)
    else:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def installed_build() -> bool:
    """True for a copy put in place by the installer, False for a source checkout.

    The two differ in defaults. An installed copy takes the Windows key out of the box;
    a checkout is somewhere ordinary programs can write, so it grabs nothing until asked.
    """
    return "site-packages" in Path(__file__).parts


@dataclass
class Settings:
    # Folders to index. Empty means every fixed drive.
    roots: list[str] = field(default_factory=list)
    # Folders that are never indexed, on top of what the classifier skips.
    exclude: list[str] = field(default_factory=list)
    # Folders that are always indexed even if the classifier would skip them.
    include: list[str] = field(default_factory=list)

    hotkey: str = "alt+space"
    # Also open the popup with a key Windows normally keeps for its own search:
    # "" (off), "win+s", or "win" (tapping the Windows key on its own, and Win+S).
    takeover: str = field(default_factory=lambda: "win" if installed_build() else "")
    # Offer installed apps and Windows settings pages in the results.
    launch_apps: bool = True
    # Battery, volume and network next to the clock above the search bar.
    show_system_status: bool = True
    # Keep a list of every file name on every disk, so files the classifier skipped
    # can still be found by name.
    all_files: bool = True
    # Speak a search instead of typing it (the microphone button, or Ctrl+M).
    voice_search: bool = True
    # "auto" (Whisper large-v3-turbo on an NVIDIA card, small otherwise), "turbo", "small",
    # or any CTranslate2 Whisper model on Hugging Face.
    voice_model: str = "auto"
    # Language spoken, as a code such as "en" or "ar". Empty: detect it each time.
    voice_language: str = ""
    model: str = "google/embeddinggemma-2"
    # Embedding size kept in the index (the model's 768 truncated). Changing it rebuilds.
    dim: int = 256
    # auto: an NVIDIA card through PyTorch if there is one, otherwise whichever of the
    # graphics adapter (DirectML) and the processor is faster. Or force one:
    # cuda | dml | dml:<adapter number> | cpu
    device: str = "auto"

    # How closely images are looked at: "fast", "balanced" or "high". Higher finds
    # small details and text in pictures better but indexes about half as fast per step.
    image_detail: str = "balanced"

    index_images: bool = True
    index_audio: bool = True
    index_video: bool = True
    index_code: bool = True

    # Read file contents on cloud-streaming drives (downloads every file once).
    index_cloud_drive_contents: bool = False

    pause_on_battery: bool = True
    pause_when_fullscreen: bool = True
    rescan_hours: float = 6.0
    max_results: int = 40
    # Where a search that finds nothing on this PC goes when Enter is pressed (or any
    # search with Shift+Enter), in the default browser. "{query}" is replaced by the
    # search. Empty turns it off.
    web_search: str = DEFAULT_WEB_SEARCH

    @classmethod
    def path(cls) -> Path:
        return data_dir() / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        p = cls.path()
        s = cls()
        if p.exists():
            try:
                # utf-8-sig: Notepad and PowerShell 5 put a byte-order mark in front.
                raw = json.loads(p.read_text(encoding="utf-8-sig"))
                known = {f.name for f in fields(cls)}
                for k, v in raw.items():
                    want = type(getattr(s, k)) if k in known else None
                    if want is float and isinstance(v, int) and not isinstance(v, bool):
                        v = float(v)
                    if want is not None and isinstance(v, want):
                        setattr(s, k, v)
                    elif want is not None:
                        logging.getLogger("bws").warning("settings: ignoring %s=%r (expected %s)", k, v, want.__name__)
            except (OSError, ValueError) as e:
                logging.getLogger("bws").warning("settings file %s could not be read (%s); using defaults", p, e)
        else:
            s.save()
        return s

    def save(self) -> None:
        self.path().write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
