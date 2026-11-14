"""Settings and on-disk locations."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP_NAME = "BetterWindowsSearch"


def data_dir() -> Path:
    override = os.environ.get("BWS_DATA_DIR")
    if override:
        base = Path(override)
    else:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


@dataclass
class Settings:
    # Folders to index. Empty means every fixed drive.
    roots: list[str] = field(default_factory=list)
    # Folders that are never indexed, on top of what the classifier skips.
    exclude: list[str] = field(default_factory=list)
    # Folders that are always indexed even if the classifier would skip them.
    include: list[str] = field(default_factory=list)

    hotkey: str = "alt+space"
    model: str = "google/embeddinggemma-2"
    # Embedding size kept in the index (the model's 768 truncated). Changing it rebuilds.
    dim: int = 256
    device: str = "auto"  # auto | cuda | cpu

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

    @classmethod
    def path(cls) -> Path:
        return data_dir() / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        p = cls.path()
        s = cls()
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                known = {f.name for f in fields(cls)}
                for k, v in raw.items():
                    if k in known and isinstance(v, type(getattr(s, k))):
                        setattr(s, k, v)
            except (OSError, ValueError):
                pass
        else:
            s.save()
        return s

    def save(self) -> None:
        self.path().write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
