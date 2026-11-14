"""Decodes images, audio and video into what the embedding model takes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

AUDIO_RATE = 16_000
AUDIO_WINDOW_S = 30.0
MAX_AUDIO_WINDOWS = 6
IMAGE_SIDE = 1024
FRAME_SIDE = 448
FRAMES_PER_SEGMENT = 6
MAX_VIDEO_SEGMENTS = 24
MIN_IMAGE_SIDE = 48

_heif_ready = False


class Unusable(Exception):
    """The file decodes but holds nothing worth embedding (icon-sized image, silent
    or empty media)."""


def _ensure_heif() -> None:
    global _heif_ready
    if not _heif_ready:
        _heif_ready = True
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except Exception:
            pass


def load_image(path: str, side: int = IMAGE_SIDE):
    from PIL import Image, ImageOps

    _ensure_heif()
    with Image.open(path) as im:
        if min(im.size) < MIN_IMAGE_SIDE:
            raise Unusable(f"tiny image {im.size[0]}x{im.size[1]}")
        im.draft("RGB", (side, side))  # lets the JPEG decoder downscale while decoding
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        im.thumbnail((side, side), Image.Resampling.BILINEAR)
        return im


@dataclass
class AudioWindow:
    t0: float
    samples: np.ndarray  # mono float32 at AUDIO_RATE


@dataclass
class AudioFile:
    windows: list[AudioWindow]
    duration: float
    tags: str  # "Artist - Title (Album)" when the file carries tags


def _tags(container) -> str:
    md = {k.lower(): v for k, v in (container.metadata or {}).items() if isinstance(v, str)}
    title, artist, album = md.get("title", "").strip(), md.get("artist", "").strip(), md.get("album", "").strip()
    head = " - ".join(x for x in (artist, title) if x)
    if album:
        head = f"{head} ({album})" if head else album
    return head


def _duration(container, stream) -> float:
    if container.duration:
        return container.duration / 1_000_000
    if stream.duration and stream.time_base:
        return float(stream.duration * stream.time_base)
    return 0.0


def _spread(duration: float, window: float, max_n: int) -> list[float]:
    """Start times of up to `max_n` windows spread evenly over the file."""
    if duration <= window * 1.2:
        return [0.0]
    n = min(max_n, math.ceil(duration / window))
    span = duration - window
    return [span * i / (n - 1) for i in range(n)] if n > 1 else [0.0]


def load_audio(path: str) -> AudioFile:
    import av

    with av.open(path) as c:
        stream = next((s for s in c.streams if s.type == "audio"), None)
        if stream is None:
            raise Unusable("no audio stream")
        duration = _duration(c, stream)
        tags = _tags(c)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_RATE)
        want = int(AUDIO_WINDOW_S * AUDIO_RATE)
        windows: list[AudioWindow] = []
        for t0 in _spread(duration, AUDIO_WINDOW_S, MAX_AUDIO_WINDOWS):
            if t0 > 0:
                try:
                    c.seek(int(t0 * 1_000_000), backward=True)
                except av.error.FFmpegError:
                    break
            got: list[np.ndarray] = []
            n = 0
            bad = 0
            for packet in c.demux(stream):
                try:
                    frames = packet.decode()
                except av.error.FFmpegError:
                    # Damaged files usually have a few bad packets among good ones.
                    bad += 1
                    if bad > 200:
                        break
                    continue
                for frame in frames:
                    for out in resampler.resample(frame):
                        arr = out.to_ndarray().reshape(-1)
                        got.append(arr)
                        n += arr.size
                if n >= want:
                    break
            if not got:
                continue
            samples = np.concatenate(got)[:want].astype(np.float32)
            if samples.size < AUDIO_RATE // 2:
                continue
            if float(np.abs(samples).max()) < 1e-4:
                continue  # silence
            windows.append(AudioWindow(t0, samples))
    if not windows:
        raise Unusable("no audible audio")
    return AudioFile(windows, duration, tags)


@dataclass
class VideoSegment:
    t0: float
    frames: list  # PIL images


def load_video(path: str) -> tuple[list[VideoSegment], float]:
    """Samples keyframes across the whole video and groups them into segments, so a
    long recording yields several embeddings, each with a timestamp."""
    import av

    with av.open(path) as c:
        stream = next((s for s in c.streams if s.type == "video"), None)
        if stream is None:
            raise Unusable("no video stream")
        stream.thread_type = "AUTO"
        stream.codec_context.skip_frame = "NONKEY"
        duration = _duration(c, stream)

        if duration <= 0:
            n_seg, per = 1, 4
        else:
            n_seg = max(1, min(MAX_VIDEO_SEGMENTS, math.ceil(duration / 60)))
            per = FRAMES_PER_SEGMENT if duration >= 12 else max(2, int(duration // 2) or 2)
        seg_len = duration / n_seg if duration > 0 else 0.0

        segments: list[VideoSegment] = []
        last_pts = None
        for s in range(n_seg):
            frames = []
            for k in range(per):
                t = s * seg_len + (k + 0.5) * seg_len / per if duration > 0 else 0.0
                try:
                    c.seek(int(t * 1_000_000), backward=True)
                    frame = next(c.decode(stream), None)
                except (av.error.FFmpegError, StopIteration):
                    frame = None
                if frame is None or frame.pts == last_pts:
                    continue  # same keyframe as before: nothing new to see
                last_pts = frame.pts
                img = frame.to_image()
                img.thumbnail((FRAME_SIDE, FRAME_SIDE))
                frames.append(img.convert("RGB"))
            if frames:
                segments.append(VideoSegment(s * seg_len, frames))
    if not segments:
        raise Unusable("no decodable frames")
    return segments, duration
