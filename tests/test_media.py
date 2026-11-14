import math
import wave

import numpy as np
import pytest

from bws import media

av = pytest.importorskip("av")


def make_video(path, seconds, fps=10, size=96):
    """A clip whose colour changes every second, with a keyframe at each change."""
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width = s.height = size
        s.pix_fmt = "yuv420p"
        s.gop_size = fps
        for i in range(int(seconds * fps)):
            sec = i // fps
            rgb = np.zeros((size, size, 3), dtype=np.uint8)
            rgb[..., sec % 3] = 60 + (sec * 37) % 180
            for packet in s.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                c.mux(packet)
        for packet in s.encode():
            c.mux(packet)
    return str(path)


def make_wav(path, seconds, amplitude=0.4):
    n = int(seconds * 16000)
    t = np.arange(n) / 16000
    data = (amplitude * 32767 * np.sin(2 * math.pi * 440 * t)).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(data.tobytes())
    return str(path)


def test_short_video_is_one_segment(tmp_path):
    segments, duration = media.load_video(make_video(tmp_path / "short.mp4", 6))
    assert 5 <= duration <= 7
    assert len(segments) == 1 and segments[0].t0 == 0
    assert 1 <= len(segments[0].frames) <= media.FRAMES_PER_SEGMENT
    assert segments[0].frames[0].mode == "RGB"


def test_long_video_is_split_into_timestamped_segments(tmp_path):
    segments, duration = media.load_video(make_video(tmp_path / "long.mp4", 200, fps=5))
    assert 195 <= duration <= 205
    assert len(segments) == 4  # one per started minute
    starts = [s.t0 for s in segments]
    assert starts == sorted(starts) and starts[0] == 0 and 140 <= starts[-1] <= 160
    assert all(2 <= len(s.frames) <= media.FRAMES_PER_SEGMENT for s in segments)
    # Frames inside a segment come from different moments, not one repeated keyframe.
    first = [np.asarray(f).reshape(-1, 3).mean(0).round() for f in segments[0].frames]
    assert len({tuple(c) for c in first}) > 1


def test_segment_count_is_capped(tmp_path):
    segments, _ = media.load_video(make_video(tmp_path / "huge.mp4", 60 * 40, fps=1, size=48))
    assert len(segments) == media.MAX_VIDEO_SEGMENTS


def test_not_a_video(tmp_path):
    p = tmp_path / "fake.mp4"
    p.write_bytes(b"this is not a video at all" * 50)
    with pytest.raises(Exception):
        media.load_video(str(p))


def test_audio_windows_spread_over_the_file(tmp_path):
    audio = media.load_audio(make_wav(tmp_path / "tone.wav", 100))
    assert 99 <= audio.duration <= 101
    starts = [w.t0 for w in audio.windows]
    assert len(starts) == 4 and starts[0] == 0 and 65 <= starts[-1] <= 71
    assert all(w.samples.dtype == np.float32 and w.samples.size == 30 * 16000 for w in audio.windows)


def test_short_audio_is_one_window(tmp_path):
    audio = media.load_audio(make_wav(tmp_path / "blip.wav", 3))
    assert len(audio.windows) == 1 and audio.windows[0].samples.size == 3 * 16000


def test_silence_is_not_embedded(tmp_path):
    with pytest.raises(media.Unusable):
        media.load_audio(make_wav(tmp_path / "silence.wav", 5, amplitude=0.0))
