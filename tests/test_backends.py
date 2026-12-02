"""The ONNX backend's own preprocessing, voice-search helpers, and build-dependent defaults."""

import numpy as np
from PIL import Image

from bws import allfiles
from bws.config import Settings, installed_build
from bws.onnx_embedder import (
    _ALLOWZERO_OFF,
    _ALLOWZERO_ON,
    PATCH,
    audio_token_count,
    fit_size,
    parse_device,
    patchify,
)
from bws.voice import RATE, SpeechEnd, to_mono_16k


def test_image_is_cut_into_the_patches_the_model_expects():
    # Reference values from the model's own processor: 640x480 at 140 tokens.
    patches, pos, tokens = patchify(Image.new("RGB", (640, 480), (120, 30, 200)), 140)
    assert patches.shape == (1260, PATCH * PATCH * 3) and pos.shape == (1260, 2)
    assert tokens == 130
    real = int((pos[:, 0] >= 0).sum())
    assert real == tokens * 9
    assert pos[0].tolist() == [0, 0] and pos[1].tolist() == [1, 0]  # (x, y), row by row
    assert (pos[real:] == -1).all() and not patches[real:].any()
    assert abs(float(patches[0, 0]) - 120 / 255) < 1e-6


def test_fit_size_keeps_shape_and_budget():
    for h, w in [(480, 640), (4000, 3000), (100, 3000), (50, 50), (3000, 90)]:
        th, tw = fit_size(h, w, 1260)
        assert th % 48 == 0 and tw % 48 == 0 and th > 0 and tw > 0
        assert (th // PATCH) * (tw // PATCH) <= 1260


def test_audio_token_count_matches_the_encoder():
    assert audio_token_count(np.ones(299, dtype=bool)) == 75  # three seconds
    mask = np.zeros(3000, dtype=bool)
    mask[:1000] = True
    assert audio_token_count(mask) == 250


def test_parse_device():
    assert parse_device("auto") == ("auto", None)
    assert parse_device("DML:1") == ("dml", 1)
    assert parse_device("cpu") == ("cpu", None)
    assert parse_device("cuda") == ("auto", None)  # not this backend's to honour


def test_reshape_flag_patch_keeps_the_file_layout():
    assert len(_ALLOWZERO_ON) == len(_ALLOWZERO_OFF) and _ALLOWZERO_ON[:-1] == _ALLOWZERO_OFF[:-1]


def _speech(seconds, level=0.2):
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def _quiet(seconds):
    return (0.002 * np.random.RandomState(0).randn(int(seconds * RATE))).astype(np.float32)


def _feed(end, audio, step=RATE // 10):
    for i in range(0, len(audio), step):
        if end.feed(audio[i : i + step]):
            return (i + step) / RATE
    return None


def test_recording_stops_shortly_after_the_speaker_does():
    end = SpeechEnd()
    stopped = _feed(end, np.concatenate([_quiet(0.5), _speech(1.5), _quiet(4)]))
    assert end.heard and stopped is not None and 3.0 <= stopped <= 3.4


def test_recording_gives_up_on_silence_and_ignores_a_click():
    end = SpeechEnd()
    click = _quiet(8).copy()
    click[RATE : RATE + 400] = 0.5  # 25 ms bang
    stopped = _feed(end, click)
    assert not end.heard and stopped is not None and 5.9 <= stopped <= 6.2


def test_recording_has_a_hard_limit():
    end = SpeechEnd(max_s=5)
    assert _feed(end, np.concatenate([_quiet(0.3), _speech(20)])) <= 5.1


def test_microphone_audio_is_converted():
    stereo_48k = np.repeat(_speech(1.0), 3)  # crude 48 kHz
    stereo_48k = np.stack([stereo_48k, stereo_48k], axis=1).reshape(-1)
    out = to_mono_16k(stereo_48k, 48000, 2)
    assert abs(len(out) - RATE) <= 1 and 0.1 < float(np.abs(out).max()) <= 0.21


def test_source_checkout_takes_no_keys_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("BWS_DATA_DIR", str(tmp_path))
    assert not installed_build()
    assert Settings().takeover == ""


def test_unreadable_snapshot_is_passed_over(tmp_path):
    good = allfiles.write_snapshot(tmp_path, [(1, 0, False, "a.txt")], 0, {"root": "X:\\", "source": "walk"})
    (tmp_path / str(int(good.name) + 5000)).mkdir()  # newer, but nothing readable inside
    assert allfiles.latest_snapshot(tmp_path) == good


def test_settings_with_byte_order_mark_are_read(tmp_path, monkeypatch):
    # PowerShell 5 and Notepad write one; ignoring the file would index every drive.
    monkeypatch.setenv("BWS_DATA_DIR", str(tmp_path))
    (tmp_path / "settings.json").write_text('{"roots": ["D:/photos"], "rescan_hours": 2}', encoding="utf-8-sig")
    s = Settings.load()
    assert s.roots == ["D:/photos"]
    assert s.rescan_hours == 2.0


def test_device_lost_errors_are_recognised():
    from bws.onnx_embedder import device_lost

    assert device_lost(RuntimeError("... 887A0005 The GPU device instance has been suspended."))
    assert device_lost(RuntimeError("DmlCommandRecorder.cpp(371) 887A0006 The GPU will not respond"))
    assert not device_lost(RuntimeError("bad allocation"))


class _FakeDml:
    """An embedder whose adapter hangs on any batch over 2 rows."""

    def __init__(self, tmp_path):
        from bws.onnx_embedder import OnnxEmbedder

        self.e = OnnxEmbedder("google/embeddinggemma-2", 4, "auto")
        self.e._text = object()  # looks loaded
        self.e.device = "dml"
        self.opened = []

        def fake_open(kind, text_only=False):
            self.opened.append(kind)
            self.e.device = kind
            self.e._text = object()

        self.e._open = fake_open

    def run(self, part):
        if self.e.device == "dml" and len(part) > 2:
            raise RuntimeError("887A0005 The GPU device instance has been suspended")
        return np.ones((len(part), 8), dtype=np.float32)


def test_hung_adapter_moves_the_work_to_the_processor(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("BWS_DATA_DIR", str(tmp_path))
    f = _FakeDml(tmp_path)
    out = f.e._batched(list(range(10)), 8, f.run)
    assert out.shape == (10, 4)
    assert f.opened == ["cpu"] and f.e.device == "cpu"
    saved = json.loads((tmp_path / "onnx-device.json").read_text(encoding="utf-8"))
    assert saved["device"] == "cpu" and saved["images_checked"]


def test_a_choice_cached_by_the_old_probe_is_redone(tmp_path, monkeypatch):
    from bws import onnx_embedder

    monkeypatch.setenv("BWS_DATA_DIR", str(tmp_path))
    (tmp_path / "onnx-device.json").write_text('{"device": "dml", "seconds": {"dml": 1.4}}', encoding="utf-8")
    assert onnx_embedder._read_choice() is None
    onnx_embedder._write_choice({"device": "cpu", "images_checked": True})
    assert onnx_embedder._read_choice()["device"] == "cpu"
