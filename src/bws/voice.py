"""Voice search: speech from the microphone turned into text, on this machine.

The query is transcribed and then searched like typed text. Embedding the recording
itself was tried and is much worse: spoken and typed versions of the same words only
shared a quarter of their top results, and names and technical terms were lost.

Whisper runs through CTranslate2, which needs no PyTorch: on an NVIDIA card if the
CUDA libraries that ship with PyTorch are present, on the processor otherwise.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("bws.voice")

RATE = 16_000
WINDOW = 30 * RATE  # Whisper reads half a minute at a time
MODELS = {
    # Best open multilingual model that is still quick: handles Arabic, English and mixes.
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    # A fifth of the size; what "auto" uses without an NVIDIA card. Noticeably worse at Arabic.
    "small": "Systran/faster-whisper-small",
}


def _cuda_libraries() -> bool:
    """Makes the CUDA libraries bundled with PyTorch visible to CTranslate2."""
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        spec = None
    if not spec or not spec.submodule_search_locations:
        return False
    lib = Path(list(spec.submodule_search_locations)[0]) / "lib"
    if not any(lib.glob("cudnn*.dll")) or not any(lib.glob("cublas*.dll")):
        return False
    if str(lib) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
    try:
        os.add_dll_directory(str(lib))
    except (OSError, AttributeError):
        pass
    return True


class Transcriber:
    """Loads lazily; `unload()` gives the memory back."""

    def __init__(self, model: str = "auto", language: str = ""):
        self.model_name = model
        self.language = language.strip().lower()
        self.device = "cpu"
        self._model = None
        self._tok = None
        self._fe = None
        self._lock = threading.RLock()
        self.last_used = 0.0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            import ctranslate2
            from huggingface_hub import snapshot_download
            from tokenizers import Tokenizer
            from transformers import WhisperFeatureExtractor

            cuda = False
            if _cuda_libraries():
                try:
                    cuda = ctranslate2.get_cuda_device_count() > 0
                except Exception:
                    cuda = False
            name = self.model_name or "auto"
            if name == "auto":
                # Turbo needs a graphics card to answer in under a second; on a processor
                # alone the small model keeps voice search usable.
                name = "turbo" if cuda else "small"
            repo = MODELS.get(name, name)
            t0 = time.perf_counter()
            try:
                root = Path(snapshot_download(repo, local_files_only=True))
            except Exception:
                log.info("downloading the speech model %s", repo)
                root = Path(snapshot_download(repo))
            for device, compute in ([("cuda", "float16")] if cuda else []) + [("cpu", "int8")]:
                try:
                    self._model = ctranslate2.models.Whisper(str(root), device=device, compute_type=compute)
                    self.device = device
                    break
                except Exception as e:
                    log.warning("speech model would not load on %s: %s", device, str(e)[:200])
            if self._model is None:
                raise RuntimeError("the speech model could not be loaded")
            self._tok = Tokenizer.from_file(str(root / "tokenizer.json"))
            mels = 80
            try:
                mels = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8")).get("feature_size", 80)
            except (OSError, ValueError):
                pass
            self._fe = WhisperFeatureExtractor(feature_size=mels)
            log.info("speech model %s on %s loaded in %.1fs", repo, self.device, time.perf_counter() - t0)

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                self._model = None
                log.info("unloaded the speech model")

    def _window(self, audio: np.ndarray, language: str) -> tuple[str, str]:
        import ctranslate2

        feats = self._fe(audio, sampling_rate=RATE, return_tensors="np").input_features.astype(np.float32)
        # Encode once; detecting the language and writing the text both read the result.
        feats = self._model.encode(ctranslate2.StorageView.from_array(np.ascontiguousarray(feats)))
        if not language:
            language = self._model.detect_language(feats)[0][0][0]  # like "<|ar|>"
        elif not language.startswith("<|"):
            language = f"<|{language}|>"
        prompt = [self._tok.token_to_id(t) for t in ("<|startoftranscript|>", language, "<|transcribe|>", "<|notimestamps|>")]
        if any(p is None for p in prompt):
            raise ValueError(f"the speech model does not know the language {language}")
        res = self._model.generate(feats, [prompt], beam_size=5, max_length=224, suppress_blank=True)
        text = self._tok.decode(res[0].sequences_ids[0], skip_special_tokens=True)
        return " ".join(text.split()), language.strip("<|>")

    def transcribe(self, audio: np.ndarray) -> tuple[str, str]:
        """16 kHz mono float samples -> (text, language code). Any length."""
        self.load()
        audio = np.asarray(audio, dtype=np.float32)
        parts: list[str] = []
        language = self.language
        with self._lock:
            for start in range(0, max(len(audio), 1), WINDOW):
                chunk = audio[start : start + WINDOW]
                if len(chunk) < RATE // 5:
                    break
                text, language = self._window(chunk, language)
                if text:
                    parts.append(text)
            self.last_used = time.monotonic()
        return " ".join(parts), language


class SpeechEnd:
    """Decides, from how loud successive pieces of a recording are, when the speaker is done."""

    FRAME = RATE * 30 // 1000

    def __init__(self, quiet_s: float = 1.1, max_s: float = 15.0, wait_s: float = 6.0):
        self.quiet_s, self.max_s, self.wait_s = quiet_s, max_s, wait_s
        self.heard = False
        self._floor: float | None = None
        self._early: list[float] = []
        self._total = 0
        self._quiet = 0
        self._loud_run = 0
        self._rest = np.zeros(0, dtype=np.float32)

    def feed(self, samples: np.ndarray) -> bool:
        """Returns True when recording should stop."""
        data = np.concatenate([self._rest, np.asarray(samples, dtype=np.float32)])
        n = len(data) // self.FRAME
        self._rest = data[n * self.FRAME :]
        for frame in data[: n * self.FRAME].reshape(n, self.FRAME):
            rms = float(np.sqrt(np.mean(frame * frame)))
            self._total += self.FRAME
            if self._floor is None:
                # The first fifth of a second sets the room's noise level.
                self._early.append(rms)
                if len(self._early) >= 7:
                    self._floor = max(0.003, float(np.median(self._early)))
                continue
            loud = rms > max(3.0 * self._floor, 0.012)
            if loud:
                self._loud_run += 1
                self._quiet = 0
                if self._loud_run >= 3:  # 90 ms: a click is not speech
                    self.heard = True
            else:
                self._loud_run = 0
                self._quiet += self.FRAME
        seconds = self._total / RATE
        if seconds >= self.max_s:
            return True
        if self.heard:
            return self._quiet / RATE >= self.quiet_s
        return seconds >= self.wait_s


def to_mono_16k(samples: np.ndarray, rate: int, channels: int) -> np.ndarray:
    """Whatever the microphone delivers -> 16 kHz mono floats."""
    a = np.asarray(samples, dtype=np.float32)
    if channels > 1:
        a = a[: len(a) // channels * channels].reshape(-1, channels).mean(axis=1)
    if rate != RATE and len(a):
        n = int(round(len(a) * RATE / rate))
        if rate > RATE:  # average neighbours first so high frequencies do not fold back
            k = int(rate // RATE)
            if k > 1:
                a = a[: len(a) // k * k].reshape(-1, k).mean(axis=1)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    return a


def load_audio(path: str, limit_s: float = 0) -> np.ndarray:
    """Decodes any audio or video file to 16 kHz mono floats."""
    import av

    out = []
    total = 0
    with av.open(path) as c:
        stream = next(s for s in c.streams if s.type == "audio")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        for frame in c.decode(stream):
            for f in resampler.resample(frame):
                arr = f.to_ndarray().reshape(-1)
                out.append(arr)
                total += len(arr)
            if limit_s and total >= limit_s * RATE:
                break
    a = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    return a[: int(limit_s * RATE)] if limit_s else a
