"""EmbeddingGemma 2 through ONNX Runtime instead of PyTorch.

This is what runs on machines without an NVIDIA card. With the DirectML build of
ONNX Runtime it uses any DirectX 12 graphics adapter, including the integrated ones
in AMD and Intel processors, and it falls back to the processor otherwise. It needs
no PyTorch at all, which takes about 3 GB off the installation.

The model is split into three graphs: a vision encoder and an audio encoder that turn
pixels and sound into "soft tokens", and the text model that reads ordinary tokens
with those soft tokens spliced in and produces the embedding. The preparation of
images and video (resize, cut into patches) is done here in NumPy, because the
library code for it requires PyTorch.

The vectors land in the same space as the PyTorch ones, so an index can be built
with either and searched with the other.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from bws.embedder import (
    AUDIO_RATE,
    IMAGE_TOKENS,
    MAX_TEXT_TOKENS,
    QUERY_PROMPT,
    TEXT_BATCH_MAX,
    document_text,
)

log = logging.getLogger("bws.embedder")

ONNX_REPOS = {"google/embeddinggemma-2": "onnx-community/embeddinggemma-2-ONNX"}
PATCH, POOL = 16, 3
VIDEO_TOKENS = 140  # soft tokens per video frame, as the model's video processor uses
MAX_FRAMES = 8
MAX_QUERY_TOKENS = 2048
MAX_AUDIO_SAMPLES = 30 * AUDIO_RATE
FEATURE_DIM = 512
# A graphics adapter compiles the graph again for every new input shape, so shapes are
# rounded up to a few sizes. Padding is masked out and does not change the result.
LENGTH_STEP = 64
TEXT_TOKEN_BUDGET = 6_000
IMAGE_BATCH = 4
AUDIO_BATCH = 2
AUDIO_DTYPE = "q4"
# Bumped when the device timing changes, so a choice cached by an older probe is redone.
PROBE_VERSION = 2
# Words in the errors DirectML raises when the adapter has hung or been reset. After
# one of these the session is dead; smaller batches on it fail too.
_DEVICE_LOST = ("887a0005", "887a0006", "887a0007", "device instance has been suspended",
                "will not respond to more commands", "device_removed", "device_hung")
_probe_lock = threading.Lock()


def device_lost(err: BaseException) -> bool:
    text = str(err).lower()
    return any(k in text for k in _DEVICE_LOST)
# The serialised form of the attribute `allowzero = 1` on a Reshape node, and the same
# bytes with the value cleared.
_ALLOWZERO_ON = b"\x0a\x09allowzero\x18\x01"
_ALLOWZERO_OFF = b"\x0a\x09allowzero\x18\x00"


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    return True


def parse_device(pref: str) -> tuple[str, int | None]:
    """'auto' | 'cpu' | 'dml' | 'dml:1' -> (kind, adapter index or None)."""
    pref = (pref or "auto").lower()
    if pref.startswith("dml:"):
        try:
            return "dml", int(pref[4:])
        except ValueError:
            return "dml", None
    return (pref if pref in ("cpu", "dml") else "auto"), None


def fit_size(height: int, width: int, max_patches: int) -> tuple[int, int]:
    """Largest size with the same shape that fits the patch budget, in whole pooled cells."""
    side = PATCH * POOL
    factor = math.sqrt(max_patches * PATCH * PATCH / (height * width))
    th = int(math.floor(factor * height / side)) * side
    tw = int(math.floor(factor * width / side)) * side
    longest = (max_patches // POOL**2) * side
    if th == 0 and tw == 0:
        th = tw = side
    elif th == 0:
        th, tw = side, max(side, min(int(math.floor(width / height)) * side, longest))
    elif tw == 0:
        tw, th = side, max(side, min(int(math.floor(height / width)) * side, longest))
    return th, tw


def patchify(image, max_tokens: int) -> tuple[np.ndarray, np.ndarray, int]:
    """PIL image -> (patches, patch positions, number of soft tokens), padded to a fixed size."""
    from PIL import Image

    max_patches = max_tokens * POOL**2
    image = image.convert("RGB")
    th, tw = fit_size(image.height, image.width, max_patches)
    if (image.height, image.width) != (th, tw):
        image = image.resize((tw, th), Image.BICUBIC)
    a = np.asarray(image, dtype=np.float32) / 255.0
    ph, pw = th // PATCH, tw // PATCH
    patches = a.reshape(ph, PATCH, pw, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(ph * pw, PATCH * PATCH * 3)
    xs, ys = np.meshgrid(np.arange(pw), np.arange(ph), indexing="xy")
    pos = np.stack([xs, ys], axis=-1).reshape(ph * pw, 2).astype(np.int64)
    pad = max_patches - ph * pw
    if pad > 0:
        patches = np.pad(patches, ((0, pad), (0, 0)))
        pos = np.pad(pos, ((0, pad), (0, 0)), constant_values=-1)
    return patches, pos, ph * pw // POOL**2


def audio_token_count(mask: np.ndarray) -> int:
    """Soft tokens the audio encoder emits for a clip: two stride-2 convolutions."""
    for _ in range(2):
        mask = mask[::2][: (len(mask) - 1) // 2 + 1]
    return int(mask.sum())


def _round_up(n: int, step: int) -> int:
    return max(step, -(-n // step) * step)


class OnnxEmbedder:
    """Same interface as `bws.embedder.Embedder`."""

    def __init__(
        self, model_id: str, dim: int, device: str = "auto", towers: str = "all", image_detail: str = "balanced"
    ):
        self.model_id = model_id
        self.repo = ONNX_REPOS.get(model_id, model_id)
        self.dim = dim
        self.towers = towers
        self.image_tokens = IMAGE_TOKENS.get(image_detail, 140)
        self._want, self._adapter = parse_device(device)
        self.device = "cpu"  # settled in load()
        self._text = self._vision = self._audio = None
        self._tok = None
        self._fe = None
        self._ids: dict[str, int] = {}
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self._text is not None

    # -- loading --------------------------------------------------------------

    def _files(self, dtype: str) -> Path:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from huggingface_hub import snapshot_download

        patterns = ["config.json", "tokenizer.json", f"onnx/model_{dtype}.onnx*"]
        if self.towers != "text":
            patterns += [f"onnx/vision_encoder_{dtype}.onnx*", f"onnx/audio_encoder_{AUDIO_DTYPE}.onnx*"]
        try:
            return Path(snapshot_download(self.repo, allow_patterns=patterns, local_files_only=True))
        except Exception:
            return Path(snapshot_download(self.repo, allow_patterns=patterns))

    def _session(self, path: Path, providers):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 4
        if providers[0] == "CPUExecutionProvider":
            return ort.InferenceSession(str(path), so, providers=providers)
        so.enable_mem_pattern = False  # required by DirectML
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # DirectML rejects Reshape nodes marked allowzero=1, which the export uses
        # throughout. No shape in these graphs contains a zero, so the flag changes
        # nothing; it is cleared in memory and the weights are read from the original folder.
        graph = path.read_bytes().replace(_ALLOWZERO_ON, _ALLOWZERO_OFF)
        so.add_session_config_entry("session.model_external_initializers_file_folder_path", str(path.parent))
        return ort.InferenceSession(graph, so, providers=providers)

    def _open(self, kind: str, text_only: bool = False) -> None:
        # Half precision on a graphics adapter; 4-bit weights on the processor, where
        # memory bandwidth is what limits speed.
        dtype = "fp16" if kind == "dml" else "q4"
        if kind == "dml":
            opts = {"device_id": str(self._adapter)} if self._adapter is not None else {
                "performance_preference": "high_performance"
            }
            providers = [("DmlExecutionProvider", opts), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        root = self._files(dtype)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config", {})
        self._ids = {
            "bos": text_cfg.get("bos_token_id", 2), "eos": text_cfg.get("eos_token_id", 1),
            "pad": text_cfg.get("pad_token_id", 0),
            "boi": cfg["boi_token_id"], "eoi": cfg["eoi_token_id"], "image": cfg["image_token_id"],
            "video": cfg["video_token_id"], "boa": cfg["boa_token_id"], "eoa": cfg["eoa_token_index"],
            "audio": cfg["audio_token_id"],
        }
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self._tok.no_padding()
        self._tok.no_truncation()
        self._text = self._session(root / "onnx" / f"model_{dtype}.onnx", providers)
        if self.towers != "text" and not text_only:
            self._vision = self._session(root / "onnx" / f"vision_encoder_{dtype}.onnx", providers)
            # The audio encoder multiplies five-dimensional tensors, which DirectML
            # cannot do, so it always runs on the processor.
            self._audio = self._session(root / "onnx" / f"audio_encoder_{AUDIO_DTYPE}.onnx", ["CPUExecutionProvider"])
        self.device = kind
        # Proves the adapter really runs the model; some old drivers load it and then fail.
        probe = self._run_text([self._text_ids("task: search result | query: test")])
        if not np.isfinite(probe).all():
            raise FloatingPointError("model produced non-finite embeddings")

    def load(self) -> None:
        with self._lock:
            if self._text is not None:
                return
            import onnxruntime as ort

            kinds = []
            if self._want in ("auto", "dml") and "DmlExecutionProvider" in ort.get_available_providers():
                kinds.append("dml")
            kinds.append("cpu")
            if self._want == "auto" and len(kinds) > 1 and self._faster() == "cpu":
                kinds = ["cpu"]
            for kind in kinds:
                t0 = time.perf_counter()
                try:
                    log.info("loading %s (%s towers) with ONNX Runtime on %s", self.repo, self.towers, kind)
                    self._open(kind)
                    log.info("loaded in %.1fs", time.perf_counter() - t0)
                    return
                except Exception as e:
                    self._text = self._vision = self._audio = None
                    if kind == kinds[-1]:
                        raise
                    log.warning("could not use the graphics adapter (%s); using the processor", e)

    def _faster(self) -> str:
        """Which of the graphics adapter and the processor to use when left to choose.

        Integrated graphics range from several times faster than the processor to
        slower than it, and some hang outright on a full batch (a Radeon Vega 8 laptop
        hung on 16 text chunks and on four images while passing small tests). So the
        adapter is tried on the real batch sizes the indexer uses, text and images,
        and timed against the processor; the answer is kept. The adapter wins unless
        the processor is clearly ahead: using it leaves the processor free for
        whatever the user is doing.
        """
        with _probe_lock:
            cached = _read_choice()
            if cached and (cached.get("images_checked") or self.towers == "text"):
                return cached["device"]
            took: dict[str, float] = {}
            errors: dict[str, str] = {}
            check_images = self.towers != "text"
            for kind in ("dml", "cpu"):
                try:
                    took[kind] = self._time_device(kind, full=kind == "dml", images=check_images and kind == "dml")
                except Exception as e:
                    errors[kind] = str(e)[:300]
                    log.warning("timing %s failed: %s", kind, str(e)[:200])
                finally:
                    self._text = self._vision = self._audio = None
            choice = "cpu" if "dml" not in took or took.get("cpu", 1e9) * 1.5 < took["dml"] else "dml"
            log.info("device timing %s -> using %s", {k: f"{v * 1000:.0f} ms/row" for k, v in took.items()}, choice)
            _write_choice({"device": choice, "seconds_per_row": took, "errors": errors,
                           "images_checked": check_images})
            return choice

    def _time_device(self, kind: str, full: bool, images: bool) -> float:
        """Seconds per text row on `kind`. With `full`, runs a batch as large as the
        indexer's, which is what exposes an adapter that hangs."""
        self._open(kind, text_only=not images)
        row = self._text_ids("title: none | text: " + "a search engine ranks documents by relevance. " * 60,
                             MAX_TEXT_TOKENS)
        n = max(1, TEXT_TOKEN_BUDGET // _round_up(len(row), LENGTH_STEP))
        rows = [row] * (n if full else max(1, n // 4))
        out = self._run_text(rows)  # the first run includes compiling the graph
        if not np.isfinite(out).all():
            raise FloatingPointError("model produced non-finite embeddings")
        t0 = time.perf_counter()
        self._run_text(rows)
        per_row = (time.perf_counter() - t0) / len(rows)
        if images:
            from PIL import Image

            rng = np.random.default_rng(0)
            pics = [Image.fromarray((rng.random((768, 1024, 3)) * 255).astype(np.uint8)) for _ in range(IMAGE_BATCH)]
            if not np.isfinite(self._run_images(pics)).all():
                raise FloatingPointError("model produced non-finite image embeddings")
        return per_row

    def _fall_back_to_cpu(self, err: BaseException) -> None:
        """The adapter failed in the middle of work: carry on on the processor, and
        remember that so the next start does not try the adapter again."""
        log.warning("the graphics adapter failed (%s); switching to the processor for good", str(err)[:200])
        self._text = self._vision = self._audio = None
        self._open("cpu")
        if self._want == "auto":
            _write_choice({"device": "cpu", "errors": {"dml": str(err)[:300]}, "images_checked": True})

    def unload(self) -> None:
        with self._lock:
            if self._text is None:
                return
            self._text = self._vision = self._audio = None
            import gc

            gc.collect()
            log.info("unloaded %s towers", self.towers)

    # -- core -----------------------------------------------------------------

    def _finish(self, emb: np.ndarray) -> np.ndarray:
        arr = np.asarray(emb, dtype=np.float32)[:, : self.dim]
        if not np.isfinite(arr).all():
            raise FloatingPointError("model produced non-finite embeddings")
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)

    def _text_ids(self, text: str, limit: int = MAX_QUERY_TOKENS) -> list[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids[:limit]
        return [self._ids["bos"], *ids, self._ids["eos"]]

    def _run_text(self, rows: list[list[int]], image=None, video=None, audio=None) -> np.ndarray:
        """Runs the text model on token rows, with soft tokens for their placeholders."""
        length = _round_up(max(len(r) for r in rows), LENGTH_STEP)
        ids = np.full((len(rows), length), self._ids["pad"], dtype=np.int64)
        mask = np.zeros((len(rows), length), dtype=np.int64)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = r
            mask[i, : len(r)] = 1
        none = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        feeds = {
            "input_ids": ids, "attention_mask": mask,
            "image_features": none if image is None else image,
            "video_features": none if video is None else video,
            "audio_features": none if audio is None else audio,
        }
        return self._text.run(["sentence_embedding"], feeds)[0]

    def _batched(self, items: list, batch: int, fn) -> np.ndarray:
        """Applies `fn` to slices of `items`, halving the slice when memory runs out.

        If the graphics adapter hangs (its session is then unusable) or still fails on
        a single item, the work moves to the processor."""
        self.load()
        out: list[np.ndarray] = []
        i, bs = 0, batch
        with self._lock:
            while i < len(items):
                part = items[i : i + bs]
                try:
                    emb = fn(part)
                except FloatingPointError:
                    raise
                except Exception as e:
                    if self.device == "dml" and (bs == 1 or device_lost(e)):
                        self._fall_back_to_cpu(e)
                        bs = batch
                        continue
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    log.warning("embedding failed (%s), retrying with batch size %d", str(e)[:120], bs)
                    continue
                out.append(self._finish(emb))
                i += len(part)
        return np.concatenate(out) if out else np.zeros((0, self.dim), dtype=np.float32)

    def _vision_features(self, images: list, max_tokens: int) -> tuple[np.ndarray, list[int]]:
        patches, positions, counts = zip(*(patchify(im, max_tokens) for im in images))
        feats = self._vision.run(
            ["image_features"], {"pixel_values": np.stack(patches), "pixel_position_ids": np.stack(positions)}
        )[0]
        if len(feats) != sum(counts):
            raise RuntimeError(f"vision encoder returned {len(feats)} tokens, expected {sum(counts)}")
        return feats, list(counts)

    # -- per modality ---------------------------------------------------------

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        self.load()
        rows = [self._text_ids(QUERY_PROMPT + t) for t in texts]
        return self._batched(rows, TEXT_BATCH_MAX, self._run_text)

    def embed_documents(self, docs: Sequence[tuple[str, str]]) -> np.ndarray:
        """docs: (title, text) pairs."""
        self.load()
        rows = [self._text_ids(document_text(t, x), MAX_TEXT_TOKENS) for t, x in docs]
        # Similar lengths go together so little is wasted on padding.
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        out = np.empty((len(rows), self.dim), dtype=np.float32)
        start = 0
        while start < len(order):
            end = start + 1
            while (
                end < len(order)
                and end - start < TEXT_BATCH_MAX
                and (end - start + 1) * _round_up(len(rows[order[end]]), LENGTH_STEP) <= TEXT_TOKEN_BUDGET
            ):
                end += 1
            idx = order[start:end]
            out[idx] = self._batched([rows[i] for i in idx], len(idx), self._run_text)
            start = end
        return out

    def _run_images(self, part: list) -> np.ndarray:
        t = self._ids
        feats, counts = self._vision_features(part, self.image_tokens)
        rows = [[t["bos"], t["boi"], *[t["image"]] * n, t["eoi"], t["eos"]] for n in counts]
        return self._run_text(rows, image=feats)

    def embed_images(self, images: list) -> np.ndarray:
        return self._batched(list(images), IMAGE_BATCH, self._run_images)

    def embed_video(self, clips: list[list]) -> np.ndarray:
        """clips: each a list of PIL frames, embedded together as one moment."""
        self.load()
        t = self._ids

        def run(part):
            frames = part[0]
            if len(frames) > MAX_FRAMES:
                pick = np.linspace(0, len(frames) - 1, MAX_FRAMES).round().astype(int)
                frames = [frames[i] for i in pick]
            size = frames[0].size
            frames = [f if f.size == size else f.resize(size) for f in frames]
            feats, counts = self._vision_features(frames, VIDEO_TOKENS)
            row = [t["bos"]]
            for n in counts:
                row += [t["boi"], *[t["video"]] * n, t["eoi"]]
            return self._run_text([row + [t["eos"]]], video=feats)

        return self._batched(list(clips), 1, run)

    def embed_audio(self, clips: list[np.ndarray]) -> np.ndarray:
        self.load()
        t = self._ids
        if self._fe is None:
            from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

            self._fe = Gemma4AudioFeatureExtractor()

        def run(part):
            # Whole seconds, so the encoder sees only a handful of different lengths.
            longest = min(MAX_AUDIO_SAMPLES, _round_up(max(len(c) for c in part), AUDIO_RATE))
            f = self._fe(
                [np.asarray(c, dtype=np.float32)[:MAX_AUDIO_SAMPLES] for c in part],
                padding="max_length", max_length=longest, return_tensors="np",
            )
            feats = self._audio.run(
                ["audio_features"],
                {"input_features": f["input_features"], "input_features_mask": f["input_features_mask"]},
            )[0]
            counts = [audio_token_count(m) for m in f["input_features_mask"]]
            if len(feats) != sum(counts):
                raise RuntimeError(f"audio encoder returned {len(feats)} tokens, expected {sum(counts)}")
            rows = [[t["bos"], t["boa"], *[t["audio"]] * n, t["eoa"], t["eos"]] for n in counts]
            return self._run_text(rows, audio=feats)

        return self._batched(list(clips), AUDIO_BATCH, run)


def _choice_path() -> Path:
    from bws.config import data_dir

    return data_dir() / "onnx-device.json"


def _read_choice() -> dict | None:
    try:
        d = json.loads(_choice_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("probe") != PROBE_VERSION or d.get("device") not in ("dml", "cpu"):
        return None
    return d


def _write_choice(d: dict) -> None:
    try:
        _choice_path().write_text(json.dumps({**d, "probe": PROBE_VERSION}, indent=2), encoding="utf-8")
    except OSError:
        pass
