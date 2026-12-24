"""Wraps EmbeddingGemma 2: text, images, audio and video into one vector space."""

from __future__ import annotations

import gc
import logging
import os
import threading
from typing import Callable, Sequence

import numpy as np

log = logging.getLogger("bws.embedder")

QUERY_PROMPT = "task: search result | query: "
# Each forward pass has a large fixed cost, so batches are as big as memory allows.
TEXT_TOKEN_BUDGET = 12_000  # padded tokens per text batch
TEXT_BATCH_MAX = 48
MAX_TEXT_TOKENS = 1024
IMAGE_BATCH = 16
AUDIO_BATCH = 6
VIDEO_BATCH = 4
RESERVED_LIMIT = 3 * 2**30  # hand cached GPU memory back above this
IMAGE_TOKENS = {"fast": 70, "balanced": 140, "high": 280}
AUDIO_RATE = 16_000


def document_text(title: str, text: str) -> str:
    title = " ".join(title.split())[:120] or "none"
    return f"title: {title} | text: {text}"


def pick_device(pref: str = "auto") -> str:
    if pref in ("cpu", "cuda"):
        return pref
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def create_embedder(model_id: str, dim: int, device: str = "auto", towers: str = "all", image_detail: str = "balanced"):
    """PyTorch on an NVIDIA card; ONNX Runtime (DirectML or the processor) everywhere else."""
    from bws import onnx_embedder

    want = (device or "auto").lower()
    use_torch = False
    if not want.startswith("dml"):
        try:
            import torch

            use_torch = want == "cuda" or (want == "auto" and torch.cuda.is_available())
        except Exception:
            use_torch = False
    if not use_torch and onnx_embedder.available():
        return onnx_embedder.OnnxEmbedder(model_id, dim, device, towers, image_detail)
    return Embedder(model_id, dim, device, towers, image_detail)


class Embedder:
    """The PyTorch backend. Loads lazily and can be unloaded to give memory back.

    `towers="text"` loads only the 270M text encoder (enough for search queries);
    `towers="all"` adds the vision and audio encoders needed for indexing.
    """

    def __init__(
        self, model_id: str, dim: int, device: str = "auto", towers: str = "all", image_detail: str = "balanced"
    ):
        self.image_tokens = IMAGE_TOKENS.get(image_detail, 140)
        self.model_id = model_id
        self.dim = dim
        self.device = pick_device(device)
        self.towers = towers
        self._model = None
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            import torch
            import transformers
            from sentence_transformers import SentenceTransformer

            transformers.utils.logging.disable_progress_bar()
            transformers.utils.logging.set_verbosity_error()

            if self.device == "cuda":
                # float16 silently produces NaNs with this model; bfloat16 is safe.
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            else:
                dtype = torch.float32
            config_kwargs = {"vision_config": None, "audio_config": None} if self.towers == "text" else {}
            log.info("loading %s (%s towers) on %s", self.model_id, self.towers, self.device)
            self._model = SentenceTransformer(
                self.model_id,
                device=self.device,
                model_kwargs={"torch_dtype": dtype},
                config_kwargs=config_kwargs,
            )
            self._model.eval()
            self._model.max_seq_length = 2048

    def unload(self) -> None:
        with self._lock:
            if self._model is None:
                return
            self._model = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            log.info("unloaded %s towers", self.towers)

    # -- core -----------------------------------------------------------------

    def _finish(self, emb) -> np.ndarray:
        """Truncates to the index size and re-normalises (Matryoshka)."""
        arr = np.asarray(emb, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        arr = arr[:, : self.dim]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if not np.isfinite(arr).all():
            raise FloatingPointError("model produced non-finite embeddings")
        return arr / np.maximum(norms, 1e-9)

    def _encode(self, inputs: list, batch_size: int, **kw) -> np.ndarray:
        """Encodes with automatic back-off when the GPU runs out of memory."""
        import torch

        self.load()
        out: list[np.ndarray] = []
        i = 0
        bs = batch_size
        with self._lock:
            while i < len(inputs):
                part = inputs[i : i + bs]
                try:
                    with torch.inference_mode():
                        emb = self._model.encode(
                            part, batch_size=len(part), convert_to_numpy=True, show_progress_bar=False, **kw
                        )
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    log.warning("GPU out of memory, retrying with batch size %d", bs)
                    continue
                out.append(self._finish(emb))
                i += len(part)
            if self.device == "cuda" and torch.cuda.memory_reserved() > RESERVED_LIMIT:
                torch.cuda.empty_cache()
        return np.concatenate(out) if out else np.zeros((0, self.dim), dtype=np.float32)

    # -- per modality ---------------------------------------------------------

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text], 1, prompt=QUERY_PROMPT)[0]

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(list(texts), len(texts), prompt=QUERY_PROMPT)

    def embed_documents(self, docs: Sequence[tuple[str, str]]) -> np.ndarray:
        """docs: (title, text) pairs."""
        self.load()
        texts = [document_text(t, x) for t, x in docs]
        tok = self._model.tokenizer
        ids = tok(texts, add_special_tokens=False)["input_ids"]
        for i, seq in enumerate(ids):
            if len(seq) > MAX_TEXT_TOKENS:  # dense text such as tables of numbers
                texts[i] = tok.decode(seq[:MAX_TEXT_TOKENS], skip_special_tokens=True)
        lengths = [min(len(seq), MAX_TEXT_TOKENS) + 8 for seq in ids]
        # Similar lengths batch together so little is wasted on padding, and each
        # batch stays inside a token budget so memory use is predictable.
        order = sorted(range(len(texts)), key=lambda i: lengths[i])
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        start = 0
        while start < len(order):
            end = start + 1
            while (
                end < len(order)
                and end - start < TEXT_BATCH_MAX
                and (end - start + 1) * lengths[order[end]] <= TEXT_TOKEN_BUDGET
            ):
                end += 1
            idx = order[start:end]
            out[idx] = self._encode([texts[i] for i in idx], len(idx), prompt="")
            start = end
        return out

    def embed_images(self, images: list) -> np.ndarray:
        return self._encode(
            [{"image": im} for im in images],
            IMAGE_BATCH,
            processing_kwargs={"image": {"max_soft_tokens": self.image_tokens}},
        )

    def embed_audio(self, clips: list[np.ndarray]) -> np.ndarray:
        items = [{"audio": {"array": c, "sampling_rate": AUDIO_RATE}} for c in clips]
        return self._encode(items, AUDIO_BATCH)

    def embed_video(self, clips: list[list]) -> np.ndarray:
        """clips: each a list of PIL frames, embedded together as one moment."""
        items = [{"video": np.stack([np.asarray(f) for f in _same_size(frames)])} for frames in clips]
        # Frames are already sampled, so tell the processor not to resample by time.
        return self._encode(items, VIDEO_BATCH, processing_kwargs={"video": {"fps": None, "max_frames": 8}})


def _same_size(frames: list) -> list:
    size = frames[0].size
    return [f if f.size == size else f.resize(size) for f in frames]


class QueryCache:
    """Remembers recent query embeddings: as-you-type search repeats itself."""

    def __init__(self, fn: Callable[[str], np.ndarray], size: int = 256):
        self._fn = fn
        self._size = size
        self._data: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def __call__(self, text: str) -> np.ndarray:
        key = " ".join(text.lower().split())
        with self._lock:
            hit = self._data.get(key)
        if hit is not None:
            return hit
        vec = self._fn(text)
        with self._lock:
            if len(self._data) >= self._size:
                self._data.pop(next(iter(self._data)))
            self._data[key] = vec
        return vec
