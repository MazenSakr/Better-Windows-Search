import hashlib
import re

import numpy as np
import pytest

DIM = 64


class FakeEmbedder:
    """Deterministic stand-in for the real model: a bag-of-words embedding, so texts
    sharing words land close together. Lets the pipeline be tested without a GPU."""

    loaded = True

    def __init__(self, dim: int = DIM):
        self.dim = dim

    def load(self):
        pass

    def unload(self):
        pass

    def _word(self, w: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.md5(w.encode()).digest()[:4], "little")
        return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)

    def _text(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v += self._word(w)
        n = np.linalg.norm(v)
        v = v / n if n else v
        # Like the real model, every embedding shares a large common component, so
        # unrelated texts score about 0.8 with a small spread and related ones a
        # little higher. Search has to cope with that, so the stand-in reproduces it.
        common = np.zeros(self.dim, dtype=np.float32)
        common[0] = 1.0
        out = 0.9 * common + 0.44 * v
        return out / np.linalg.norm(out)

    def embed_query(self, text):
        return self._text(text)

    def embed_documents(self, docs):
        return np.stack([self._text(text) for _title, text in docs])

    def embed_images(self, images):
        return np.stack([self._text("picture image") for _ in images])

    def embed_audio(self, clips):
        return np.stack([self._text("sound audio") for _ in clips])

    def embed_video(self, clips):
        return np.stack([self._text("movie video") for _ in clips])


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


def write(path, content=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path
