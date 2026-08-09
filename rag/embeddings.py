import hashlib
import numpy as np


class Embedder:
    def __init__(self, config):
        self.cfg = config
        self._model = None
        self._dim = 384

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.cfg.embedding_model, device=self.cfg.device)
            self._dim = self._model.get_sentence_embedding_dimension()
        except Exception:
            self._model = _HashingEmbedder(self._dim)

    def encode(self, texts) -> np.ndarray:
        self._load()
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        vectors = self._model.encode(
            batch, batch_size=self.cfg.embedding_batch_size,
            normalize_embeddings=True, show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        return vectors[0] if single else vectors

    @property
    def dim(self) -> int:
        self._load()
        return self._dim


class _HashingEmbedder:
    def __init__(self, dim: int):
        self.dim = dim

    def encode(self, texts, **kwargs) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
        return out / norms
