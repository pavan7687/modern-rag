import numpy as np
from .retrievers import Scored, tokenize


class CrossEncoderReranker:
    def __init__(self, config):
        self.cfg = config
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.cfg.reranker_model, device=self.cfg.device)
        except Exception:
            self._model = _LexicalOverlapScorer(self.cfg)

    def rerank(self, query: str, candidates: list[Scored]) -> list[Scored]:
        if not candidates:
            return []
        self._load()
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self._model.predict(pairs)
        scores = _sigmoid(np.asarray(scores, dtype=np.float32))
        reranked = [Scored(c.chunk, float(s)) for c, s in zip(candidates, scores)]
        reranked.sort(key=lambda s: s.score, reverse=True)
        return reranked[:self.cfg.rerank_top_n]


class _LexicalOverlapScorer:
    def __init__(self, config):
        self.cfg = config

    def predict(self, pairs):
        out = []
        for query, doc in pairs:
            q = set(tokenize(query, self.cfg.stopwords))
            d = set(tokenize(doc, self.cfg.stopwords))
            overlap = len(q & d) / (len(q) + 1e-8)
            out.append(overlap * 6 - 3)
        return np.array(out, dtype=np.float32)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
