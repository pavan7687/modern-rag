import re
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_id: int
    metadata: dict = field(default_factory=dict)


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _rough_token_count(text: str) -> int:
    return max(1, len(text) // 4)


class SemanticChunker:
    def __init__(self, embedder, config):
        self.embedder = embedder
        self.cfg = config

    def chunk(self, text: str, doc_id: str, metadata: dict | None = None) -> list[Chunk]:
        sentences = split_sentences(text)
        if len(sentences) <= 1:
            return self._emit(sentences, doc_id, metadata)

        embeddings = self.embedder.encode(sentences)
        similarities = self._adjacent_similarities(embeddings)
        threshold = np.percentile(1 - similarities, self.cfg.semantic_threshold_percentile)

        boundaries = {i for i, dist in enumerate(1 - similarities) if dist >= threshold}
        groups = self._group_by_boundaries(sentences, boundaries)
        return self._emit(groups, doc_id, metadata)

    def _adjacent_similarities(self, embeddings: np.ndarray) -> np.ndarray:
        a, b = embeddings[:-1], embeddings[1:]
        return np.sum(a * b, axis=1) / (
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8
        )

    def _group_by_boundaries(self, sentences: list[str], boundaries: set) -> list[str]:
        groups, current, tokens = [], [], 0
        for i, sentence in enumerate(sentences):
            current.append(sentence)
            tokens += _rough_token_count(sentence)
            hard_break = tokens >= self.cfg.chunk_target_tokens
            semantic_break = i in boundaries and tokens > self.cfg.chunk_target_tokens // 3
            if hard_break or semantic_break:
                groups.append(" ".join(current))
                overlap = current[-self.cfg.chunk_overlap_sentences:] if self.cfg.chunk_overlap_sentences else []
                current, tokens = list(overlap), sum(_rough_token_count(s) for s in overlap)
        if current:
            groups.append(" ".join(current))
        return groups

    def _emit(self, texts, doc_id, metadata) -> list[Chunk]:
        return [
            Chunk(text=t, doc_id=doc_id, chunk_id=i, metadata=dict(metadata or {}))
            for i, t in enumerate(texts) if t.strip()
        ]
