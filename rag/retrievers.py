import math
import re
import numpy as np
from collections import Counter, defaultdict
from dataclasses import dataclass

from .chunking import Chunk


@dataclass
class Scored:
    chunk: Chunk
    score: float


_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str, stopwords: set) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in stopwords]


class DenseRetriever:
    def __init__(self, embedder, config):
        self.embedder = embedder
        self.cfg = config
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def index(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.matrix = self.embedder.encode([c.text for c in chunks])

    def search(self, query: str, top_k: int) -> list[Scored]:
        q = self.embedder.encode(query)
        scores = self.matrix @ q
        top = np.argsort(scores)[::-1][:top_k]
        return [Scored(self.chunks[i], float(scores[i])) for i in top]


class BM25Retriever:
    def __init__(self, config, k1: float = 1.5, b: float = 0.75):
        self.cfg = config
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self.doc_tokens: list[list[str]] = []
        self.df: Counter = Counter()
        self.idf: dict = {}
        self.avg_len: float = 0.0

    def index(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_tokens = [tokenize(c.text, self.cfg.stopwords) for c in chunks]
        self.avg_len = sum(len(t) for t in self.doc_tokens) / max(1, len(self.doc_tokens))
        for tokens in self.doc_tokens:
            for term in set(tokens):
                self.df[term] += 1
        n = len(self.doc_tokens)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }

    def search(self, query: str, top_k: int) -> list[Scored]:
        q_terms = tokenize(query, self.cfg.stopwords)
        scores = np.zeros(len(self.chunks))
        for idx, tokens in enumerate(self.doc_tokens):
            tf = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                freq = tf[term]
                numerator = freq * (self.k1 + 1)
                denom = freq + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += self.idf.get(term, 0.0) * numerator / denom
            scores[idx] = score
        top = np.argsort(scores)[::-1][:top_k]
        return [Scored(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


class HybridRetriever:
    def __init__(self, dense: DenseRetriever, sparse: BM25Retriever, config):
        self.dense = dense
        self.sparse = sparse
        self.cfg = config

    def index(self, chunks: list[Chunk]):
        self.dense.index(chunks)
        self.sparse.index(chunks)

    def search(self, query: str) -> list[Scored]:
        dense_hits = self.dense.search(query, self.cfg.dense_top_k)
        sparse_hits = self.sparse.search(query, self.cfg.sparse_top_k)
        return self._reciprocal_rank_fusion([dense_hits, sparse_hits])

    def _reciprocal_rank_fusion(self, ranked_lists: list[list[Scored]]) -> list[Scored]:
        fused: dict = defaultdict(float)
        lookup: dict = {}
        for hits in ranked_lists:
            for rank, hit in enumerate(hits):
                key = (hit.chunk.doc_id, hit.chunk.chunk_id)
                fused[key] += 1.0 / (self.cfg.rrf_k + rank + 1)
                lookup[key] = hit.chunk
        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return [Scored(lookup[key], score) for key, score in ordered[:self.cfg.fused_top_k]]
