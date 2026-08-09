from dataclasses import dataclass, field

from .config import Config
from .chunking import SemanticChunker, Chunk
from .embeddings import Embedder
from .retrievers import DenseRetriever, BM25Retriever, HybridRetriever, Scored
from .reranker import CrossEncoderReranker
from .generator import Generator


@dataclass
class RAGResult:
    answer: str
    action: str
    confidence: float
    sources: list[dict] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, config: Config | None = None):
        self.cfg = config or Config()
        self.embedder = Embedder(self.cfg)
        self.chunker = SemanticChunker(self.embedder, self.cfg)
        self.hybrid = HybridRetriever(
            DenseRetriever(self.embedder, self.cfg),
            BM25Retriever(self.cfg),
            self.cfg,
        )
        self.reranker = CrossEncoderReranker(self.cfg)
        self.generator = Generator(self.cfg)
        self._chunks: list[Chunk] = []

    def add_documents(self, documents: list[dict]):
        chunks = []
        for doc in documents:
            chunks.extend(self.chunker.chunk(doc["text"], doc["id"], doc.get("metadata")))
        self._chunks = chunks
        self.hybrid.index(chunks)
        return len(chunks)

    def query(self, question: str) -> RAGResult:
        fused = self.hybrid.search(question)
        reranked = self.reranker.rerank(question, fused)
        action, confidence = self._corrective_decision(reranked)
        selected = self._select_context(reranked, action)
        blocks = self._format_blocks(selected)
        answer = self.generator.generate(question, blocks)
        return RAGResult(
            answer=answer,
            action=action,
            confidence=confidence,
            sources=[self._source(s) for s in selected],
        )

    def _corrective_decision(self, reranked: list[Scored]) -> tuple[str, float]:
        top_score = reranked[0].score if reranked else 0.0
        if top_score >= self.cfg.relevance_upper:
            return "CORRECT", top_score
        if top_score <= self.cfg.relevance_lower:
            return "REJECT", top_score
        return "AMBIGUOUS", top_score

    def _select_context(self, reranked: list[Scored], action: str) -> list[Scored]:
        if action == "REJECT":
            return []
        keep = reranked if action == "CORRECT" else reranked[:max(1, self.cfg.rerank_top_n // 2)]
        selected, tokens = [], 0
        for hit in keep:
            cost = len(hit.chunk.text) // 4
            if tokens + cost > self.cfg.max_context_tokens:
                break
            selected.append(hit)
            tokens += cost
        return selected

    def _format_blocks(self, selected: list[Scored]) -> list[str]:
        return [
            f"[{s.chunk.doc_id}#{s.chunk.chunk_id}] {s.chunk.text}"
            for s in selected
        ]

    def _source(self, s: Scored) -> dict:
        return {
            "doc_id": s.chunk.doc_id,
            "chunk_id": s.chunk.chunk_id,
            "score": round(s.score, 4),
            "preview": s.chunk.text[:160],
        }
