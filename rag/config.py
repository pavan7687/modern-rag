from dataclasses import dataclass, field


@dataclass
class Config:
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    generator_model: str = "gpt-4o-mini"

    generator_backend: str = "auto"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    chunk_target_tokens: int = 512
    chunk_overlap_sentences: int = 1
    semantic_threshold_percentile: int = 90

    dense_top_k: int = 20
    sparse_top_k: int = 20
    rrf_k: int = 60
    fused_top_k: int = 20
    rerank_top_n: int = 5

    relevance_upper: float = 0.55
    relevance_lower: float = 0.20

    max_context_tokens: int = 4000
    temperature: float = 0.0

    device: str = "cpu"
    embedding_batch_size: int = 64
    stopwords: set = field(default_factory=lambda: {
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are",
        "was", "were", "for", "on", "with", "as", "by", "at", "this", "that",
    })
