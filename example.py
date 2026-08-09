from rag import RAGPipeline, Config

DOCUMENTS = [
    {
        "id": "rag_survey",
        "text": (
            "Retrieval-Augmented Generation couples a language model with a retriever that fetches "
            "external evidence at inference time. Hybrid RAG systems tightly couple the retriever and "
            "generator, treating retrieval and generation as co-adaptive reasoning agents. Corrective RAG, "
            "or CRAG, evaluates retrieved evidence quality before generation and dynamically decides whether "
            "to proceed, re-trigger retrieval, or decompose the input into simpler sub-queries. Reranking "
            "refines document ordering before passage selection using a cross-encoder that scores each "
            "query-document pair directly, reducing hallucinations and improving response accuracy."
        ),
        "metadata": {"year": 2025, "topic": "rag"},
    },
    {
        "id": "hybrid_search",
        "text": (
            "Hybrid retrieval combines dense vector search for semantic similarity with sparse BM25 keyword "
            "search for exact term matching. The two ranked lists are merged with reciprocal rank fusion. "
            "Dense retrieval handles paraphrasing and synonyms, while sparse retrieval captures rare names, "
            "acronyms, and product codes that embeddings often miss. This pattern is the production standard."
        ),
        "metadata": {"year": 2026, "topic": "retrieval"},
    },
]


def main():
    pipeline = RAGPipeline(Config())
    n_chunks = pipeline.add_documents(DOCUMENTS)
    print(f"Indexed {n_chunks} chunks\n")

    for question in [
        "What is corrective RAG and when does it re-trigger retrieval?",
        "Why combine dense and sparse retrieval?",
        "What is the boiling point of helium?",
    ]:
        result = pipeline.query(question)
        print(f"Q: {question}")
        print(f"   action={result.action}  confidence={result.confidence:.3f}")
        print(f"   answer: {result.answer[:200]}")
        print(f"   sources: {[s['doc_id'] + '#' + str(s['chunk_id']) for s in result.sources]}\n")


if __name__ == "__main__":
    main()
