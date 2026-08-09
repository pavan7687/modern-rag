import argparse

from rag import RAGPipeline, Config
from rag.loaders import load_path


def main():
    parser = argparse.ArgumentParser(description="Interactive RAG over your documents")
    parser.add_argument("path", help="File or folder to load (.pdf .txt .md)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ollama-model", default="llama3.1")
    args = parser.parse_args()

    config = Config(device=args.device, ollama_model=args.ollama_model)
    pipeline = RAGPipeline(config)

    print(f"Loading documents from: {args.path}")
    documents = load_path(args.path)
    if not documents:
        print("No documents found. Supported: .pdf .txt .md")
        return

    n_chunks = pipeline.add_documents(documents)
    print(f"Indexed {len(documents)} document(s) into {n_chunks} chunks.")
    print("Ask a question, or type 'exit' to quit.\n")

    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        result = pipeline.query(question)
        print(f"\nrag > {result.answer}")
        print(f"      [decision={result.action}  confidence={result.confidence:.3f}]")
        if result.sources:
            cites = ", ".join(f"{s['doc_id']}#{s['chunk_id']}" for s in result.sources)
            print(f"      sources: {cites}")
        print()


if __name__ == "__main__":
    main()
