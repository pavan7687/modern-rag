# Modern RAG

A production-grade **Retrieval-Augmented Generation** system built from scratch, implementing the 2026 industry-standard pipeline: **semantic chunking → hybrid retrieval → reciprocal rank fusion → cross-encoder reranking → corrective adaptive generation** with a local LLM.

Runs fully offline on a single GPU. Answers questions grounded in your own documents (with citations), and falls back to the model's own knowledge when the documents don't cover the question.

---

## Architecture

```
PDFs / text
    │
    ▼
Semantic chunking          split on meaning-shift, not fixed size
    │
    ▼
Hybrid retrieval           dense (BGE embeddings) + sparse (BM25) in parallel
    │
    ▼
Reciprocal Rank Fusion     merge the two ranked lists by rank, not raw score
    │
    ▼
Cross-encoder reranking    BGE reranker scores each (query, chunk) pair jointly
    │
    ▼
Corrective gate (CRAG)     CORRECT / AMBIGUOUS / REJECT based on top relevance
    │
    ▼
Context selection          pack top chunks within a token budget, with citations
    │
    ▼
Generation (Ollama)        grounded answer + [doc#chunk] citations, or open fallback
```

The funnel goes wide-and-cheap to narrow-and-accurate: retrieval casts a wide net, fusion merges, reranking picks the truly relevant, the gate decides if they are good enough, and only then does the LLM write.

### Mapping to the RAG survey taxonomy

| Stage | Technique | Survey category |
|-------|-----------|-----------------|
| Chunking | Embedding-similarity boundary detection | Granularity-aware retrieval |
| Retrieval | Dense (BGE) + sparse (BM25) | Hybrid / structured retrieval |
| Fusion | Reciprocal Rank Fusion | RAG-Fusion |
| Reranking | Cross-encoder (BGE reranker v2) | Unified reranking pipelines |
| Decision | CORRECT / AMBIGUOUS / REJECT gating | Corrective RAG (CRAG) |
| Generation | Grounded vs. open-knowledge prompting | Faithfulness-aware decoding |

---

## Features

- **Hybrid search** — combines semantic (dense) and keyword (sparse) retrieval; handles both paraphrasing and exact terms like acronyms and names.
- **Cross-encoder reranking** — a precise second pass that reads query and chunk together.
- **Corrective gating** — decides whether retrieved context is trustworthy before generating, and reports the decision with a confidence score.
- **Grounded + open modes** — answers from your documents when relevant (with citations), otherwise from the LLM's own knowledge.
- **Multi-document** — load a whole folder; retrieval spans all documents and cites which one answered.
- **Fully offline** — local embeddings, local reranker, local LLM via Ollama. No API keys, no internet at inference time.
- **Graceful fallbacks** — degrades to hashing embeddings, lexical reranking, and extractive answering if a component is missing.

---

## Installation

```bash
conda create -n rag python=3.11 -y
conda activate rag

pip install -r requirements.txt

# PyTorch with CUDA (match your GPU's CUDA version; cu121 is common)
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

For local generation, install [Ollama](https://ollama.com) and pull a model:

```bash
ollama pull llama3.1
```

---

## Usage

### Interactive chat over your documents

Put your PDFs / `.txt` / `.md` files in a folder, then:

```bash
ollama serve &

python chat.py ./docs \
  --ollama-host http://127.0.0.1:11434 \
  --ollama-model llama3.1 \
  --device cuda
```

Then ask questions in the prompt:

```
you > what projects has the candidate worked on?
rag > ... grounded answer with [doc#chunk] citations ...
      [decision=CORRECT  confidence=0.72]
      sources: resume#0, resume#3
```

Type `exit` to quit. The `[decision=...]` tag tells you whether an answer came from your documents (CORRECT / AMBIGUOUS) or the model's own knowledge (REJECT).

### Programmatic use

```python
from rag import RAGPipeline, Config

pipeline = RAGPipeline(Config(device="cuda", ollama_model="llama3.1"))
pipeline.add_documents([{"id": "doc1", "text": "...", "metadata": {}}])

result = pipeline.query("your question")
print(result.answer, result.action, result.confidence)
print(result.sources)
```

---

## Running on an HPC cluster (Slurm)

Login nodes usually have no GPU and compute nodes have no internet. Download models on the login node, then run on a GPU node in offline mode.

**On the login node** (has internet): pull the Ollama model and let the embedding/reranker models cache once.

**On a GPU node:**

```bash
srun --partition=interactive --gres=gpu:1 --cpus-per-task=4 --time=01:00:00 --pty bash

conda activate rag
cd ~/modern_rag
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OLLAMA_HOST=127.0.0.1:11500
ollama serve > ~/ollama.log 2>&1 &
sleep 5

python chat.py ~/modern_rag/docs \
  --ollama-host http://127.0.0.1:11500 \
  --ollama-model llama3.1 --device cuda
```

`start.sh` bundles the environment setup — `source start.sh` after landing on a GPU node.

---

## Configuration

All tuning lives in `rag/config.py`:

| Setting | Meaning |
|---------|---------|
| `embedding_model` | Dense retriever model (BGE) |
| `reranker_model` | Cross-encoder reranker model |
| `ollama_model` | Local generation model |
| `chunk_target_tokens` | Approximate chunk size |
| `dense_top_k` / `sparse_top_k` | Candidates from each retriever |
| `rerank_top_n` | Chunks kept after reranking (raise for multi-document comparisons) |
| `relevance_upper` / `relevance_lower` | Thresholds for the CORRECT / REJECT decision |
| `max_context_tokens` | Context budget sent to the LLM |
| `device` | `cuda` or `cpu` |

**Tuning tips.** For multi-document comparison questions, raise `rerank_top_n` so chunks from every document survive. For small corpora where good matches score low, lower `relevance_lower` so weaker-but-valid matches are still trusted.

---

## Project structure

```
modern_rag/
├── chat.py              interactive CLI
├── example.py           minimal programmatic demo
├── requirements.txt
├── start.sh             HPC environment setup
└── rag/
    ├── config.py        all tunable settings
    ├── chunking.py      semantic chunker
    ├── embeddings.py    embedding wrapper (+ fallback)
    ├── retrievers.py    dense, BM25, hybrid + RRF
    ├── reranker.py      cross-encoder reranker (+ fallback)
    ├── generator.py     Ollama / OpenAI / extractive backends
    └── pipeline.py      orchestration + corrective gate
```

---

## How the corrective gate works

After reranking, the top relevance score decides the path:

- **CORRECT** (score ≥ `relevance_upper`) — confident retrieval; use all chunks, answer strictly from documents.
- **AMBIGUOUS** (between thresholds) — partial match; use a trimmed set, combine documents with model knowledge.
- **REJECT** (score ≤ `relevance_lower`) — nothing relevant; answer from the model's own knowledge and flag it.

This is what separates the system from naive RAG: it knows when *not* to trust retrieval, which reduces hallucinated "grounded" answers.

---

## Notes

- Dense search is brute-force (a matrix multiply over all chunks), which is ideal for up to a few thousand chunks. For larger corpora, swap in a vector index such as FAISS or Qdrant.
- When the gate falls back to open-knowledge mode, answers can hallucinate like any chatbot — the decision tag is the signal for which answers are document-grounded.

## License

MIT
