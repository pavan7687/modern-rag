import os
import json
import textwrap
import urllib.request

SYSTEM_PROMPT = (
    "You answer strictly from the provided context. Cite sources inline as [doc_id#chunk_id]. "
    "If the context is insufficient, say so plainly rather than guessing."
)


class Generator:
    def __init__(self, config):
        self.cfg = config
        self._backend = None

    def _load(self):
        if self._backend is not None:
            return
        backend = getattr(self.cfg, "generator_backend", "auto")
        if backend in ("ollama", "auto") and self._ollama_available():
            self._backend = _OllamaBackend(self.cfg)
        elif backend in ("openai", "auto") and os.getenv("OPENAI_API_KEY"):
            self._backend = _OpenAIBackend(self.cfg)
        else:
            self._backend = _ExtractiveBackend()

    def generate(self, query: str, context_blocks: list[str]) -> str:
        self._load()
        return self._backend.answer(query, context_blocks)

    def _ollama_available(self) -> bool:
        try:
            urllib.request.urlopen(self.cfg.ollama_host + "/api/tags", timeout=2)
            return True
        except Exception:
            return False


class _OllamaBackend:
    def __init__(self, config):
        self.cfg = config

    def answer(self, query: str, context_blocks: list[str]) -> str:
        context = "\n\n".join(context_blocks) or "(no context retrieved)"
        payload = {
            "model": self.cfg.ollama_model,
            "prompt": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:",
            "system": SYSTEM_PROMPT,
            "stream": False,
            "options": {"temperature": self.cfg.temperature},
        }
        request = urllib.request.Request(
            self.cfg.ollama_host + "/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())["response"].strip()


class _OpenAIBackend:
    def __init__(self, config):
        from openai import OpenAI
        self.cfg = config
        self.client = OpenAI()

    def answer(self, query: str, context_blocks: list[str]) -> str:
        context = "\n\n".join(context_blocks)
        response = self.client.chat.completions.create(
            model=self.cfg.generator_model,
            temperature=self.cfg.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        )
        return response.choices[0].message.content.strip()


class _ExtractiveBackend:
    def answer(self, query: str, context_blocks: list[str]) -> str:
        if not context_blocks:
            return "No relevant context was retrieved to answer this question."
        head = textwrap.shorten(context_blocks[0], width=600, placeholder=" ...")
        return (
            "[offline extractive mode - start Ollama or set OPENAI_API_KEY for full answers]\n\n"
            f"Most relevant retrieved passage:\n{head}"
        )
