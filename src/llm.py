"""LLM backend (Ollama).

Thin wrapper around a local Ollama server. Kept behind a small interface so a
different backend could be slotted in later without touching the RAG layer.
"""
from __future__ import annotations

from .config import LLMConfig


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        try:
            import ollama
        except ImportError as e:  # pragma: no cover
            raise LLMError("The 'ollama' package is not installed.") from e
        self._client = ollama.Client(host=cfg.host)

    def is_available(self) -> tuple[bool, str]:
        """Check the server is up and the model is pulled."""
        try:
            resp = self._client.list()
        except Exception as e:
            return False, f"Cannot reach Ollama at {self.cfg.host}: {e}"
        names = {m.get("model") or m.get("name") for m in resp.get("models", [])}
        # Match with or without an explicit ':tag'.
        base = self.cfg.model.split(":")[0]
        if self.cfg.model not in names and not any(
            (n or "").split(":")[0] == base for n in names
        ):
            return False, (
                f"Model '{self.cfg.model}' not found. Pull it with: "
                f"ollama pull {self.cfg.model}"
            )
        return True, "ok"

    def generate(self, system: str, user: str) -> str:
        try:
            resp = self._client.chat(
                model=self.cfg.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={
                    "temperature": self.cfg.temperature,
                    "num_ctx": self.cfg.num_ctx,
                },
            )
        except Exception as e:
            raise LLMError(f"Ollama generation failed: {e}") from e
        return resp["message"]["content"].strip()


def get_llm(cfg: LLMConfig):
    if cfg.backend == "ollama":
        return OllamaLLM(cfg)
    raise LLMError(f"Unknown LLM backend: {cfg.backend}")
