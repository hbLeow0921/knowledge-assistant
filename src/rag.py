"""RAG orchestration: retrieve context, prompt the LLM, return a grounded,
citation-aware answer.

The prompt instructs the model to answer *only* from the supplied context and
to cite sources with inline ``[n]`` markers that map back to the numbered
context blocks. The returned :class:`Answer` carries the sources so the UI can
render a references panel.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .llm import get_llm
from .retriever import RetrievedChunk, Retriever

SYSTEM_PROMPT = (
    "You are a precise research assistant answering questions about the user's "
    "personal library of AI/ML paper summaries. Follow these rules strictly:\n"
    "- Answer ONLY using the numbered context blocks provided.\n"
    "- If the context does not contain the answer, say so plainly; do not invent "
    "facts or rely on outside knowledge.\n"
    "- Cite every claim with inline markers like [1], [2] that refer to the "
    "context block numbers. Combine markers when several support a point.\n"
    "- Be concise and technically accurate."
)

_USER_TEMPLATE = """Context blocks:
{context}

Question: {question}

Answer the question using only the context above, with inline [n] citations."""


@dataclass
class Answer:
    question: str
    text: str
    sources: list[RetrievedChunk]


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, rc in enumerate(chunks, start=1):
        c = rc.chunk
        blocks.append(f"[{i}] Source: {c.citation} (file: {c.source})\n{c.text}")
    return "\n\n".join(blocks)


class RAGPipeline:
    def __init__(self, cfg: Config, retriever: Retriever | None = None):
        self.cfg = cfg
        self.retriever = retriever or Retriever.from_disk(cfg)
        self.llm = get_llm(cfg.llm)

    def answer(self, question: str, top_k: int | None = None) -> Answer:
        hits = self.retriever.retrieve(question, top_k=top_k)
        if not hits:
            return Answer(
                question=question,
                text="I couldn't find anything relevant in your vault for that question.",
                sources=[],
            )
        context = _format_context(hits)
        user = _USER_TEMPLATE.format(context=context, question=question)
        text = self.llm.generate(SYSTEM_PROMPT, user)
        return Answer(question=question, text=text, sources=hits)
