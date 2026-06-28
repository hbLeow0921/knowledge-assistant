"""Retrieval: embed the query, search FAISS, filter by score."""
from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunk
from .config import Config
from .embeddings import Embedder
from .vectorstore import VectorStore


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int


class Retriever:
    def __init__(self, cfg: Config, store: VectorStore, embedder: Embedder | None = None):
        self.cfg = cfg
        self.store = store
        self.embedder = embedder or Embedder(cfg.embeddings)

    @classmethod
    def from_disk(cls, cfg: Config) -> "Retriever":
        if not VectorStore.exists(cfg.index_dir):
            raise FileNotFoundError(
                f"No index at {cfg.index_dir}. Run ingestion first."
            )
        return cls(cfg, VectorStore.load(cfg.index_dir))

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self.cfg.retrieval.top_k
        qvec = self.embedder.encode_one(query)
        hits = self.store.search(qvec, k)
        min_score = self.cfg.retrieval.min_score
        results = []
        for rank, (chunk, score) in enumerate(hits, start=1):
            if min_score and score < min_score:
                continue
            results.append(RetrievedChunk(chunk=chunk, score=score, rank=rank))
        return results
