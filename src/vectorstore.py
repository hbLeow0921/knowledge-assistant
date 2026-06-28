"""FAISS-backed vector store with on-disk persistence.

Uses an inner-product index (``IndexFlatIP``). Because embeddings are L2-
normalized at encode time, inner product equals cosine similarity, so scores
are bounded in roughly [-1, 1] and directly comparable to ``retrieval.min_score``.

Chunk metadata is stored alongside the index as JSON so retrieved hits can be
rendered as citations without re-reading the vault.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk

INDEX_FILE = "index.faiss"
META_FILE = "chunks.json"
INFO_FILE = "info.json"


class VectorStore:
    def __init__(self, dim: int):
        import faiss
        self._faiss = faiss
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []

    # ---- build ---------------------------------------------------------
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors length mismatch")
        self.index.add(vectors.astype("float32"))
        self.chunks.extend(chunks)

    # ---- query ---------------------------------------------------------
    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if self.index.ntotal == 0:
            return []
        q = query_vec.reshape(1, -1).astype("float32")
        scores, idxs = self.index.search(q, min(top_k, self.index.ntotal))
        hits = []
        for score, i in zip(scores[0], idxs[0]):
            if i == -1:
                continue
            hits.append((self.chunks[i], float(score)))
        return hits

    # ---- persistence ---------------------------------------------------
    def save(self, directory: Path, info: dict | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self.index, str(directory / INDEX_FILE))
        with open(directory / META_FILE, "w", encoding="utf-8") as fh:
            json.dump([asdict(c) for c in self.chunks], fh, ensure_ascii=False)
        with open(directory / INFO_FILE, "w", encoding="utf-8") as fh:
            json.dump({"dim": self.dim, **(info or {})}, fh)

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        import faiss
        with open(directory / INFO_FILE, "r", encoding="utf-8") as fh:
            info = json.load(fh)
        store = cls(dim=info["dim"])
        store.index = faiss.read_index(str(directory / INDEX_FILE))
        with open(directory / META_FILE, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        store.chunks = [Chunk(**c) for c in raw]
        return store

    @staticmethod
    def exists(directory: Path) -> bool:
        return (directory / INDEX_FILE).exists() and (directory / META_FILE).exists()
