"""Sentence-transformer embedding wrapper.

Lazy-loads the model on first use so importing the module (e.g. for the
chunker or tests) stays cheap.
"""
from __future__ import annotations

import numpy as np

from .config import EmbeddingsConfig


class Embedder:
    def __init__(self, cfg: EmbeddingsConfig):
        self.cfg = cfg
        self._model = None

    @property
    def model(self):
        if self._model is None:
            # Imported lazily — heavyweight dependency.
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.cfg.model)
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=self.cfg.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype="float32")

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
