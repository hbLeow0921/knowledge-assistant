"""Vault ingestion: chunk -> embed -> build & persist FAISS index."""
from __future__ import annotations

from .chunking import chunk_vault
from .config import Config
from .embeddings import Embedder
from .vectorstore import VectorStore


def build_index(cfg: Config, verbose: bool = True) -> VectorStore:
    vault = cfg.vault_path
    if not vault.exists():
        raise FileNotFoundError(f"Vault not found: {vault}")

    if verbose:
        print(f"Reading vault: {vault}")
    chunks = chunk_vault(vault, cfg.vault.glob, cfg.chunking)
    if not chunks:
        raise ValueError(f"No markdown notes found under {vault}")
    if verbose:
        n_notes = len({c.source for c in chunks})
        print(f"Chunked {n_notes} notes into {len(chunks)} chunks")

    embedder = Embedder(cfg.embeddings)
    if verbose:
        print(f"Embedding with {cfg.embeddings.model} ...")
    vectors = embedder.encode([c.embed_text for c in chunks], show_progress=verbose)

    store = VectorStore(dim=vectors.shape[1])
    store.add(chunks, vectors)
    store.save(cfg.index_dir, info={"model": cfg.embeddings.model})
    if verbose:
        print(f"Saved index ({store.index.ntotal} vectors) to {cfg.index_dir}")
    return store


if __name__ == "__main__":
    import argparse

    from .config import load_config

    ap = argparse.ArgumentParser(description="Index an Obsidian vault for RAG.")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    args = ap.parse_args()

    build_index(load_config(args.config))
