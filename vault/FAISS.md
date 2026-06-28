---
title: "FAISS: Billion-scale Similarity Search with GPUs"
authors: [Johnson, Douze, Jégou]
year: 2017
tags: [vector-search, ann, infrastructure, faiss]
venue: arXiv
---

# FAISS: Billion-scale Similarity Search with GPUs

## Summary
FAISS is a library for efficient similarity search and clustering of dense
vectors. It provides exact and approximate nearest-neighbor indexes that scale
to billions of vectors, with optimized CPU and GPU implementations.

## Key Index Types
### Flat (Exact)
IndexFlatL2 and IndexFlatIP compute exact distances against every vector. Simple
and accurate, suitable for small to medium collections like a personal vault.

### IVF and PQ (Approximate)
Inverted-file indexes (IVF) partition the space into cells to prune the search,
and product quantization (PQ) compresses vectors to cut memory. Together they
trade a little recall for large speed and memory gains at scale.

## Practical Guidance
For inner-product indexes, L2-normalize embeddings so the score equals cosine
similarity. Start with a flat index for correctness, then move to IVF+PQ only
when latency or memory demands it.

## Relevance
FAISS is the vector store in this project. With a few thousand note chunks an
exact flat inner-product index is more than fast enough and keeps results
perfectly accurate.
