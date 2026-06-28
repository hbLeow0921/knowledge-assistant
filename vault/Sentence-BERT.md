---
title: "Sentence-BERT: Sentence Embeddings using Siamese Networks"
authors: [Reimers and Gurevych]
year: 2019
tags: [embeddings, sentence-transformers, similarity]
venue: EMNLP
---

# Sentence-BERT: Sentence Embeddings using Siamese Networks

## Summary
Sentence-BERT (SBERT) adapts BERT with siamese and triplet network structures
to produce fixed-size sentence embeddings whose cosine similarity is meaningful,
making semantic search and clustering fast and practical.

## Problem
Vanilla BERT needs both sentences fed together to score a pair, so finding the
most similar sentence in a collection of n requires O(n^2) forward passes —
infeasible for retrieval. SBERT produces independent embeddings that can be
compared with a cheap cosine similarity.

## Method
### Pooling
A pooling operation (mean pooling over token embeddings by default) converts
BERT's token outputs into a single fixed-length vector per sentence.

### Training Objectives
Trained with a siamese setup on natural language inference and semantic textual
similarity data, optionally with a triplet loss, so that semantically similar
sentences land close together in vector space.

## Why It Matters Here
The all-MiniLM family used by this project descends from SBERT. It gives compact
(384-dim) embeddings that are fast to compute and index with FAISS, ideal for a
local personal knowledge assistant.
