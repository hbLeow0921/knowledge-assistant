---
title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP"
authors: [Lewis et al.]
year: 2020
tags: [rag, retrieval, generation, knowledge]
venue: NeurIPS
---

# Retrieval-Augmented Generation for Knowledge-Intensive NLP

## Summary
RAG combines a parametric seq2seq generator with a non-parametric retriever over
a dense vector index of documents. The model retrieves relevant passages and
conditions generation on them, letting it access and cite external knowledge
without baking every fact into its weights.

## Method
### Architecture
A dense passage retriever (DPR) encodes the query and documents into a shared
embedding space; top-k passages are fetched by maximum inner-product search. A
BART generator then produces the output conditioned on the query and retrieved
passages.

### RAG-Sequence vs RAG-Token
RAG-Sequence uses the same retrieved document for the whole output, while
RAG-Token can attend to different documents per generated token, trading
simplicity for flexibility.

## Why Retrieval Helps
Knowledge stored non-parametrically can be updated by swapping the index without
retraining, reduces hallucination by grounding answers in retrieved text, and
provides provenance so outputs can be traced to sources.

## Relevance to This Project
This is the conceptual basis for a personal knowledge assistant: chunk notes,
embed them, retrieve the most relevant chunks for a question, and condition an
LLM on them to produce grounded, citation-aware answers.
