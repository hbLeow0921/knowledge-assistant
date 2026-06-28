---
title: "Dense Passage Retrieval for Open-Domain QA"
authors: [Karpukhin et al.]
year: 2020
tags: [retrieval, embeddings, question-answering, dpr]
venue: EMNLP
---

# Dense Passage Retrieval for Open-Domain QA

## Summary
DPR shows that retrieval for open-domain question answering can be done with
dense embeddings learned by a dual-encoder, outperforming the long-standing
BM25 sparse baseline by a large margin.

## Method
### Dual Encoder
Two BERT encoders map questions and passages into a shared dense space.
Relevance is the dot product of the two embeddings, so retrieval reduces to
maximum inner-product search over a precomputed passage index.

### Training with In-Batch Negatives
Each question is trained against its gold passage plus all other passages in the
batch as negatives. Reusing in-batch passages as negatives makes training
efficient and is the key trick behind DPR's strong results.

## Results
DPR improves top-20 passage retrieval accuracy by 9-19 points over BM25 across
several QA datasets and lifts end-to-end answer accuracy.

## Practical Notes
FAISS is used for the similarity search at scale. Embedding normalization makes
inner product equivalent to cosine similarity, which is convenient for setting
score thresholds.
