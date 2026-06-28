---
title: Attention Is All You Need
authors: [Vaswani et al.]
year: 2017
tags: [transformers, attention, nlp, architecture]
venue: NeurIPS
---

# Attention Is All You Need

## Summary
Introduces the Transformer, a sequence-transduction architecture that relies
entirely on attention mechanisms and dispenses with recurrence and convolutions
altogether. Because it removes sequential dependencies along the time axis, it
trains far more in parallel than RNNs and reaches state-of-the-art translation
quality at a fraction of the training cost.

## Problem
Recurrent models process tokens step by step, which prevents parallelization
within a sequence and makes learning long-range dependencies hard. Earlier
attention work bolted attention onto recurrent encoders/decoders but kept the
sequential bottleneck.

## Method
### Scaled Dot-Product Attention
Attention is computed as softmax(QK^T / sqrt(d_k))V. The 1/sqrt(d_k) scaling
counteracts large dot-product magnitudes that would otherwise push the softmax
into regions with vanishing gradients.

### Multi-Head Attention
Instead of one attention function, the model projects queries, keys, and values
into h lower-dimensional subspaces, attends in each, and concatenates the
results. This lets the model jointly attend to information from different
representation subspaces at different positions.

### Positional Encoding
Since the model has no recurrence, fixed sinusoidal positional encodings are
added to token embeddings so the network can use order information. Sinusoids
were chosen to allow extrapolation to longer sequences than seen in training.

## Results
On WMT 2014 English-to-German the big Transformer reaches 28.4 BLEU, beating
prior best results including ensembles, while training in 3.5 days on 8 GPUs.

## Why It Matters
The Transformer became the backbone of nearly all modern NLP and, later,
vision and multimodal models. Self-attention as the core primitive enabled the
scaling that produced large language models.
