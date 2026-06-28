---
title: "BERT: Pre-training of Deep Bidirectional Transformers"
authors: [Devlin et al.]
year: 2018
tags: [transformers, pretraining, nlp, representation-learning]
venue: NAACL
---

# BERT: Pre-training of Deep Bidirectional Transformers

## Summary
BERT pre-trains a deep bidirectional Transformer encoder on unlabeled text and
then fine-tunes it with one extra output layer for a wide range of downstream
tasks. Unlike left-to-right language models, it conditions on both left and
right context simultaneously in every layer.

## Method
### Masked Language Modeling
A fraction (15%) of input tokens are masked and the model is trained to predict
them from surrounding context. This enables true bidirectionality, which a
standard left-to-right objective cannot provide. To reduce the pretrain/fine-tune
mismatch from the artificial [MASK] token, masked positions are replaced 80% of
the time with [MASK], 10% with a random token, and 10% left unchanged.

### Next Sentence Prediction
The model also learns to predict whether sentence B follows sentence A, giving
it a signal for inter-sentence relationships useful in QA and inference tasks.
Later work (RoBERTa) found this objective largely unnecessary.

## Results
BERT advanced the state of the art on eleven NLP tasks, including pushing GLUE
to 80.5% and SQuAD v1.1 question answering to 93.2 F1.

## Takeaways
The pre-train then fine-tune recipe became the dominant paradigm in NLP.
Bidirectional context and large-scale self-supervised pretraining matter far
more than task-specific architecture engineering.
