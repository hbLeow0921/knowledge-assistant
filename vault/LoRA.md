---
title: "LoRA: Low-Rank Adaptation of Large Language Models"
authors: [Hu et al.]
year: 2021
tags: [fine-tuning, peft, efficiency, llm]
venue: ICLR
---

# LoRA: Low-Rank Adaptation of Large Language Models

## Summary
LoRA freezes the pretrained weights of a large model and injects trainable
low-rank decomposition matrices into each layer, drastically cutting the number
of trainable parameters needed to adapt a model to a new task.

## Method
### Low-Rank Update
A weight update is parameterized as the product of two small matrices, B and A,
of rank r, so W + BA replaces a full-rank update. Only A and B are trained,
reducing trainable parameters by orders of magnitude.

### No Inference Latency
Because BA can be merged into W after training, LoRA adds no extra latency at
inference time, unlike adapter layers that sit in the forward path.

## Results
LoRA matches or beats full fine-tuning on GPT-3 scale models while training a
tiny fraction of the parameters and shrinking checkpoint storage enormously.

## Takeaways
Parameter-efficient fine-tuning makes it feasible to customize large models on
modest hardware, and to keep many task-specific adapters cheaply.
