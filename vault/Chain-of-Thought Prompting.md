---
title: "Chain-of-Thought Prompting Elicits Reasoning in LLMs"
authors: [Wei et al.]
year: 2022
tags: [prompting, reasoning, llm, in-context-learning]
venue: NeurIPS
---

# Chain-of-Thought Prompting Elicits Reasoning in LLMs

## Summary
Chain-of-thought (CoT) prompting provides exemplars that include intermediate
reasoning steps, prompting large models to generate their own step-by-step
reasoning before the final answer. This sharply improves performance on
arithmetic, commonsense, and symbolic reasoning.

## Key Findings
### Emergence with Scale
CoT benefits appear only in sufficiently large models; small models produce
fluent but illogical chains. The ability to reason step by step is an emergent
property of scale.

### Where It Helps
Gains are largest on multi-step problems such as GSM8K math word problems, where
breaking the task into intermediate steps reduces error accumulation.

## Limitations
The reasoning chain is not guaranteed to be faithful — a model can reach the
right answer with flawed steps, or rationalize a wrong one. Chains should not be
read as a transparent window into the model's computation.

## Relevance
Prompt design materially affects answer quality in RAG systems too; structuring
the instruction and context clearly is part of getting grounded answers.
