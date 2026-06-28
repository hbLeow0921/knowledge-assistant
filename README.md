# Personal Knowledge Assistant with Smart Chunking

A retrieval-augmented generation (RAG) system for natural-language Q&A over a
personal Obsidian vault of AI/ML paper summaries. It chunks notes along their
markdown structure, embeds them with sentence-transformers, indexes them in
FAISS, and uses a local LLM (via Ollama) to produce grounded, citation-aware
answers.

![Architecture](docs/architecture.png)

## Features

- **Markdown-aware smart chunking** — segments notes on heading/section
  boundaries (code-fence safe) instead of fixed-size slices, so each chunk is
  semantically coherent and carries its heading breadcrumb for citations.
- **Vector search** — sentence-transformer embeddings (`all-MiniLM-L6-v2`)
  in a FAISS inner-product index (cosine similarity via normalized vectors).
- **Grounded generation** — retrieved context is fed to a local LLM that is
  instructed to answer only from the notes and cite sources with inline `[n]`
  markers.
- **Two interfaces** — a Streamlit chat UI and a CLI.
- **Runs fully local** — no API keys, no data leaves your machine.

## Demo

The Streamlit app is a three-pane workspace: your notes on the left, the chat in
the middle, and the exact chunks retrieved for each answer (with similarity
scores) on the right — so every response is traceable to its sources.

![Streamlit demo](docs/demo.png)

## Project layout

```
knowledge-assistant/
├── config.yaml          # all tunables (chunking, embeddings, retrieval, llm)
├── requirements.txt
├── cli.py               # index / ask / search / repl
├── app.py               # Streamlit chat UI
├── vault/               # sample Obsidian notes (replace with your own)
├── src/
│   ├── config.py        # typed config loader
│   ├── chunking.py      # markdown-aware smart chunker
│   ├── embeddings.py    # sentence-transformer wrapper
│   ├── vectorstore.py   # FAISS index + metadata persistence
│   ├── ingest.py        # chunk -> embed -> build index
│   ├── retriever.py     # query embedding + similarity search
│   ├── llm.py           # Ollama backend
│   └── rag.py           # retrieve -> prompt -> grounded answer
└── tests/
    └── test_chunking.py
```

## Setup

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Install and start Ollama**, then pull the model (default `llama3.1:8b`):

   ```bash
   # https://ollama.com/download
   ollama pull llama3.1:8b
   ```

   To use a smaller/faster model, change `llm.model` in `config.yaml`
   (e.g. `llama3.2:3b` or `qwen2.5:7b`).

3. **Build the index** from the vault:

   ```bash
   python cli.py index
   ```

## Usage

**Streamlit UI:**

```bash
streamlit run app.py
```

**CLI:**

```bash
python cli.py ask "How does multi-head attention work?"
python cli.py search "why normalize embeddings"   # retrieval only, no LLM
python cli.py repl                                  # interactive loop
```

## Using your own vault

Point `vault.path` in `config.yaml` at your Obsidian vault (absolute or relative
to the project), then re-run `python cli.py index`. Frontmatter `title` and
`tags` are picked up automatically; headings drive the chunk structure.

## How chunking works

![Smart chunking](docs/chunking.png)

1. YAML frontmatter is stripped and kept as note metadata.
2. The note is parsed into a tree of sections by ATX headings (`#`..`######`),
   with fenced code blocks protected so `#` inside them isn't read as a heading.
3. Each leaf section becomes a chunk carrying its full heading breadcrumb
   (e.g. *Attention Is All You Need › Method › Multi-Head Attention*).
4. Sections larger than `max_chars` are soft-split on paragraph boundaries with
   a small overlap; fragments below `min_chars` are merged into a neighbour.

The breadcrumb is prepended to the text that gets embedded, which improves
retrieval and makes every answer's citations precise.

## Configuration

All behaviour is controlled in `config.yaml`: chunk sizing, embedding model and
batch size, retrieval `top_k` and `min_score`, and the LLM backend/model. See
the inline comments there.

## Evaluating retrieval quality

Retrieval is the part of a RAG system that most determines answer usefulness, so
it ships with an evaluation harness instead of leaving quality to chance. The
question set lives in `eval/qa_eval.yaml` as editable *question → expected
note(s)* pairs; matching is at the note level (a question is a hit if an expected
note appears in the top-k).

```bash
python eval.py                 # metrics at the configured top_k
python eval.py --k 5 --verbose # per-question pass/fail and ranks
python eval.py --sweep         # table of Hit@k / MRR over k and min_score
```

Metrics reported:

- **Hit@k** — fraction of questions where a correct note is in the top-k.
- **Recall@k** — fraction of all expected notes retrieved (for multi-source questions).
- **MRR** — mean reciprocal rank of the first correct note (rewards ranking it high).

Tuning loop: run `--sweep`, pick the smallest `top_k` where Hit@k plateaus and
the largest `min_score` that doesn't hurt it, set them in `config.yaml`. If
numbers are low, try a stronger embedding model (e.g. `all-mpnet-base-v2`),
adjust chunk sizes, or add reranking. Add your own questions to the YAML as your
vault grows so the metric tracks *your* content. Retrieval-only, so it needs no
LLM and runs in seconds.

## Tests

```bash
python tests/test_chunking.py
```
