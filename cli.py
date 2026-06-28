#!/usr/bin/env python3
"""Command-line entry point.

Usage:
    python cli.py index            # (re)build the FAISS index from the vault
    python cli.py ask "question"   # one-shot grounded answer
    python cli.py search "query"   # show raw retrieved chunks (no LLM)
    python cli.py repl             # interactive Q&A loop
"""
from __future__ import annotations

import argparse
import sys

from src.config import load_config


def cmd_index(args):
    from src.ingest import build_index
    cfg = load_config(args.config)
    build_index(cfg)


def cmd_search(args):
    from src.retriever import Retriever
    cfg = load_config(args.config)
    retr = Retriever.from_disk(cfg)
    for rc in retr.retrieve(args.query):
        print(f"[{rc.rank}] {rc.score:.3f}  {rc.chunk.citation}  ({rc.chunk.source})")
        snippet = rc.chunk.text.replace("\n", " ")
        print(f"      {snippet[:200]}...\n")


def _print_answer(ans):
    print("\n" + ans.text + "\n")
    if ans.sources:
        print("Sources:")
        for i, rc in enumerate(ans.sources, start=1):
            print(f"  [{i}] {rc.chunk.citation}  ({rc.chunk.source})  score={rc.score:.3f}")


def cmd_ask(args):
    from src.rag import RAGPipeline
    cfg = load_config(args.config)
    rag = RAGPipeline(cfg)
    ok, msg = rag.llm.is_available()
    if not ok:
        print(f"LLM unavailable: {msg}", file=sys.stderr)
        sys.exit(1)
    _print_answer(rag.answer(args.question))


def cmd_repl(args):
    from src.rag import RAGPipeline
    cfg = load_config(args.config)
    rag = RAGPipeline(cfg)
    ok, msg = rag.llm.is_available()
    if not ok:
        print(f"LLM unavailable: {msg}", file=sys.stderr)
        sys.exit(1)
    print("Personal Knowledge Assistant. Ask a question (Ctrl-C to quit).")
    try:
        while True:
            q = input("\n> ").strip()
            if not q:
                continue
            _print_answer(rag.answer(q))
    except (KeyboardInterrupt, EOFError):
        print("\nbye")


def main():
    ap = argparse.ArgumentParser(description="Personal Knowledge Assistant CLI")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("index", help="build the FAISS index").set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    p_ask.set_defaults(func=cmd_ask)

    p_search = sub.add_parser("search", help="show retrieved chunks only")
    p_search.add_argument("query")
    p_search.set_defaults(func=cmd_search)

    sub.add_parser("repl", help="interactive Q&A").set_defaults(func=cmd_repl)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
