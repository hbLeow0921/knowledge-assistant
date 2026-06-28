#!/usr/bin/env python3
"""Retrieval evaluation harness.

Turns "I hope retrieval is useful" into numbers you can tune against. It runs
the eval questions in ``eval/qa_eval.yaml`` through the retriever and reports,
at the note level:

    Hit@k    fraction of questions where an expected note appears in top-k
    Recall@k fraction of all expected notes that were retrieved (matters when a
             question lists several valid sources)
    MRR      mean reciprocal rank of the first correct note (rewards ranking it
             high, not just somewhere in the list)

Usage:
    python eval.py                      # evaluate at config's top_k
    python eval.py --k 5                # evaluate at a specific k
    python eval.py --sweep              # table of metrics over several k values
    python eval.py --sweep --min-score-grid 0,0.1,0.2,0.3
    python eval.py --verbose            # per-question pass/fail + ranks

This only exercises retrieval (no LLM needed), so it's fast and deterministic.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from src.config import load_config
from src.retriever import Retriever
from src.vectorstore import VectorStore

EVAL_FILE = Path(__file__).resolve().parent / "eval" / "qa_eval.yaml"


def load_eval_set(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        items = yaml.safe_load(fh)
    norm = []
    for it in items:
        exp = it["expected"]
        exp = [exp] if isinstance(exp, str) else list(exp)
        norm.append({"question": it["question"], "expected": exp})
    return norm


def _retrieved_sources(retriever: Retriever, question: str, k: int) -> list[str]:
    """Ranked, de-duplicated list of source notes for a question."""
    hits = retriever.retrieve(question, top_k=k)
    seen, ordered = set(), []
    for h in hits:
        src = h.chunk.source
        if src not in seen:
            seen.add(src)
            ordered.append(src)
    return ordered


def evaluate(retriever: Retriever, eval_set: list[dict], k: int) -> dict:
    n = len(eval_set)
    hits = 0
    recall_sum = 0.0
    rr_sum = 0.0
    per_q = []
    for item in eval_set:
        expected = set(item["expected"])
        got = _retrieved_sources(retriever, item["question"], k)
        got_set = set(got)

        found = expected & got_set
        is_hit = bool(found)
        hits += int(is_hit)
        recall_sum += len(found) / len(expected)

        rank = next((i + 1 for i, s in enumerate(got) if s in expected), None)
        rr_sum += (1.0 / rank) if rank else 0.0

        per_q.append({
            "question": item["question"],
            "expected": item["expected"],
            "got": got,
            "hit": is_hit,
            "rank": rank,
        })

    return {
        "k": k,
        "n": n,
        "hit_rate": hits / n,
        "recall": recall_sum / n,
        "mrr": rr_sum / n,
        "per_q": per_q,
    }


def print_report(res: dict, verbose: bool):
    if verbose:
        print(f"\nPer-question results (k={res['k']}):")
        for q in res["per_q"]:
            mark = "PASS" if q["hit"] else "FAIL"
            rank = f"rank {q['rank']}" if q["rank"] else "not found"
            print(f"  [{mark}] {rank:11s}  {q['question']}")
            if not q["hit"]:
                print(f"          expected {q['expected']}, got {q['got'][:3]}")
    print(
        f"\nk={res['k']}  n={res['n']}  "
        f"Hit@{res['k']}={res['hit_rate']:.2%}  "
        f"Recall@{res['k']}={res['recall']:.2%}  "
        f"MRR={res['mrr']:.3f}"
    )


def sweep(retriever, eval_set, ks, min_scores, cfg):
    print(f"\n{'min_score':>10} " + " ".join(f"{'Hit@'+str(k):>10}" for k in ks))
    print("-" * (11 + 11 * len(ks)))
    for ms in min_scores:
        cfg.retrieval.min_score = ms
        row = []
        for k in ks:
            res = evaluate(retriever, eval_set, k)
            row.append(f"{res['hit_rate']:.0%} ({res['mrr']:.2f})")
        print(f"{ms:>10.2f} " + " ".join(f"{c:>10}" for c in row))
    print("\nCell = Hit@k (MRR).  Higher is better; pick the smallest k that "
          "plateaus, and the largest min_score that doesn't drop Hit@k.")


def main():
    ap = argparse.ArgumentParser(description="Retrieval evaluation harness")
    ap.add_argument("--config", default=None)
    ap.add_argument("--eval-file", default=str(EVAL_FILE))
    ap.add_argument("--k", type=int, default=None, help="k for single run")
    ap.add_argument("--sweep", action="store_true", help="sweep over k / min_score")
    ap.add_argument("--k-grid", default="1,3,5,10")
    ap.add_argument("--min-score-grid", default="0,0.1,0.2,0.3")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if not VectorStore.exists(cfg.index_dir):
        print("No index found. Build it first:  python cli.py index", file=sys.stderr)
        sys.exit(1)

    eval_set = load_eval_set(Path(args.eval_file))
    retriever = Retriever.from_disk(cfg)

    if args.sweep:
        ks = [int(x) for x in args.k_grid.split(",")]
        mins = [float(x) for x in args.min_score_grid.split(",")]
        sweep(retriever, eval_set, ks, mins, cfg)
    else:
        # Single run: disable score filtering so reported recall reflects pure
        # ranking quality at the chosen k.
        cfg.retrieval.min_score = 0.0
        k = args.k or cfg.retrieval.top_k
        print_report(evaluate(retriever, eval_set, k), args.verbose)


if __name__ == "__main__":
    main()
