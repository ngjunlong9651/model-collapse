"""Contamination check: evaluate saved Phase 2 adapters on GSM-Symbolic.

GSM-Symbolic (Mirzadeh et al., 2024) rewrites 100 GSM8K test problems as
templates and draws new names and numbers for each. For every adapter we score
(a) the 100 original GSM8K questions, sampled K times each, and (b) K
GSM-Symbolic variants of each of the same 100 questions, using the same
decoding as the paper's evaluation. If accuracy on the variants is close to
accuracy on the originals, the model is not relying on memorised GSM8K
answers, and the collapse pattern can be compared across the two.

Run from the project root on a GPU box:
    python scripts/eval_symbolic.py --out phase2_results/symbolic_eval.jsonl
"""
from __future__ import annotations
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets import load_dataset
from data import extract_answer
from generate import generate_synthetic

K = 5  # samples per original question and variants per template
ROOT = "phase2_results"
RUNS = {
    "replace_none_seed42": [5, 10],
    "real_anchor_w3_none_seed42": [5, 10],
    "sliding_window_w3_none_seed42": list(range(1, 11)),
    "sliding_window_w3_verifier_seed42": list(range(1, 11)),
}


def load_sets():
    ds = load_dataset("apple/GSM-Symbolic", "main", split="test")
    variants = [r for r in ds if r["instance"] < K]
    originals = {}
    for r in ds:
        originals.setdefault(r["original_id"], (r["original_question"], r["original_answer"]))
    orig = [originals[i] for i in sorted(originals)]
    return orig, [(r["question"], r["answer"]) for r in variants]


def score(adapter, items, k, seed):
    preds = generate_synthetic(adapter, [q for q, _ in items], k=k, seed=seed, batch_size=max(8, 512 // k))
    golds = [a for _, a in items for _ in range(k)]
    return sum(extract_answer(p["answer"]) == extract_answer(g) for p, g in zip(preds, golds)) / len(golds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/symbolic_eval.jsonl")
    args = ap.parse_args()
    orig, variants = load_sets()
    print(f"{len(orig)} original questions, {len(variants)} variants", flush=True)

    done = set()
    if os.path.exists(args.out):
        done = {(r["run"], r["generation"]) for r in map(json.loads, open(args.out))}
    jobs = [("_gen0_seed42", 0, f"{ROOT}/_gen0_seed42/gen_0")]
    jobs += [(run, g, f"{ROOT}/{run}/gen_{g}") for run, gens in RUNS.items() for g in gens]
    for run, gen, adapter in jobs:
        if (run, gen) in done:
            continue
        seed = 7000 + gen
        row = {"run": run, "generation": gen,
               "original_acc": score(adapter, orig, K, seed),
               "symbolic_acc": score(adapter, variants, 1, seed + 1),
               "n_original": len(orig) * K, "n_symbolic": len(variants)}
        print(json.dumps(row), flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
