from __future__ import annotations
import os
os.environ.setdefault("WANDB_MODE", "disabled")
import argparse
import json
import shutil
import time
from dataclasses import dataclass
from datasets import Dataset
from data import load_gsm8k, format_for_sft, extract_answer
from buffer import Replace, AccumulateAll, SlidingWindow, RealAnchorWindow, Reservoir
from filters import (filter_none, filter_perplexity, filter_random, filter_self_consistency,
                     filter_verifier, build_gold_lookup)

# Phase 2 protocol. Every condition trains for exactly STEPS optimisation steps
# per generation (Phase 1 Replace's budget: 2 epochs over 7,473 at batch 16),
# so compute is matched across buffer policies. Defaults match the paper; the
# smoke test overrides them via Settings.
@dataclass
class Settings:
    steps: int = 936
    n_test: int = 500
    n_probe: int = 50
    k_consistency: int = 5
    train_subsample: int | None = None
    min_train_examples: int = 16

W = 3
GEN_SEQUENCES = 512  # sequences generated per batch
# Matches the capacity of the W=3 window when unfiltered (3 x 7,473), so
# Reservoir vs Real Anchor + Window differs in retention mechanism, not size.
RESERVOIR_BUDGET = W * 7473

BUFFERS = {
    "replace": lambda seed: Replace(),
    "accumulate_all": lambda seed: AccumulateAll(),
    "sliding_window_w3": lambda seed: SlidingWindow(W=W),
    "real_anchor_w3": lambda seed: RealAnchorWindow(W=W),
    "reservoir": lambda seed: Reservoir(budget=RESERVOIR_BUDGET, seed=seed),
}
FILTERS = ["none", "perplexity", "self_consistency", "verifier"]

# Ordered by priority, so a partially funded grid still answers the most
# important questions first: the two anchors, then H5 (sliding window vs real
# anchor, protected in the brief), then the rest.
CONDITIONS = {}
for _name in ("replace", "accumulate_all"):
    CONDITIONS[f"{_name}_none"] = (_name, "none")
for _filt in ("none", "verifier", "self_consistency", "perplexity"):
    for _buf in ("sliding_window_w3", "real_anchor_w3", "reservoir"):
        CONDITIONS[f"{_buf}_{_filt}"] = (_buf, _filt)

# Follow-ups outside the 14-condition grid. Their admission rate is a constant,
# so no gold answers are used, not even to set the count. 0.4 is close to the
# 38 to 40% the calibrated perplexity filter admitted at seed 42.
FIXED_RATES = {"perplexity_fixed50": 0.5, "random_fixed40": 0.4}
for _filt in FIXED_RATES:
    CONDITIONS[f"sliding_window_w3_{_filt}"] = ("sliding_window_w3", _filt)


class GpuBackend:
    """The four GPU operations the loop needs. Imported lazily so the rest of
    this module (and its tests) work without torch."""

    def train(self, dataset, gen, out_dir, seed, steps):
        from train import fine_tune
        return fine_tune(dataset, generation=gen, output_dir=out_dir,
                         max_steps=steps, seed=seed, return_stats=True)

    def generate(self, adapter, questions, k, seed):
        from generate import generate_synthetic
        # Batch by sequences, not questions: 0.5B-parameter generation is bound
        # by per-step overhead, so large batches are nearly free on 24GB. The
        # first Phase 2 run (replace_none) used 64 questions per batch and took
        # ~28 min per generation, almost all of it sampling.
        return generate_synthetic(adapter, questions, k=k, seed=seed,
                                  batch_size=max(8, GEN_SEQUENCES // k))

    def perplexities(self, adapter, samples):
        from filters import compute_perplexities
        return compute_perplexities(adapter, samples, batch_size=16)

    def evaluate(self, adapter, n_test, probe_questions, seed):
        from evaluate import evaluate_accuracy, evaluate_probe
        acc = evaluate_accuracy(adapter, n_test=n_test, seed=seed)
        div, length = evaluate_probe(adapter, probe_questions, seed=seed)
        return acc, div, length


def _read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)

def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)

def _append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")

def _fresh_dir(path):
    """A generation that crashed midway may have left a partial adapter."""
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)

def _to_dataset(samples: list[dict]) -> Dataset:
    return Dataset.from_list(samples).map(format_for_sft) if samples else Dataset.from_list([])

def _save_admitted(ds: Dataset, path: str):
    """Dataset.save_to_disk cannot write a zero-row dataset (no schema to
    infer), and a strict filter can admit nothing late in a collapsing run."""
    _fresh_dir(path)
    if len(ds) == 0:
        os.makedirs(path)
        open(f"{path}/EMPTY", "w").close()
    else:
        ds.save_to_disk(path)

def _load_admitted(path: str) -> Dataset:
    return Dataset.from_list([]) if os.path.exists(f"{path}/EMPTY") else Dataset.load_from_disk(path)

def _is_correct(ex: dict, gold_lookup: dict[str, str]) -> bool:
    gold = gold_lookup.get(ex["question"])
    return bool(gold) and extract_answer(ex["answer"]) == extract_answer(gold)


def ensure_gen0(out_root: str, seed: int, real_data: Dataset, probe_questions,
                settings: Settings, backend) -> tuple[str, dict]:
    """G0 is fine-tuning the base model on the real data, identical for every
    condition at a given seed, so it is trained and evaluated once and shared."""
    gen0_root = f"{out_root}/_gen0_seed{seed}"
    metrics_path = f"{gen0_root}/metrics.json"
    metrics = _read_json(metrics_path)
    adapter = f"{gen0_root}/gen_0"
    if metrics is None:
        os.makedirs(gen0_root, exist_ok=True)
        _fresh_dir(adapter)
        adapter, stats = backend.train(real_data, 0, gen0_root, seed, settings.steps)
        acc, div, length = backend.evaluate(adapter, settings.n_test, probe_questions, seed * 1000 + 900)
        metrics = {"generation": 0, "accuracy": acc, "diversity": div, "length": length,
                   "train_size": len(real_data), **stats}
        _write_json(metrics_path, metrics)
    return adapter, metrics


def run_condition(name: str, seed: int, n_generations: int, out_root: str,
                  backend, settings: Settings = Settings(), train=None) -> list[dict]:
    """Runs (or resumes) one condition. Per generation: sample from the
    current model, filter, THEN pass the admitted set to the buffer policy,
    which decides the training set; fine-tune a fresh adapter on it for a fixed
    number of steps; evaluate.

    Filter calibration: perplexity and self-consistency admit exactly as many
    samples as the verifier would (the model's own correct rate on the train
    questions). The gold answers are used only to set that count, never to
    select samples, so differences between filters are not just differences
    in how much data they keep. The FIXED_RATES conditions skip this and admit
    a constant fraction.

    Resume: after each generation the admitted set is persisted and
    state.json updated, so a restart replays the admitted sets through a fresh
    policy (buffer.py is a deterministic function of that sequence)."""
    buffer_name, filter_name = CONDITIONS[name]
    run_dir = f"{out_root}/{name}_seed{seed}"
    os.makedirs(run_dir, exist_ok=True)
    state_path = f"{run_dir}/state.json"
    state = _read_json(state_path, {"last_completed_gen": 0, "halted": False})

    if train is None:
        train, _ = load_gsm8k()
    if settings.train_subsample is not None:
        train = train.select(range(settings.train_subsample))
    real_data = train.map(format_for_sft)
    questions = train["question"]
    probe_questions = train.select(range(min(settings.n_probe, len(train))))["question"]
    gold_lookup = build_gold_lookup(real_data)

    adapter, gen0 = ensure_gen0(out_root, seed, real_data, probe_questions, settings, backend)
    metrics_path = f"{run_dir}/metrics.jsonl"
    if not os.path.exists(metrics_path) or state["last_completed_gen"] == 0:
        _fresh_dir(metrics_path)
        _append_jsonl(metrics_path, {**gen0, "condition": name, "seed": seed})

    policy = BUFFERS[buffer_name](seed)
    for i in range(1, state["last_completed_gen"] + 1):
        policy.update(real_data, _load_admitted(f"{run_dir}/gen_{i}_admitted"))
        adapter = f"{run_dir}/gen_{i}"

    k = settings.k_consistency if filter_name == "self_consistency" else 1
    gen = state["last_completed_gen"] + 1
    while gen <= n_generations and not state["halted"]:
        t0 = time.time()
        raw = backend.generate(adapter, questions, k, seed * 1000 + gen)
        n_correct = sum(_is_correct(ex, gold_lookup) for ex in raw)
        correct_rate = n_correct / len(raw)
        target_n = round(FIXED_RATES.get(filter_name, correct_rate) * len(questions))

        if filter_name == "none":
            admitted = filter_none(raw)
        elif filter_name == "verifier":
            admitted = filter_verifier(raw, gold_lookup)
        elif filter_name == "random_fixed40":
            admitted = filter_random(raw, admit_rate=FIXED_RATES[filter_name], seed=seed * 1000 + gen)
        elif filter_name in ("perplexity", "perplexity_fixed50"):
            ppl = backend.perplexities(adapter, raw)
            admitted = filter_perplexity(raw, ppl, admit_rate=target_n / len(raw))
        else:
            admitted = filter_self_consistency(raw, admit_rate=target_n / len(questions))

        admitted_ds = _to_dataset(admitted)
        _save_admitted(admitted_ds, f"{run_dir}/gen_{gen}_admitted")
        train_data = policy.update(real_data, admitted_ds)

        row = {"condition": name, "seed": seed, "generation": gen,
               "raw_correct_rate": correct_rate, "target_admitted": target_n,
               "admitted": len(admitted),
               "admitted_correct_rate": (sum(_is_correct(e, gold_lookup) for e in admitted) / len(admitted))
                                         if admitted else None,
               "train_size": len(train_data)}

        if len(train_data) < settings.min_train_examples:
            # Nothing meaningful to train on (e.g. a strict filter late in a
            # collapsing run). Record it and stop rather than crash.
            state["halted"] = True
            _append_jsonl(metrics_path, {**row, "halted": True})
            _write_json(state_path, state)
            break

        gen_dir = f"{run_dir}/gen_{gen}"
        _fresh_dir(gen_dir)
        adapter, stats = backend.train(train_data, gen, run_dir, seed, settings.steps)
        acc, div, length = backend.evaluate(adapter, settings.n_test, probe_questions, seed * 1000 + 900 + gen)
        _append_jsonl(metrics_path, {**row, "accuracy": acc, "diversity": div, "length": length,
                                     "seconds": time.time() - t0, **stats})
        state["last_completed_gen"] = gen
        _write_json(state_path, state)
        print(f"{name} seed{seed} G{gen} | acc={acc:.3f} div={div:.3f} len={length:.1f} | "
              f"admitted={len(admitted)}/{target_n} train_size={len(train_data)}", flush=True)
        gen += 1

    return [json.loads(line) for line in open(metrics_path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="all",
                    help="comma-separated names, or 'all' (priority order)")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--out", default="./runs/phase2")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny settings to check the pipeline on a GPU in a few minutes")
    args = ap.parse_args()

    settings = Settings()
    if args.smoke:
        settings = Settings(steps=6, n_test=16, n_probe=8, train_subsample=96)
    names = list(CONDITIONS) if args.conditions == "all" else args.conditions.split(",")
    for n in names:
        assert n in CONDITIONS, f"unknown condition {n}; choose from {list(CONDITIONS)}"
    backend = GpuBackend()
    for seed in [int(s) for s in args.seeds.split(",")]:
        for name in names:
            run_condition(name, seed, args.gens, args.out, backend, settings)

if __name__ == "__main__":
    main()
