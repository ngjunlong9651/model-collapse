"""Make the figures used in paper.tex.

Phase 2 figures read phase2_results/<condition>_seed<N>/metrics.jsonl. The
Phase 1 figure uses the values in Table 1 of the paper, since the Phase 1 logs
are not in this repository.

    uv run --with matplotlib python scripts/paper_figures.py
"""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "phase2_results"
OUT = ROOT / "figures"
GENS = list(range(11))

# Fixed colour order, shared with scripts/plot_metrics.py.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GREY = "#6b6b6b"
THR = "#c0392b"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 1.8, "lines.markersize": 3.5, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def rows(cond: str, seed: int = 42) -> list[dict]:
    path = RES / f"{cond}_seed{seed}" / "metrics.jsonl"
    out = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out = sorted((r for r in out if r.get("accuracy") is not None), key=lambda r: r["generation"])
    g0 = json.loads((RES / f"_gen0_seed{seed}" / "metrics.json").read_text())
    if out[0]["generation"] != 0:
        out.insert(0, g0)
    return out


def series(cond: str, key: str, seed: int = 42) -> tuple[list[int], list[float]]:
    rs = [r for r in rows(cond, seed) if r.get(key) is not None]
    return [r["generation"] for r in rs], [r[key] for r in rs]


def threshold(ax, value: float, label: bool = True) -> None:
    ax.axhline(value, color=THR, lw=1, ls=(0, (4, 3)))
    if label:
        ax.text(0, value - 0.006, f"threshold {value:.3f}", color=THR,
                ha="left", va="top", fontsize=7.5)


def gen_axis(ax) -> None:
    ax.set_xticks(GENS[::2])
    ax.set_xticklabels([f"G{g}" for g in GENS[::2]])
    ax.set_xlim(-0.3, 10.3)
    ax.set_xlabel("Generation")


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def fig_phase1() -> None:
    rep = [0.290, 0.225, 0.190, 0.150, 0.105, 0.055, 0.045, 0.035, 0.030, 0.025, 0.010]
    acc = [0.290, 0.235, 0.230, 0.215, 0.160, 0.125, 0.135, 0.090, 0.095, 0.060, 0.100]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(GENS, rep, marker="o", color=C[0], label="Replace")
    ax.plot(GENS, acc, marker="s", color=C[3], label="Accumulate-All")
    threshold(ax, 0.145)
    ax.set_ylim(0, 0.32)
    ax.set_ylabel("Test accuracy")
    gen_axis(ax)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Phase 1 (200 questions, unmatched compute, seed 42)")
    save(fig, "phase1_accuracy")


def fig_replace_loss() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.5))
    g, v = series("replace_none", "accuracy")
    a.plot(g, v, marker="o", color=C[0])
    threshold(a, v[0] / 2)
    a.set_ylim(0, 0.32); a.set_ylabel("Test accuracy"); a.set_title("Accuracy")
    g, v = series("replace_none", "train_loss")
    b.plot(g, v, marker="o", color=GREY)
    i = v.index(min(v))
    b.annotate(f"minimum {v[i]:.3f} at G{g[i]}", (g[i], v[i]), (g[i] - 2.6, v[i] - 0.06),
               fontsize=7.5, va="top")
    b.set_ylim(v[i] - 0.1, max(v) + 0.03)
    b.set_ylabel("Training loss on own samples"); b.set_title("Training loss")
    for ax in (a, b):
        gen_axis(ax)
    fig.tight_layout()
    save(fig, "phase2_replace_loss")


def fig_grid() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    for (cond, lab), col, m in zip(
            [("replace_none", "Replace"), ("sliding_window_w3_none", "Sliding Window"),
             ("real_anchor_w3_none", "Real Anchor + Window"), ("accumulate_all_none", "Accumulate-All")],
            C, "os^D"):
        a.plot(*series(cond, "accuracy"), marker=m, color=col, label=lab)
    for (cond, lab), col, m in zip(
            [("sliding_window_w3_verifier", "Verifier"), ("sliding_window_w3_perplexity", "Perplexity"),
             ("sliding_window_w3_self_consistency", "Self-consistency")], C, "os^"):
        b.plot(*series(cond, "accuracy"), marker=m, color=col, label=lab)
    b.plot(*series("sliding_window_w3_none", "accuracy"), color=GREY, lw=1.2, ls=":",
           label="No filter (same window)")
    thr = rows("replace_none")[0]["accuracy"] / 2
    threshold(a, thr); threshold(b, thr, label=False)
    a.set_title("No filter, by buffer"); b.set_title("Sliding Window ($W=3$) + filter")
    a.set_ylabel("Test accuracy"); a.set_ylim(0, 0.34)
    for ax in (a, b):
        gen_axis(ax)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    save(fig, "phase2_grid")


def fig_seeds() -> None:
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for cond, lab, col in [("sliding_window_w3_none", "Window, no filter", C[1]),
                           ("sliding_window_w3_verifier", "Window + verifier", C[0])]:
        runs = [series(cond, "accuracy", s)[1] for s in (42, 43, 44)]
        lo = [min(x) for x in zip(*runs)]; hi = [max(x) for x in zip(*runs)]
        mu = [sum(x) / 3 for x in zip(*runs)]
        ax.fill_between(GENS, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(GENS, mu, marker="o", color=col, label=lab + " (mean of 3 seeds)")
    ax.set_ylim(0, 0.34); ax.set_ylabel("Test accuracy"); gen_axis(ax)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Seeds 42, 43, 44: mean and range")
    save(fig, "phase2_seeds")


def fig_controls() -> None:
    conds = [("sliding_window_w3_perplexity", "Perplexity, calibrated", C[2], "^", "-"),
             ("sliding_window_w3_perplexity_fixed50", "Perplexity, fixed 50%", C[3], "D", "--"),
             ("sliding_window_w3_random_fixed40", "Random, fixed 40%", C[4], "v", "--"),
             ("sliding_window_w3_none", "No filter", GREY, "s", ":")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for cond, lab, col, m, ls in conds:
        a.plot(*series(cond, "accuracy"), marker=m, color=col, ls=ls, label=lab)
        b.plot(*series(cond, "length"), marker=m, color=col, ls=ls, label=lab)
    threshold(a, rows("replace_none")[0]["accuracy"] / 2)
    a.set_ylim(0, 0.34); a.set_ylabel("Test accuracy"); a.set_title("Accuracy")
    b.set_ylabel("Mean words per answer"); b.set_title("Response length (probe set)")
    for ax in (a, b):
        gen_axis(ax)
    fig.tight_layout()
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4)
    save(fig, "phase2_controls")


def fig_symbolic() -> None:
    """Same adapters scored on the 100 original GSM8K questions and on
    GSM-Symbolic variants of them (scripts/eval_symbolic.py)."""
    rs = [json.loads(l) for l in open(ROOT / "phase2_results" / "symbolic_eval.jsonl")]
    g0 = next(r for r in rs if r["generation"] == 0)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for cond, lab, col in [("sliding_window_w3_none", "Window, no filter", C[1]),
                           ("sliding_window_w3_verifier", "Window + verifier", C[0])]:
        pts = sorted((r["generation"], r) for r in rs if r["run"] == f"{cond}_seed42")
        x = [0] + [g for g, _ in pts]
        for key, ls, tag in [("original_acc", "-", "original"), ("symbolic_acc", "--", "GSM-Symbolic")]:
            ax.plot(x, [g0[key]] + [r[key] for _, r in pts], ls=ls, marker="o", color=col,
                    label=f"{lab}, {tag}")
    ax.set_ylim(0, 0.34); ax.set_ylabel("Accuracy"); gen_axis(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    ax.set_title("Original questions vs GSM-Symbolic variants (seed 42)")
    save(fig, "phase2_symbolic")


def fig_tails() -> None:
    """Illustrative simulation of the tail-loss mechanism (no model involved).
    (a) A 20-outcome Zipf distribution re-estimated each generation from 200
    samples of the previous estimate: an outcome drawn zero times gets
    probability 0 and can never return. (b) A Gaussian re-fitted each
    generation to 100 samples from the previous fit: the spread shrinks."""
    import numpy as np
    rng = np.random.default_rng(3)
    K, N = 20, 200
    p0 = 1 / np.arange(1, K + 1) ** 1.5; p0 /= p0.sum()
    hist = [p0]
    for _ in range(30):
        hist.append(rng.multinomial(N, hist[-1]) / N)
    blues = ["#b9d5f5", "#6fa8ea", "#257de0", "#0d3f78"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    x = np.arange(1, K + 1); w = 0.27
    for i, (g, col) in enumerate(zip([0, 10, 30], [blues[0], blues[2], blues[3]])):
        alive = int((hist[g] > 0).sum())
        a.bar(x + (i - 1) * w, hist[g], w, color=col, label=f"G{g} ({alive} of {K} outcomes left)")
    a.set_xlabel("Outcome (most to least likely)"); a.set_ylabel("Probability")
    a.set_xticks([1, 5, 10, 15, 20]); a.grid(axis="x", visible=False)
    a.legend(frameon=False); a.set_title("(a) Rare outcomes vanish and never return")

    rng = np.random.default_rng(0)
    mu, sd, fits = 0.0, 1.0, {}
    for g in range(201):
        fits[g] = (mu, sd)
        smp = rng.normal(mu, sd, 100); mu, sd = smp.mean(), smp.std()
    xs = np.linspace(-3.5, 3.5, 400)
    for g, col in zip([0, 50, 100, 150], blues):
        m, s_ = fits[g]
        b.plot(xs, np.exp(-0.5 * ((xs - m) / s_) ** 2) / (s_ * np.sqrt(2 * np.pi)), color=col,
               label=f"G{g} (spread {s_:.2f})")
    b.set_xlabel("Value"); b.set_ylabel("Density"); b.set_ylim(bottom=0)
    b.legend(frameon=False, loc="upper left", fontsize=7)
    b.set_title("(b) The distribution narrows to a point")
    fig.tight_layout()
    save(fig, "tail_loss")


def fig_health() -> None:
    """Share of sampled training answers that reach a final '#### <number>'
    line, and their mean length, from the saved samples of each generation's
    model (phase2_results/output_health.json, seed 42, all 7,473 questions)."""
    h = json.load(open(RES / "output_health.json"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for run, lab, col in [("replace_none_seed42", "Replace", C[0]),
                          ("sliding_window_w3_none_seed42", "Window, no filter", C[1])]:
        g = sorted(h[run], key=int)
        x = [int(k) for k in g]
        a.plot(x, [100 * h[run][k]["finished"] for k in g], marker="o", color=col, label=lab)
        b.plot(x, [h[run][k]["words"] for k in g], marker="o", color=col, label=lab)
    for ax in (a, b):
        ax.set_xticks(range(0, 10)); ax.set_xticklabels([f"G{i}" for i in range(10)])
        ax.set_xlabel("Model generation")
    a.set_ylabel("% of answers"); a.set_ylim(40, 100)
    a.set_title("(a) Answers that reach a final answer")
    b.set_ylabel("Words per answer"); b.set_ylim(40, 85)
    b.set_title("(b) Answers get longer")
    a.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "phase2_health")


if __name__ == "__main__":
    fig_phase1(); fig_replace_loss(); fig_grid(); fig_seeds(); fig_controls(); fig_symbolic(); fig_tails(); fig_health()
