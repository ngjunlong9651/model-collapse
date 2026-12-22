"""Plot and tabulate Phase 2 metrics.

Reads every phase2_results/<condition>_seed<N>/metrics.jsonl and writes one
figure per seed (accuracy, diversity and response length by generation), then
prints a Markdown summary table.

    python scripts/plot_metrics.py                 # seed 42
    python scripts/plot_metrics.py --seed 43
    python scripts/plot_metrics.py --table-only    # needs no matplotlib
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Fixed order, so a condition keeps its colour whichever runs are present.
# (condition, label, panel, colour)
CONDITIONS = [
    ("replace_none", "Replace", "none", "#257de0"),
    ("sliding_window_w3_none", "Sliding window", "none", "#f47230"),
    ("real_anchor_w3_none", "Real anchor + window", "none", "#00b894"),
    ("accumulate_all_none", "Accumulate all", "none", "#f2a600"),
    ("sliding_window_w3_verifier", "Verifier", "filtered", "#257de0"),
    ("sliding_window_w3_perplexity", "Perplexity", "filtered", "#f47230"),
    ("sliding_window_w3_self_consistency", "Self-consistency", "filtered", "#00b894"),
    ("sliding_window_w3_perplexity_fixed50", "Perplexity, fixed 50%", "filtered", "#f2a600"),
    ("sliding_window_w3_random_fixed40", "Random, fixed 40%", "filtered", "#ee7fac"),
]
MARKERS = ["o", "s", "^", "D", "v"]
PANELS = {"none": "No filter", "filtered": "Sliding window (W=3) + filter"}
METRICS = [("accuracy", "Test accuracy"), ("diversity", "Answer diversity"),
           ("length", "Mean length (words)")]


def load_runs(results_dir: Path, seed: int) -> dict[str, list[dict]]:
    """condition -> rows ordered by generation, for runs that exist. Rows with
    no accuracy (a run that halted before training) are dropped."""
    runs = {}
    for name, *_ in CONDITIONS:
        path = results_dir / f"{name}_seed{seed}" / "metrics.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            rows = [r for r in rows if r.get("accuracy") is not None]
            runs[name] = sorted(rows, key=lambda r: r["generation"])
    return runs


def generations_to_collapse(rows: list[dict]) -> int | None:
    """First generation below 50% of the run's own G0 accuracy, or None if the
    run never crossed it."""
    threshold = 0.5 * rows[0]["accuracy"]
    return next((r["generation"] for r in rows if r["accuracy"] < threshold), None)


def summary_table(runs: dict[str, list[dict]]) -> str:
    lines = ["| Condition | Filter | Generations run | Collapsed at | Final accuracy |",
             "|---|---|---|---|---|"]
    for name, label, panel, _ in CONDITIONS:
        if name not in runs:
            continue
        rows = runs[name]
        gtc = generations_to_collapse(rows)
        buffer, filt = (label, "none") if panel == "none" else ("Sliding window", label)
        lines.append(f"| {buffer} | {filt} | {rows[-1]['generation']} | "
                     f"{'not reached' if gtc is None else f'G{gtc}'} | {rows[-1]['accuracy']:.3f} |")
    return "\n".join(lines)


def plot(runs: dict[str, list[dict]], seed: int, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(3, 2, figsize=(10, 9.5), sharex=True, sharey="row")
    for col, (panel, title) in enumerate(PANELS.items()):
        members = [c for c in CONDITIONS if c[2] == panel]
        for row, (metric, ylabel) in enumerate(METRICS):
            ax = axes[row][col]
            for i, (name, label, _, colour) in enumerate(members):
                if name not in runs:
                    continue
                ax.plot([r["generation"] for r in runs[name]], [r[metric] for r in runs[name]],
                        color=colour, linewidth=2, marker=MARKERS[i], markersize=6,
                        markeredgecolor="white", markeredgewidth=0.8, label=label)
            ax.grid(axis="y", color=grid, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(grid)
            ax.tick_params(length=0)
            if col == 0:
                ax.set_ylabel(ylabel)
            if metric == "accuracy":
                g0 = next(iter(runs.values()))[0]["accuracy"]
                ax.axhline(0.5 * g0, color=muted, linewidth=1, linestyle=(0, (4, 3)))
                if col == 0:
                    ax.text(10, 0.5 * g0 + 0.005, "collapse threshold (50% of G0)",
                            color=muted, fontsize=8, ha="right")
        axes[0][col].set_title(title, loc="left", fontweight="bold", pad=52)
        axes[0][col].legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2,
                            frameon=False, fontsize=8.5, handlelength=1.8)
        axes[-1][col].set_xlabel("Generation")
        axes[-1][col].set_xticks(range(0, 11, 2))
    # After every line is drawn: setting a limit turns autoscaling off, and the
    # row shares its y axis, so doing it earlier clips the second column.
    axes[0][0].set_ylim(bottom=0)
    fig.text(0.01, 0.005, f"Seed {seed} only. Accuracy on 500 GSM8K test questions "
             "(standard error about 0.02 at 0.28).", color=muted, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results", type=Path, default=ROOT / "phase2_results")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args()

    runs = load_runs(args.results, args.seed)
    if not runs:
        raise SystemExit(f"no metrics.jsonl files for seed {args.seed} in {args.results}")
    print(summary_table(runs))
    if not args.table_only:
        out = args.out or ROOT / "figures" / f"phase2_seed{args.seed}.png"
        plot(runs, args.seed, out)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
