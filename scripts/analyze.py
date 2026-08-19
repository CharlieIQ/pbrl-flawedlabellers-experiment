"""
Reads results.csv (produced by run_sweep.py) and produces:
  - plot.png: the core evidence figure query budget (x) vs. final true
    return (y), one line per (query_strategy, labeller) combination, showing
    whether disagreement sampling's advantage over random sampling survives
    labeller degradation.
  - A short printed/saved summary of what the numbers show.

Kept as a separate script (rather than folded into run_sweep.py) so you can
re-plot/re-summarize without re-running the sweep.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
IN_CSV = RESULTS_DIR / "results.csv"
OUT_PLOT = RESULTS_DIR / "plot.png"
OUT_SUMMARY = RESULTS_DIR / "summary.txt"

# Fixed color-per-labeller and linestyle-per-strategy, so identity is never
# color-alone: two strategies with the SAME labeller share a hue and differ
# only by line style; two labellers with the SAME strategy share a line
# style and differ only by hue. Colors drawn from a validated categorical
# palette (blue/yellow/violet/red), ordered from "least flawed" (blue) to
# "most flawed" (red) so the degradation story reads left-to-right in the
# legend.
LABELLER_COLOR = {
    "oracle": "#2a78d6",       # blue
    "noisy_p0.2": "#eda100",   # yellow
    "noisy_p0.4": "#e34948",   # red
    "myopic_k3": "#4a3aa7",    # violet
}
LABELLER_ORDER = ["oracle", "noisy_p0.2", "noisy_p0.4", "myopic_k3"]
STRATEGY_STYLE = {
    "disagreement": dict(linestyle="-", marker="o"),
    "random": dict(linestyle="--", marker="x"),
}
STRATEGY_ORDER = ["disagreement", "random"]


def load_rows(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "strategy": r["strategy"],
                "labeller": r["labeller"],
                "query_budget": int(r["query_budget"]),
                "seed": int(r["seed"]),
                "cumulative_queries": int(r["cumulative_queries"]),
                "true_return": float(r["true_return"]),
            })
    return rows


def final_returns_by_condition(rows):
    """For each (strategy, labeller, query_budget), collect the FINAL
    checkpoint's true_return across seeds (i.e. performance at the end of
    training, for that many total preference queries)."""
    by_run = defaultdict(list)  # (strategy, labeller, budget, seed) -> [(cum_q, true_r), ...]
    for r in rows:
        key = (r["strategy"], r["labeller"], r["query_budget"], r["seed"])
        by_run[key].append((r["cumulative_queries"], r["true_return"]))

    final = defaultdict(list)  # (strategy, labeller, budget) -> [true_r per seed]
    for (strategy, labeller, budget, seed), checkpoints in by_run.items():
        checkpoints.sort()
        final[(strategy, labeller, budget)].append(checkpoints[-1][1])
    return final


def make_plot(final, budgets):
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    ax.set_facecolor("#fcfcfb")
    fig.patch.set_facecolor("#fcfcfb")

    for labeller in LABELLER_ORDER:
        for strategy in STRATEGY_ORDER:
            means, stds = [], []
            for b in budgets:
                vals = final.get((strategy, labeller, b), [])
                means.append(np.mean(vals))
                stds.append(np.std(vals))
            means = np.array(means)
            stds = np.array(stds)
            style = STRATEGY_STYLE[strategy]
            color = LABELLER_COLOR[labeller]
            ax.plot(budgets, means, color=color, linewidth=2, markersize=6,
                     label=f"{strategy} / {labeller}", **style)
            ax.fill_between(budgets, means - stds, means + stds, color=color, alpha=0.12, linewidth=0)

    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("Query budget (total preference queries)")
    ax.set_ylabel("Final true return (mean over 5 seeds, +/- 1 std)")
    ax.set_title("Query efficiency of active vs. random sampling under flawed labellers")
    ax.axhline(0, color="#c3c2b7", linewidth=1, zorder=0)
    ax.grid(True, which="both", axis="both", color="#e5e4df", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend: color = labeller quality, linestyle = query strategy (kept as
    # one combined legend since there are only 8 lines total).
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9, ncol=2)

    fig.tight_layout()
    fig.savefig(OUT_PLOT, facecolor=fig.get_facecolor())
    print(f"Saved {OUT_PLOT}")


def write_summary(final, budgets):
    lines = []
    lines.append("=== Query efficiency under flawed labellers: summary ===\n")

    # 1. Disagreement's advantage over random at each labeller, at a fixed
    # mid-range budget (100 queries), and at the smallest budget (20) where
    # query efficiency should matter most.
    for budget in [20, 100, 400]:
        lines.append(f"-- At query_budget={budget} --")
        for labeller in LABELLER_ORDER:
            disagreement_vals = final.get(("disagreement", labeller, budget), [])
            random_vals = final.get(("random", labeller, budget), [])
            d_mean = np.mean(disagreement_vals)
            r_mean = np.mean(random_vals)
            gap = d_mean - r_mean
            lines.append(
                f"  {labeller:<12s} disagreement={d_mean:6.1f}  random={r_mean:6.1f}  "
                f"advantage(disagreement-random)={gap:+6.1f}"
            )
        lines.append("")

    # 2. Does the advantage shrink as labeller quality degrades? Compare the
    # mean advantage (averaged across all budgets) for oracle vs. each flawed
    # labeller.
    lines.append("-- Disagreement's advantage over random, averaged across all budgets --")
    for labeller in LABELLER_ORDER:
        gaps = []
        for budget in budgets:
            d_vals = final.get(("disagreement", labeller, budget), [])
            r_vals = final.get(("random", labeller, budget), [])
            gaps.append(np.mean(d_vals) - np.mean(r_vals))
        lines.append(f"  {labeller:<12s} mean advantage={np.mean(gaps):+6.2f}")

    summary = "\n".join(lines)
    print("\n" + summary)
    with open(OUT_SUMMARY, "w") as f:
        f.write(summary + "\n")
    print(f"\nSaved {OUT_SUMMARY}")


def main():
    rows = load_rows(IN_CSV)
    budgets = sorted(set(r["query_budget"] for r in rows))
    final = final_returns_by_condition(rows)
    make_plot(final, budgets)
    write_summary(final, budgets)


if __name__ == "__main__":
    main()
