"""
Two extra report-ready static figures, built from results.csv:

  - learning_curves.png: for the largest query budget (400, since it has the
    finest-grained checkpoint resolution), true_return vs. cumulative_queries
    within a single run -- one subplot per labeller, disagreement vs. random
    as two lines. This shows CONVERGENCE SPEED: how many queries each
    strategy needs to reach its plateau, for a given labeller.
  - advantage_heatmap.png: disagreement's advantage over random
    (mean final true_return, disagreement minus random) for every
    (labeller, query_budget) cell -- the whole sweep in one picture.

Run after run_sweep.py / analyze.py (reads the same results.csv).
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

LABELLER_COLOR = {
    "oracle": "#2a78d6",
    "noisy_p0.2": "#eda100",
    "noisy_p0.4": "#e34948",
    "myopic_k3": "#4a3aa7",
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
        for r in csv.DictReader(f):
            rows.append({
                "strategy": r["strategy"],
                "labeller": r["labeller"],
                "query_budget": int(r["query_budget"]),
                "seed": int(r["seed"]),
                "cumulative_queries": int(r["cumulative_queries"]),
                "true_return": float(r["true_return"]),
            })
    return rows


def make_learning_curves(rows, budget=400):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=150, sharex=True, sharey=True)
    fig.patch.set_facecolor("#fcfcfb")

    for ax, labeller in zip(axes.flat, LABELLER_ORDER):
        ax.set_facecolor("#fcfcfb")
        for strategy in STRATEGY_ORDER:
            # group by cumulative_queries checkpoint, average true_return over seeds
            by_cq = defaultdict(list)
            for r in rows:
                if r["labeller"] == labeller and r["strategy"] == strategy and r["query_budget"] == budget:
                    by_cq[r["cumulative_queries"]].append(r["true_return"])
            cqs = sorted(by_cq)
            means = np.array([np.mean(by_cq[c]) for c in cqs])
            stds = np.array([np.std(by_cq[c]) for c in cqs])
            color = LABELLER_COLOR[labeller]
            style = STRATEGY_STYLE[strategy]
            # disagreement drawn solid+full color, random drawn dashed+lighter
            alpha_line = 1.0 if strategy == "disagreement" else 0.6
            ax.plot(cqs, means, color=color, linewidth=2, markersize=5,
                     alpha=alpha_line, label=strategy, **style)
            ax.fill_between(cqs, means - stds, means + stds, color=color, alpha=0.10, linewidth=0)

        ax.axhline(0, color="#c3c2b7", linewidth=1, zorder=0)
        ax.set_title(labeller, fontsize=11, color=LABELLER_COLOR[labeller], fontweight="bold")
        ax.grid(True, color="#e5e4df", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    for ax in axes[-1, :]:
        ax.set_xlabel("Cumulative preference queries")
    for ax in axes[:, 0]:
        ax.set_ylabel("True return")

    fig.suptitle(f"Learning curves within a single run (query_budget={budget})", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "learning_curves.png", facecolor=fig.get_facecolor())
    print("Saved results/learning_curves.png")


def make_heatmap(rows):
    budgets = sorted(set(r["query_budget"] for r in rows))

    # final true_return per (strategy, labeller, budget, seed)
    by_run = defaultdict(list)
    for r in rows:
        key = (r["strategy"], r["labeller"], r["query_budget"], r["seed"])
        by_run[key].append((r["cumulative_queries"], r["true_return"]))
    final = defaultdict(list)
    for (strategy, labeller, budget, seed), checkpoints in by_run.items():
        checkpoints.sort()
        final[(strategy, labeller, budget)].append(checkpoints[-1][1])

    advantage = np.zeros((len(LABELLER_ORDER), len(budgets)))
    for i, labeller in enumerate(LABELLER_ORDER):
        for j, budget in enumerate(budgets):
            d = np.mean(final[("disagreement", labeller, budget)])
            r_ = np.mean(final[("random", labeller, budget)])
            advantage[i, j] = d - r_

    vmax = np.abs(advantage).max()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    # diverging: blue (random better) - white (tie) - red (disagreement better)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "advantage", ["#2a78d6", "#fcfcfb", "#e34948"]
    )
    im = ax.imshow(advantage, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels(budgets)
    ax.set_yticks(range(len(LABELLER_ORDER)))
    ax.set_yticklabels(LABELLER_ORDER)
    ax.set_xlabel("Query budget")
    ax.set_title("Disagreement's advantage over random\n(mean final true_return, disagreement - random)")

    for i in range(len(LABELLER_ORDER)):
        for j in range(len(budgets)):
            val = advantage[i, j]
            text_color = "#0b0b0b" if abs(val) < vmax * 0.6 else "#ffffff"
            ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=9, color=text_color)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("advantage (disagreement - random)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "advantage_heatmap.png", facecolor=fig.get_facecolor())
    print("Saved results/advantage_heatmap.png")


def main():
    rows = load_rows(IN_CSV)
    make_learning_curves(rows, budget=400)
    make_heatmap(rows)


if __name__ == "__main__":
    main()
