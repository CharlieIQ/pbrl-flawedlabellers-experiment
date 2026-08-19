"""
Full experimental sweep: every (query_strategy, labeller, query_budget, seed)
combination, run through run_experiment() and written to a CSV of learning
curves. This is the script that produces the evidence for the report --
run it with `python run_sweep.py`.

Design of the sweep:
  - QUERY_STRATEGIES x LABELLERS: the two independent variables under study
    (how you pick which pair to query, and how "flawed" the labeller is).
  - QUERY_BUDGETS: several total preference-query budgets, so we can plot
    query-efficiency curves (return achieved *per query spent*) rather than
    a single end-of-training number.
  - SEEDS: several random seeds per condition, so the summary/plot can show
    a mean +/- variability band instead of one noisy run.

Everything here is seeded, so re-running this script reproduces the same CSV
byte-for-byte (same numpy Generator seeding path is used throughout
experiment.py/agent.py/reward_model.py).
"""
import csv
import sys
import time
from pathlib import Path

# Make the `pbrl_exp` package importable regardless of the working directory
# this script is launched from.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pbrl_exp.experiment import run_experiment
from pbrl_exp.labellers import LABELLERS
from pbrl_exp.query_strategies import QUERY_STRATEGIES

QUERY_BUDGETS = [20, 50, 100, 200, 400]
SEEDS = [0, 1, 2, 3, 4]

RESULTS_DIR = REPO_ROOT / "results"
OUT_CSV = RESULTS_DIR / "results.csv"


def main():
    t_start = time.time()
    rows = []  # (strategy, labeller, query_budget, seed, cumulative_queries, true_return)

    conditions = [
        (strategy, labeller, budget, seed)
        for strategy in QUERY_STRATEGIES
        for labeller in LABELLERS
        for budget in QUERY_BUDGETS
        for seed in SEEDS
    ]

    for i, (strategy, labeller, budget, seed) in enumerate(conditions):
        checkpoints = run_experiment(strategy, labeller, budget, seed=seed)
        for cumulative_queries, true_return in checkpoints:
            rows.append((strategy, labeller, budget, seed, cumulative_queries, true_return))
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t_start
            print(f"  {i + 1}/{len(conditions)} conditions done ({elapsed:.1f}s elapsed)")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "labeller", "query_budget", "seed", "cumulative_queries", "true_return"])
        writer.writerows(rows)

    elapsed = time.time() - t_start
    print(f"Wrote {len(rows)} rows ({len(conditions)} runs) to {OUT_CSV} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
