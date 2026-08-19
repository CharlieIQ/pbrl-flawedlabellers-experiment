"""
One-command reproduction of the whole project: runs the full experimental
sweep, then generates every figure and the text summary.

    python run_all.py

Equivalent to running, in order:
    python scripts/run_sweep.py    (~3 min -- writes results/results.csv)
    python scripts/analyze.py      (writes results/plot.png, results/summary.txt)
    python scripts/plot_extra.py   (writes results/learning_curves.png, results/advantage_heatmap.png)

See README.md for what each of these actually does.
"""
import runpy
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"


def run(script_name):
    print(f"\n=== {script_name} ===")
    runpy.run_path(str(SCRIPTS_DIR / script_name), run_name="__main__")


def main():
    run("run_sweep.py")
    run("analyze.py")
    run("plot_extra.py")
    print("\nDone. See results/ for results.csv, plot.png, learning_curves.png, "
          "advantage_heatmap.png, and summary.txt.")


if __name__ == "__main__":
    sys.exit(main())
