# Testing Query-Efficiency Claims Under Realistic Labellers in Preference Based Reinforcement Learning

## The Research Question

Does the query efficiency advantage of active/disagreement based sampling (the strategy PEBBLE and similar preference-based RL (PBRL) methods use) over plain random sampling hold up under realistic, *flawed* labellers or does it only show up because most PBRL papers evaluate against a synthetic "oracle" labeller with perfect access to ground-truth reward?

Put a simpler way: Smart query selection is supposed to save you labelling effort. Does that saving survive a labeller that's noisy or short sighted, the way a real human labeller would be or does the benefit quietly depend on the labeller being perfect?

## A Good Analogy of the Problem

Imagine you're a contestant on a cooking show, trying to figure out what the judges consider a "good dish". Except, the judges never give you a rubric or a score. Each round, you just find out which of two dishes they preferred.

You get to choose which two dishes go up for judging each round, and there are two ways to pick:

The first strategy: pick two dishes completely at random. 

The second strategy: you've got a panel of three trusted advisors quietly guessing which dishes are good. Pick the two dishes your advisors disagree about the most, since that's the comparison that'll teach you the most about what the judges actually value.

That second strategy is better when the judges are careful, consistent tasters who always get it right.

But what if a judge is having an off day and occasionally prefers the worse dish by mistake? Or only tastes the last bite of each dish, missing that one of them was undercooked at the start?

Does "ask about the dishes my advisors disagree on most" still beat "ask at random" once the judges themselves are flawed? That's the question this project tests except instead of judging dishes, it's an AI agent learning which of two behaviors is better from a flawed human judge.

## The Experiment

Our AI agent is never just told the real score for what it does. Instead, here's how it learns:

1. The agent tries stuff in a simple grid world and we record what it did, like a replay.
2. We take two short clips from these replays and show them to a judge (we call this the "labeller"). The judge just says which clip it liked better.
3. We use a bunch of these judged pairs to train a small predictor (the reward model) that learns to guess "which clip is better" the same way the judge did.
4. The agent then practices using that predictor's guesses. It never gets to see the real, true reward while learning.
5. Only we (behind the scenes, for grading purposes) peek at the real reward, just to check how well the agent actually ended up doing. The agent itself never sees this number.

Two things get changed to test our question:

- **Which pair of clips do we ask the judge about?** Either pick two clips
  at random, or pick the two clips that our predictor (which is really a
  small team of 3 guessers) disagrees about the most. The idea being that
  disagreement points at the most useful thing to ask about.
- **Who is the judge?** Either a perfect judge, a judge that sometimes
  gives the wrong answer on purpose (to act like an inconsistent human), or
  a judge that only watches the end of each clip and can miss something
  important that happened earlier.

If "ask about what the guessers disagree on" is really a smarter way to
pick questions, it should still beat "ask randomly" even with a flawed
judge.

If it only works because we assumed a perfect judge, then that advantage
should shrink or disappear once the judge stops being perfect.

## Project layout

| File | Role | Maps to |
|---|---|---|
| `pbrl_exp/gridworld.py` | A tiny 4x4 GridWorld: fixed start, fixed goal (+10), a trap cell (-8) placed early on a likely path, wall-bump penalty, -1/step. | The environment. The trap is placed early *specifically* so a myopic labeller (see below) can plausibly miss it. |
| `pbrl_exp/reward_model.py` | An ensemble of 3 small MLPs (`RewardEnsemble`), trained via the Bradley-Terry pairwise loss. Uses pure numpy & manual gradients. | Step 3 above: turns preference labels into a differentiable reward function. The ensemble's *disagreement* (std dev of predicted preferences across the 3 models) is what disagreement sampling uses to pick "informative" pairs. |
| `pbrl_exp/labellers.py` | `oracle_labeller` (always correct), `noisy_labeller_factory` (flips its answer with probability p), `myopic_labeller_factory` (only looks at the last k steps of a clip). | The independent variable "who's answering the query." This is the core manipulation the research question is about. |
| `pbrl_exp/query_strategies.py` | `random_query` (uniform random pair) vs. `disagreement_query` (samples a candidate pool, picks the pair the ensemble disagrees on most). | The independent variable "which pair to ask about." |
| `pbrl_exp/agent.py` | A tabular Q-learning agent (`QLearningAgent`), trained using the reward *ensemble's* predictions as reward, never the true environment reward. | Step 4 above. `evaluate_true_return` is the ONLY place true environment reward is used, and only for measurement, never for training. This is what keeps the experiment honest. |
| `pbrl_exp/experiment.py` | `run_experiment(strategy, labeller, total_query_budget, seed)` -- ties the whole loop together and returns `(cumulative_queries, true_return)` checkpoints. | The full pipeline for one (query strategy, labeller, budget) condition. |
| `scripts/run_sweep.py` | Runs every combination of strategy x labeller x budget x seed and writes `results/results.csv`. | The full experimental sweep. |
| `scripts/analyze.py` | Reads `results/results.csv`, produces `results/plot.png` (the core evidence figure) and `results/summary.txt`. | Turns raw runs into the answer to the research question. |
| `scripts/plot_extra.py` | Reads `results/results.csv`, produces `results/learning_curves.png` (convergence speed, per labeller) and `results/advantage_heatmap.png` (advantage across every condition). | Two supplementary figures for the report. |

## How to run

From the repo root, with `numpy` and `matplotlib` installed (`pip install -r requirements.txt`):

```
[python run_all.py](https://github.com/CharlieIQ/pbrl-flawedlabellers-experiment)
```

This runs the full sweep and generates every figure. Everything lands in `results/`.

If you want to run the steps separately (e.g. to re-plot without re-running the sweep):

```
python scripts/run_sweep.py    # ~3 min, writes results/results.csv
python scripts/analyze.py      # writes results/plot.png + results/summary.txt
python scripts/plot_extra.py   # writes results/learning_curves.png + results/advantage_heatmap.png
```

To use the pipeline directly:

```python
from pbrl_exp import run_experiment
checkpoints = run_experiment("disagreement", "oracle", total_query_budget=200, seed=0)
```

Everything is seeded (`numpy.random.default_rng(seed)` throughout), so re-running reproduces the same numbers.

## Results (see `summary.txt` for the full numbers)

When the judge is perfect, "smart picking" (disagreement sampling) wins by a lot. It only needs about 50 questions to reach the same good result that "ask randomly" needs about 400 questions for. That's a big deal: 8x fewer questions for the same outcome.

But once the judge starts making mistakes, that advantage shrinks. And once the judge is either pretty unreliable (flips its answer a lot) or only watches the end of each clip, the advantage mostly disappears, and sometimes "smart picking" even does a little worse than just guessing randomly.

In short: asking smarter questions can save you a lot of effort, but only if you can trust the judge answering them. It's not a free win that works no matter who's judging.
