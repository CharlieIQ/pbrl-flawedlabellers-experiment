"""
Central place for every hyperparameter / magic number used by the
experiment. Nothing here is derived -- these are the knobs you'd turn to
change what the experiment measures (as opposed to constants like ACTIONS
that are just structural).

Grouped by the module that consumes them.
"""

# ---------------------------------------------------------------------------
# gridworld.py -- environment layout and reward shaping
# ---------------------------------------------------------------------------

# 4x4 grid
GRID_SIZE = 4
# Special cells: agent starts top-left, goal is bottom-right, trap is a
# single cell near the start that a myopic labeller (one that only looks at
# the end of a clip) won't "see" if it happened early in the segment.
GOAL = (3, 3)
TRAP = (1, 1)
START = (0, 0)
# Episode length cap (steps)
MAX_STEPS = 20

# Reward shaping: every step costs STEP_COST (encourages efficiency), an
# extra WALL_PENALTY is applied on top of that when the agent bumps into a
# wall, stepping on TRAP applies TRAP_PENALTY once, and reaching GOAL applies
# GOAL_REWARD and ends the episode.
STEP_COST = -1.0
WALL_PENALTY = -1.0
TRAP_PENALTY = -8.0
GOAL_REWARD = 10.0

# ---------------------------------------------------------------------------
# agent.py -- Q-learning agent
# ---------------------------------------------------------------------------

# Q-table learning rate
AGENT_LR = 0.2
# Discount factor
AGENT_GAMMA = 0.9
# Probability of taking a random action instead of the greedy one
AGENT_EPSILON = 0.7
# Std dev used to randomly initialize the Q-table (kept small/near-zero so
# early behavior is close to uniform-random)
Q_INIT_STD = 0.01
# Predicted-reward Q-learning targets are clipped to this range to keep
# training stable against an early, poorly-calibrated reward model
Q_TARGET_CLIP = 15.0
# Number of episodes averaged when evaluating the agent's TRUE return
# (never used for training, evaluation only)
EVAL_EPISODES = 10

# ---------------------------------------------------------------------------
# reward_model.py -- reward model MLP / ensemble
# ---------------------------------------------------------------------------

# Number of independently-initialized MLPs in the reward ensemble
ENSEMBLE_N_MODELS = 3
# Default hidden layer width of each MLP (used by RewardEnsemble/TinyMLP
# when no explicit hidden size is given)
ENSEMBLE_HIDDEN = 16
# Hidden layer width actually used for the reward ensemble trained during
# run_experiment() -- intentionally smaller than ENSEMBLE_HIDDEN
EXPERIMENT_ENSEMBLE_HIDDEN = 12
# Gradient step size used to train each MLP on preference pairs
ENSEMBLE_LR = 0.05
# Std dev used to randomly initialize each MLP's weight matrices
MLP_INIT_STD = 0.3
# Small constant added inside logs to avoid log(0) in the preference
# cross-entropy loss / division-by-zero when averaging that loss
LOSS_EPS = 1e-8

# ---------------------------------------------------------------------------
# query_strategies.py -- candidate segment sampling and pair selection
# ---------------------------------------------------------------------------

# Number of candidate pairs sampled when picking the pair the ensemble
# disagrees on most (PEBBLE-style disagreement sampling)
DISAGREEMENT_N_CANDIDATES = 30

# ---------------------------------------------------------------------------
# labellers.py -- simulated preference labellers
# ---------------------------------------------------------------------------

# Probability the noisy labeller flips an otherwise-correct preference label
NOISY_FLIP_PROB_LOW = 0.2
NOISY_FLIP_PROB_HIGH = 0.4
# Number of trailing steps the myopic labeller bases its judgment on
MYOPIC_LAST_K = 3

# ---------------------------------------------------------------------------
# experiment.py -- training loop shape
# ---------------------------------------------------------------------------

# Min/max length (inclusive) of a sampled trajectory segment
SEG_LEN_RANGE = (3, 8)
# Trajectories collected per training round
TRAJS_PER_ROUND = 10
# Size of the candidate segment pool a query strategy chooses pairs from
CANDIDATE_POOL_SIZE = 20
# Total number of training rounds. Fixed across conditions so only the
# number of preference queries varies -- differences in final performance
# reflect reward model quality, not incomplete Q-learning convergence.
N_TRAIN_ROUNDS = 40
# Evaluate true return every this-many training rounds
EVAL_EVERY = 4
# Epochs of ensemble training run on the preference dataset each round
ENSEMBLE_EPOCHS_PER_ROUND = 4
# Max preference pairs sampled per training epoch (dataset is subsampled
# once it exceeds this size)
ENSEMBLE_TRAIN_BATCH_SIZE = 64

# ---------------------------------------------------------------------------
# scripts/run_sweep.py -- full experimental sweep
# ---------------------------------------------------------------------------

# Total preference-query budgets swept over, so query-efficiency curves can
# be plotted (return achieved per query spent) rather than a single
# end-of-training number.
QUERY_BUDGETS = [20, 50, 100, 200, 400]
# Random seeds swept over per condition, so the summary/plot can show a
# mean +/- variability band instead of one noisy run.
SEEDS = [0, 1, 2, 3, 4]
