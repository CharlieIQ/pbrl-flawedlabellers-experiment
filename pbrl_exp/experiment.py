import numpy as np
from .gridworld import GridWorld
from .agent import QLearningAgent
from .reward_model import RewardEnsemble
from .query_strategies import sample_segments, segment_to_states, QUERY_STRATEGIES
from .labellers import LABELLERS
from .config import (
    SEG_LEN_RANGE, TRAJS_PER_ROUND, CANDIDATE_POOL_SIZE, N_TRAIN_ROUNDS, EVAL_EVERY,
    ENSEMBLE_N_MODELS, EXPERIMENT_ENSEMBLE_HIDDEN, ENSEMBLE_LR,
    ENSEMBLE_EPOCHS_PER_ROUND, ENSEMBLE_TRAIN_BATCH_SIZE, EVAL_EPISODES,
)


def _query_schedule(total_budget, n_rounds):
    """Spread total_budget queries as evenly as possible across n_rounds
    training rounds"""
    base = total_budget // n_rounds
    remainder = total_budget % n_rounds
    schedule = [base] * n_rounds
    # distribute the remainder across the first remainder rounds
    for i in range(remainder):
        schedule[i] += 1
    return schedule


def run_experiment(strategy_name, labeller_name, total_query_budget, seed=0):
    """
    Trains an agent using preference feedback only (never true reward), under
    one (query_strategy, labeller) condition. Training length is FIXED across
    conditions so only the number of preference queries varies so that
    differences in final performance reflect reward model quality, not
    incomplete Q-learning convergence. Returns a list of
    (cumulative_queries, true_return) checkpoints.
    """
    rng = np.random.default_rng(seed)
    env = GridWorld(seed=seed)
    agent = QLearningAgent(seed=seed)
    ensemble = RewardEnsemble(n_models=ENSEMBLE_N_MODELS, hidden=EXPERIMENT_ENSEMBLE_HIDDEN, seed=seed * 100, lr=ENSEMBLE_LR)

    query_fn = QUERY_STRATEGIES[strategy_name]
    labeller_fn = LABELLERS[labeller_name]
    schedule = _query_schedule(total_query_budget, N_TRAIN_ROUNDS)

    pref_dataset = []
    checkpoints = []
    cumulative_queries = 0

    for round_i in range(N_TRAIN_ROUNDS):
        # 1. collect trajectories with current (imperfect) policy
        trajectories = [
            env.random_start_rollout(agent.epsilon_greedy_policy_fn())
            for _ in range(TRAJS_PER_ROUND)
        ]

        # 2. build a pool of candidate segments to query about
        candidates = sample_segments(trajectories, SEG_LEN_RANGE, CANDIDATE_POOL_SIZE, rng)

        # 3. spend this round's query allowance (may be 0)
        n_queries_this_round = schedule[round_i]
        if len(candidates) >= 2:
            for _ in range(n_queries_this_round):
                seg0, seg1 = query_fn(candidates, ensemble, rng)
                label = labeller_fn(seg0, seg1, rng)
                pref_dataset.append((segment_to_states(seg0), segment_to_states(seg1), label))
                cumulative_queries += 1

        # 4. train the reward ensemble on the preference dataset so far
        if pref_dataset:
            for _epoch in range(ENSEMBLE_EPOCHS_PER_ROUND):
                batch = pref_dataset if len(pref_dataset) <= ENSEMBLE_TRAIN_BATCH_SIZE else [
                    pref_dataset[i] for i in rng.choice(len(pref_dataset), ENSEMBLE_TRAIN_BATCH_SIZE, replace=False)
                ]
                ensemble.train_on_batch(batch)

        # 5. Q-learning updates using the learned reward, not true reward
        agent.update_from_trajectories(trajectories, ensemble)

        # 6. evaluate true performance periodically
        if (round_i + 1) % EVAL_EVERY == 0:
            true_return = agent.evaluate_true_return(env, n_episodes=EVAL_EPISODES)
            checkpoints.append((cumulative_queries, true_return))

    return checkpoints
