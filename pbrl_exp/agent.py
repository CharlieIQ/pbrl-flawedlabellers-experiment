import numpy as np
from .gridworld import N_STATES, N_ACTIONS, state_to_idx, GridWorld, one_hot, MAX_STEPS
from .config import AGENT_LR, AGENT_GAMMA, AGENT_EPSILON, Q_INIT_STD, Q_TARGET_CLIP, EVAL_EPISODES

class QLearningAgent:
    def __init__(self, lr=AGENT_LR, gamma=AGENT_GAMMA, epsilon=AGENT_EPSILON, seed=0):
        rng0 = np.random.default_rng(seed)
        self.Q = rng0.normal(0, Q_INIT_STD, size=(N_STATES, N_ACTIONS)).astype(np.float32)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def act(self, pos, greedy=False):
        s = state_to_idx(pos)
        if (not greedy) and self.rng.random() < self.epsilon:
            return self.rng.integers(N_ACTIONS)
        return int(np.argmax(self.Q[s]))

    def update_from_trajectories(self, trajectories, ensemble):
        """Q-learning updates using the reward ENSEMBLE's predicted reward
        instead of the environment's true reward."""
        for traj in trajectories:
            for (pos, a, true_r, next_pos, done) in traj:
                # Reward is predicted from next_pos (the arrival state), matching
                # how the reward model is trained in query_strategies.segment_to_states
                pred_r = ensemble.predict_reward(one_hot(next_pos)[None, :])[0]
                s, ns = state_to_idx(pos), state_to_idx(next_pos)
                target = pred_r if done else pred_r + self.gamma * np.max(self.Q[ns])
                target = np.clip(target, -Q_TARGET_CLIP, Q_TARGET_CLIP)
                self.Q[s, a] += self.lr * (target - self.Q[s, a])

    def evaluate_true_return(self, env: GridWorld, n_episodes=EVAL_EPISODES):
        """Run the CURRENT greedy policy in the real env and measure TRUE reward
        this is our evaluation metric, never used for training."""
        returns = []
        for _ in range(n_episodes):
            env.reset()
            total = 0.0
            for _ in range(MAX_STEPS):
                a = self.act(env.pos, greedy=True)
                _, r, done = env.step(a)
                total += r
                if done:
                    break
            returns.append(total)
        return float(np.mean(returns))

    def epsilon_greedy_policy_fn(self):
        return lambda pos: self.act(pos, greedy=False)
