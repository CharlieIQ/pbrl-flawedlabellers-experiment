"""
A small GridWorld built specifically to make labeller quality matter.

Layout (4x4):
  - Agent starts top-left, goal is bottom-right (+10 reward).
  - Every step costs -1 (encourages efficiency).
  - A "trap" cell early in a likely path gives -8 reward once, and staying near
    it doesn't matter after -- the point is a myopic labeller that only looks
    at the END of a clip won't see the trap if it happened early in the clip.

State representation: (row, col) as a flat index 0..15, one-hot encoded for the
reward-model MLP.
"""
import numpy as np
from .config import (
    GRID_SIZE, GOAL, TRAP, START, MAX_STEPS,
    STEP_COST, WALL_PENALTY, TRAP_PENALTY, GOAL_REWARD,
)
# Action space = {up, down, left, right}
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)] 
N_ACTIONS = len(ACTIONS)
N_STATES = GRID_SIZE * GRID_SIZE

def state_to_idx(pos):
    r, c = pos
    return r * GRID_SIZE + c


def one_hot(pos):
    v = np.zeros(N_STATES, dtype=np.float32)
    v[state_to_idx(pos)] = 1.0
    return v


class GridWorld:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.pos = START
        self.t = 0
        return self.pos

    def step(self, action_idx):
        dr, dc = ACTIONS[action_idx]
        r, c = self.pos
        nr, nc = r + dr, c + dc
        # walls
        hit_wall = not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE)
        if not hit_wall:
            self.pos = (nr, nc)
        self.t += 1

        reward = STEP_COST
        if hit_wall:
            reward += WALL_PENALTY
        if self.pos == TRAP:
            reward += TRAP_PENALTY
        done = False
        if self.pos == GOAL:
            reward += GOAL_REWARD
            done = True
        if self.t >= MAX_STEPS:
            done = True
        return self.pos, reward, done

    def random_start_rollout(self, policy_fn, max_len=None):
        """Roll out a full episode using policy_fn(pos) -> action_idx."""
        self.reset()
        traj = []
        max_len = max_len or MAX_STEPS
        for _ in range(max_len):
            pos = self.pos
            a = policy_fn(pos)
            next_pos, r, done = self.step(a)
            traj.append((pos, a, r, next_pos, done))
            if done:
                break
        return traj
