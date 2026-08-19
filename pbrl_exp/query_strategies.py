import numpy as np
from .gridworld import one_hot
from .config import DISAGREEMENT_N_CANDIDATES


def segment_to_states(seg):
    return np.stack([one_hot(step[3]) for step in seg], axis=0)


def sample_segments(trajectories, seg_len_range, n_segments, rng):
    lo, hi = seg_len_range
    segments = []
    tries = 0
    while len(segments) < n_segments and tries < n_segments * 20:
        tries += 1
        traj = trajectories[rng.integers(len(trajectories))]
        seg_len = int(rng.integers(lo, hi + 1))
        if len(traj) < seg_len:
            continue
        start = rng.integers(0, len(traj) - seg_len + 1)
        segments.append(traj[start:start + seg_len])
    return segments


def random_query(candidate_segments, ensemble, rng, n_candidates=None):
    """Pick a uniformly random pair from the candidate pool."""
    i, j = rng.choice(len(candidate_segments), size=2, replace=False)
    return candidate_segments[i], candidate_segments[j]


def disagreement_query(candidate_segments, ensemble, rng, n_candidates=DISAGREEMENT_N_CANDIDATES):
    """PEBBLE-style: sample a pool of candidate pairs, pick the one the
    reward-model ensemble disagrees on most."""
    best_pair, best_score = None, -1.0
    n = len(candidate_segments)
    n_candidates = min(n_candidates, n * (n - 1) // 2)
    seen = set()
    for _ in range(n_candidates):
        i, j = rng.choice(n, size=2, replace=False)
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        seg0, seg1 = candidate_segments[i], candidate_segments[j]
        s0 = segment_to_states(seg0)
        s1 = segment_to_states(seg1)
        score = ensemble.disagreement(s0, s1)
        if score > best_score:
            best_score = score
            best_pair = (seg0, seg1)
    if best_pair is None:
        return random_query(candidate_segments, ensemble, rng)
    return best_pair


QUERY_STRATEGIES = {
    "random": random_query,
    "disagreement": disagreement_query,
}
