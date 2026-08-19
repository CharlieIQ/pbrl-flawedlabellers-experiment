"""
Labellers take two trajectory segments and return a preference label:
  0.0 -> segment 0 preferred
  1.0 -> segment 1 preferred
  0.5 -> tie
"""
import numpy as np
from .config import NOISY_FLIP_PROB_LOW, NOISY_FLIP_PROB_HIGH, MYOPIC_LAST_K


def _segment_return(seg, last_k=None):
    rewards = [step[2] for step in seg]
    if last_k is not None:
        rewards = rewards[-last_k:]
    return sum(rewards)


def oracle_labeller(seg0, seg1, rng=None):
    """Perfect judge: always picks the segment with higher true return."""
    r0, r1 = _segment_return(seg0), _segment_return(seg1)
    if r0 == r1:
        return 0.5
    return 1.0 if r1 > r0 else 0.0


def noisy_labeller_factory(flip_prob=NOISY_FLIP_PROB_LOW):
    def labeller(seg0, seg1, rng):
        true_label = oracle_labeller(seg0, seg1)
        if rng.random() < flip_prob:
            # flip: if it was a clean 0/1 then invert it. otherwise ties stay ties
            if true_label == 0.5:
                return 0.5
            return 1.0 - true_label
        return true_label
    return labeller


def myopic_labeller_factory(last_k=MYOPIC_LAST_K):
    """Judge only looks at the last `last_k` steps of each segment."""
    def labeller(seg0, seg1, rng):
        r0 = _segment_return(seg0, last_k=last_k)
        r1 = _segment_return(seg1, last_k=last_k)
        if r0 == r1:
            return 0.5
        return 1.0 if r1 > r0 else 0.0
    return labeller


LABELLERS = {
    "oracle": oracle_labeller,
    "noisy_p0.2": noisy_labeller_factory(NOISY_FLIP_PROB_LOW),
    "noisy_p0.4": noisy_labeller_factory(NOISY_FLIP_PROB_HIGH),
    "myopic_k3": myopic_labeller_factory(MYOPIC_LAST_K),
}
