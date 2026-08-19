import numpy as np
from .gridworld import N_STATES
from .config import ENSEMBLE_N_MODELS, ENSEMBLE_HIDDEN, ENSEMBLE_LR, MLP_INIT_STD, LOSS_EPS


class TinyMLP:
    """One hidden layer MLP: N_STATES -> hidden -> 1 (predicted reward)."""

    def __init__(self, hidden=ENSEMBLE_HIDDEN, seed=None, lr=ENSEMBLE_LR):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, MLP_INIT_STD, size=(N_STATES, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.normal(0, MLP_INIT_STD, size=(hidden, 1)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)
        self.lr = lr

    def _forward_states(self, X):
        # X: (N, N_STATES) one hot states -> per-state predicted reward (N,)
        Z1 = X @ self.W1 + self.b1
        H = np.tanh(Z1)
        r = H @ self.W2 + self.b2
        return r.flatten(), H, Z1

    def predict_reward(self, X):
        r, _, _ = self._forward_states(X)
        return r

    def segment_return(self, seg_states):
        # seg_states: (T, N_STATES) one hot per timestep
        r = self.predict_reward(seg_states)
        return r.sum()

    def train_step(self, seg0_states, seg1_states, label):
        """
        One gradient step
        label = 1.0 if seg1 preferred, 0.0 if seg0 preferred, 0.5 for tie.
        """
        r0, H0, _ = self._forward_states(seg0_states)
        r1, H1, _ = self._forward_states(seg1_states)
        R0, R1 = r0.sum(), r1.sum()

        logit = R1 - R0
        p1 = 1.0 / (1.0 + np.exp(-logit))  # predicted P(seg1 preferred)
        # cross entropy grad wrt logit
        dlogit = (p1 - label)

        self._backward(seg0_states, H0, -dlogit)
        self._backward(seg1_states, H1, dlogit)

        loss = -(label * np.log(p1 + LOSS_EPS) + (1 - label) * np.log(1 - p1 + LOSS_EPS))
        return loss

    def _backward(self, X, H, dlogit_scalar):
        T = X.shape[0]
        # R = sum_t r(s_t), so dR/d(r_t) = 1 for every timestep
        dOut = np.full((T, 1), dlogit_scalar, dtype=np.float32)
        dW2 = H.T @ dOut
        db2 = dOut.sum(axis=0)
        dH = dOut @ self.W2.T
        dZ1 = dH * (1 - H ** 2)
        dW1 = X.T @ dZ1
        db1 = dZ1.sum(axis=0)

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1


class RewardEnsemble:
    def __init__(self, n_models=ENSEMBLE_N_MODELS, hidden=ENSEMBLE_HIDDEN, seed=0, lr=ENSEMBLE_LR):
        self.models = [TinyMLP(hidden=hidden, seed=seed + i, lr=lr) for i in range(n_models)]

    def predict_reward(self, X):
        """Average predicted per-state reward across ensemble."""
        preds = np.stack([m.predict_reward(X) for m in self.models], axis=0)
        return preds.mean(axis=0)

    def segment_pref_prob(self, seg0_states, seg1_states):
        """Per-model P(seg1 preferred); returns array of shape (n_models,)."""
        probs = []
        for m in self.models:
            R0 = m.segment_return(seg0_states)
            R1 = m.segment_return(seg1_states)
            probs.append(1.0 / (1.0 + np.exp(-(R1 - R0))))
        return np.array(probs)

    def disagreement(self, seg0_states, seg1_states):
        """Std dev across ensemble of P(seg1 preferred). Higher = more disagreement."""
        probs = self.segment_pref_prob(seg0_states, seg1_states)
        return probs.std()

    def train_on_batch(self, pairs):
        """pairs: list of (seg0_states, seg1_states, label). One epoch, all models."""
        total_loss = 0.0
        for seg0, seg1, label in pairs:
            for m in self.models:
                total_loss += m.train_step(seg0, seg1, label)
        return total_loss / (len(pairs) * len(self.models) + LOSS_EPS)
