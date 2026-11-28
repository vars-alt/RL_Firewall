"""Policy implementations for the offline simulator."""
import numpy as np
from .env import ACTIONS

class QAgent:
    def __init__(self, alpha=0.12, gamma=0.93, epsilon=1.0, seed=0):
        self.q = np.zeros((5, 4, 3, len(ACTIONS)), dtype=float)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = np.random.default_rng(seed)
    def act(self, state, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        return int(np.argmax(self.q[state]))
    def update(self, s, a, reward, ns, done):
        target = reward if done else reward + self.gamma * np.max(self.q[ns])
        self.q[s][a] += self.alpha * (target - self.q[s][a])

class ThresholdAgent:
    """Parameterized risk threshold policy: escalate action with risk bins."""
    def __init__(self, limit_at=2, quarantine_at=4):
        self.limit_at, self.quarantine_at = limit_at, quarantine_at
    def act(self, state):
        risk, load, trend = state
        if risk >= self.quarantine_at: return 2
        if risk >= self.limit_at or (trend == 2 and risk >= self.limit_at - 1): return 1
        return 0

class StaticRestrictiveAgent:
    def act(self, state): return 2

class RandomAgent:
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def act(self, state): return int(self.rng.integers(3))
