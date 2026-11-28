"""Offline, abstract environment for defensive decision-policy research.

No packets, sockets, external data, or real firewall controls are used.
"""
from dataclasses import dataclass
import numpy as np

ACTIONS = ("allow", "rate_limit", "quarantine")

@dataclass
class EpisodeConfig:
    steps: int = 100
    seed: int = 0
    threat_rate: float = 0.22
    drift: float = 0.0
    score_quality: float = 0.58  # separation of synthetic score distributions
    batch_size: int = 32

class FirewallSim:
    """Synthetic batches and abstract response costs; not a network simulator."""
    def __init__(self, config: EpisodeConfig):
        if config.steps < 1 or config.batch_size < 1:
            raise ValueError("steps and batch_size must be positive")
        if not 0 <= config.threat_rate <= 1 or not 0 <= config.score_quality <= 1:
            raise ValueError("threat_rate and score_quality must be in [0, 1]")
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.t = 0
        self.load = 0.0
        self.recent = 0.0
        self.trend = 0.0

    def reset(self):
        self.t = 0
        self.load = float(self.rng.uniform(0.15, 0.7))
        self.recent = float(self.cfg.threat_rate)
        self.trend = 0.0
        return self._state()

    def _state(self):
        risk_bin = int(np.clip(self.recent * 5, 0, 4))
        load_bin = int(np.clip(self.load * 4, 0, 3))
        trend_bin = int(np.clip(self.trend + 1, 0, 2))
        return risk_bin, load_bin, trend_bin

    def step(self, action: int):
        if action not in range(len(ACTIONS)):
            raise ValueError("action must be 0, 1 or 2")
        progress = self.t / max(1, self.cfg.steps - 1)
        p = float(np.clip(self.cfg.threat_rate + self.cfg.drift * progress, 0.02, 0.75))
        n = self.cfg.batch_size
        labels = self.rng.binomial(1, p, n).astype(bool)
        separation = self.cfg.score_quality
        # Quality controls the overlap between benign and threat score distributions.
        scores = np.clip(self.rng.normal(0.30 + labels * separation, 0.20, n), 0, 1)
        benign, malicious = ~labels, labels
        # Actions represent abstract response intensity; never operational commands.
        if action == 0:
            flagged = np.zeros(n, dtype=bool); restricted = np.zeros(n, dtype=bool)
        elif action == 1:
            flagged = scores >= 0.73; restricted = (scores >= 0.52) & ~flagged
        else:
            flagged = scores >= 0.56; restricted = np.zeros(n, dtype=bool)
        tp = int(np.sum(flagged & malicious)); fp = int(np.sum(flagged & benign))
        missed = int(np.sum((~flagged & ~restricted) & malicious))
        rt = int(np.sum(restricted & malicious)); rb = int(np.sum(restricted & benign))
        # Availability cost increases with baseline simulated load.
        disruption_cost = 0.8 + 1.5 * self.load
        reward = (2.2 * tp + 0.65 * rt - 3.0 * missed - disruption_cost * fp
                  - 0.65 * rb - 0.10 * int(action != 0))
        old = self.recent
        observed = float(np.mean(scores))
        self.recent = 0.7 * old + 0.3 * observed
        self.trend = float(np.clip(observed - old, -1, 1))
        # Action intensity has a small simulated availability/load consequence.
        self.load = float(np.clip(self.load + self.rng.normal(0, 0.055) + (0.025 if action == 2 else 0.008 if action == 1 else -0.005), 0, 1))
        self.t += 1
        done = self.t >= self.cfg.steps
        info = dict(tp=tp, fp=fp, missed=missed, restricted_threat=rt,
                    restricted_benign=rb, malicious=int(np.sum(malicious)),
                    benign=int(np.sum(benign)), action=action, score_mean=observed,
                    simulated_load=self.load)
        return self._state(), float(reward), done, info
