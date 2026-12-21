import math
from dataclasses import dataclass

import numpy as np

from .vendor.cardi import clinical_risk, search, threshold


def protected(d, s, tau):
    mask = s > tau
    np.put_along_axis(mask, d.argmax(axis=-1, keepdims=True), True, axis=-1)
    return mask


def omission(weights, mask, severity):
    weighted = weights * severity
    return (weighted * ~mask).sum(axis=-1) / weighted.sum(axis=-1)


def estimate(d, s, mask, severity):
    return 0.5 * (1 - d.max(axis=-1) + omission(s, mask, severity))


def select_threshold(s, reference, alpha):
    return threshold.calibrate_differential_risk_threshold(s, reference, alpha=alpha, delta=alpha)[
        "threshold"
    ]


def calibrate(d, s, patients, severity, alpha):
    half = len(d) // 2
    tau = np.array(
        [
            select_threshold(stage, patients.differential[:half], alpha)
            for stage in s[:half].transpose(1, 0, 2)
        ]
    )
    d, s = d[half:], s[half:]
    masks = protected(d, s, tau[:, None])
    wrong = d.argmax(axis=-1) != patients.labels[half:, None]
    loss = 0.5 * (wrong + omission(patients.differential[half:, None], masks, severity))
    residual = loss - estimate(d, s, masks, severity)
    k = math.ceil((len(d) + 1) * (1 - alpha))
    correction = np.sort(np.vstack([residual, np.ones(d.shape[1])]), axis=0)[k - 1]
    return tau, np.maximum(0, correction)


@dataclass
class Action:
    evidence_id: str


@dataclass
class Planner:
    diagnostic: object
    safety: object
    severity: np.ndarray
    associations: np.ndarray
    tau: np.ndarray
    correction: np.ndarray
    simulations: int
    questions: list
    cost: float = 0.02

    def __post_init__(self):
        self.indices = {key: i for i, key in enumerate(self.questions)}
        self.actions = [Action(key) for key in self.questions]

    def risk(self, d, s, t):
        mask = clinical_risk.protected_differential_mask(d, s, self.tau[t])
        proxy = clinical_risk.two_role_commit_proxy(
            diagnostic_probs=d,
            safety_probs=s,
            included=mask,
            consequence_weights=self.severity,
            diagnostic_weight=0.5,
        )
        return clinical_risk.conformal_upper_commit_risk(proxy["plugin_risk"], self.correction[t])

    def transitions(self, node, legal, current):
        """Batch both binary branches, caching their states for the official search."""
        available = legal.copy()
        for key in node.asked:
            available[self.indices[key]] = False
        d, s = node.diagnostic_probs, node.safety_probs
        proposals = [self.associations[p.argsort()[-8:]].any(axis=0) & available for p in (d, s)]
        candidates = np.flatnonzero(proposals[0] | proposals[1])
        prob, next_d = self.diagnostic.branches(d, candidates)
        _, next_s = self.safety.branches(s, candidates)
        t = node.turn + 1
        masks = protected(next_d, next_s, self.tau[t])
        risks = np.minimum(1, estimate(next_d, next_s, masks, self.severity) + self.correction[t])
        gain = current - (prob * risks).sum(axis=1)
        transitions = {}
        for i, q in enumerate(candidates):
            branches = [
                (("__absent__",), prob[i, 0], next_d[i, 0], next_s[i, 0]),
                (("present",), prob[i, 1], next_d[i, 1], next_s[i, 1]),
            ]
            transitions[self.questions[q]] = gain[i], branches
        roles = [[self.actions[j] for j in np.flatnonzero(role)] for role in proposals]
        return roles[0], roles[1], transitions

    def choose(self, d, s, legal, t, rng):
        key = search.joint_mcts_action(self, d, s, legal, t, int(rng.integers(2**63 - 1)))
        return self.indices.get(key, -1)

    def predict(self, patients, rng):
        initial_d = self.diagnostic.start(patients.intake)
        initial_s = self.safety.start(patients.intake)
        masks = np.empty((len(initial_d), len(self.tau), len(self.severity)), dtype=bool)
        queries = np.full(masks.shape[:1] + (len(self.tau) - 1,), -1, dtype=int)
        for i, (d, s) in enumerate(zip(initial_d, initial_s)):
            legal = np.ones(self.associations.shape[1], dtype=bool)
            legal[patients.intake[i, 2]] = False
            for t in range(len(self.tau)):
                masks[i, t] = clinical_risk.protected_differential_mask(d, s, self.tau[t])
                if t == len(self.tau) - 1 or not legal.any():
                    masks[i, t:] = masks[i, t]
                    break
                q = self.choose(d, s, legal, t, rng)
                if q == -1:
                    masks[i, t:] = masks[i, t]
                    break
                queries[i, t] = q
                legal[q] = False
                answer = patients.answers[i, q]
                d = self.diagnostic.update(d, q, answer)
                s = self.safety.update(s, q, answer)
        return masks, queries
