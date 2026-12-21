from __future__ import annotations

import math

import numpy as np


def differential_set_mask(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Nested probability-threshold sets with a non-empty top-1 fallback."""
    values = np.asarray(probabilities, dtype=np.float64)
    included = values > threshold
    if values.ndim == 1:
        included[int(np.argmax(values))] = True
    elif values.ndim == 2:
        included[np.arange(values.shape[0]), np.argmax(values, axis=1)] = True
    else:
        raise ValueError("probabilities must be one- or two-dimensional")
    return included


def calibrate_differential_risk_threshold(
    probabilities: np.ndarray,
    target_weights: np.ndarray,
    *,
    alpha: float,
    delta: float,
    grid_size: int = 201,
) -> dict[str, float | bool]:
    """Choose the tightest nested set whose missed-mass UCB is <= alpha.

    This is a bounded-loss risk-control gate over the supplied history
    distribution, not a claim of per-patient conditional coverage.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    target_weights = np.asarray(target_weights, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape != target_weights.shape:
        raise ValueError("probabilities and target_weights must have matching 2-D shapes")
    n = probabilities.shape[0]
    if n <= 0:
        raise ValueError("Cannot calibrate differential risk without samples")
    if not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("alpha and delta must lie in (0, 1)")
    upper = float(np.max(probabilities))
    candidates = np.unique(
        np.concatenate(
            (
                np.asarray([0.0, 0.01, upper]),
                np.linspace(0.0, upper, max(2, grid_size)),
            )
        )
    )
    margin = math.sqrt(math.log(1.0 / delta) / (2.0 * n))
    selected = {
        "threshold": 0.0,
        "empirical_missed_mass": 0.0,
        "risk_ucb": min(1.0, margin),
        "mean_set_size": float(probabilities.shape[1]),
        "informative": False,
    }
    for threshold in candidates:
        included = differential_set_mask(probabilities, float(threshold))
        missing = ~included
        losses = np.sum(target_weights * missing, axis=1)
        empirical = float(np.mean(losses))
        ucb = min(1.0, empirical + margin)
        if ucb <= alpha + 1e-12:
            selected = {
                "threshold": float(threshold),
                "empirical_missed_mass": empirical,
                "risk_ucb": ucb,
                "mean_set_size": float(np.mean(np.sum(included, axis=1))),
                "informative": bool(
                    threshold > 0 and np.mean(np.sum(included, axis=1)) < probabilities.shape[1]
                ),
            }
    selected["confidence_delta"] = float(delta)
    return selected


# CaRDI-A940 (Apache-2.0) — Extracted threshold functions from experiment.py.
