from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _probability_vector(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    if np.any(~np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} must be finite and non-negative")
    total = float(array.sum())
    if total <= 0:
        raise ValueError(f"{name} must have positive mass")
    return array / total


def _probability_rows(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim not in (1, 2):
        raise ValueError(f"{name} must be 1-D or 2-D")
    if np.any(~np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} must be finite and non-negative")
    totals = array.sum(axis=-1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError(f"{name} must have positive mass in every row")
    return array / totals


def binary_consequence_weights(
    labels: Sequence[str],
    condition_meta: Mapping[str, Mapping[str, Any]],
    severe_multiplier: float,
) -> np.ndarray:
    """Map the existing DDXPlus severity<3 definition to fixed costs."""

    multiplier = float(severe_multiplier)
    if not np.isfinite(multiplier) or multiplier < 1.0:
        raise ValueError("severe_multiplier must be finite and at least one")
    return np.asarray(
        [
            multiplier if int(condition_meta.get(label, {}).get("severity", 3)) < 3 else 1.0
            for label in labels
        ],
        dtype=np.float64,
    )


def protected_differential_mask(
    diagnostic_probs: np.ndarray,
    safety_probs: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Protect safety-supported diseases and the diagnostic Top-1."""

    diagnostic = _probability_rows(diagnostic_probs, "diagnostic_probs")
    safety = _probability_rows(safety_probs, "safety_probs")
    if diagnostic.shape != safety.shape:
        raise ValueError("diagnostic_probs and safety_probs must match")
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")
    included = safety > threshold
    if included.ndim == 1:
        included[int(np.argmax(diagnostic))] = True
    else:
        included[np.arange(len(included)), np.argmax(diagnostic, axis=1)] = True
    return included


def two_role_commit_proxy(
    *,
    diagnostic_probs: np.ndarray,
    safety_probs: np.ndarray,
    included: np.ndarray,
    consequence_weights: np.ndarray,
    diagnostic_weight: float,
) -> dict[str, float]:
    """Mirror the two realized-loss terms using observable beliefs."""

    diagnostic = _probability_vector(diagnostic_probs, "diagnostic_probs")
    safety = _probability_vector(safety_probs, "safety_probs")
    included = np.asarray(included, dtype=bool)
    consequence = np.asarray(consequence_weights, dtype=np.float64)
    if not (diagnostic.shape == safety.shape == included.shape == consequence.shape):
        raise ValueError("beliefs, included, and consequence_weights must match")
    if np.any(~np.isfinite(consequence)) or np.any(consequence < 1.0):
        raise ValueError("consequence_weights must be finite and at least one")
    diagnostic_weight = float(diagnostic_weight)
    if not 0.0 <= diagnostic_weight <= 1.0:
        raise ValueError("diagnostic_weight must lie in [0, 1]")

    omitted = ~included
    diagnostic_proxy = 1.0 - float(diagnostic.max())
    weighted_safety = safety * consequence
    consequence_proxy = float(weighted_safety[omitted].sum() / weighted_safety.sum())
    plugin_risk = (
        diagnostic_weight * diagnostic_proxy + (1.0 - diagnostic_weight) * consequence_proxy
    )
    return {
        "diagnostic_error_proxy": diagnostic_proxy,
        "consequence_omission_proxy": consequence_proxy,
        "plugin_risk": float(plugin_risk),
    }


def conformal_upper_commit_risk(plugin_risk: float, residual_qhat: float) -> float:
    """Apply one nonnegative one-sided residual correction and clip to [0, 1]."""

    plugin = float(plugin_risk)
    residual = float(residual_qhat)
    if not np.isfinite(plugin) or not 0.0 <= plugin <= 1.0:
        raise ValueError("plugin_risk must lie in [0, 1]")
    if not np.isfinite(residual):
        raise ValueError("residual_qhat must be finite")
    return float(np.clip(plugin + max(0.0, residual), 0.0, 1.0))


# CaRDI-A940 (Apache-2.0) — Removed module docstring and applied Ruff formatting.
