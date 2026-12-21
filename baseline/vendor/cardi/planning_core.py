from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass
class PlanningEdge:
    visits: int = 0
    value_sum: float = 0.0
    children: dict[str, Any] | None = None
    terminal: bool = False
    exact_value: float | None = None

    @property
    def mean_value(self) -> float:
        if self.exact_value is not None:
            return float(self.exact_value)
        return self.value_sum / self.visits if self.visits else float("-inf")


def exact_commit_edge(commit_risk: float) -> PlanningEdge:
    """Create an initialized terminal edge with return ``-U(s)``."""

    risk = float(commit_risk)
    if not 0.0 <= risk <= 1.0:
        raise ValueError("commit_risk must lie in [0, 1]")
    value = -risk
    return PlanningEdge(
        visits=1,
        value_sum=value,
        children={},
        terminal=True,
        exact_value=value,
    )


def effective_horizon(configured_horizon: int, remaining_budget: int) -> int:
    """Bound planning depth by the real interaction budget."""

    configured = int(configured_horizon)
    remaining = int(remaining_budget)
    if configured < 0 or remaining < 0:
        raise ValueError("horizon and remaining_budget must be non-negative")
    return min(configured, remaining)


def select_greedy_rollout_action(
    *,
    commit_value: float | None,
    ask_values: Mapping[str, float],
) -> str:
    """Choose the greatest one-step clinical return for rollout.

    Commit wins exact ties: a question must improve the expected clinical
    return enough to justify its interaction cost.
    """

    if commit_value is None and not ask_values:
        raise ValueError("rollout requires at least one feasible action")
    candidates = dict(ask_values)
    if commit_value is not None:
        candidates["__commit__"] = float(commit_value)
    return max(
        candidates,
        key=lambda key: (
            float(candidates[key]),
            key == "__commit__",
            key,
        ),
    )


def select_root_action(edges: Mapping[str, PlanningEdge]) -> str:
    """Choose the greatest estimated return; visits break value ties only."""

    if not edges:
        raise ValueError("root must contain at least one action")
    return max(
        edges,
        key=lambda key: (
            edges[key].mean_value,
            edges[key].visits,
            key,
        ),
    )


# CaRDI-A940 (Apache-2.0) — Removed module docstring.
