from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import planning_core


@dataclass
class _JointNode:
    diagnostic_probs: np.ndarray
    safety_probs: np.ndarray
    asked: frozenset[str]
    positive: frozenset[str]
    turn: int
    actions: list | None = None
    transitions: dict | None = None
    risk: float | None = None
    visits: int = 0
    edges: dict[str, planning_core.PlanningEdge] | None = None
    priors: dict[str, float] | None = None


def _backup_query_value(
    *,
    child_value: float,
    ask_cost: float,
    discount: float,
) -> float:
    """Back up one Ask edge without counting terminal risk twice."""

    return -float(ask_cost) + float(discount) * float(child_value)


def _balanced_candidate_actions(
    diagnostic: Sequence[Any],
    safety: Sequence[Any],
    *,
    max_candidates: int,
    gain: Callable[[Any], float],
) -> list[Any]:
    """Keep both diagnostic and safety proposals before gain-based filling."""

    if max_candidates <= 0:
        return []
    selected: dict[str, Any] = {}
    diagnostic_quota = (max_candidates + 1) // 2
    safety_quota = max_candidates // 2
    diagnostic_ranked = sorted(
        diagnostic,
        key=lambda action: (-float(gain(action)), action.evidence_id),
    )
    safety_ranked = sorted(
        safety,
        key=lambda action: (-float(gain(action)), action.evidence_id),
    )
    for action in diagnostic_ranked[:diagnostic_quota]:
        selected.setdefault(action.evidence_id, action)
    for action in safety_ranked[:safety_quota]:
        selected.setdefault(action.evidence_id, action)
    merged = {action.evidence_id: action for action in [*diagnostic, *safety]}
    remaining = sorted(
        merged.values(),
        key=lambda action: (-float(gain(action)), action.evidence_id),
    )
    for action in remaining:
        if len(selected) >= max_candidates:
            break
        selected.setdefault(action.evidence_id, action)
    return list(selected.values())


def _expected_myopic_query_value(
    *,
    branch_objectives: Sequence[tuple[float, float]],
    ask_cost: float,
    discount: float,
) -> float:
    """Exact one-step Ask value under the shared clinical objective."""

    expected_objective = sum(
        float(weight) * float(objective) for weight, objective in branch_objectives
    )
    return -float(ask_cost) - float(discount) * expected_objective


def _joint_commit_allowed(*, turn: int, min_queries: int) -> bool:
    """Expose Commit after the declared interaction constraint is satisfied."""

    return int(turn) >= int(min_queries)


def joint_mcts_action(planner, diagnostic_probs, safety_probs, legal, turn, seed):
    simulations = planner.simulations
    ask_cost = planner.cost
    discount, exploration, min_queries = 1.0, 1.4, 0
    search_horizon = planning_core.effective_horizon(2, len(planner.tau) - 1 - turn)
    rng = random.Random(seed)
    root = _JointNode(diagnostic_probs, safety_probs, frozenset(), frozenset(), turn)
    expanded_nodes = leaf_evaluations = response_children_created = rollout_steps = 0
    max_new_response_children_per_simulation = 0

    def uncertainty(node):
        if node.risk is None:
            node.risk = planner.risk(node.diagnostic_probs, node.safety_probs, node.turn)
        return node.risk

    def commit_allowed(node):
        return _joint_commit_allowed(turn=node.turn, min_queries=min_queries)

    def candidate_actions(node):
        if node.actions is None:
            diag, safe, node.transitions = planner.transitions(node, legal, uncertainty(node))
            node.actions = _balanced_candidate_actions(
                diag,
                safe,
                max_candidates=8,
                gain=lambda action: expected_gain(node, action.evidence_id),
            )
        return node.actions

    def branches(node, evidence_id):
        return node.transitions[evidence_id][1]

    def expected_gain(node, evidence_id):
        return node.transitions[evidence_id][0]

    def expand(node: _JointNode) -> None:
        nonlocal expanded_nodes
        if node.edges is not None:
            return
        expanded_nodes += 1
        actions = candidate_actions(node)
        node.edges = {}
        raw_priors: dict[str, float] = {}
        if commit_allowed(node):
            node.edges["__commit__"] = planning_core.exact_commit_edge(uncertainty(node))
        for action in actions:
            gain = expected_gain(node, action.evidence_id)
            node.edges[action.evidence_id] = planning_core.PlanningEdge(children={})
            raw_priors[action.evidence_id] = max(gain, 1e-4)
        if not node.edges:
            node.edges["__commit__"] = planning_core.exact_commit_edge(uncertainty(node))
            raw_priors["__commit__"] = 1.0
        elif "__commit__" in node.edges:
            ask_priors = [value for key, value in raw_priors.items() if key != "__commit__"]
            raw_priors["__commit__"] = float(np.mean(ask_priors)) if ask_priors else 1.0
        total = sum(raw_priors.values())
        node.priors = {key: value / total for key, value in raw_priors.items()}

    def select(node: _JointNode) -> str:
        assert node.edges is not None and node.priors is not None
        unvisited = [key for key, edge in node.edges.items() if edge.visits == 0]
        if unvisited:
            return max(unvisited, key=lambda key: node.priors[key])
        return max(
            node.edges,
            key=lambda key: (
                node.edges[key].mean_value
                + exploration
                * node.priors[key]
                * math.sqrt(max(node.visits, 1))
                / (1 + node.edges[key].visits),
                node.edges[key].visits,
            ),
        )

    def sample_response(
        node: _JointNode,
        evidence_id: str,
    ) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
        all_branches = branches(node, evidence_id)
        weights = [row[1] for row in all_branches]
        draw = rng.random() * sum(weights)
        cumulative = 0.0
        selected_branch = all_branches[-1]
        for branch in all_branches:
            cumulative += branch[1]
            if draw <= cumulative:
                selected_branch = branch
                break
        outcome, _, diagnostic_child, safety_child = selected_branch
        return outcome, diagnostic_child, safety_child

    def response_child(
        node: _JointNode,
        evidence_id: str,
        outcome: tuple[str, ...],
        diagnostic_child: np.ndarray,
        safety_child: np.ndarray,
    ) -> _JointNode:
        positive_child = set(node.positive)
        if all(value not in {"__absent__", "__unknown__"} for value in outcome):
            positive_child.add(evidence_id)
        return _JointNode(
            diagnostic_child,
            safety_child,
            frozenset(set(node.asked) | {evidence_id}),
            frozenset(positive_child),
            node.turn + 1,
        )

    def rollout(node: _JointNode, depth: int) -> float:
        """Complete a simulation without adding further nodes to the tree."""

        nonlocal leaf_evaluations, rollout_steps
        if depth <= 0:
            leaf_evaluations += 1
            return -uncertainty(node)

        commit_value = -uncertainty(node) if commit_allowed(node) else None
        ask_values = {
            action.evidence_id: _expected_myopic_query_value(
                branch_objectives=[
                    (
                        weight,
                        uncertainty(
                            response_child(
                                node,
                                action.evidence_id,
                                outcome,
                                diagnostic_child,
                                safety_child,
                            )
                        ),
                    )
                    for outcome, weight, diagnostic_child, safety_child in branches(
                        node, action.evidence_id
                    )
                ],
                ask_cost=ask_cost,
                discount=discount,
            )
            for action in candidate_actions(node)
        }
        if commit_value is None and not ask_values:
            leaf_evaluations += 1
            return -uncertainty(node)
        key = planning_core.select_greedy_rollout_action(
            commit_value=commit_value,
            ask_values=ask_values,
        )
        if key == "__commit__":
            leaf_evaluations += 1
            assert commit_value is not None
            return float(commit_value)

        outcome, diagnostic_child, safety_child = sample_response(node, key)
        child = response_child(
            node,
            key,
            outcome,
            diagnostic_child,
            safety_child,
        )
        rollout_steps += 1
        return _backup_query_value(
            child_value=rollout(child, depth - 1),
            ask_cost=ask_cost,
            discount=discount,
        )

    def simulate(node: _JointNode, depth: int) -> float:
        """Run selection, one expansion, rollout, and backpropagation."""

        nonlocal leaf_evaluations
        nonlocal response_children_created
        nonlocal max_new_response_children_per_simulation
        path: list[tuple[planning_core.PlanningEdge, str]] = []
        current = node
        remaining = depth
        new_response_children = 0

        while True:
            current.visits += 1
            if remaining <= 0:
                leaf_evaluations += 1
                value = -uncertainty(current)
                break
            expand(current)
            assert current.edges is not None
            key = select(current)
            edge = current.edges[key]
            path.append((edge, key))
            if key == "__commit__":
                assert edge.exact_value is not None
                leaf_evaluations += 1
                value = float(edge.exact_value)
                break

            outcome, diagnostic_child, safety_child = sample_response(current, key)
            assert edge.children is not None
            response_key = repr(outcome)
            child = edge.children.get(response_key)
            if child is None:
                child = response_child(
                    current,
                    key,
                    outcome,
                    diagnostic_child,
                    safety_child,
                )
                edge.children[response_key] = child
                response_children_created += 1
                new_response_children += 1
                value = rollout(child, remaining - 1)
                break
            current = child
            remaining -= 1

        for edge, key in reversed(path):
            edge.visits += 1
            if key == "__commit__":
                assert edge.exact_value is not None
                value = float(edge.exact_value)
                continue
            value = _backup_query_value(
                child_value=value,
                ask_cost=ask_cost,
                discount=discount,
            )
            edge.value_sum += value
        max_new_response_children_per_simulation = max(
            max_new_response_children_per_simulation,
            new_response_children,
        )
        return value

    if search_horizon == 1:
        expand(root)
        values = {"__commit__": -uncertainty(root)}
        for action in candidate_actions(root):
            key = action.evidence_id
            values[key] = expected_gain(root, key) - uncertainty(root) - ask_cost
        return max(values, key=lambda key: (values[key], key))

    for _ in range(simulations):
        simulate(root, search_horizon)
    return planning_core.select_root_action(root.edges)


# CaRDI-A940 (Apache-2.0) — Adapted dual_experiment.py for batched binary search transitions.
