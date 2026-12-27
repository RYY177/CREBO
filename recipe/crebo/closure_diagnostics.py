"""Paired Bellman-closure diagnostics on one frozen rollout batch.

This module is deliberately separate from the training advantage path.  It
builds the same empirical graph as :mod:`recipe.crebo.core_crebo`, evaluates a
set of closure depths on that *same* graph, and returns JSON-serializable
aggregate statistics.  Callers should invoke it only at configured diagnostic
steps; none of the returned values should be written back to the training
batch.

The diagnostics assume ``next_obs`` already uses the same terminal
canonicalization as the CREBO rollout collector.  In particular, baseline
collectors that do not mark failed/timeout terminal transitions must repair a
copy of ``next_obs`` before calling this function.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Iterable

import numpy as np

from . import core_crebo


DEFAULT_DEPTHS = (0, 1, 2, 3, 4, -1)


def _depth_label(depth: int) -> str:
    return "kinf" if int(depth) < 0 else f"k{int(depth)}"


def _stable_id(value: Any) -> str:
    payload = repr(core_crebo.to_hashable(value)).encode("utf-8", errors="replace")
    return hashlib.sha1(payload).hexdigest()[:16]


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _set_ratio(
    metrics: dict[str, float],
    key: str,
    numerator: float,
    denominator: float,
) -> None:
    """Store a ratio together with additive components for run aggregation."""
    metrics[key] = _ratio(numerator, denominator)
    metrics[f"{key}_num"] = float(numerator)
    metrics[f"{key}_den"] = float(denominator)


def _sign(value: float, epsilon: float) -> int:
    if value > epsilon:
        return 1
    if value < -epsilon:
        return -1
    return 0


def _reachable_states(
    start: Any,
    adjacency: dict[Any, set[Any]],
    depth: int,
) -> set[Any]:
    """Return internal states reachable in at most ``depth`` graph edges.

    The start state is included.  ``depth < 0`` means transitive closure.
    """
    visited = {start}
    frontier = {start}
    remaining = int(depth)
    while frontier and (remaining < 0 or remaining > 0):
        next_frontier = set()
        for state in frontier:
            next_frontier.update(adjacency.get(state, ()))
        next_frontier.difference_update(visited)
        if not next_frontier:
            break
        visited.update(next_frontier)
        frontier = next_frontier
        if remaining > 0:
            remaining -= 1
    return visited


def _normalize_depths(depths: Iterable[int]) -> tuple[int, ...]:
    normalized = []
    seen = set()
    for depth in depths:
        depth = int(depth)
        if depth < -1:
            raise ValueError(
                f"diagnostic closure depth must be -1 or non-negative, got {depth}"
            )
        if depth not in seen:
            normalized.append(depth)
            seen.add(depth)
    if 0 not in seen:
        raise ValueError("paired closure diagnostics require depth 0 as baseline")
    if not normalized:
        raise ValueError("paired closure diagnostics require at least one depth")
    return tuple(normalized)


def _build_group_graph(
    group_indices: np.ndarray,
    anchor_obs: np.ndarray,
    next_obs: np.ndarray,
    actions: np.ndarray,
    traj_uids: np.ndarray,
    scores: np.ndarray,
    episode_scores: np.ndarray | None,
    terminal_success: str,
    terminal_failure: str,
) -> dict[str, Any]:
    traj_outcomes, traj_positions, traj_lengths = (
        core_crebo._build_trajectory_context(
            group_indices=group_indices,
            traj_uids=traj_uids,
            scores=scores,
            episode_scores=episode_scores,
        )
    )

    actions_by_state: dict[Any, dict[Any, Counter]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    action_counts_by_state: dict[Any, Counter] = defaultdict(Counter)
    action_sample_indices_by_state: dict[Any, dict[Any, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    state_traj_uids: dict[Any, set[Any]] = defaultdict(set)
    action_traj_uids: dict[tuple[Any, Any], set[Any]] = defaultdict(set)
    states_in_order: list[Any] = []
    seen_states: set[Any] = set()

    def add_state(state: Any) -> None:
        if (
            core_crebo._is_success_state(state, terminal_success)
            or core_crebo._is_failure_state(state, terminal_failure)
            or state == core_crebo.UNKNOWN_STATE
        ):
            return
        if state not in seen_states:
            seen_states.add(state)
            states_in_order.append(state)

    for sample_idx in group_indices:
        sample_idx = int(sample_idx)
        state = core_crebo.to_hashable(anchor_obs[sample_idx])
        action = core_crebo.to_hashable(actions[sample_idx])
        successor = core_crebo.to_hashable(next_obs[sample_idx])
        traj_uid = core_crebo.to_hashable(traj_uids[sample_idx])
        if core_crebo._is_success_state(successor, terminal_success):
            successor = terminal_success
        elif core_crebo._is_failure_state(successor, terminal_failure):
            successor = terminal_failure

        add_state(state)
        add_state(successor)
        actions_by_state[state][action][successor] += 1
        action_counts_by_state[state][action] += 1
        action_sample_indices_by_state[state][action].append(sample_idx)
        state_traj_uids[state].add(traj_uid)
        action_traj_uids[(state, action)].add(traj_uid)

    adjacency: dict[Any, set[Any]] = defaultdict(set)
    internal_states = set(states_in_order)
    for state, state_actions in actions_by_state.items():
        for successor_counts in state_actions.values():
            for successor in successor_counts:
                if successor in internal_states:
                    adjacency[state].add(successor)

    return {
        "states": states_in_order,
        "actions_by_state": actions_by_state,
        "action_counts_by_state": action_counts_by_state,
        "action_sample_indices_by_state": action_sample_indices_by_state,
        "state_traj_uids": state_traj_uids,
        "action_traj_uids": action_traj_uids,
        "adjacency": adjacency,
        "traj_outcomes": traj_outcomes,
        "traj_positions": traj_positions,
        "traj_lengths": traj_lengths,
    }


def _solve_depths(
    graph: dict[str, Any],
    depths: tuple[int, ...],
    traj_uids: np.ndarray,
    alpha: float,
    bellman_gamma: float,
    group_v0: float,
    ridge: float,
    terminal_success: str,
    terminal_failure: str,
) -> dict[str, dict[str, dict[Any, float]]]:
    solutions = {}
    for depth in depths:
        label = _depth_label(depth)
        if depth < 0:
            values, q_values, _, _ = core_crebo._solve_success_values(
                states=graph["states"],
                actions_by_state=graph["actions_by_state"],
                action_counts_by_state=graph["action_counts_by_state"],
                alpha=alpha,
                bellman_gamma=bellman_gamma,
                v0=group_v0,
                ridge=ridge,
                terminal_success=terminal_success,
                terminal_failure=terminal_failure,
            )
        else:
            values, q_values, _, _ = core_crebo._solve_finite_closure_values(
                states=graph["states"],
                actions_by_state=graph["actions_by_state"],
                action_counts_by_state=graph["action_counts_by_state"],
                action_sample_indices_by_state=graph[
                    "action_sample_indices_by_state"
                ],
                traj_uids=traj_uids,
                traj_outcomes=graph["traj_outcomes"],
                traj_positions=graph["traj_positions"],
                traj_lengths=graph["traj_lengths"],
                backup_depth=depth,
                alpha=alpha,
                bellman_gamma=bellman_gamma,
                v0=group_v0,
                terminal_success=terminal_success,
                terminal_failure=terminal_failure,
            )
        solutions[label] = {"v": values, "q": q_values}
    return solutions


def _first_rescue_label(
    action_row: dict[str, Any],
    ordered_rescue_labels: list[str],
    q_epsilon: float,
) -> str:
    if not action_row["local_all_suffixes_fail"]:
        return "not_applicable"
    for label in ordered_rescue_labels:
        if action_row["q"][label] > q_epsilon:
            return label
    return "unrescued"


def _summarize_rows(
    anchor_rows: list[dict[str, Any]],
    action_rows: list[dict[str, Any]],
    labels: list[str],
    q_epsilon: float,
    a_epsilon: float,
    tie_epsilon: float,
) -> tuple[dict[str, float], dict[str, Any]]:
    metrics: dict[str, float] = {}
    action_count = len(action_rows)
    occurrence_count = int(sum(row["count"] for row in action_rows))
    anchor_count = len(anchor_rows)

    local_failure_rows = [
        row for row in action_rows if row["local_all_suffixes_fail"]
    ]
    local_failure_action_count = len(local_failure_rows)
    local_failure_occurrence_count = int(
        sum(row["count"] for row in local_failure_rows)
    )

    shared_anchor_count = sum(row["shared_anchor"] for row in anchor_rows)
    shared_anchor_occurrences = sum(
        row["occurrences"] for row in anchor_rows if row["shared_anchor"]
    )
    spliceable_action_count = sum(row["spliceable"] for row in action_rows)
    spliceable_occurrences = sum(
        row["count"] for row in action_rows if row["spliceable"]
    )
    _set_ratio(
        metrics,
        "structural/shared_anchor_ratio",
        shared_anchor_count,
        anchor_count,
    )
    _set_ratio(
        metrics,
        "structural/shared_anchor_occurrence_ratio",
        shared_anchor_occurrences,
        occurrence_count,
    )
    _set_ratio(
        metrics,
        "structural/spliceable_action_ratio",
        spliceable_action_count,
        action_count,
    )
    _set_ratio(
        metrics,
        "structural/spliceable_occurrence_ratio",
        spliceable_occurrences,
        occurrence_count,
    )

    depth_counts: dict[str, dict[str, int]] = {}
    for label in labels:
        credited_rows = [
            row for row in action_rows if abs(row["a"][label]) > a_epsilon
        ]
        newly_credited_rows = [
            row
            for row in action_rows
            if abs(row["a"]["k0"]) <= a_epsilon
            and abs(row["a"][label]) > a_epsilon
        ]
        credited_anchor_count = sum(
            any(abs(action["a"][label]) > a_epsilon for action in row["actions"])
            for row in anchor_rows
        )
        rescued_rows = [
            row for row in local_failure_rows if row["q"][label] > q_epsilon
        ]
        actionable_rescued_rows = [
            row
            for row in rescued_rows
            if abs(row["a"][label]) > a_epsilon
        ]

        _set_ratio(
            metrics,
            f"{label}/credit_anchor_ratio",
            credited_anchor_count,
            anchor_count,
        )
        _set_ratio(
            metrics,
            f"{label}/credit_action_ratio",
            len(credited_rows),
            action_count,
        )
        _set_ratio(
            metrics,
            f"{label}/credit_occurrence_ratio",
            sum(row["count"] for row in credited_rows),
            occurrence_count,
        )
        _set_ratio(
            metrics,
            f"{label}/new_credit_action_ratio",
            len(newly_credited_rows),
            action_count,
        )
        _set_ratio(
            metrics,
            f"{label}/new_credit_occurrence_ratio",
            sum(row["count"] for row in newly_credited_rows),
            occurrence_count,
        )
        _set_ratio(
            metrics,
            f"{label}/rescue_action_ratio",
            len(rescued_rows),
            local_failure_action_count,
        )
        _set_ratio(
            metrics,
            f"{label}/rescue_occurrence_ratio",
            sum(row["count"] for row in rescued_rows),
            local_failure_occurrence_count,
        )
        _set_ratio(
            metrics,
            f"{label}/actionable_rescue_action_ratio",
            len(actionable_rescued_rows),
            local_failure_action_count,
        )
        _set_ratio(
            metrics,
            f"{label}/actionable_rescue_occurrence_ratio",
            sum(row["count"] for row in actionable_rescued_rows),
            local_failure_occurrence_count,
        )

        top_set_changed_anchors = 0
        tie_broken_anchors = 0
        pair_count = 0
        pair_changed_count = 0
        tie_broken_pair_count = 0
        pair_reversal_count = 0
        for anchor in anchor_rows:
            rows = anchor["actions"]
            q0_max = max(row["q"]["k0"] for row in rows)
            qk_max = max(row["q"][label] for row in rows)
            top0 = {
                row["action_id"]
                for row in rows
                if q0_max - row["q"]["k0"] <= tie_epsilon
            }
            topk = {
                row["action_id"]
                for row in rows
                if qk_max - row["q"][label] <= tie_epsilon
            }
            if top0 != topk:
                top_set_changed_anchors += 1

            anchor_tie_broken = False
            for left, right in combinations(rows, 2):
                sign0 = _sign(
                    left["q"]["k0"] - right["q"]["k0"], tie_epsilon
                )
                signk = _sign(
                    left["q"][label] - right["q"][label], tie_epsilon
                )
                pair_count += 1
                if sign0 != signk:
                    pair_changed_count += 1
                if sign0 == 0 and signk != 0:
                    tie_broken_pair_count += 1
                    anchor_tie_broken = True
                if sign0 != 0 and signk == -sign0:
                    pair_reversal_count += 1
            if anchor_tie_broken:
                tie_broken_anchors += 1

        _set_ratio(
            metrics,
            f"{label}/q_top_set_changed_anchor_ratio",
            top_set_changed_anchors,
            anchor_count,
        )
        _set_ratio(
            metrics,
            f"{label}/q_tie_broken_anchor_ratio",
            tie_broken_anchors,
            anchor_count,
        )
        _set_ratio(
            metrics,
            f"{label}/q_tie_broken_pair_ratio",
            tie_broken_pair_count,
            pair_count,
        )
        _set_ratio(
            metrics,
            f"{label}/q_pairwise_changed_pair_ratio",
            pair_changed_count,
            pair_count,
        )
        _set_ratio(
            metrics,
            f"{label}/q_pairwise_reversal_pair_ratio",
            pair_reversal_count,
            pair_count,
        )

        sign_changed_rows = [
            row
            for row in action_rows
            if _sign(row["a"]["k0"], a_epsilon)
            != _sign(row["a"][label], a_epsilon)
        ]
        strict_flip_rows = [
            row
            for row in action_rows
            if _sign(row["a"]["k0"], a_epsilon)
            * _sign(row["a"][label], a_epsilon)
            == -1
        ]
        _set_ratio(
            metrics,
            f"{label}/a_sign_changed_action_ratio",
            len(sign_changed_rows),
            action_count,
        )
        _set_ratio(
            metrics,
            f"{label}/a_sign_changed_occurrence_ratio",
            sum(row["count"] for row in sign_changed_rows),
            occurrence_count,
        )
        _set_ratio(
            metrics,
            f"{label}/a_strict_sign_flip_action_ratio",
            len(strict_flip_rows),
            action_count,
        )
        _set_ratio(
            metrics,
            f"{label}/a_strict_sign_flip_occurrence_ratio",
            sum(row["count"] for row in strict_flip_rows),
            occurrence_count,
        )

        evidence_fractions = [
            _ratio(
                row["reachable_distinct_trajectories"][label],
                row["group_trajectory_count"],
            )
            for row in anchor_rows
        ]
        evidence_counts = [
            row["reachable_distinct_trajectories"][label]
            for row in anchor_rows
        ]
        anchor_occurrence_weights = [row["occurrences"] for row in anchor_rows]
        base_fractions = [
            _ratio(
                row["reachable_distinct_trajectories"]["k0"],
                row["group_trajectory_count"],
            )
            for row in anchor_rows
        ]
        evidence_expansions = [
            current - base
            for current, base in zip(evidence_fractions, base_fractions)
        ]
        _set_ratio(
            metrics,
            f"{label}/reachable_distinct_traj_fraction_mean",
            float(np.sum(evidence_fractions)),
            len(evidence_fractions),
        )
        _set_ratio(
            metrics,
            f"{label}/reachable_distinct_traj_fraction_occ_weighted_mean",
            float(
                np.sum(
                    np.asarray(evidence_fractions, dtype=np.float64)
                    * np.asarray(anchor_occurrence_weights, dtype=np.float64)
                )
            ),
            float(np.sum(anchor_occurrence_weights)),
        )
        _set_ratio(
            metrics,
            f"{label}/reachable_distinct_traj_count_mean",
            float(np.sum(evidence_counts)),
            len(evidence_counts),
        )
        _set_ratio(
            metrics,
            f"{label}/evidence_expansion_vs_k0_mean",
            float(np.sum(evidence_expansions)),
            len(evidence_expansions),
        )
        centering_residuals = [
            abs(row["solver_centering_residual"][label])
            for row in anchor_rows
        ]
        _set_ratio(
            metrics,
            f"{label}/solver_centering_residual_abs_mean",
            float(np.sum(centering_residuals)),
            len(centering_residuals),
        )
        metrics[f"{label}/solver_centering_residual_abs_max"] = (
            float(np.max(centering_residuals))
            if centering_residuals
            else 0.0
        )

        depth_counts[label] = {
            "credited_anchors": int(credited_anchor_count),
            "credited_actions": int(len(credited_rows)),
            "credited_occurrences": int(
                sum(row["count"] for row in credited_rows)
            ),
            "newly_credited_actions": int(len(newly_credited_rows)),
            "rescued_actions": int(len(rescued_rows)),
            "rescued_occurrences": int(
                sum(row["count"] for row in rescued_rows)
            ),
            "actionable_rescued_actions": int(
                len(actionable_rescued_rows)
            ),
            "actionable_rescued_occurrences": int(
                sum(row["count"] for row in actionable_rescued_rows)
            ),
            "q_changed_pairs": int(pair_changed_count),
            "q_tie_broken_pairs": int(tie_broken_pair_count),
            "a_sign_changed_actions": int(len(sign_changed_rows)),
        }

    counts = {
        "global": {
            "eligible_anchors": int(anchor_count),
            "eligible_actions": int(action_count),
            "eligible_occurrences": int(occurrence_count),
            "local_failure_actions": int(local_failure_action_count),
            "local_failure_occurrences": int(local_failure_occurrence_count),
            "shared_anchors": int(shared_anchor_count),
            "spliceable_actions": int(spliceable_action_count),
        },
        "by_depth": depth_counts,
    }
    return metrics, counts


def compute_paired_closure_diagnostics(
    *,
    anchor_obs: np.ndarray,
    next_obs: np.ndarray,
    actions: np.ndarray,
    index: np.ndarray,
    traj_index: np.ndarray,
    scores: np.ndarray,
    episode_scores: np.ndarray | None = None,
    depths: Iterable[int] = DEFAULT_DEPTHS,
    alpha: float = 0.0,
    bellman_gamma: float = 0.98,
    v0: float | None = None,
    ridge: float = 1e-6,
    terminal_success: str = "success",
    terminal_failure: str = "failure",
    min_anchor_count: int = 2,
    min_action_count: int = 1,
    epsilon: float = 1e-6,
    q_epsilon: float = 1e-8,
    a_epsilon: float = 1e-8,
    tie_epsilon: float = 1e-8,
    save_action_records: bool = False,
    max_action_records: int = 0,
) -> dict[str, Any]:
    """Evaluate several closure depths on exactly the same rollout batch.

    ``scores`` and ``episode_scores`` are one scalar per step occurrence.
    ``episode_scores`` should be the unpenalized terminal success signal when
    available; it is used only to label realized suffixes as successful or
    failed.  The returned dictionary is JSON serializable.
    """
    depths = _normalize_depths(depths)
    labels = [_depth_label(depth) for depth in depths]
    if "k0" not in labels:
        raise AssertionError("normalized diagnostic depths unexpectedly omit k0")
    ordered_rescue_labels = [
        _depth_label(depth)
        for depth in sorted(depth for depth in depths if depth > 0)
    ]
    if -1 in depths:
        ordered_rescue_labels.append("kinf")

    arrays = {
        "anchor_obs": np.asarray(anchor_obs, dtype=object),
        "next_obs": np.asarray(next_obs, dtype=object),
        "actions": np.asarray(actions, dtype=object),
        "index": np.asarray(index, dtype=object),
        "traj_index": np.asarray(traj_index, dtype=object),
        "scores": np.asarray(scores, dtype=np.float64),
    }
    length = len(arrays["anchor_obs"])
    for name, array in arrays.items():
        if len(array) != length:
            raise ValueError(
                f"paired closure diagnostic input {name} has length "
                f"{len(array)}, expected {length}"
            )
    episode_scores_arr = (
        None
        if episode_scores is None
        else np.asarray(episode_scores, dtype=np.float64)
    )
    if episode_scores_arr is not None and len(episode_scores_arr) != length:
        raise ValueError(
            "paired closure diagnostic episode_scores has length "
            f"{len(episode_scores_arr)}, expected {length}"
        )

    group_to_indices: dict[Any, list[int]] = defaultdict(list)
    group_display: dict[Any, str] = {}
    for sample_idx, uid in enumerate(arrays["index"]):
        uid_key = core_crebo.to_hashable(uid)
        group_to_indices[uid_key].append(sample_idx)
        group_display.setdefault(uid_key, _stable_id(uid))

    all_anchor_rows: list[dict[str, Any]] = []
    all_action_rows: list[dict[str, Any]] = []
    group_records: list[dict[str, Any]] = []

    for group_uid, raw_indices in group_to_indices.items():
        group_indices = np.asarray(raw_indices, dtype=np.int64)
        graph = _build_group_graph(
            group_indices=group_indices,
            anchor_obs=arrays["anchor_obs"],
            next_obs=arrays["next_obs"],
            actions=arrays["actions"],
            traj_uids=arrays["traj_index"],
            scores=arrays["scores"],
            episode_scores=episode_scores_arr,
            terminal_success=terminal_success,
            terminal_failure=terminal_failure,
        )
        score_source = (
            episode_scores_arr
            if episode_scores_arr is not None
            else arrays["scores"]
        )
        normalized_group_traj_uids = np.asarray(
            [
                core_crebo.to_hashable(arrays["traj_index"][idx])
                for idx in group_indices
            ],
            dtype=object,
        )
        group_scores = score_source[group_indices]
        group_v0 = (
            core_crebo._estimate_group_prior(
                group_scores,
                normalized_group_traj_uids,
                epsilon,
            )
            if v0 is None
            else float(np.clip(v0, epsilon, 1.0 - epsilon))
        )
        solutions = _solve_depths(
            graph=graph,
            depths=depths,
            traj_uids=arrays["traj_index"],
            alpha=alpha,
            bellman_gamma=bellman_gamma,
            group_v0=group_v0,
            ridge=ridge,
            terminal_success=terminal_success,
            terminal_failure=terminal_failure,
        )

        group_trajectory_ids = {
            core_crebo.to_hashable(arrays["traj_index"][idx])
            for idx in group_indices
        }
        group_trajectory_count = len(group_trajectory_ids)
        group_anchor_rows: list[dict[str, Any]] = []
        group_action_rows: list[dict[str, Any]] = []

        for state, action_counts in graph["action_counts_by_state"].items():
            eligible_actions = [
                action
                for action, count in action_counts.items()
                if int(count) >= int(min_action_count)
            ]
            total_count = int(sum(action_counts.values()))
            if (
                len(eligible_actions) < 2
                or total_count < int(min_anchor_count)
            ):
                continue

            reachable_distinct_trajectories = {}
            for depth, label in zip(depths, labels):
                reachable = _reachable_states(
                    state, graph["adjacency"], int(depth)
                )
                contributors = set()
                for reachable_state in reachable:
                    contributors.update(
                        graph["state_traj_uids"].get(reachable_state, ())
                    )
                reachable_distinct_trajectories[label] = len(contributors)

            anchor_row = {
                "uid": group_display[group_uid],
                "state_id": _stable_id(state),
                "occurrences": total_count,
                "group_trajectory_count": group_trajectory_count,
                "state_distinct_trajectories": len(
                    graph["state_traj_uids"].get(state, ())
                ),
                "reachable_distinct_trajectories": (
                    reachable_distinct_trajectories
                ),
                "shared_anchor": (
                    len(graph["state_traj_uids"].get(state, ())) >= 2
                ),
                "solver_centering_residual": {},
                "actions": [],
            }

            behavior_values = {}
            for label in labels:
                behavior_values[label] = _ratio(
                    sum(
                        int(count)
                        * float(
                            solutions[label]["q"].get(
                                (state, candidate_action), 0.0
                            )
                        )
                        for candidate_action, count in action_counts.items()
                    ),
                    total_count,
                )
                anchor_row["solver_centering_residual"][label] = float(
                    behavior_values[label]
                    - solutions[label]["v"].get(state, group_v0)
                )

            for action in eligible_actions:
                action_key = (state, action)
                count = int(action_counts[action])
                sample_indices = graph["action_sample_indices_by_state"][
                    state
                ][action]
                local_all_suffixes_fail = all(
                    graph["traj_outcomes"].get(
                        core_crebo.to_hashable(arrays["traj_index"][sample_idx]),
                        0.0,
                    )
                    <= 0.0
                    for sample_idx in sample_indices
                )
                q_by_depth = {
                    label: float(
                        solutions[label]["q"].get(action_key, 0.0)
                    )
                    for label in labels
                }
                a_by_depth = {
                    label: float(
                        q_by_depth[label]
                        - behavior_values[label]
                    )
                    for label in labels
                }
                action_trajs = graph["action_traj_uids"].get(action_key, set())
                # A continuation can be joined not only at the immediate
                # successor but at any downstream shared anchor.  Every edge
                # still has to be observed; this is only a structural
                # reachability diagnostic.
                downstream_states = set()
                for successor in graph["actions_by_state"][state][action]:
                    if successor not in graph["state_traj_uids"]:
                        continue
                    downstream_states.update(
                        _reachable_states(
                            successor, graph["adjacency"], depth=-1
                        )
                    )
                downstream_trajs = set()
                for downstream_state in downstream_states:
                    downstream_trajs.update(
                        graph["state_traj_uids"].get(
                            downstream_state, ()
                        )
                    )
                spliceable = bool(downstream_trajs - set(action_trajs))

                action_row = {
                    "uid": group_display[group_uid],
                    "state_id": anchor_row["state_id"],
                    "action_id": _stable_id(action),
                    "count": count,
                    "local_all_suffixes_fail": bool(
                        local_all_suffixes_fail
                    ),
                    "q": q_by_depth,
                    "a": a_by_depth,
                    "solver_a": {
                        label: float(
                            q_by_depth[label]
                            - solutions[label]["v"].get(state, group_v0)
                        )
                        for label in labels
                    },
                    "spliceable": bool(spliceable),
                    "state_distinct_trajectories": anchor_row[
                        "state_distinct_trajectories"
                    ],
                    "group_trajectory_count": group_trajectory_count,
                    "reachable_distinct_trajectories": (
                        reachable_distinct_trajectories
                    ),
                }
                action_row["first_rescue_depth"] = _first_rescue_label(
                    action_row=action_row,
                    ordered_rescue_labels=ordered_rescue_labels,
                    q_epsilon=q_epsilon,
                )
                anchor_row["actions"].append(action_row)
                group_action_rows.append(action_row)
            group_anchor_rows.append(anchor_row)

        group_metrics, group_counts = _summarize_rows(
            anchor_rows=group_anchor_rows,
            action_rows=group_action_rows,
            labels=labels,
            q_epsilon=q_epsilon,
            a_epsilon=a_epsilon,
            tie_epsilon=tie_epsilon,
        )
        depth_metrics = {}
        for label in labels:
            prefix = f"{label}/"
            depth_metrics[label] = {
                key[len(prefix) :]: value
                for key, value in group_metrics.items()
                if key.startswith(prefix)
            }
        group_records.append(
            {
                "uid": group_display[group_uid],
                "num_trajectories": int(group_trajectory_count),
                "num_eligible_anchors": group_counts["global"][
                    "eligible_anchors"
                ],
                "num_eligible_actions": group_counts["global"][
                    "eligible_actions"
                ],
                "num_eligible_occurrences": group_counts["global"][
                    "eligible_occurrences"
                ],
                "shared_anchor_count": group_counts["global"][
                    "shared_anchors"
                ],
                "spliceable_action_count": group_counts["global"][
                    "spliceable_actions"
                ],
                "structural_metrics": {
                    key[len("structural/") :]: value
                    for key, value in group_metrics.items()
                    if key.startswith("structural/")
                },
                "depth_metrics": depth_metrics,
            }
        )
        all_anchor_rows.extend(group_anchor_rows)
        all_action_rows.extend(group_action_rows)

    summary_metrics, counts = _summarize_rows(
        anchor_rows=all_anchor_rows,
        action_rows=all_action_rows,
        labels=labels,
        q_epsilon=q_epsilon,
        a_epsilon=a_epsilon,
        tie_epsilon=tie_epsilon,
    )
    metrics = {
        f"crebo/paired/{key}": float(value)
        for key, value in summary_metrics.items()
    }

    histogram_labels = list(ordered_rescue_labels) + ["unrescued"]
    action_histogram = {label: 0 for label in histogram_labels}
    occurrence_histogram = {label: 0 for label in histogram_labels}
    for row in all_action_rows:
        rescue_label = row["first_rescue_depth"]
        if rescue_label not in action_histogram:
            continue
        action_histogram[rescue_label] += 1
        occurrence_histogram[rescue_label] += int(row["count"])

    action_records = []
    if save_action_records:
        # Never keep the first N rows: graph insertion order would systematically
        # favor early tasks/states.  Stable hash ranking gives a deterministic,
        # approximately uniform action-edge sample for the descriptive scatter
        # plot while all paper ratios above continue to use the full batch.
        records_to_save = sorted(
            all_action_rows,
            key=lambda row: _stable_id(
                (
                    row.get("uid"),
                    row.get("state_id"),
                    row.get("action_id"),
                )
            ),
        )
        if int(max_action_records) > 0:
            records_to_save = records_to_save[: int(max_action_records)]
        for row in records_to_save:
            action_records.append(dict(row))

    return {
        "schema_version": 1,
        "diagnostic_only": True,
        "depths": labels,
        "config": {
            "alpha": float(alpha),
            "bellman_gamma": float(bellman_gamma),
            "ridge": float(ridge),
            "min_anchor_count": int(min_anchor_count),
            "min_action_count": int(min_action_count),
            "q_epsilon": float(q_epsilon),
            "a_epsilon": float(a_epsilon),
            "tie_epsilon": float(tie_epsilon),
            "advantage_definition": "q_minus_empirical_behavior_mean_q",
            "finite_depth_uses_ridge": False,
            "fixed_point_uses_ridge": bool(ridge > 0.0),
        },
        "metrics": metrics,
        "counts": counts,
        "first_rescue_depth_hist": {
            "action": action_histogram,
            "occurrence": occurrence_histogram,
        },
        "group_records": group_records,
        "action_records": action_records,
        "action_record_sampling": (
            "deterministic_hash_top_k" if save_action_records else "disabled"
        ),
        "action_record_total": int(len(all_action_rows)),
        "action_record_saved": int(len(action_records)),
        "action_records_truncated": bool(
            save_action_records
            and int(max_action_records) > 0
            and len(all_action_rows) > int(max_action_records)
        ),
    }
