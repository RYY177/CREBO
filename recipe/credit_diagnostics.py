"""Read-only rollout/credit diagnostics shared by agentic-RL estimators.

The functions in this module never mutate a ``DataProto`` and never feed values
back into policy optimization.  They operate on numpy-like arrays so the same
diagnostic hook can be used by GRPO, GiGPO, GraphGPO, and CREBO/Ours.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = "credit_diag.v1"


def to_hashable(value: Any) -> Any:
    """Convert nested numpy/Python values into stable hashable objects."""
    if isinstance(value, (str, bytes, bool, int, float, type(None))):
        return value
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            return (
                "ndarray",
                tuple(array.shape),
                array.dtype.str,
                tuple(to_hashable(item) for item in array.flat),
            )
        return ("ndarray", tuple(array.shape), array.dtype.str, array.tobytes())
    if isinstance(value, (list, tuple)):
        return tuple(to_hashable(item) for item in value)
    if isinstance(value, dict):
        return tuple(
            sorted((to_hashable(key), to_hashable(item)) for key, item in value.items())
        )
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def stable_id(value: Any) -> str:
    """Return a compact deterministic identifier without persisting raw text."""
    payload = repr(to_hashable(value)).encode("utf-8", errors="replace")
    return hashlib.sha1(payload).hexdigest()[:16]


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "float"):
        value = value.float()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def response_scalar(advantages: Any, response_mask: Any) -> np.ndarray:
    """Reduce a token-broadcast advantage to one scalar per environment step."""
    advantage_array = _to_numpy(advantages).astype(np.float64, copy=False)
    mask_array = _to_numpy(response_mask).astype(np.float64, copy=False)
    if advantage_array.shape != mask_array.shape:
        raise ValueError(
            "advantages and response_mask must have the same shape, got "
            f"{advantage_array.shape} and {mask_array.shape}"
        )
    if advantage_array.ndim != 2:
        raise ValueError(
            f"expected two-dimensional token tensors, got {advantage_array.ndim}D"
        )
    denominators = mask_array.sum(axis=-1)
    numerators = (advantage_array * mask_array).sum(axis=-1)
    return np.divide(
        numerators,
        denominators,
        out=np.zeros_like(numerators, dtype=np.float64),
        where=denominators > 0,
    )


def _entropy_from_counts(counts: Iterable[int]) -> float:
    values = np.asarray(list(counts), dtype=np.float64)
    total = float(values.sum())
    if total <= 0.0:
        return 0.0
    probabilities = values / total
    probabilities = probabilities[probabilities > 0.0]
    return float(-(probabilities * np.log(probabilities)).sum())


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(array.mean()) if array.size else 0.0


def _median(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(np.median(array)) if array.size else 0.0


def _trajectory_context(
    task_uids: np.ndarray,
    traj_uids: np.ndarray,
    episode_rewards: np.ndarray,
) -> tuple[dict[tuple[Any, Any], list[int]], dict[tuple[Any, Any], bool]]:
    trajectory_indices: dict[tuple[Any, Any], list[int]] = defaultdict(list)
    for index, (task_uid, traj_uid) in enumerate(zip(task_uids, traj_uids)):
        trajectory_indices[(to_hashable(task_uid), to_hashable(traj_uid))].append(index)

    trajectory_success: dict[tuple[Any, Any], bool] = {}
    for key, indices in trajectory_indices.items():
        trajectory_success[key] = bool(
            np.max(np.asarray(episode_rewards[indices], dtype=np.float64)) > 0.0
        )
    return trajectory_indices, trajectory_success


def _canonical_successor(
    index: int,
    task_uid: Any,
    traj_uid: Any,
    next_observation: Any,
    trajectory_indices: dict[tuple[Any, Any], list[int]],
    trajectory_success: dict[tuple[Any, Any], bool],
    terminal_success: str,
    terminal_failure: str,
) -> Any:
    key = (to_hashable(task_uid), to_hashable(traj_uid))
    if index == trajectory_indices[key][-1]:
        return terminal_success if trajectory_success[key] else terminal_failure
    successor = to_hashable(next_observation)
    if successor == to_hashable(terminal_success):
        return terminal_success
    if successor == to_hashable(terminal_failure):
        return terminal_failure
    return successor


def _reachable_states(
    start: Any,
    adjacency: dict[Any, set[Any]],
    max_depth: int,
    terminal_states: set[Any],
) -> set[Any]:
    reached = {start}
    queue: deque[tuple[Any, int]] = deque([(start, 0)])
    while queue:
        state, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for successor in adjacency.get(state, set()):
            if successor in terminal_states or successor in reached:
                continue
            reached.add(successor)
            queue.append((successor, depth + 1))
    return reached


def _states_reaching_success(
    adjacency: dict[Any, set[Any]],
    terminal_success: Any,
) -> set[Any]:
    reverse: dict[Any, set[Any]] = defaultdict(set)
    for state, successors in adjacency.items():
        for successor in successors:
            reverse[successor].add(state)
    reachable: set[Any] = set()
    queue: deque[Any] = deque([terminal_success])
    seen = {terminal_success}
    while queue:
        state = queue.popleft()
        for predecessor in reverse.get(state, set()):
            if predecessor in seen:
                continue
            seen.add(predecessor)
            reachable.add(predecessor)
            queue.append(predecessor)
    return reachable


def _group_diagnostics(
    *,
    group_uid: Any,
    indices: np.ndarray,
    task_uids: np.ndarray,
    traj_uids: np.ndarray,
    anchor_obs: np.ndarray,
    next_obs: np.ndarray,
    actions: np.ndarray,
    episode_rewards: np.ndarray,
    credit_scalars: np.ndarray,
    trajectory_indices: dict[tuple[Any, Any], list[int]],
    trajectory_success: dict[tuple[Any, Any], bool],
    evidence_depths: tuple[int, ...],
    credit_epsilon: float,
    min_anchor_count: int,
    min_action_count: int,
    terminal_success: str,
    terminal_failure: str,
) -> dict[str, Any]:
    state_occurrences: Counter[Any] = Counter()
    state_trajectories: dict[Any, set[Any]] = defaultdict(set)
    state_actions: dict[Any, Counter[Any]] = defaultdict(Counter)
    state_action_trajectories: dict[tuple[Any, Any], set[Any]] = defaultdict(set)
    state_action_successors: dict[tuple[Any, Any], Counter[Any]] = defaultdict(Counter)
    state_action_success_flags: dict[tuple[Any, Any], list[bool]] = defaultdict(list)
    state_action_credit: dict[tuple[Any, Any], list[float]] = defaultdict(list)
    adjacency: dict[Any, set[Any]] = defaultdict(set)
    graph_states: set[Any] = set()

    terminal_states = {terminal_success, terminal_failure}
    for index in indices:
        state = to_hashable(anchor_obs[index])
        action = to_hashable(actions[index])
        traj_uid = to_hashable(traj_uids[index])
        successor = _canonical_successor(
            int(index),
            task_uids[index],
            traj_uids[index],
            next_obs[index],
            trajectory_indices,
            trajectory_success,
            terminal_success,
            terminal_failure,
        )
        trajectory_key = (to_hashable(task_uids[index]), traj_uid)

        state_occurrences[state] += 1
        state_trajectories[state].add(traj_uid)
        state_actions[state][action] += 1
        state_action_trajectories[(state, action)].add(traj_uid)
        state_action_successors[(state, action)][successor] += 1
        state_action_success_flags[(state, action)].append(
            trajectory_success[trajectory_key]
        )
        state_action_credit[(state, action)].append(float(credit_scalars[index]))
        adjacency[state].add(successor)
        graph_states.add(state)
        if successor not in terminal_states:
            graph_states.add(successor)

    anchor_states = list(state_occurrences)
    group_trajectory_keys = {
        (to_hashable(task_uids[index]), to_hashable(traj_uids[index]))
        for index in indices
    }
    trajectory_count = len(group_trajectory_keys)
    successful_trajectory_count = sum(
        bool(trajectory_success[key]) for key in group_trajectory_keys
    )
    trajectory_lengths = [
        len(trajectory_indices[key]) for key in group_trajectory_keys
    ]
    occurrence_count = int(len(indices))
    shared_states = {
        state for state in anchor_states if len(state_trajectories[state]) >= 2
    }
    multi_action_states = {
        state
        for state in anchor_states
        if sum(count >= min_action_count for count in state_actions[state].values()) >= 2
        and state_occurrences[state] >= min_anchor_count
    }
    shared_multi_action_states = shared_states & multi_action_states

    anchor_denominator = len(anchor_states)
    shared_occurrences = sum(state_occurrences[state] for state in shared_states)
    multi_action_occurrences = sum(
        state_occurrences[state] for state in multi_action_states
    )
    shared_multi_action_occurrences = sum(
        state_occurrences[state] for state in shared_multi_action_states
    )

    action_entropies = [
        _entropy_from_counts(state_actions[state].values()) for state in anchor_states
    ]
    successor_entropies = [
        _entropy_from_counts(successor_counts.values())
        for successor_counts in state_action_successors.values()
    ]
    successor_entropy_occurrence_weighted = _safe_ratio(
        sum(
            sum(successor_counts.values())
            * _entropy_from_counts(successor_counts.values())
            for successor_counts in state_action_successors.values()
        ),
        occurrence_count,
    )

    credit_nonzero = np.abs(credit_scalars[indices]) > credit_epsilon
    credit_positive = credit_scalars[indices] > credit_epsilon
    credit_negative = credit_scalars[indices] < -credit_epsilon

    active_actionable_states = 0
    for state in multi_action_states:
        action_values = [
            _mean(state_action_credit[(state, action)])
            for action, count in state_actions[state].items()
            if count >= min_action_count
        ]
        if action_values and max(action_values) - min(action_values) > credit_epsilon:
            active_actionable_states += 1

    success_state_reachability = _states_reaching_success(adjacency, terminal_success)
    reachable_success_occurrences = sum(
        state_occurrences[state]
        for state in anchor_states
        if state in success_state_reachability
    )

    rescue_candidate_actions = 0
    rescue_candidate_occurrences = 0
    failed_suffix_actions = 0
    failed_suffix_occurrences = 0
    for state_action, success_flags in state_action_success_flags.items():
        count = int(sum(state_action_successors[state_action].values()))
        if any(success_flags):
            continue
        failed_suffix_actions += 1
        failed_suffix_occurrences += count
        successors = state_action_successors[state_action]
        if any(
            successor == terminal_success or successor in success_state_reachability
            for successor in successors
        ):
            rescue_candidate_actions += 1
            rescue_candidate_occurrences += count

    metrics: dict[str, float] = {
        "common/group/trajectory_count": float(trajectory_count),
        "common/group/successful_trajectory_count": float(
            successful_trajectory_count
        ),
        "common/group/success_rate_traj": _safe_ratio(
            successful_trajectory_count, trajectory_count
        ),
        "common/group/episode_length_mean": _mean(trajectory_lengths),
        "common/group/occurrence_count": float(occurrence_count),
        "common/graph/anchor_state_count": float(len(anchor_states)),
        "common/graph/state_count": float(len(graph_states)),
        "common/graph/action_edge_count": float(len(state_action_successors)),
        "common/graph/transition_edge_count": float(
            sum(len(counts) for counts in state_action_successors.values())
        ),
        "common/graph/shared_anchor_count": float(len(shared_states)),
        "common/graph/shared_anchor_occurrence_count": float(shared_occurrences),
        "common/graph/multi_action_anchor_count": float(len(multi_action_states)),
        "common/graph/multi_action_occurrence_count": float(
            multi_action_occurrences
        ),
        "common/graph/shared_multi_action_anchor_count": float(
            len(shared_multi_action_states)
        ),
        "common/graph/shared_multi_action_occurrence_count": float(
            shared_multi_action_occurrences
        ),
        "common/graph/shared_anchor_ratio": _safe_ratio(
            len(shared_states), anchor_denominator
        ),
        "common/graph/shared_anchor_occurrence_ratio": _safe_ratio(
            shared_occurrences, occurrence_count
        ),
        "common/graph/multi_action_anchor_ratio": _safe_ratio(
            len(multi_action_states), anchor_denominator
        ),
        "common/graph/multi_action_occurrence_ratio": _safe_ratio(
            multi_action_occurrences, occurrence_count
        ),
        "common/graph/shared_multi_action_anchor_ratio": _safe_ratio(
            len(shared_multi_action_states), anchor_denominator
        ),
        "common/graph/shared_multi_action_occurrence_ratio": _safe_ratio(
            shared_multi_action_occurrences, occurrence_count
        ),
        "common/graph/distinct_trajectories_per_anchor_mean": _mean(
            len(state_trajectories[state]) for state in anchor_states
        ),
        "common/graph/distinct_trajectories_per_anchor_median": _median(
            len(state_trajectories[state]) for state in anchor_states
        ),
        "common/graph/action_entropy_mean": _mean(action_entropies),
        "common/graph/successor_entropy_mean": _mean(successor_entropies),
        "common/graph/successor_entropy_occurrence_weighted": float(
            successor_entropy_occurrence_weighted
        ),
        "common/graph/success_reachable_anchor_ratio": _safe_ratio(
            len(success_state_reachability & set(anchor_states)), anchor_denominator
        ),
        "common/graph/success_reachable_occurrence_ratio": _safe_ratio(
            reachable_success_occurrences, occurrence_count
        ),
        "common/graph/success_reachable_anchor_count": float(
            len(success_state_reachability & set(anchor_states))
        ),
        "common/graph/success_reachable_occurrence_count": float(
            reachable_success_occurrences
        ),
        "common/graph/failed_suffix_action_count": float(failed_suffix_actions),
        "common/graph/failed_suffix_occurrence_count": float(
            failed_suffix_occurrences
        ),
        "common/graph/closure_rescue_candidate_action_count": float(
            rescue_candidate_actions
        ),
        "common/graph/closure_rescue_candidate_occurrence_count": float(
            rescue_candidate_occurrences
        ),
        "common/graph/closure_rescue_candidate_action_ratio": _safe_ratio(
            rescue_candidate_actions, failed_suffix_actions
        ),
        "common/graph/closure_rescue_candidate_occurrence_ratio": _safe_ratio(
            rescue_candidate_occurrences, failed_suffix_occurrences
        ),
        "common/native_final_credit/nonzero_occurrence_ratio": float(
            np.mean(credit_nonzero)
        )
        if credit_nonzero.size
        else 0.0,
        "common/native_final_credit/nonzero_occurrence_count": float(
            np.sum(credit_nonzero)
        ),
        "common/native_final_credit/positive_occurrence_ratio": float(
            np.mean(credit_positive)
        )
        if credit_positive.size
        else 0.0,
        "common/native_final_credit/positive_occurrence_count": float(
            np.sum(credit_positive)
        ),
        "common/native_final_credit/negative_occurrence_ratio": float(
            np.mean(credit_negative)
        )
        if credit_negative.size
        else 0.0,
        "common/native_final_credit/negative_occurrence_count": float(
            np.sum(credit_negative)
        ),
        "common/native_final_credit/abs_mean": float(
            np.mean(np.abs(credit_scalars[indices]))
        )
        if occurrence_count
        else 0.0,
        "common/native_final_credit/std": float(np.std(credit_scalars[indices]))
        if occurrence_count
        else 0.0,
        "common/native_final_credit/active_actionable_anchor_ratio": _safe_ratio(
            active_actionable_states, len(multi_action_states)
        ),
        "common/native_final_credit/active_actionable_anchor_count": float(
            active_actionable_states
        ),
    }

    for depth in evidence_depths:
        anchor_fractions = []
        occurrence_numerator = 0.0
        for state in anchor_states:
            reached = _reachable_states(
                state,
                adjacency,
                max_depth=depth,
                terminal_states=terminal_states,
            )
            contributing_trajectories: set[Any] = set()
            for reached_state in reached:
                contributing_trajectories.update(
                    state_trajectories.get(reached_state, set())
                )
            fraction = _safe_ratio(len(contributing_trajectories), trajectory_count)
            anchor_fractions.append(fraction)
            occurrence_numerator += state_occurrences[state] * fraction
        metrics[
            f"common/evidence/depth_{depth}/reachable_rollout_fraction_anchor_mean"
        ] = _mean(anchor_fractions)
        metrics[
            f"common/evidence/depth_{depth}/reachable_rollout_fraction_anchor_sum"
        ] = float(sum(anchor_fractions))
        metrics[
            f"common/evidence/depth_{depth}/reachable_rollout_fraction_occurrence_weighted"
        ] = _safe_ratio(occurrence_numerator, occurrence_count)
        metrics[
            f"common/evidence/depth_{depth}/reachable_rollout_fraction_occurrence_numerator"
        ] = float(occurrence_numerator)

    return {
        "uid": stable_id(group_uid),
        "metrics": metrics,
    }


def compute_common_credit_diagnostics(
    *,
    task_uids: Any,
    traj_uids: Any,
    anchor_obs: Any,
    next_obs: Any,
    actions: Any,
    episode_rewards: Any,
    advantages: Any,
    response_mask: Any,
    evidence_depths: Iterable[int] = (0, 1, 2, 3, 4),
    credit_epsilon: float = 1e-4,
    min_anchor_count: int = 2,
    min_action_count: int = 1,
    terminal_success: str = "success",
    terminal_failure: str = "failure",
) -> dict[str, Any]:
    """Compute method-agnostic graph structure and final-credit diagnostics."""
    task_uid_array = np.asarray(task_uids, dtype=object)
    traj_uid_array = np.asarray(traj_uids, dtype=object)
    anchor_array = np.asarray(anchor_obs, dtype=object)
    next_array = np.asarray(next_obs, dtype=object)
    action_array = np.asarray(actions, dtype=object)
    episode_reward_array = np.asarray(episode_rewards, dtype=np.float64)
    credit_scalars = response_scalar(advantages, response_mask)
    n = len(task_uid_array)
    arrays = (
        traj_uid_array,
        anchor_array,
        next_array,
        action_array,
        episode_reward_array,
        credit_scalars,
    )
    if any(len(array) != n for array in arrays):
        raise ValueError("all rollout diagnostic arrays must have the same length")

    depths = tuple(sorted({int(depth) for depth in evidence_depths if int(depth) >= 0}))
    trajectory_indices, trajectory_success = _trajectory_context(
        task_uid_array,
        traj_uid_array,
        episode_reward_array,
    )
    group_records = []
    for group_uid in dict.fromkeys(to_hashable(uid) for uid in task_uid_array):
        indices = np.asarray(
            [
                index
                for index, uid in enumerate(task_uid_array)
                if to_hashable(uid) == group_uid
            ],
            dtype=np.int64,
        )
        group_records.append(
            _group_diagnostics(
                group_uid=group_uid,
                indices=indices,
                task_uids=task_uid_array,
                traj_uids=traj_uid_array,
                anchor_obs=anchor_array,
                next_obs=next_array,
                actions=action_array,
                episode_rewards=episode_reward_array,
                credit_scalars=credit_scalars,
                trajectory_indices=trajectory_indices,
                trajectory_success=trajectory_success,
                evidence_depths=depths,
                credit_epsilon=float(credit_epsilon),
                min_anchor_count=int(min_anchor_count),
                min_action_count=int(min_action_count),
                terminal_success=terminal_success,
                terminal_failure=terminal_failure,
            )
        )

    all_metric_keys = sorted(
        {
            key
            for record in group_records
            for key in record.get("metrics", {})
        }
    )
    metrics = {
        key: _mean(
            record["metrics"][key]
            for record in group_records
            if key in record.get("metrics", {})
        )
        for key in all_metric_keys
    }
    metrics["common/group/count"] = float(len(group_records))
    trajectory_count = sum(
        record["metrics"]["common/group/trajectory_count"]
        for record in group_records
    )
    successful_trajectory_count = sum(
        record["metrics"]["common/group/successful_trajectory_count"]
        for record in group_records
    )
    occurrence_count = sum(
        record["metrics"]["common/group/occurrence_count"]
        for record in group_records
    )
    episode_length_numerator = sum(
        record["metrics"]["common/group/episode_length_mean"]
        * record["metrics"]["common/group/trajectory_count"]
        for record in group_records
    )
    metrics.update(
        {
            "common/batch/trajectory_count": float(trajectory_count),
            "common/batch/successful_trajectory_count": float(
                successful_trajectory_count
            ),
            "common/batch/success_rate_traj": _safe_ratio(
                successful_trajectory_count, trajectory_count
            ),
            "common/batch/occurrence_count": float(occurrence_count),
            "common/batch/episode_length_mean": _safe_ratio(
                episode_length_numerator, trajectory_count
            ),
        }
    )
    # The existing common/graph fields above are macro averages over task
    # groups. Pool occurrence counts separately so coverage gives every
    # collected step equal weight when trajectories/groups differ in length.
    # Reuse the group predicates: sharing requires distinct trajectories,
    # while multi-action eligibility retains the configured count thresholds.
    for batch_name, group_name in (
        ("shared_anchor", "shared_anchor_occurrence_count"),
        ("multi_action_anchor", "multi_action_occurrence_count"),
        ("shared_multi_action_anchor", "shared_multi_action_occurrence_count"),
    ):
        matched_occurrences = sum(
            record["metrics"][f"common/graph/{group_name}"]
            for record in group_records
        )
        metrics[f"common/batch/{batch_name}_occurrence_count"] = float(
            matched_occurrences
        )
        metrics[f"common/batch/{batch_name}_coverage_occurrence"] = _safe_ratio(
            matched_occurrences, occurrence_count
        )
    return {
        "metrics": metrics,
        "groups": group_records,
    }


def canonicalize_terminal_successors(
    *,
    task_uids: Any,
    traj_uids: Any,
    next_obs: Any,
    episode_rewards: Any,
    terminal_success: str = "success",
    terminal_failure: str = "failure",
) -> np.ndarray:
    """Return a copy whose final edge in every trajectory ends at success/failure.

    GraphGPO's collector historically rewrites successful terminal edges only,
    whereas CREBO rewrites both outcomes.  The diagnostic graph uses this copied,
    method-independent convention without changing either collector's batch.
    """
    task_uid_array = np.asarray(task_uids, dtype=object)
    traj_uid_array = np.asarray(traj_uids, dtype=object)
    successor_array = np.asarray(next_obs, dtype=object)
    episode_reward_array = np.asarray(episode_rewards, dtype=np.float64)
    n = len(task_uid_array)
    if any(
        len(array) != n
        for array in (traj_uid_array, successor_array, episode_reward_array)
    ):
        raise ValueError("terminal canonicalization arrays must have equal lengths")
    trajectory_indices, trajectory_success = _trajectory_context(
        task_uid_array,
        traj_uid_array,
        episode_reward_array,
    )
    canonical = successor_array.copy()
    for index in range(n):
        canonical[index] = _canonical_successor(
            index,
            task_uid_array[index],
            traj_uid_array[index],
            successor_array[index],
            trajectory_indices,
            trajectory_success,
            terminal_success,
            terminal_failure,
        )
    return canonical


def compute_training_batch_diagnostics(
    *,
    data: Any,
    config: Any,
    closure_defaults: Any | None = None,
) -> dict[str, Any]:
    """Compute the unified common and paired-closure payload for one batch.

    ``config`` is the shared ``algorithm.analysis_diagnostics`` block.
    ``closure_defaults`` is normally ``algorithm.crebo`` for Ours and ``None``
    for baselines.  Values under ``config.paired_closure`` take precedence.
    """
    closure_defaults = closure_defaults or {}
    action_key = config.get("action_key", "text_actions")
    required_non_tensor = (
        "uid",
        "traj_uid",
        "anchor_obs",
        "next_obs",
        action_key,
        "episode_rewards",
    )
    missing_non_tensor = [
        key for key in required_non_tensor if key not in data.non_tensor_batch
    ]
    if missing_non_tensor:
        raise KeyError(
            "credit diagnostics require non-tensor fields "
            + ", ".join(missing_non_tensor)
        )
    for key in ("advantages", "response_mask", "token_level_rewards"):
        if key not in data.batch:
            raise KeyError(f"credit diagnostics require batch['{key}']")

    terminal_success = str(
        config.get(
            "terminal_success",
            closure_defaults.get("terminal_success", "success"),
        )
    )
    terminal_failure = str(
        config.get(
            "terminal_failure",
            closure_defaults.get("terminal_failure", "failure"),
        )
    )
    canonical_next_obs = canonicalize_terminal_successors(
        task_uids=data.non_tensor_batch["uid"],
        traj_uids=data.non_tensor_batch["traj_uid"],
        next_obs=data.non_tensor_batch["next_obs"],
        episode_rewards=data.non_tensor_batch["episode_rewards"],
        terminal_success=terminal_success,
        terminal_failure=terminal_failure,
    )

    common = compute_common_credit_diagnostics(
        task_uids=data.non_tensor_batch["uid"],
        traj_uids=data.non_tensor_batch["traj_uid"],
        anchor_obs=data.non_tensor_batch["anchor_obs"],
        next_obs=canonical_next_obs,
        actions=data.non_tensor_batch[action_key],
        episode_rewards=data.non_tensor_batch["episode_rewards"],
        advantages=data.batch["advantages"],
        response_mask=data.batch["response_mask"],
        evidence_depths=config.get("evidence_depths", (0, 1, 2, 3, 4)),
        credit_epsilon=float(config.get("credit_epsilon", 1e-4)),
        min_anchor_count=int(
            config.get(
                "min_anchor_count",
                closure_defaults.get("min_anchor_count", 2),
            )
        ),
        min_action_count=int(
            config.get(
                "min_action_count",
                closure_defaults.get("min_action_count", 1),
            )
        ),
        terminal_success=terminal_success,
        terminal_failure=terminal_failure,
    )
    if "is_action_valid" in data.non_tensor_batch:
        valid_mask = np.asarray(
            data.non_tensor_batch["is_action_valid"], dtype=bool
        ).reshape(-1)
        expected = len(data.non_tensor_batch["uid"])
        if len(valid_mask) != expected:
            raise ValueError(
                "credit diagnostics require is_action_valid to have one value "
                f"per occurrence, got {len(valid_mask)} for {expected}"
            )
        common["metrics"]["common/batch/valid_action_ratio"] = (
            float(np.mean(valid_mask)) if valid_mask.size else 0.0
        )
        common["metrics"]["common/batch/valid_action_count"] = float(
            np.sum(valid_mask)
        )
        common["metrics"]["common/batch/invalid_action_count"] = float(
            np.sum(~valid_mask)
        )
        if np.any(valid_mask):
            valid_common = compute_common_credit_diagnostics(
                task_uids=np.asarray(
                    data.non_tensor_batch["uid"], dtype=object
                )[valid_mask],
                traj_uids=np.asarray(
                    data.non_tensor_batch["traj_uid"], dtype=object
                )[valid_mask],
                anchor_obs=np.asarray(
                    data.non_tensor_batch["anchor_obs"], dtype=object
                )[valid_mask],
                next_obs=canonical_next_obs[valid_mask],
                actions=np.asarray(
                    data.non_tensor_batch[action_key], dtype=object
                )[valid_mask],
                episode_rewards=np.asarray(
                    data.non_tensor_batch["episode_rewards"], dtype=np.float64
                )[valid_mask],
                advantages=_to_numpy(data.batch["advantages"])[valid_mask],
                response_mask=_to_numpy(data.batch["response_mask"])[valid_mask],
                evidence_depths=config.get(
                    "evidence_depths", (0, 1, 2, 3, 4)
                ),
                credit_epsilon=float(config.get("credit_epsilon", 1e-4)),
                min_anchor_count=int(
                    config.get(
                        "min_anchor_count",
                        closure_defaults.get("min_anchor_count", 2),
                    )
                ),
                min_action_count=int(
                    config.get(
                        "min_action_count",
                        closure_defaults.get("min_action_count", 1),
                    )
                ),
                terminal_success=terminal_success,
                terminal_failure=terminal_failure,
            )
            valid_structural_suffixes = {
                "anchor_state_count",
                "shared_anchor_count",
                "shared_anchor_occurrence_count",
                "multi_action_anchor_count",
                "multi_action_occurrence_count",
                "shared_multi_action_anchor_count",
                "shared_multi_action_occurrence_count",
                "shared_anchor_ratio",
                "shared_anchor_occurrence_ratio",
                "multi_action_anchor_ratio",
                "multi_action_occurrence_ratio",
                "shared_multi_action_anchor_ratio",
                "shared_multi_action_occurrence_ratio",
                "distinct_trajectories_per_anchor_mean",
                "distinct_trajectories_per_anchor_median",
                "action_entropy_mean",
            }
            for key, value in valid_common["metrics"].items():
                if (
                    key.startswith("common/graph/")
                    and key.removeprefix("common/graph/")
                    in valid_structural_suffixes
                ):
                    renamed = key.replace(
                        "common/graph/", "common/graph_valid/", 1
                    )
                    common["metrics"][renamed] = value
                elif key.startswith("common/native_final_credit/"):
                    renamed = key.replace(
                        "common/native_final_credit/",
                        "common/native_final_credit_valid/",
                        1,
                    )
                    common["metrics"][renamed] = value
    if not bool(config.get("save_group_records", True)):
        common.pop("groups", None)
    common["common_config"] = {
        "action_key": str(action_key),
        "evidence_depths": [
            int(depth) for depth in config.get("evidence_depths", (0, 1, 2, 3, 4))
        ],
        "credit_epsilon": float(config.get("credit_epsilon", 1e-4)),
        "min_anchor_count": int(
            config.get(
                "min_anchor_count",
                closure_defaults.get("min_anchor_count", 2),
            )
        ),
        "min_action_count": int(
            config.get(
                "min_action_count",
                closure_defaults.get("min_action_count", 1),
            )
        ),
        "terminal_success": terminal_success,
        "terminal_failure": terminal_failure,
    }

    paired_config = config.get("paired_closure", {})
    if not bool(paired_config.get("enable", True)):
        return common

    from recipe.crebo.closure_diagnostics import (
        compute_paired_closure_diagnostics,
    )

    reward_array = _to_numpy(data.batch["token_level_rewards"]).astype(
        np.float64, copy=False
    )
    scores = reward_array.sum(axis=-1)

    def closure_value(name: str, default: Any) -> Any:
        return paired_config.get(name, closure_defaults.get(name, default))

    paired = compute_paired_closure_diagnostics(
        anchor_obs=np.asarray(data.non_tensor_batch["anchor_obs"], dtype=object),
        next_obs=canonical_next_obs,
        actions=np.asarray(data.non_tensor_batch[action_key], dtype=object),
        index=np.asarray(data.non_tensor_batch["uid"], dtype=object),
        traj_index=np.asarray(data.non_tensor_batch["traj_uid"], dtype=object),
        scores=scores,
        episode_scores=np.asarray(
            data.non_tensor_batch["episode_rewards"], dtype=np.float64
        ),
        depths=paired_config.get("depths", (0, 1, 2, 3, 4, -1)),
        alpha=float(closure_value("alpha", 0.0)),
        bellman_gamma=float(closure_value("bellman_gamma", 0.98)),
        v0=closure_value("v0", None),
        ridge=float(closure_value("ridge", 1e-6)),
        terminal_success=terminal_success,
        terminal_failure=terminal_failure,
        min_anchor_count=int(closure_value("min_anchor_count", 2)),
        min_action_count=int(closure_value("min_action_count", 1)),
        epsilon=float(paired_config.get("epsilon", 1e-6)),
        q_epsilon=float(paired_config.get("q_epsilon", 1e-4)),
        a_epsilon=float(paired_config.get("a_epsilon", 1e-4)),
        tie_epsilon=float(paired_config.get("tie_epsilon", 1e-8)),
        save_action_records=bool(
            paired_config.get("save_action_records", False)
        ),
        max_action_records=int(paired_config.get("max_action_records", 0)),
    )
    if not bool(config.get("save_group_records", True)):
        paired["group_records"] = []
    return merge_diagnostics(
        common,
        {
            "metrics": paired.get("metrics", {}),
            "paired_closure": paired,
        },
    )


def merge_diagnostics(*diagnostics: dict[str, Any] | None) -> dict[str, Any]:
    """Merge metric dictionaries and retain named nested diagnostic payloads."""
    merged: dict[str, Any] = {"metrics": {}}
    for diagnostic in diagnostics:
        if not diagnostic:
            continue
        merged["metrics"].update(diagnostic.get("metrics", {}))
        for key, value in diagnostic.items():
            if key == "metrics":
                continue
            merged[key] = value
    return merged


def append_credit_diagnostics(
    *,
    filename: str,
    step: int,
    method: str,
    diagnostics: dict[str, Any],
    run: dict[str, Any] | None = None,
    record_type: str = "batch_summary",
) -> None:
    """Append one compact, schema-versioned diagnostic snapshot as JSONL."""
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    entry = {
        "schema_version": SCHEMA_VERSION,
        "record_type": str(record_type),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "global_step": int(step),
        "method": str(method),
        "run": run or {},
        "diagnostics": diagnostics,
    }
    with open(filename, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def diagnostics_due(config: Any, step: int, is_last_step: bool) -> bool:
    """Return whether the read-only analysis hook should run at this step."""
    if not bool(config.get("enable", False)):
        return False
    if int(step) == 1 and bool(config.get("include_first", True)):
        return True
    if bool(is_last_step) and bool(config.get("include_last", True)):
        return True
    interval = int(config.get("interval", 0) or 0)
    return interval > 0 and int(step) % interval == 0


def record_training_batch_diagnostics(
    *,
    data: Any,
    config: Any,
    closure_defaults: Any | None,
    step: int,
    is_last_step: bool,
    method: str,
    default_local_dir: str,
    run: dict[str, Any],
    extra_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute and append a due diagnostic snapshot; return it for logging."""
    if not diagnostics_due(config, step, is_last_step):
        return None
    diagnostics = compute_training_batch_diagnostics(
        data=data,
        config=config,
        closure_defaults=closure_defaults,
    )
    diagnostics = merge_diagnostics(extra_diagnostics, diagnostics)
    dump_dir = config.get("dump_dir", None)
    if dump_dir is None:
        dump_dir = os.path.join(default_local_dir, "credit_diagnostics")
    filename = os.path.join(str(dump_dir), "credit_diagnostics.jsonl")
    append_credit_diagnostics(
        filename=filename,
        step=step,
        method=method,
        run=run,
        diagnostics=diagnostics,
    )
    print(f"Dumped credit diagnostics to {filename}")
    return diagnostics


def record_validation_diagnostics(
    *,
    metrics: dict[str, Any],
    config: Any,
    step: int,
    method: str,
    default_local_dir: str,
    run: dict[str, Any],
) -> dict[str, float] | None:
    """Append scalar validation metrics beside the training diagnostics."""
    if not bool(config.get("enable", False)) or not bool(
        config.get("save_validation", True)
    ):
        return None
    scalar_metrics: dict[str, float] = {}
    for key, value in metrics.items():
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(scalar):
            scalar_metrics[str(key)] = scalar
    if not scalar_metrics:
        return None
    dump_dir = config.get("dump_dir", None)
    if dump_dir is None:
        dump_dir = os.path.join(default_local_dir, "credit_diagnostics")
    filename = os.path.join(str(dump_dir), "credit_diagnostics.jsonl")
    append_credit_diagnostics(
        filename=filename,
        step=step,
        method=method,
        run=run,
        diagnostics={"metrics": scalar_metrics},
        record_type="validation_summary",
    )
    print(f"Dumped validation diagnostics to {filename}")
    return scalar_metrics


def numeric_metrics(diagnostics: dict[str, Any]) -> dict[str, float]:
    """Return finite scalar metrics suitable for W&B/logger backends."""
    result: dict[str, float] = {}
    for key, value in diagnostics.get("metrics", {}).items():
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(scalar):
            result[key] = scalar
    return result
