"""
Core CREBO advantage computation.

CREBO builds a small empirical absorbing MDP inside each rollout group, solves
for success probability, and converts local Q - V differences into step-level
advantages. It stays critic-free: the solved values are only used to construct
advantages for the sampled actions.
"""

import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch

from recipe.GiGPO.core_gigpo import episode_norm_reward

# Reserved state keys retain their serialized values for existing rollout data.
SUCCESS_STATE = "__emca_success__"
FAILURE_STATE = "__emca_failure__"
UNKNOWN_STATE = "__emca_unknown__"


def _accumulate_timing(timing: dict[str, float] | None, key: str, value: float) -> None:
    """Accumulate a driver-side CREBO timing value when requested.

    The timing dictionary is optional so the estimator remains usable from
    analysis code and unit tests without changing its return signature.  The
    trainer passes its per-update timing dictionary, which is later logged as
    ``timing_s/<key>``.
    """
    if timing is not None:
        timing[key] = float(timing.get(key, 0.0)) + float(value)


def _as_float(x) -> float:
    return float(x.detach().cpu().item()) if isinstance(x, torch.Tensor) else float(x)


def _as_int(x) -> int:
    return int(x.detach().cpu().item()) if isinstance(x, torch.Tensor) else int(x)


def _short_text(x, max_chars: int = 240) -> str:
    text = str(x).replace("\n", " ").replace("\r", " ")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "nonzero_ratio": 0.0,
            "positive_ratio": 0.0,
            "negative_ratio": 0.0,
        }
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "nonzero_ratio": float(np.mean(np.abs(values) > 1e-12)),
        "positive_ratio": float(np.mean(values > 0)),
        "negative_ratio": float(np.mean(values < 0)),
    }


def to_hashable(x):
    if isinstance(x, (int, float, str, bool, bytes)) or x is None:
        return x
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        array = np.ascontiguousarray(x)
        if array.dtype.hasobject:
            if (
                array.ndim == 1
                and array.size == 4
                and isinstance(array[0], str)
                and array[0] == "ndarray"
            ):
                candidate = tuple(to_hashable(item) for item in array.tolist())
                if (
                    isinstance(candidate[1], tuple)
                    and isinstance(candidate[2], str)
                    and isinstance(candidate[3], (bytes, tuple))
                ):
                    return candidate
            payload = tuple(to_hashable(item) for item in array.flat)
        else:
            payload = array.tobytes()
        return ("ndarray", tuple(array.shape), array.dtype.str, payload)
    if isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    if isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    return str(x)


def _is_success_state(x, terminal_success: str) -> bool:
    return x == SUCCESS_STATE or x == terminal_success


def _is_failure_state(x, terminal_failure: str) -> bool:
    return x == FAILURE_STATE or x == terminal_failure


def _terminal_value(x, v0: float, terminal_success: str, terminal_failure: str) -> float | None:
    if _is_success_state(x, terminal_success):
        return 1.0
    if _is_failure_state(x, terminal_failure):
        return 0.0
    if x == UNKNOWN_STATE:
        return float(v0)
    return None


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0:
        return 0.0
    return float(np.sum(values * weights) / weight_sum)


def _weighted_std(values: np.ndarray, weights: np.ndarray, center: bool) -> float:
    if len(values) == 0:
        return 0.0
    mean = _weighted_mean(values, weights) if center else 0.0
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0:
        return 0.0
    var = float(np.sum(weights * (values - mean) ** 2) / weight_sum)
    return float(np.sqrt(max(var, 0.0)))


def _safe_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    if matrix.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        solution, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
        return solution


def _posterior_successor_probs(succ_counts: Counter, alpha: float) -> list[tuple[Any, float]]:
    successors = list(succ_counts.keys())
    if alpha > 0:
        successors.append(UNKNOWN_STATE)

    denom = float(sum(succ_counts.values()) + alpha * len(successors))
    if denom <= 0:
        return []

    probs = []
    for succ in successors:
        count = float(succ_counts.get(succ, 0))
        probs.append((succ, (count + alpha) / denom))
    return probs


def _estimate_group_prior(scores: np.ndarray, traj_uids: np.ndarray, epsilon: float) -> float:
    """Estimate prior success probability once per trajectory in a group."""
    seen = set()
    outcomes = []
    for score, traj_uid in zip(scores, traj_uids):
        if traj_uid in seen:
            continue
        seen.add(traj_uid)
        outcomes.append(float(score > 0))
    if not outcomes:
        return 0.5
    prior = float(np.mean(outcomes))
    return float(np.clip(prior, epsilon, 1.0 - epsilon))


def _build_trajectory_context(
    group_indices: np.ndarray,
    traj_uids: np.ndarray,
    scores: np.ndarray,
    episode_scores: np.ndarray | None,
) -> tuple[dict[Any, float], dict[int, int], dict[int, int]]:
    traj_to_indices = defaultdict(list)
    for i in group_indices:
        traj_to_indices[to_hashable(traj_uids[i])].append(int(i))

    traj_outcomes = {}
    traj_positions = {}
    traj_lengths = {}
    score_source = episode_scores if episode_scores is not None else scores
    for traj_uid, indices in traj_to_indices.items():
        traj_scores = np.asarray([score_source[i] for i in indices], dtype=np.float64)
        traj_outcomes[traj_uid] = float(np.max(traj_scores) > 0.0) if traj_scores.size else 0.0
        traj_len = len(indices)
        for pos, sample_idx in enumerate(indices):
            traj_positions[sample_idx] = pos
            traj_lengths[sample_idx] = traj_len

    return traj_outcomes, traj_positions, traj_lengths


def _use_singleton_action_backup(singleton_action_backup: Any) -> bool:
    if isinstance(singleton_action_backup, str):
        return singleton_action_backup.lower() not in {"", "none", "false", "off", "0"}
    return bool(singleton_action_backup)


def _use_confidence_weight(confidence_enable: Any) -> bool:
    if isinstance(confidence_enable, str):
        return confidence_enable.lower() not in {"", "none", "false", "off", "0"}
    return bool(confidence_enable)


def _count_confidence(action_count: int, state_count: int, action_k: float, state_k: float) -> tuple[float, float, float]:
    action_count = max(int(action_count), 0)
    state_count = max(int(state_count), 0)
    action_k = max(float(action_k), 0.0)
    state_k = max(float(state_k), 0.0)
    action_conf = np.sqrt(action_count / (action_count + action_k)) if action_count + action_k > 0 else 0.0
    state_conf = np.sqrt(state_count / (state_count + state_k)) if state_count + state_k > 0 else 0.0
    confidence = float(action_conf * state_conf)
    return confidence, float(action_conf), float(state_conf)


def _solve_success_values(
    states: list[Any],
    actions_by_state: dict[Any, dict[Any, Counter]],
    action_counts_by_state: dict[Any, Counter],
    alpha: float,
    bellman_gamma: float,
    v0: float,
    ridge: float,
    terminal_success: str,
    terminal_failure: str,
) -> tuple[dict[Any, float], dict[tuple[Any, Any], float], np.ndarray, dict[Any, int]]:
    state_to_idx = {state: i for i, state in enumerate(states)}
    n_states = len(states)
    lhs = np.eye(n_states, dtype=np.float64)
    rhs = np.zeros(n_states, dtype=np.float64)

    for state in states:
        row = state_to_idx[state]
        actions = actions_by_state.get(state, {})
        total_action_count = float(sum(action_counts_by_state.get(state, {}).values()))
        if total_action_count <= 0:
            continue

        for action, succ_counts in actions.items():
            action_weight = float(action_counts_by_state[state][action]) / total_action_count
            for succ, prob in _posterior_successor_probs(succ_counts, alpha):
                weighted_prob = action_weight * prob * bellman_gamma
                term_val = _terminal_value(succ, v0, terminal_success, terminal_failure)
                if term_val is None and succ in state_to_idx:
                    lhs[row, state_to_idx[succ]] -= weighted_prob
                elif term_val is not None:
                    rhs[row] += weighted_prob * term_val

    if ridge > 0:
        lhs = lhs + ridge * np.eye(n_states, dtype=np.float64)

    values_arr = _safe_solve(lhs, rhs)
    values = {state: float(np.clip(values_arr[i], 0.0, 1.0)) for state, i in state_to_idx.items()}

    q_values = {}
    for state, actions in actions_by_state.items():
        for action, succ_counts in actions.items():
            q = 0.0
            for succ, prob in _posterior_successor_probs(succ_counts, alpha):
                term_val = _terminal_value(succ, v0, terminal_success, terminal_failure)
                if term_val is None:
                    term_val = values.get(succ, 0.0)
                q += prob * bellman_gamma * term_val
            q_values[(state, action)] = float(np.clip(q, 0.0, 1.0))

    return values, q_values, lhs, state_to_idx


def _solve_finite_closure_values(
    states: list[Any],
    actions_by_state: dict[Any, dict[Any, Counter]],
    action_counts_by_state: dict[Any, Counter],
    action_sample_indices_by_state: dict[Any, dict[Any, list[int]]],
    traj_uids: np.ndarray,
    traj_outcomes: dict[Any, float],
    traj_positions: dict[int, int],
    traj_lengths: dict[int, int],
    backup_depth: int,
    alpha: float,
    bellman_gamma: float,
    v0: float,
    terminal_success: str,
    terminal_failure: str,
) -> tuple[dict[Any, float], dict[tuple[Any, Any], float], np.ndarray, dict[Any, int]]:
    """Estimate the matched finite-depth Bellman-closure family.

    ``backup_depth == 0`` is visit-local Monte Carlo: every observed
    ``(state, action)`` receives the mean discounted terminal outcome of the
    suffixes that actually traversed it.  Each subsequent depth applies the
    same empirical action/state Bellman operators used by the fixed-point
    estimator.  With ``bellman_gamma < 1``, repeated backups converge to the
    fixed point independently of this MC initializer.

    The terminal convention deliberately matches :func:`_solve_success_values`:
    an action that transitions directly to success has value
    ``bellman_gamma``, so an occurrence at position ``t`` in a trajectory with
    ``T`` recorded transitions uses ``bellman_gamma ** (T - t)``.
    """
    backup_depth = int(backup_depth)
    if backup_depth < 0:
        raise ValueError(f"backup_depth must be non-negative, got {backup_depth}")

    state_to_idx = {state: i for i, state in enumerate(states)}
    lhs = np.eye(len(states), dtype=np.float64)

    q_values: dict[tuple[Any, Any], float] = {}
    for state, actions in actions_by_state.items():
        for action in actions:
            returns = []
            for sample_idx in action_sample_indices_by_state[state][action]:
                traj_uid = to_hashable(traj_uids[sample_idx])
                traj_len = int(traj_lengths.get(sample_idx, 1))
                position = int(traj_positions.get(sample_idx, 0))
                remaining_transitions = max(traj_len - position, 1)
                outcome = float(traj_outcomes.get(traj_uid, 0.0))
                returns.append((bellman_gamma ** remaining_transitions) * outcome)
            q_values[(state, action)] = (
                float(np.clip(np.mean(returns), 0.0, 1.0)) if returns else 0.0
            )

    def mix_action_values(action_values: dict[tuple[Any, Any], float]) -> dict[Any, float]:
        values: dict[Any, float] = {}
        for state in states:
            action_counts = action_counts_by_state.get(state, {})
            total = float(sum(action_counts.values()))
            if total <= 0.0:
                values[state] = 0.0
                continue
            value = sum(
                (float(count) / total) * action_values.get((state, action), 0.0)
                for action, count in action_counts.items()
            )
            values[state] = float(np.clip(value, 0.0, 1.0))
        return values

    values = mix_action_values(q_values)
    for _ in range(backup_depth):
        backed_up_q: dict[tuple[Any, Any], float] = {}
        for state, actions in actions_by_state.items():
            for action, succ_counts in actions.items():
                q_value = 0.0
                for succ, prob in _posterior_successor_probs(succ_counts, alpha):
                    term_val = _terminal_value(
                        succ, v0, terminal_success, terminal_failure
                    )
                    if term_val is None:
                        term_val = values.get(succ, 0.0)
                    q_value += prob * bellman_gamma * term_val
                backed_up_q[(state, action)] = float(np.clip(q_value, 0.0, 1.0))
        q_values = backed_up_q
        values = mix_action_values(q_values)

    return values, q_values, lhs, state_to_idx


def _solve_success_conditioned_cost(
    states: list[Any],
    actions_by_state: dict[Any, dict[Any, Counter]],
    action_counts_by_state: dict[Any, Counter],
    success_values: dict[Any, float],
    q_success: dict[tuple[Any, Any], float],
    lhs_template: np.ndarray,
    state_to_idx: dict[Any, int],
    alpha: float,
    bellman_gamma: float,
    v0: float,
    min_success_prob: float,
    terminal_success: str,
    terminal_failure: str,
) -> tuple[dict[Any, float], dict[tuple[Any, Any], float]]:
    n_states = len(states)
    rhs = np.zeros(n_states, dtype=np.float64)

    def succ_success(succ):
        term_val = _terminal_value(succ, v0, terminal_success, terminal_failure)
        if term_val is not None:
            return term_val
        return success_values.get(succ, 0.0)

    for state in states:
        row = state_to_idx[state]
        actions = actions_by_state.get(state, {})
        total_action_count = float(sum(action_counts_by_state.get(state, {}).values()))
        if total_action_count <= 0:
            continue

        for action, succ_counts in actions.items():
            action_weight = float(action_counts_by_state[state][action]) / total_action_count
            for succ, prob in _posterior_successor_probs(succ_counts, alpha):
                rhs[row] += action_weight * prob * bellman_gamma * succ_success(succ)

    joint_cost_arr = _safe_solve(lhs_template, rhs)
    joint_cost = {state: max(float(joint_cost_arr[i]), 0.0) for state, i in state_to_idx.items()}

    state_cost = {}
    for state in states:
        h = success_values.get(state, 0.0)
        state_cost[state] = joint_cost.get(state, 0.0) / h if h >= min_success_prob else 0.0

    action_cost = {}
    for state, actions in actions_by_state.items():
        for action, succ_counts in actions.items():
            numerator = 0.0
            for succ, prob in _posterior_successor_probs(succ_counts, alpha):
                h_succ = succ_success(succ)
                future_joint_cost = 0.0 if _terminal_value(succ, v0, terminal_success, terminal_failure) is not None else joint_cost.get(succ, 0.0)
                numerator += prob * bellman_gamma * (h_succ + future_joint_cost)

            h_action = q_success.get((state, action), 0.0)
            action_cost[(state, action)] = numerator / h_action if h_action >= min_success_prob else 0.0

    return state_cost, action_cost


def _compute_group_crebo_step_advantages(
    group_uid: Any,
    group_indices: np.ndarray,
    anchor_obs: np.ndarray,
    next_obs: np.ndarray,
    actions: np.ndarray,
    traj_uids: np.ndarray,
    scores: np.ndarray,
    episode_scores: np.ndarray | None,
    alpha: float,
    bellman_gamma: float,
    v0: float | None,
    lambda_cost: float,
    use_cost: bool,
    singleton_action_backup: Any,
    singleton_decay: float,
    singleton_alpha: float | None,
    confidence_enable: Any,
    confidence_ka: float,
    confidence_ks: float,
    std_floor: float,
    min_anchor_count: int,
    min_action_count: int,
    min_success_prob: float,
    ridge: float,
    terminal_success: str,
    terminal_failure: str,
    backup_depth: int,
    epsilon: float,
    max_record_text_chars: int,
    timing: dict[str, float] | None = None,
) -> tuple[dict[int, float], dict[str, float], list[dict[str, Any]]]:
    score_source = episode_scores if episode_scores is not None else scores
    group_scores = score_source[group_indices]
    group_traj_uids = traj_uids[group_indices]
    group_v0 = _estimate_group_prior(group_scores, group_traj_uids, epsilon) if v0 is None else float(np.clip(v0, epsilon, 1.0 - epsilon))
    bellman_gamma = float(bellman_gamma)
    if bellman_gamma < 0.0 or bellman_gamma > 1.0:
        raise ValueError(f"CREBO bellman_gamma must be in [0, 1], got {bellman_gamma}")
    backup_depth = int(backup_depth)
    if backup_depth < -1:
        raise ValueError(
            f"CREBO backup_depth must be -1 (fixed point) or non-negative, got {backup_depth}"
        )
    if backup_depth >= 0 and use_cost:
        raise ValueError(
            "Finite Bellman-closure ablations require use_cost=False so closure "
            "depth is the only changing credit operator."
        )
    graph_start = time.perf_counter()
    traj_outcomes, traj_positions, traj_lengths = _build_trajectory_context(
        group_indices=group_indices,
        traj_uids=traj_uids,
        scores=scores,
        episode_scores=episode_scores,
    )
    singleton_enabled = _use_singleton_action_backup(singleton_action_backup)
    confidence_enabled = _use_confidence_weight(confidence_enable)
    singleton_decay = float(np.clip(singleton_decay, 0.0, 1.0))
    singleton_alpha_value = alpha if singleton_alpha is None else max(float(singleton_alpha), 0.0)

    actions_by_state: dict[Any, dict[Any, Counter]] = defaultdict(lambda: defaultdict(Counter))
    action_counts_by_state: dict[Any, Counter] = defaultdict(Counter)
    action_sample_indices_by_state: dict[Any, dict[Any, list[int]]] = defaultdict(lambda: defaultdict(list))
    states_in_order = []
    seen_states = set()
    sample_key = {}

    def add_state(state):
        if _is_success_state(state, terminal_success) or _is_failure_state(state, terminal_failure) or state == UNKNOWN_STATE:
            return
        if state not in seen_states:
            seen_states.add(state)
            states_in_order.append(state)

    for i in group_indices:
        state = to_hashable(anchor_obs[i])
        action = to_hashable(actions[i])
        succ = to_hashable(next_obs[i])
        if _is_success_state(succ, terminal_success):
            succ = terminal_success
        elif _is_failure_state(succ, terminal_failure):
            succ = terminal_failure

        add_state(state)
        add_state(succ)
        actions_by_state[state][action][succ] += 1
        action_counts_by_state[state][action] += 1
        action_sample_indices_by_state[state][action].append(int(i))
        sample_key[int(i)] = (state, action)

    _accumulate_timing(
        timing,
        "crebo_graph_build",
        time.perf_counter() - graph_start,
    )

    solve_start = time.perf_counter()
    if backup_depth < 0:
        success_values, q_success, lhs, state_to_idx = _solve_success_values(
            states=states_in_order,
            actions_by_state=actions_by_state,
            action_counts_by_state=action_counts_by_state,
            alpha=alpha,
            bellman_gamma=bellman_gamma,
            v0=group_v0,
            ridge=ridge,
            terminal_success=terminal_success,
            terminal_failure=terminal_failure,
        )
    else:
        success_values, q_success, lhs, state_to_idx = _solve_finite_closure_values(
            states=states_in_order,
            actions_by_state=actions_by_state,
            action_counts_by_state=action_counts_by_state,
            action_sample_indices_by_state=action_sample_indices_by_state,
            traj_uids=traj_uids,
            traj_outcomes=traj_outcomes,
            traj_positions=traj_positions,
            traj_lengths=traj_lengths,
            backup_depth=backup_depth,
            alpha=alpha,
            bellman_gamma=bellman_gamma,
            v0=group_v0,
            terminal_success=terminal_success,
            terminal_failure=terminal_failure,
        )

    _accumulate_timing(
        timing,
        "crebo_bellman_solve",
        time.perf_counter() - solve_start,
    )

    credit_start = time.perf_counter()
    state_cost = {}
    action_cost = {}
    if use_cost:
        state_cost, action_cost = _solve_success_conditioned_cost(
            states=states_in_order,
            actions_by_state=actions_by_state,
            action_counts_by_state=action_counts_by_state,
            success_values=success_values,
            q_success=q_success,
            lhs_template=lhs,
            state_to_idx=state_to_idx,
            alpha=alpha,
            bellman_gamma=bellman_gamma,
            v0=group_v0,
            min_success_prob=min_success_prob,
            terminal_success=terminal_success,
            terminal_failure=terminal_failure,
        )

    action_adv = {}
    edge_records = []
    anchor_count = 0
    active_anchor_count = 0
    all_state_totals = [int(sum(action_counts.values())) for action_counts in action_counts_by_state.values()]
    all_action_counts = [
        int(count)
        for action_counts in action_counts_by_state.values()
        for count in action_counts.values()
    ]
    eligible_action_counts = []
    for state, action_counts in action_counts_by_state.items():
        eligible_actions = [a for a, count in action_counts.items() if count >= min_action_count]
        total_count = int(sum(action_counts.values()))
        if len(eligible_actions) < 2 or total_count < min_anchor_count:
            continue

        anchor_count += 1
        weights = np.array([float(action_counts[a]) for a in eligible_actions], dtype=np.float64)
        weights = weights / max(float(weights.sum()), epsilon)

        q_for_adv = []
        q_sources = []
        singleton_returns = []
        singleton_remaining_steps = []
        for action in eligible_actions:
            eligible_action_counts.append(int(action_counts[action]))
            bellman_q = float(q_success.get((state, action), 0.0))
            q_value = bellman_q
            q_source = "bellman" if backup_depth < 0 else (
                "mc_suffix" if backup_depth == 0 else f"bellman_k{backup_depth}"
            )
            singleton_return = 0.0
            remaining_steps = 0
            if singleton_enabled and int(action_counts[action]) == 1:
                sample_indices = action_sample_indices_by_state[state][action]
                if sample_indices:
                    sample_idx = sample_indices[0]
                    traj_uid = to_hashable(traj_uids[sample_idx])
                    remaining_steps = max(int(traj_lengths.get(sample_idx, 1)) - int(traj_positions.get(sample_idx, 0)) - 1, 0)
                    singleton_return = float((singleton_decay ** remaining_steps) * traj_outcomes.get(traj_uid, 0.0))
                    q_value = float((singleton_return + singleton_alpha_value * group_v0) / (1.0 + singleton_alpha_value))
                    q_value = float(np.clip(q_value, 0.0, 1.0))
                    q_source = "trajectory_outcome"

            q_for_adv.append(q_value)
            q_sources.append(q_source)
            singleton_returns.append(singleton_return)
            singleton_remaining_steps.append(remaining_steps)

        q_for_adv = np.array(q_for_adv, dtype=np.float64)
        ap_raw = q_for_adv - success_values.get(state, group_v0)
        ap_std = max(_weighted_std(ap_raw, weights, center=False), std_floor)
        ap_norm = ap_raw / ap_std
        confidence = []
        confidence_action = []
        confidence_state = []
        for action in eligible_actions:
            if confidence_enabled:
                conf, action_conf, state_conf = _count_confidence(
                    action_count=int(action_counts[action]),
                    state_count=total_count,
                    action_k=confidence_ka,
                    state_k=confidence_ks,
                )
            else:
                conf, action_conf, state_conf = 1.0, 1.0, 1.0
            confidence.append(conf)
            confidence_action.append(action_conf)
            confidence_state.append(state_conf)
        confidence = np.array(confidence, dtype=np.float64)
        confidence_action = np.array(confidence_action, dtype=np.float64)
        confidence_state = np.array(confidence_state, dtype=np.float64)
        ap_conf = ap_norm * confidence

        if use_cost:
            ac_raw = np.array([state_cost.get(state, 0.0) - action_cost.get((state, a), 0.0) for a in eligible_actions], dtype=np.float64)
            ac_mean = _weighted_mean(ac_raw, weights)
            ac_centered = ac_raw - ac_mean
            ac_std = max(_weighted_std(ac_centered, weights, center=False), std_floor)
            ac_norm = ac_centered / ac_std
        else:
            ac_raw = np.zeros_like(ap_raw)
            ac_centered = np.zeros_like(ap_raw)
            ac_norm = np.zeros_like(ap_norm)

        combined = ap_conf + lambda_cost * ac_norm
        if np.any(np.abs(combined) > 0):
            active_anchor_count += 1
        state_value = success_values.get(state, group_v0)
        state_c = state_cost.get(state, 0.0)
        for j, (action, value) in enumerate(zip(eligible_actions, combined)):
            action_adv[(state, action)] = float(value)
            successors = [
                {
                    "next_obs": _short_text(succ, max_record_text_chars),
                    "count": _as_int(count),
                }
                for succ, count in actions_by_state[state][action].most_common()
            ]
            cost_component = float(lambda_cost * ac_norm[j])
            denom = max(abs(float(ap_conf[j])), epsilon)
            edge_records.append(
                {
                    "uid": str(group_uid),
                    "state": _short_text(state, max_record_text_chars),
                    "action": _short_text(action, max_record_text_chars),
                    "successors": successors,
                    "count": _as_int(action_counts[action]),
                    "anchor_total_count": _as_int(total_count),
                    "num_actions": _as_int(len(eligible_actions)),
                    "group_prior_success": float(group_v0),
                    "bellman_gamma": float(bellman_gamma),
                    "backup_depth": int(backup_depth),
                    "v_p": float(state_value),
                    "q_p": float(q_for_adv[j]),
                    "q_p_bellman": float(q_success.get((state, action), 0.0)),
                    "q_p_source": q_sources[j],
                    "singleton_return": float(singleton_returns[j]),
                    "singleton_remaining_steps": _as_int(singleton_remaining_steps[j]),
                    "a_p_raw": float(ap_raw[j]),
                    "a_p_norm": float(ap_norm[j]),
                    "confidence": float(confidence[j]),
                    "confidence_action": float(confidence_action[j]),
                    "confidence_state": float(confidence_state[j]),
                    "a_p_conf": float(ap_conf[j]),
                    "c_state": float(state_c),
                    "c_action": float(action_cost.get((state, action), 0.0)),
                    "a_cost_raw": float(ac_raw[j]),
                    "a_cost_centered": float(ac_centered[j]),
                    "a_cost_norm": float(ac_norm[j]),
                    "cost_component": cost_component,
                    "cost_to_success_abs_ratio": float(abs(cost_component) / denom),
                    "a_step": float(value),
                }
            )

    sample_adv = {idx: action_adv.get(key, 0.0) for idx, key in sample_key.items()}
    all_sample_state_totals = []
    all_sample_action_counts = []
    assigned_sample_action_counts = []
    for idx, key in sample_key.items():
        state, action = key
        state_total = int(sum(action_counts_by_state.get(state, {}).values()))
        action_count = int(action_counts_by_state.get(state, {}).get(action, 0))
        all_sample_state_totals.append(state_total)
        all_sample_action_counts.append(action_count)
        if key in action_adv:
            assigned_sample_action_counts.append(action_count)

    def _ratio(values, predicate):
        if not values:
            return 0.0
        return float(np.mean([predicate(v) for v in values]))

    diagnostics = {
        "crebo/anchor_count": float(anchor_count),
        "crebo/active_anchor_count": float(active_anchor_count),
        "crebo/active_anchor_ratio": float(active_anchor_count / anchor_count) if anchor_count > 0 else 0.0,
        "crebo/group_prior_success": float(group_v0),
        "crebo/bellman_gamma": float(bellman_gamma),
        "crebo/backup_depth": float(backup_depth),
        "crebo/edge_record_count": float(len(edge_records)),
        "crebo/all_state_count": float(len(all_state_totals)),
        "crebo/all_action_edge_count": float(len(all_action_counts)),
        "crebo/all_state_singleton_ratio": _ratio(all_state_totals, lambda x: x == 1),
        "crebo/all_action_singleton_ratio": _ratio(all_action_counts, lambda x: x == 1),
        "crebo/all_sample_singleton_state_ratio": _ratio(all_sample_state_totals, lambda x: x == 1),
        "crebo/all_sample_singleton_action_ratio": _ratio(all_sample_action_counts, lambda x: x == 1),
        "crebo/eligible_action_singleton_ratio": _ratio(eligible_action_counts, lambda x: x == 1),
        "crebo/assigned_sample_singleton_action_ratio": _ratio(assigned_sample_action_counts, lambda x: x == 1),
        "crebo/singleton_backup_edge_ratio": _ratio([r["q_p_source"] for r in edge_records], lambda x: x == "trajectory_outcome"),
    }
    _accumulate_timing(
        timing,
        "crebo_credit_build",
        time.perf_counter() - credit_start,
    )
    return sample_adv, diagnostics, edge_records


def _build_diagnostics(
    diag_accumulator: dict[str, list[float]],
    edge_records: list[dict[str, Any]],
    episode_advantages: torch.Tensor,
    step_scalars: np.ndarray,
    final_advantages: torch.Tensor,
    response_mask: torch.Tensor,
    episode_advantage_w: float,
    step_advantage_w: float,
    top_k: int,
) -> dict[str, Any]:
    metrics = {}
    for key, values in diag_accumulator.items():
        if values:
            metrics[key] = float(np.mean(values))

    for prefix, values in (
        ("crebo/step_advantage", step_scalars),
        ("crebo/edge_a_step", np.array([r["a_step"] for r in edge_records], dtype=np.float64)),
        ("crebo/edge_a_p_raw", np.array([r["a_p_raw"] for r in edge_records], dtype=np.float64)),
        ("crebo/edge_a_p_norm", np.array([r["a_p_norm"] for r in edge_records], dtype=np.float64)),
        ("crebo/edge_confidence", np.array([r["confidence"] for r in edge_records], dtype=np.float64)),
        ("crebo/edge_a_p_conf", np.array([r["a_p_conf"] for r in edge_records], dtype=np.float64)),
        ("crebo/edge_a_cost_norm", np.array([r["a_cost_norm"] for r in edge_records], dtype=np.float64)),
        ("crebo/edge_cost_to_success_abs_ratio", np.array([r["cost_to_success_abs_ratio"] for r in edge_records], dtype=np.float64)),
    ):
        for stat_name, value in _stats(values).items():
            metrics[f"{prefix}_{stat_name}"] = value

    episode_values = episode_advantages.detach().float().cpu()
    final_values = final_advantages.detach().float().cpu()
    for prefix, tensor in (("crebo/episode_advantage", episode_values), ("crebo/final_advantage", final_values)):
        arr = tensor[tensor != 0].numpy()
        for stat_name, value in _stats(arr).items():
            metrics[f"{prefix}_{stat_name}"] = value

    # The actor receives the weighted sum of the episode- and step-level
    # signals.  Their nominal coefficients are not directly comparable because
    # the two signals use different normalizations, so record their *effective*
    # magnitudes on the same valid response-token mask.  This makes the
    # ``r_step`` statistic useful for auditing a weight sweep:
    #
    #   r_step = mean(|w_step A_step|) / mean(|w_episode A_episode|).
    #
    # A step scalar is broadcast to all response tokens of its environment
    # occurrence, exactly as in ``step_advantages`` below.  For step-only runs
    # the denominator is zero; use a finite sentinel (0) and expose a
    # separate ``r_step_defined`` flag so JSONL/W&B consumers do not receive an
    # inf/nan value.
    mask = response_mask.detach().float().cpu().numpy() > 0
    episode_array = episode_values.numpy()
    final_array = final_values.numpy()
    step_array = np.asarray(step_scalars, dtype=np.float64).reshape(-1, 1)
    if episode_array.shape == mask.shape and step_array.shape[0] == mask.shape[0]:
        step_array = np.broadcast_to(step_array, mask.shape)
        episode_valid = episode_array[mask]
        step_valid = step_array[mask]
        final_valid = final_array[mask]
    else:
        # This should not occur for the trainer's [batch, response] tensors,
        # but keeping diagnostics robust is preferable to failing a training
        # run solely because a custom caller supplied a different shape.
        episode_valid = episode_array.reshape(-1)
        step_valid = np.broadcast_to(step_array, episode_array.shape).reshape(-1)
        final_valid = final_array.reshape(-1)

    episode_component = float(episode_advantage_w) * episode_valid
    step_component = float(step_advantage_w) * step_valid
    final_component = final_valid
    episode_abs_mean = (
        float(np.mean(np.abs(episode_component)))
        if episode_component.size
        else 0.0
    )
    step_abs_mean = (
        float(np.mean(np.abs(step_component)))
        if step_component.size
        else 0.0
    )
    episode_rms = (
        float(np.sqrt(np.mean(np.square(episode_component))))
        if episode_component.size
        else 0.0
    )
    step_rms = (
        float(np.sqrt(np.mean(np.square(step_component))))
        if step_component.size
        else 0.0
    )
    final_abs_mean = (
        float(np.mean(np.abs(final_component))) if final_component.size else 0.0
    )
    final_rms = (
        float(np.sqrt(np.mean(np.square(final_component))))
        if final_component.size
        else 0.0
    )
    ratio_defined = episode_abs_mean > 1e-12
    rms_ratio_defined = episode_rms > 1e-12
    metrics.update(
        {
            "crebo/episode_advantage_weight": float(episode_advantage_w),
            "crebo/step_advantage_weight": float(step_advantage_w),
            "crebo/valid_response_token_count": float(np.sum(mask)),
            "crebo/episode_component_abs_mean": episode_abs_mean,
            "crebo/step_component_abs_mean": step_abs_mean,
            "crebo/final_component_abs_mean": final_abs_mean,
            "crebo/episode_component_rms": episode_rms,
            "crebo/step_component_rms": step_rms,
            "crebo/final_component_rms": final_rms,
            "crebo/r_step": float(step_abs_mean / episode_abs_mean)
            if ratio_defined
            else 0.0,
            "crebo/r_step_rms": float(step_rms / episode_rms)
            if rms_ratio_defined
            else 0.0,
            "crebo/r_step_defined": float(ratio_defined),
            "crebo/r_step_rms_defined": float(rms_ratio_defined),
        }
    )

    sorted_positive = sorted(edge_records, key=lambda r: r["a_step"], reverse=True)
    sorted_negative = sorted(edge_records, key=lambda r: r["a_step"])
    sorted_abs = sorted(edge_records, key=lambda r: abs(r["a_step"]), reverse=True)
    top_k = max(int(top_k), 0)
    return {
        "metrics": metrics,
        "top_positive_edges": sorted_positive[:top_k],
        "top_negative_edges": sorted_negative[:top_k],
        "top_abs_edges": sorted_abs[:top_k],
        "edge_record_count": len(edge_records),
    }


def compute_crebo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    anchor_obs: np.ndarray,
    next_obs: np.ndarray,
    actions: np.ndarray,
    index: np.ndarray,
    traj_index: np.ndarray,
    episode_scores: np.ndarray | None = None,
    epsilon: float = 1e-6,
    episode_advantage_w: float = 1.0,
    step_advantage_w: float = 5.0,
    lambda_cost: float = 0.1,
    alpha: float = 0.0,
    bellman_gamma: float = 0.98,
    v0: float | None = None,
    mode: str = "mean_std_norm",
    use_cost: bool = False,
    singleton_action_backup: Any = "none",
    singleton_decay: float = 0.98,
    singleton_alpha: float | None = None,
    confidence_enable: Any = False,
    confidence_ka: float = 4.0,
    confidence_ks: float = 4.0,
    std_floor: float = 0.1,
    min_anchor_count: int = 2,
    min_action_count: int = 1,
    min_success_prob: float = 1e-3,
    ridge: float = 1e-6,
    terminal_success: str = "success",
    terminal_failure: str = "failure",
    backup_depth: int = -1,
    return_diagnostics: bool = False,
    diagnostics_top_k: int = 20,
    diagnostics_max_text_chars: int = 240,
    timing: dict[str, float] | None = None,
):
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown CREBO mode: {mode}")

    response_length = response_mask.shape[-1]
    device = response_mask.device

    if episode_advantage_w != 0:
        episode_start = time.perf_counter()
        episode_advantages = episode_norm_reward(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            traj_index=traj_index,
            epsilon=epsilon,
            remove_std=remove_std,
        )
        _accumulate_timing(
            timing,
            "episode_advantage",
            time.perf_counter() - episode_start,
        )
    else:
        episode_advantages = torch.zeros_like(response_mask, dtype=torch.float32)

    scores = token_level_rewards.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
    episode_scores_arr = None if episode_scores is None else np.asarray(episode_scores, dtype=np.float64)
    step_scalars = np.zeros(len(anchor_obs), dtype=np.float32)
    diag_accumulator = defaultdict(list)
    edge_records = []
    core_start = time.perf_counter()

    for uid in np.unique(index):
        group_indices = np.where(index == uid)[0]
        sample_adv, diagnostics, group_edge_records = _compute_group_crebo_step_advantages(
            group_uid=uid,
            group_indices=group_indices,
            anchor_obs=anchor_obs,
            next_obs=next_obs,
            actions=actions,
            traj_uids=traj_index,
            scores=scores,
            episode_scores=episode_scores_arr,
            alpha=alpha,
            bellman_gamma=bellman_gamma,
            v0=v0,
            lambda_cost=lambda_cost,
            use_cost=use_cost,
            singleton_action_backup=singleton_action_backup,
            singleton_decay=singleton_decay,
            singleton_alpha=singleton_alpha,
            confidence_enable=confidence_enable,
            confidence_ka=confidence_ka,
            confidence_ks=confidence_ks,
            std_floor=std_floor,
            min_anchor_count=min_anchor_count,
            min_action_count=min_action_count,
            min_success_prob=min_success_prob,
            ridge=ridge,
            terminal_success=terminal_success,
            terminal_failure=terminal_failure,
            backup_depth=backup_depth,
            epsilon=epsilon,
            max_record_text_chars=diagnostics_max_text_chars,
            timing=timing,
        )
        for sample_idx, value in sample_adv.items():
            step_scalars[sample_idx] = value
        for key, value in diagnostics.items():
            diag_accumulator[key].append(value)
        edge_records.extend(group_edge_records)

    _accumulate_timing(
        timing,
        "crebo_core_total",
        time.perf_counter() - core_start,
    )

    if diag_accumulator:
        diag_msg = ", ".join(f"{key}={np.mean(values):.3f}" for key, values in sorted(diag_accumulator.items()))
        print(f"[CREBO] {diag_msg}")

    step_tensor = torch.tensor(step_scalars, dtype=torch.float32, device=device)
    step_advantages = step_tensor.unsqueeze(-1).expand(-1, response_length) * response_mask
    scores_tensor = episode_advantage_w * episode_advantages + step_advantage_w * step_advantages
    if return_diagnostics:
        diagnostics_start = time.perf_counter()
        diagnostics = _build_diagnostics(
            diag_accumulator=diag_accumulator,
            edge_records=edge_records,
            episode_advantages=episode_advantages,
            step_scalars=step_scalars,
            final_advantages=scores_tensor,
            response_mask=response_mask,
            episode_advantage_w=episode_advantage_w,
            step_advantage_w=step_advantage_w,
            top_k=diagnostics_top_k,
        )
        _accumulate_timing(
            timing,
            "crebo_diagnostics",
            time.perf_counter() - diagnostics_start,
        )
        return scores_tensor, scores_tensor, diagnostics
    return scores_tensor, scores_tensor
