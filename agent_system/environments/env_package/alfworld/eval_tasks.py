"""Opt-in, one-episode-per-task ALFWorld evaluation and driver-side audit records.

This module deliberately has no Ray, Torch, or TextWorld dependencies so manifest
validation and outcome accounting can also run in CPU-only preparation tools.
"""

import copy
import json
import math
import os
from pathlib import Path


EVAL_SPLITS = {
    "eval_in_distribution": "valid_seen",
    "eval_out_of_distribution": "valid_unseen",
}


def canonical_gamefile(gamefile):
    return str(Path(gamefile).expanduser().resolve())


def validate_gamefile(info, expected):
    """Require the actual reset identity; never silently substitute the manifest."""
    actual = info.get("extra.gamefile")
    if isinstance(actual, (list, tuple)):
        actual = actual[0] if len(actual) == 1 else None
    if not actual or canonical_gamefile(actual) != canonical_gamefile(expected):
        raise ValueError(f"Fixed ALFWorld task mismatch: expected {expected!r}, got {actual!r}")


def fixed_game_environment(base_env, gamefile):
    """Keep the shared collection untouched when initializing each Ray worker."""
    worker_base = copy.deepcopy(base_env)
    worker_base.game_files = [gamefile]
    worker_base.num_games = 1
    return worker_base


def load_eval_tasks(manifest_path, game_files, *, eval_dataset, is_train, env_num, group_n):
    if is_train:
        raise ValueError("Fixed ALFWorld task manifests are evaluation-only")
    if group_n != 1:
        raise ValueError("Fixed ALFWorld evaluation requires group_n=1")
    with open(manifest_path, encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != "alfworld_eval_tasks.v1":
        raise ValueError("Unsupported ALFWorld task manifest schema_version")
    expected_split = EVAL_SPLITS.get(eval_dataset)
    if expected_split is None or manifest.get("split") != expected_split:
        raise ValueError("ALFWorld manifest split does not match eval_dataset")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks or len(tasks) != env_num:
        raise ValueError("Fixed ALFWorld evaluation requires env_num == len(manifest tasks) > 0")
    pool = [canonical_gamefile(path) for path in game_files]
    if len(set(pool)) != len(pool):
        raise ValueError("Actual ALFWorld filtered pool contains duplicate game files")
    normalized = []
    for task in tasks:
        path = task.get("gamefile")
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError("Manifest gamefile paths must be absolute")
        task = dict(task, gamefile=canonical_gamefile(path))
        if not Path(task["gamefile"]).is_file():
            raise ValueError(f"Manifest gamefile does not exist: {path}")
        with open(Path(path).with_name("traj_data.json"), encoding="utf-8") as stream:
            trajectory = json.load(stream)
        if task.get("task_type") != trajectory["task_type"]:
            raise ValueError(f"Manifest task_type disagrees with traj_data.json: {path}")
        if "scene" not in task or task["scene"] != trajectory["scene"]["floor_plan"]:
            raise ValueError(f"Manifest scene disagrees with traj_data.json: {path}")
        normalized.append(task)
    paths = [task["gamefile"] for task in normalized]
    if len(set(paths)) != len(paths):
        raise ValueError("ALFWorld task manifest contains duplicate game files")
    if set(paths) != set(pool):
        missing = len(set(pool) - set(paths))
        extra = len(set(paths) - set(pool))
        raise ValueError(f"ALFWorld manifest must match the full filtered pool (missing={missing}, extra={extra})")
    return normalized


class FixedTaskEvaluation:
    """Driver-owned outcomes, with optional complete repeated evaluation rounds."""

    def __init__(self, tasks, max_steps, records_path=None, *, allow_repeats=False):
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError("Fixed ALFWorld evaluation requires a positive integer max_steps")
        if not isinstance(allow_repeats, bool):
            raise ValueError("Fixed ALFWorld allow_repeats must be a boolean")
        self.tasks = tasks
        self.max_steps = max_steps
        self.allow_repeats = allow_repeats
        self.evaluation_round = -1
        self.records_path = Path(records_path) if records_path else None
        if self.records_path is not None:
            self.records_path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation catches accidental reuse even before the first outcome.
            with self.records_path.open("x", encoding="utf-8"):
                pass
        self.started = False
        self.finished = [False] * len(tasks)
        self.lengths = [0] * len(tasks)
        self.returns = [0.0] * len(tasks)
        self.terminal_observations = {}

    def begin_reset(self):
        if self.started:
            if not self.allow_repeats:
                raise RuntimeError("Fixed ALFWorld evaluation permits exactly one reset per run")
            if not all(self.finished):
                raise RuntimeError("Finish every fixed ALFWorld task before starting another evaluation round")
        # A partially failed reset is not retryable in the same audit run.
        self.started = True
        self.evaluation_round += 1
        self.finished = [False] * len(self.tasks)
        self.lengths = [0] * len(self.tasks)
        self.returns = [0.0] * len(self.tasks)
        self.terminal_observations = {}

    def validate_reset(self, index, info):
        validate_gamefile(info, self.tasks[index]["gamefile"])

    def active_indices(self):
        if not self.started:
            raise RuntimeError("Reset fixed ALFWorld evaluation before stepping")
        return [index for index, finished in enumerate(self.finished) if not finished]

    def observe_step(self, index, info, reward, done):
        if not self.started or self.finished[index]:
            raise RuntimeError("Cannot record a step outside an active fixed ALFWorld episode")
        task = self.tasks[index]
        # TextWorld may omit gamefile after reset, but any identity it supplies must match.
        if info.get("extra.gamefile") is not None:
            validate_gamefile(info, task["gamefile"])
        info["extra.gamefile"] = task["gamefile"]
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError("ALFWorld episode reward must be finite")
        self.lengths[index] += 1
        self.returns[index] += reward
        success = bool(info["won"])
        timed_out = self.lengths[index] >= self.max_steps
        terminal = success or bool(done) or timed_out
        if terminal:
            record = {
                "schema_version": "alfworld_eval_outcome.v1",
                "task_index": index,
                "gamefile": task["gamefile"],
                "task_type": task["task_type"],
                "scene": task["scene"],
                "success": success,
                "episode_length": self.lengths[index],
                "episode_return": self.returns[index],
                "termination": "success" if success else "max_steps" if timed_out else "done",
            }
            if self.allow_repeats:
                # Round 0 is the first evaluation, independently of trainer step.
                record["evaluation_round"] = self.evaluation_round
            if self.records_path is not None:
                with self.records_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            self.finished[index] = True
        return terminal
