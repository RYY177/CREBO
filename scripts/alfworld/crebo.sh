#!/usr/bin/env bash
set -euo pipefail
# Exact empirical Bellman fixed point over observed transitions (backup_depth=-1).
# Shared training, validation and resource settings: ../run_main.py.
credit_args=(
  algorithm.adv_estimator=crebo
  algorithm.gamma=1.0
  algorithm.crebo.step_advantage_w=5.0
  algorithm.crebo.episode_advantage_w=1.0
  algorithm.crebo.mode=mean_std_norm
  algorithm.crebo.bellman_gamma=0.98
  algorithm.crebo.backup_depth=-1
)

if [[ ${1:-} == --print-overrides ]]; then
  printf '%s\n' "${credit_args[@]}"
  exit 0
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "${script_dir}/../run_alfworld.sh" "$@" --method crebo
