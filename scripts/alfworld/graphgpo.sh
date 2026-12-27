#!/usr/bin/env bash
set -euo pipefail
# Discount shortest-path costs on the sampled transition graph.
# Shared training, validation and resource settings: ../run_main.py.
credit_args=(
  algorithm.adv_estimator=graphgpo
  algorithm.gamma=0.1
  algorithm.graphgpo.step_advantage_w=1.0
  algorithm.graphgpo.episode_advantage_w=1.0
  algorithm.graphgpo.mode=mean_std_norm
  algorithm.graphgpo.enable_similarity=False
  algorithm.graphgpo.normalize_distance=False
)

if [[ ${1:-} == --print-overrides ]]; then
  printf '%s\n' "${credit_args[@]}"
  exit 0
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "${script_dir}/../run_alfworld.sh" "$@" --method graphgpo
