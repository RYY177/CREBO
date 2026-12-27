#!/usr/bin/env bash
set -euo pipefail
# Discount trajectory returns and compare visits to the same anchor.
# Shared training, validation and resource settings: ../run_main.py.
credit_args=(
  algorithm.adv_estimator=gigpo
  algorithm.gamma=0.95
  algorithm.gigpo.step_advantage_w=1.0
  algorithm.gigpo.mode=mean_std_norm
  algorithm.gigpo.enable_similarity=False
)

if [[ ${1:-} == --print-overrides ]]; then
  printf '%s\n' "${credit_args[@]}"
  exit 0
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "${script_dir}/../run_alfworld.sh" "$@" --method gigpo
