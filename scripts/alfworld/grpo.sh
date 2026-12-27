#!/usr/bin/env bash
set -euo pipefail
# Group-normalized trajectory outcome rewards.
# Shared training, validation and resource settings: ../run_main.py.
credit_args=(
  algorithm.adv_estimator=grpo
  algorithm.gamma=1.0
  algorithm.norm_adv_by_std_in_grpo=True
)

if [[ ${1:-} == --print-overrides ]]; then
  printf '%s\n' "${credit_args[@]}"
  exit 0
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "${script_dir}/../run_alfworld.sh" "$@" --method grpo
