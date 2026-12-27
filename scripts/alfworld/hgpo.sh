#!/usr/bin/env bash
set -euo pipefail
# Compare returns within nested groups of anchor histories.
# Shared training, validation and resource settings: ../run_main.py.
credit_args=(
  algorithm.adv_estimator=hgpo
  algorithm.gamma=0.95
  algorithm.hgpo.mode=mean_std_norm
  algorithm.hgpo.length_weight_alpha=1.0
  algorithm.hgpo.base_group=False
)

if [[ ${1:-} == --print-overrides ]]; then
  printf '%s\n' "${credit_args[@]}"
  exit 0
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "${script_dir}/../run_alfworld.sh" "$@" --method hgpo
