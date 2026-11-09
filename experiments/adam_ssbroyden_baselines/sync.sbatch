#!/usr/bin/env bash
# Submit with afterany:<training-job> so offline streams are no longer being written.
set -euo pipefail
: "${BASELINE_ROOT:?Set the durable experiment root}"
shopt -s nullglob globstar
files=("${BASELINE_ROOT}"/runs/**/wandb/offline-run-*/run-*.wandb)
if (( ${#files[@]} == 0 )); then
  echo "No offline runs to upload"
  exit 0
fi
srun --ntasks=1 env CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu \
  "${BASELINE_ROOT}/venv/bin/wandb" sync --yes -n 1 \
  --entity hazy-research --project precision-mlps-baselines "${files[@]}"
