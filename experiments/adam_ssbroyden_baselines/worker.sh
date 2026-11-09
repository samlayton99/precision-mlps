#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside Slurm}"
: "${SLURM_STEP_ID:?Run inside srun}"
: "${CUDA_VISIBLE_DEVICES:?Missing allocated GPU mask}"
scontrol show job "${SLURM_JOB_ID}"
scontrol show step "${SLURM_JOB_ID}.${SLURM_STEP_ID}"
if [[ ! -x "${BASELINE_ROOT}/venv/bin/python" ]]; then
  "${HOME}/.local/bin/uv" venv --python 3.12 "${BASELINE_ROOT}/venv"
fi
"${HOME}/.local/bin/uv" pip install --python "${BASELINE_ROOT}/venv/bin/python" \
  'jax[cuda12]==0.8.2' 'optax==0.2.6' 'equinox==0.13.8' 'lineax==0.1.0' \
  pytest mpmath wandb -e "${SSBROYDEN_SOURCE}/optimistix"
"${BASELINE_ROOT}/venv/bin/python" -m pytest -q \
  tests/test_baseline_ssbroyden.py tests/test_baseline_runner.py
"${BASELINE_ROOT}/venv/bin/python" -m experiments.adam_ssbroyden_baselines.study \
  --root "${BASELINE_ROOT}/runs" --source "${SSBROYDEN_SOURCE}" \
  --require-gpu --wandb-mode online "$@"
