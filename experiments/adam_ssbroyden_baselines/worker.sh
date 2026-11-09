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
if [[ "${BASELINE_ENV_READY:-0}" != 1 ]]; then
  "${HOME}/.local/bin/uv" pip install --python "${BASELINE_ROOT}/venv/bin/python" \
    'jax[cuda12]==0.8.2' 'optax==0.2.6' 'equinox==0.13.8' 'lineax==0.1.0' \
    pytest mpmath 'wandb==0.31.0' -e "${SSBROYDEN_SOURCE}/optimistix"
fi
"${BASELINE_ROOT}/venv/bin/python" - <<'PY'
import jax
import jax.numpy as jnp
devices = jax.devices()
if len(devices) != 1 or devices[0].platform != "gpu":
    raise RuntimeError(f"Expected exactly one allocated GPU, got {devices}")
x = jnp.ones(2, dtype=jnp.float64)
if x.dtype != jnp.float64:
    raise RuntimeError("FP64 is disabled")
print("Allocated FP64 runtime:", devices, flush=True)
PY
"${BASELINE_ROOT}/venv/bin/python" -m pytest -q \
  tests/test_baseline_ssbroyden.py tests/test_baseline_runner.py
"${BASELINE_ROOT}/venv/bin/python" -m experiments.adam_ssbroyden_baselines.study \
  --root "${BASELINE_ROOT}/runs" --source "${SSBROYDEN_SOURCE}" \
  --require-gpu --wandb-mode online "$@"
