#!/bin/bash
set -euo pipefail
mode=${1:?mode}
root=${2:?root}
phase=${3:-preflight}
attempt=${4:-0}
base=${PRECISION_BASE:?}
cd "${BOOST_CODE:?}"
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export WANDB_BASE_URL=https://api.forge.coreweave.com
unset WANDB_SERVICE _WANDB_SERVICE
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE
export MPLCONFIGDIR="$root/matplotlib-cache"
export PYTHONPATH="$PWD:$base/dependencies/ssbroyden:$base/report-deps"
if [[ "$mode" == worker ]]; then
  unset JAX_PLATFORMS
  srun --cpu-bind=cores --ntasks=1 --gpus=1 "$base/venv/bin/python" -m experiments.adam_ssbroyden_baselines.boosting_study \
    --root "$root" --worker --phase "$phase" --attempt "$attempt" --index "$SLURM_ARRAY_TASK_ID"
else
  export JAX_PLATFORMS=cpu
  if [[ "$mode" == start-width ]]; then
    srun --cpu-bind=cores --ntasks=1 "$base/venv/bin/python" -m experiments.adam_ssbroyden_baselines.boosting_study \
      --root "$root" --parent-root "$base/runs/paper-width-fp64-final-20261111" \
      --pilot-root "$base/runs/boosting-fp64-20261112"
  elif [[ "$mode" == start ]]; then
    srun --cpu-bind=cores --ntasks=1 "$base/venv/bin/python" -m experiments.adam_ssbroyden_baselines.boosting_study \
      --root "$root" --parent-root "$base/runs/paper-width-fp64-final-20261111"
  elif [[ "$mode" == advance ]]; then
    srun --cpu-bind=cores --ntasks=1 "$base/venv/bin/python" -m experiments.adam_ssbroyden_baselines.boosting_study \
      --root "$root" --phase "$phase" --attempt "$attempt"
  else
    exit 2
  fi
fi
