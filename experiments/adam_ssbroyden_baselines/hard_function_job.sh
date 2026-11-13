#!/bin/bash
set -euo pipefail
action=${1:?action}
root=${2:?root}
cd "${HARD_CODE:?}"
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export WANDB_BASE_URL=https://api.forge.coreweave.com
export MPLCONFIGDIR="$root/matplotlib-cache"
export PYTHONPATH="$PWD:${PRECISION_BASE:?}/dependencies/ssbroyden:$PRECISION_BASE/report-deps"
unset WANDB_SERVICE _WANDB_SERVICE JAX_PLATFORMS
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE
arguments=(--root "$root" --action "$action")
if [[ "$action" == worker ]]; then arguments+=(--seed "${3:?seed}"); fi
srun --cpu-bind=cores --ntasks=1 --gpus=1 "$PRECISION_BASE/venv/bin/python" \
  -m experiments.adam_ssbroyden_baselines.hard_function_slurm "${arguments[@]}"
