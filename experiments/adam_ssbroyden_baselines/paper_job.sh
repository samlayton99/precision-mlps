#!/bin/bash
set -euo pipefail
mode=${1:?mode}
root=${2:?root}
phase=${3:-gate}
attempt=${4:-0}
base=${PRECISION_BASE:?}
cd "${PAPER_CODE:?}"
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export WANDB_BASE_URL=https://api.forge.coreweave.com
# SDK service sockets belong to the submitting process/node, not the next job.
unset WANDB_SERVICE _WANDB_SERVICE
# A controller's core mask is invalid for jobs placed on different cores.
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE
export MPLCONFIGDIR="$root/matplotlib-cache"
export PYTHONPATH="$PWD:$base/dependencies/ssbroyden:$base/report-deps"
if [[ "$mode" == advance ]]; then export JAX_PLATFORMS=cpu; else unset JAX_PLATFORMS; fi
case "$mode" in
  gate)
    srun --cpu-bind=cores --ntasks=1 --gpus=1 "$base/venv/bin/python" -m pytest -q \
      tests/test_baseline_paper_initialization.py tests/test_baseline_paper_study.py \
      tests/test_baseline_campaign_run.py tests/test_baseline_bfgs.py tests/test_baseline_ssbroyden.py
    srun --cpu-bind=cores --ntasks=1 --gpus=1 "$base/venv/bin/python" -m experiments.adam_ssbroyden_baselines.paper_gate --root "$root"
    ;;
  worker)
    srun --cpu-bind=cores --ntasks=1 --gpus=1 "$base/venv/bin/python" -m experiments.adam_ssbroyden_baselines.paper_pipeline \
      --root "$root" --worker --phase "$phase" --attempt "$attempt" --index "$SLURM_ARRAY_TASK_ID"
    ;;
  advance)
    srun --cpu-bind=cores --ntasks=1 "$base/venv/bin/python" -m experiments.adam_ssbroyden_baselines.paper_pipeline \
      --root "$root" --phase "$phase" --attempt "$attempt"
    ;;
  reference)
    srun --cpu-bind=cores --ntasks=1 --gpus=1 "$base/venv/bin/python" -m experiments.adam_ssbroyden_baselines.paper_results --root "$root" --reference
    ;;
  *) exit 2;;
esac
