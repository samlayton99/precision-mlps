#!/usr/bin/env bash
# Resources are selected at submission from live Together Slurm state.
set -euo pipefail
: "${BASELINE_ROOT:?Set the durable experiment root}"
cd "${BASELINE_CODE:-${BASELINE_ROOT}/code}"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export SSBROYDEN_SOURCE="${BASELINE_ROOT}/dependencies/ssbroyden"
srun --ntasks=1 bash experiments/adam_ssbroyden_baselines/worker.sh "$@"
