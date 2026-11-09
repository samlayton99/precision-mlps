#!/usr/bin/env bash
# Resources are selected at submission from live Together Slurm state.
set -euo pipefail
: "${BASELINE_ROOT:?Set the durable experiment root}"
cd "${BASELINE_CODE:-${BASELINE_ROOT}/code}"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export SSBROYDEN_SOURCE="${BASELINE_ROOT}/dependencies/ssbroyden"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  shared_handoff=false
  for argument in "$@"; do
    if [[ "$argument" == --handoff-from ]]; then shared_handoff=true; fi
  done
  if [[ "$shared_handoff" != true ]]; then
    echo 'Independent array jobs require --handoff-from with one archived Adam run' >&2
    exit 1
  fi
  recipes=(custom-curv1e-32 library-curv1e-32 custom-curv1e-50 library-curv1e-50 \
    custom-curv2.220446049250313e-16 library-curv2.220446049250313e-16)
  set -- "$@" --only-recipe "${recipes[${SLURM_ARRAY_TASK_ID}]}"
fi
srun --ntasks=1 bash experiments/adam_ssbroyden_baselines/worker.sh "$@"
