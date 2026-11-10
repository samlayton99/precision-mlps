#!/usr/bin/env bash
#SBATCH --job-name=fp64-addons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=08:00:00
set -euo pipefail
: "${BASELINE_ROOT:?Set the existing durable experiment root}"
: "${BASELINE_CODE:?Set the immutable code snapshot}"
: "${ADDON_ROOT:?Set a new output root for this campaign}"
cd "${BASELINE_CODE}"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export SSBROYDEN_SOURCE="${BASELINE_ROOT}/dependencies/ssbroyden"
PYTHON="${BASELINE_ROOT}/venv/bin/python"
"$PYTHON" -m experiments.adam_ssbroyden_baselines.addon_study \
  --baseline-root "${BASELINE_ROOT}" --root "${ADDON_ROOT}" "$@"
