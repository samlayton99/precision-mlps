#!/usr/bin/env bash
#SBATCH --job-name=fp64-addons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem=32G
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
srun --exclusive --exact -N1 -n1 -c2 --gres=gpu:1 --mem=16G "$PYTHON" -m pytest -q \
  tests/test_baseline_ssbroyden.py tests/test_baseline_runner.py tests/test_baseline_addons.py \
  tests/test_baseline_addon_study.py -k 'not 80_digit'
"$PYTHON" -m experiments.adam_ssbroyden_baselines.addon_study \
  --baseline-root "${BASELINE_ROOT}" --root "${ADDON_ROOT}" "$@"
