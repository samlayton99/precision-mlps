#!/usr/bin/env bash
#SBATCH --job-name=fp64-rescue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
: "${BASELINE_ROOT:?Set the durable experiment root}"
: "${BASELINE_CODE:?Set the immutable source snapshot}"
: "${RESCUE_ROOT:?Set the new rescue output root}"
: "${SLURM_ARRAY_TASK_ID:?Submit the 12 cases as an array limited to two concurrent tasks}"
cd "${BASELINE_CODE}"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 WANDB_BASE_URL=https://api.forge.coreweave.com
PYTHON="${BASELINE_ROOT}/venv/bin/python"
srun "$PYTHON" -m experiments.adam_ssbroyden_baselines.rescue_run \
  --root "$RESCUE_ROOT" --index "$SLURM_ARRAY_TASK_ID" --require-gpu
NAME=$("$PYTHON" -c 'import sys; from experiments.adam_ssbroyden_baselines.rescue_run import cases, case_name; print(case_name(cases()[int(sys.argv[1])]))' "$SLURM_ARRAY_TASK_ID")
srun "$PYTHON" -m experiments.adam_ssbroyden_baselines.rescue_run --verify "$RESCUE_ROOT/$NAME"
