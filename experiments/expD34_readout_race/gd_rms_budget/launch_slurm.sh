#!/usr/bin/env bash
# Submit with sbatch; arguments: staged root, pilot|run, optional assignment file.
#SBATCH --partition=all
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
study_root="$1"
study_action="$2"
assignment_path="${3:-}"
: "${SLURM_JOB_ID:?Submit through sbatch}"
export PYTHONPATH="${study_root}/code"
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
if [[ "$study_action" == pilot ]]; then
  srun --ntasks=1 --gres=gpu:1 bash -c '
    test -n "${CUDA_VISIBLE_DEVICES:-}"
    scontrol show job "$SLURM_JOB_ID"
    scontrol show step "$SLURM_JOB_ID.$SLURM_STEP_ID"
    exec "$1/venv/bin/python" -m experiments.expD34_readout_race.gd_rms_budget.run \
      --inputs "$1/inputs" --output "$1/evidence/pilots/slurm" --backend slurm --pilot
  ' bash "$study_root"
else
  srun --ntasks=1 --gres=gpu:1 bash -c '
    test -n "${CUDA_VISIBLE_DEVICES:-}"
    scontrol show job "$SLURM_JOB_ID"
    scontrol show step "$SLURM_JOB_ID.$SLURM_STEP_ID"
    exec "$1/venv/bin/python" -m experiments.expD34_readout_race.gd_rms_budget.run \
      --inputs "$1/inputs" --output "$1/evidence/runs" --backend slurm \
      --assignment "$2" --task "$SLURM_ARRAY_TASK_ID" --seconds 3300
  ' bash "$study_root" "$assignment_path"
fi
