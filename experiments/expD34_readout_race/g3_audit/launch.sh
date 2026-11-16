#!/usr/bin/env bash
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
phase="$2"
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
if [[ "$phase" == pilot ]]; then
  indices='0,4,57'
  updates=5000
else
  indices="$SLURM_ARRAY_TASK_ID"
  updates=100000
fi
srun --ntasks=1 --gres=gpu:1 \
  /data/home/jhu/precision-mlps-g4/venv/bin/python "$study_root/code/replay.py" \
  --inputs "$study_root/inputs" --source "$study_root/source" \
  --output "$study_root/evidence/$phase" --indices "$indices" --updates "$updates"
