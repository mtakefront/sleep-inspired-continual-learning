#!/bin/bash
# =============================================================================
# Sleep Stage 1 (memory consolidation) for Qwen3-4B.
# Submit from inside the sleep-inspired-continual-learning folder on Explorer:
#
#   mkdir -p logs
#   sbatch --time=00:45:00 run_sleep_stage1.sbatch --steps 2 --batch-size 4 --gen-len 256 --run-name sleep_smoke
#                                                    # quick test first
#   sbatch run_sleep_stage1.sbatch                   # full run (H200)
#   sbatch --gres=gpu:a100:1 run_sleep_stage1.sbatch # or an A100
#
# Resumable: if the job hits its time limit, submit the same command again.
# Anything after the script name is passed to sleep_stage1.py.
# =============================================================================
#SBATCH --job-name=sleep-stage1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00                  # gpu partition maximum
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda3/2024.06 cuda/12.8.0
eval "$(conda shell.bash hook)"
conda activate "$HOME/envs/pydl"

export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation

echo "Job $SLURM_JOB_ID on $(hostname) - $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python sleep_stage1.py "$@"

echo "Finished $(date)"
