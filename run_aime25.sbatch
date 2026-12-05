#!/bin/bash
# =============================================================================
# Qwen3-4B on AIME 2025.
# Submit from inside the sleep-inspired-continual-learning folder on Explorer:
#
#   mkdir -p logs
#   sbatch --time=00:30:00 run_aime25.sbatch --limit 2 --max-new-tokens 2048 --run-name smoke
#                                                              # quick test first
#   sbatch run_aime25.sbatch                                   # full run, thinking mode, H200
#   sbatch run_aime25.sbatch --no-thinking                     # non-thinking mode
#   sbatch --gres=gpu:a100:1 run_aime25.sbatch                 # use an A100 instead
#   sbatch --gres=gpu:v100-sxm2:1 run_aime25.sbatch            # or a V100
#   sbatch run_aime25.sbatch --experts runs/sleep_stage1_v2/experts   # Sleep Stage 1
#
# Needs aime24_eval.py in the same folder (aime25_eval.py imports it).
# Anything after the script name is passed to aime25_eval.py.
# Results: results/aime25/<run-name>/
# Check GPU type names with:  sinfo -p gpu -h -o "%G" | tr ',' '\n' | sort -u
# =============================================================================
#SBATCH --job-name=qwen3-aime25
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00                  # gpu partition maximum
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda3/2024.06 cuda/12.8.0
eval "$(conda shell.bash hook)"
conda activate "$HOME/envs/pydl"

# Model download (~8 GB) goes to scratch, not the 75 GB home. Scratch is purged
# monthly; the model just downloads again next time.
export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"
export TOKENIZERS_PARALLELISM=false

echo "Job $SLURM_JOB_ID on $(hostname) - $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python aime25_eval.py "$@"

echo "Finished $(date)"
