#!/bin/bash
# =============================================================================
# Qwen3-4B on AIME 2024.
# Submit from the repository root (the sleep-inspired-continual-learning folder) on Explorer:
#
#   mkdir -p logs
#   sbatch slurm/run_aime24.sbatch                                   # full run, H200
#   sbatch --gres=gpu:a100:1 slurm/run_aime24.sbatch                 # use an A100 instead
#   sbatch --gres=gpu:v100-sxm2:1 slurm/run_aime24.sbatch            # or a V100
#   sbatch --time=00:30:00 slurm/run_aime24.sbatch --limit 2 --max-new-tokens 2048 --run-name smoke
#                                                              # quick test first
# Anything after the script name is passed to aime24_eval.py.
# Check GPU type names with:  sinfo -p gpu -h -o "%G" | tr ',' '\n' | sort -u
# =============================================================================
#SBATCH --job-name=qwen3-aime24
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
[ -f training/sleep_experts.py ] || { echo "Submit from the repository root: sbatch slurm/<script>.sbatch"; exit 1; }
# The scripts import each other across folders (see README, "Python path")
export PYTHONPATH="$PWD/training:$PWD/benchmarking/evaluation:$PWD/benchmarking/common:$PWD/quantization/runtime${PYTHONPATH:+:$PYTHONPATH}"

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

python benchmarking/evaluation/aime24_eval.py "$@"

echo "Finished $(date)"
