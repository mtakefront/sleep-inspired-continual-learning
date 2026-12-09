#!/bin/bash
# =============================================================================
# Sleep Stage 2 (dreaming) for Qwen3-4B, starting from the Stage 1 experts.
# After Stage 1 has finished, submit from the repository root (the
# sleep-inspired-continual-learning folder) on Explorer:
#
#   mkdir -p logs
#   sbatch --time=01:00:00 slurm/run_sleep_stage2.sbatch --rounds 1 --tasks-per-round 2 --dreams 3 \
#          --tau-samples 4 --no-thinking --tau-len 768 --dream-len 384 --run-name sleep_stage2_smoke
#                                                      # quick test first
#   sbatch slurm/run_sleep_stage2.sbatch                     # full run (A100)
#   sbatch --gres=gpu:h200:1 slurm/run_sleep_stage2.sbatch   # or an H200
#
# Resumable: if the job hits its time limit, submit the same command again.
# Anything after the script name is passed to sleep_stage2.py.
# =============================================================================
#SBATCH --job-name=sleep-stage2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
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

export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation

echo "Job $SLURM_JOB_ID on $(hostname) - $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python training/sleep_stage2.py "$@"

echo "Finished $(date)"
