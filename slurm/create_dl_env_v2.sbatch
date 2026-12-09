#!/bin/bash
# =============================================================================
# Create the deep learning conda env for the CS5130 Qwen3 project on Explorer.
#
#   Python 3.12  |  PyTorch built for CUDA 12.8  |  module cuda/12.8.0
#   + INT8 libraries:
#       llm-compressor      (Red Hat) quantizes the model to INT8 (W8A8 / W8A16)
#       compressed-tensors  lets transformers load and run the INT8 model it saves
#       bitsandbytes        (in the base list) LLM.int8(), an alternative INT8 path in transformers
#   vLLM is NOT installed: it brings its own PyTorch, recent builds may need a newer
#   CUDA than Explorer's driver (570, CUDA 12.8), and it can't run the Sleep experts.
#
# Two ways to run it:
#   A. Same versions as the env used for the H200 runs (recommended): the lock file is
#      envs/explorer-pydl-requirements-lock.txt (the final "pip freeze" of ~/envs/pydl).
#      Every package is installed at exactly that version (override with LOCK_FILE=...).
#   B. LOCK_FILE pointing to a missing file: installs the newest versions (may differ from the
#      original env).
#
# Submit from the Explorer LOGIN node, from the repository root:
#     mkdir -p logs && sbatch slurm/create_dl_env_v2.sbatch
#     sbatch --export=ALL,WITH_LLMCOMPRESSOR=0 slurm/create_dl_env_v2.sbatch   # skip llm-compressor
#     squeue -u $USER                       # PD = waiting, R = running
#     tail -f logs/create-dl-env.<jobid>.out # follow the log (Ctrl-C stops watching only)
#
# What this job creates or changes (nothing else):
#   ~/envs/pydl/                     the environment (same path the project's sbatch files use)
#   ~/envs/pydl/torch-pins.txt       PyTorch versions, for later "pip install <pkg> -c torch-pins.txt"
#   ~/envs/pydl/requirements-lock.txt  what was finally installed
#   ~/.conda/environments.txt        conda adds one line here automatically
#   /scratch/$USER/.cache/, /scratch/$USER/tmp   download/build caches
#   ./create-dl-env.<jobid>.out      this log
# It does NOT edit ~/.bashrc or ~/.condarc and does not register a Jupyter kernel.
# If ~/envs/pydl already exists it is reused (re-running continues an unfinished install).
# Runs on a CPU node: no GPU is needed to install.
# =============================================================================
#SBATCH --job-name=create-dl-env
#SBATCH --partition=courses          # class accounts; use "short" if you have access to it
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/create-dl-env.%j.out

set -eo pipefail     # stop at the first error

ENV_PATH="$HOME/envs/pydl"
PYTHON_VERSION="3.12"
CUDA_MODULE="cuda/12.8.0"
ANACONDA_MODULE="anaconda3/2024.06"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"   # PyTorch built for CUDA 12.8
LOCK_FILE="${LOCK_FILE:-${SLURM_SUBMIT_DIR:-$PWD}/envs/explorer-pydl-requirements-lock.txt}"
WITH_LLMCOMPRESSOR="${WITH_LLMCOMPRESSOR:-1}"

echo "Job $SLURM_JOB_ID on $(hostname) - $(date)"

# --- Downloads and temporary build files go to /scratch, not the 75 GB home ---
mkdir -p "/scratch/$USER/.cache/pip" "/scratch/$USER/.cache/conda-pkgs" "/scratch/$USER/tmp"
export PIP_CACHE_DIR="/scratch/$USER/.cache/pip"
export CONDA_PKGS_DIRS="/scratch/$USER/.cache/conda-pkgs"
export TMPDIR="/scratch/$USER/tmp"

# --- Modules: RC's conda + CUDA toolkit (toolkit is only used to compile GPU code) ---
module load "$ANACONDA_MODULE"
module load "$CUDA_MODULE"
echo "Loaded: $(module list 2>&1 | tr -s ' ' | tail -n +2)"
nvcc --version | tail -n 2

# --- Step 1: create the env (Python + pip only, from conda-forge) ---
eval "$(conda shell.bash hook)"
if [ -x "$ENV_PATH/bin/python" ]; then
    echo "== $ENV_PATH already exists, reusing it"
else
    echo "== Step 1: creating $ENV_PATH with Python $PYTHON_VERSION"
    mkdir -p "$(dirname "$ENV_PATH")"
    conda create -y --prefix "$ENV_PATH" --override-channels -c conda-forge \
        "python=$PYTHON_VERSION" pip
fi
conda activate "$ENV_PATH"
python -m pip install --upgrade pip setuptools wheel

if [ -f "$LOCK_FILE" ]; then
    # --- Steps 2-3 (A): exact versions from the original env ---
    echo "== Steps 2-3: installing the exact versions listed in $LOCK_FILE"
    # Drop comments, editable installs and "name @ file://..." lines (local builds that can't be reinstalled).
    USED_LOCK="$ENV_PATH/pydl-lock.used.txt"
    grep -vE '^[[:space:]]*(#|-e[[:space:]])| @ ' "$LOCK_FILE" | grep -vE '^[[:space:]]*$' > "$USED_LOCK" || true
    echo "Using $(wc -l < "$USED_LOCK") of $(grep -cvE '^[[:space:]]*$' "$LOCK_FILE") lines (skipped: local/editable builds)"
    # torch==X+cu128 only exists on the PyTorch index; everything else comes from PyPI.
    python -m pip install -r "$USED_LOCK" --extra-index-url "$TORCH_INDEX"
    grep -iE '^(torch|torchvision|torchaudio)==' "$USED_LOCK" > "$ENV_PATH/torch-pins.txt"
    CONSTRAINTS="$USED_LOCK"      # later installs may not change any of these versions
else
    # --- Steps 2-3 (B): newest versions ---
    echo "== No $LOCK_FILE found: installing the newest versions (may differ from the original env)"
    echo "== Step 2: installing PyTorch"
    python -m pip install torch torchvision torchaudio --index-url "$TORCH_INDEX"
    # Pin the installed PyTorch so later installs cannot replace it with another build.
    python -m pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > "$ENV_PATH/torch-pins.txt"

    echo "== Step 3: installing libraries"
    python -m pip install -c "$ENV_PATH/torch-pins.txt" \
        numpy scipy pandas pyarrow scikit-learn statsmodels \
        matplotlib seaborn tqdm pyyaml h5py \
        jupyterlab ipykernel ipywidgets \
        lightning torchmetrics timm einops tensorboard torchinfo \
        transformers datasets accelerate peft evaluate safetensors huggingface_hub sentencepiece \
        bitsandbytes \
        xgboost lightgbm catboost optuna \
        opencv-python-headless pillow scikit-image albumentations \
        wandb
    CONSTRAINTS="$ENV_PATH/torch-pins.txt"
fi
echo "Pinned: $(tr '\n' ' ' < "$ENV_PATH/torch-pins.txt")"

# --- Step 4: INT8 libraries (must fit the versions above, or they are skipped) ---
LLMC_OK=0
if [ "$WITH_LLMCOMPRESSOR" = "1" ]; then
    echo "== Step 4: installing INT8 libraries (llm-compressor, compressed-tensors)"
    if python -m pip install -c "$CONSTRAINTS" llmcompressor compressed-tensors; then
        LLMC_OK=1
    else
        echo "WARNING: llm-compressor needs package versions that differ from this env's"
        echo "         (pip's message above names them). Nothing was changed by that install;"
        echo "         the rest of the env is complete and usable. Decide with your team"
        echo "         before loosening the versions."
        echo "== Step 4b: trying compressed-tensors alone (to load and run INT8 models)"
        python -m pip install -c "$CONSTRAINTS" compressed-tensors \
            || echo "WARNING: compressed-tensors could not be installed either (see above)."
    fi
else
    echo "== Step 4: skipped (WITH_LLMCOMPRESSOR=0)"
fi

# --- Step 5: check and record ---
echo "== Step 5: checking imports"
LLMC_OK=$LLMC_OK python - <<'PY'
import importlib, os
mods = ["numpy", "pandas", "sklearn", "torch", "torchvision", "torchaudio", "lightning",
        "timm", "transformers", "datasets", "accelerate", "peft", "bitsandbytes",
        "xgboost", "lightgbm", "catboost", "cv2", "matplotlib", "wandb"]
mods += ["compressed_tensors"]                       # INT8 checkpoints in transformers
if os.environ.get("LLMC_OK") == "1":
    mods += ["llmcompressor"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:<18} {getattr(mod, '__version__', '')}")
    except ImportError:
        print(f"  {m:<18} NOT INSTALLED")
import torch
print(f"torch built for CUDA {torch.version.cuda}")
PY

python -m pip check || echo "(pip check warnings above are usually harmless)"
python -m pip freeze > "$ENV_PATH/requirements-lock.txt"
conda clean -y --all > /dev/null
echo "Env size: $(du -sh "$ENV_PATH" | cut -f1)"
echo "== DONE $(date)"
