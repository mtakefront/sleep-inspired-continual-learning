# CS5130: Benchmarking Qwen3, adding Sleep, and running it in INT8

This project has three parts:

1. **Baseline benchmarks** (`notebooks/`): the first experiments. They compare Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B on AIME 2024, GSM8K, GSM-Plus and SQuAD.
2. **Qwen3-4B on AIME, with and without Sleep** (`training/`, `benchmarking/evaluation/`): a benchmark of [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) on AIME 2024 and AIME 2025 with the model card's settings, and our implementation of Stage 1 (memory consolidation) and Stage 2 (dreaming) of *Language Models Need Sleep* (Behrouz et al., arXiv 2606.03979).
3. **W8A8 INT8 quantization and inference benchmarking** (`quantization/`, `benchmarking/desktop_6144/`, `benchmarking/explorer_h200_32k/`): a W8A8 checkpoint of the Qwen3-4B backbone, a runtime that executes its linear layers as real INT8 matrix multiplications (`torch._int_mm`), and AIME 2024 benchmarks of four configurations:

| Config | Backbone | Sleep experts |
|---|---|---|
| **A** BF16 Base | BF16 | none |
| **B** W8A8 Base | W8A8 INT8 | none |
| **C** BF16 Sleep | BF16 | Stage 2 experts, FP32 compute |
| **D** W8A8 Sleep | W8A8 INT8 | Stage 2 experts, FP32 compute |

Two benchmark protocols were run. **Their numbers are not comparable with each other** (see [Protocols](#the-two-int8-benchmark-protocols)):
- **Desktop:** RTX 4070 Ti SUPER, 6,144 new tokens, batch 1, CUDA Graph decode, configs A/B/C/D.
- **Explorer H200:** 32,768 total context tokens, batch 19, batched eager `model.generate`, configs B and D.

## Repository layout

```
README.md
requirements.txt                  packages for training, evaluation and notebooks
training/                         Sleep Stage 1, Stage 2 and the shared expert module
  sleep_experts.py                low-rank experts + router added to the MLPs; load_experts(); probe LoRA for Stage 2
  sleep_stage1.py                 Stage 1: memory consolidation
  sleep_stage2.py                 Stage 2: dreaming
quantization/
  compression/                    makes the W8A8 checkpoint (LLM Compressor, GPTQ)
    quantize_w8a8.py
    recipe.yaml                   recipe written by the run that made the reported checkpoint
    quantization_info.json        calibration record of that run (rows, tokens, versions, GPU)
  runtime/                        loads the checkpoint and runs it in INT8
    w8a8_int_mm.py                W8A8Linear: per-token INT8 activations x INT8 weights via torch._int_mm
    w8a8_int_mm_smoke_local.py    build_model() (W8A8 loader), profiler helpers, and an end-to-end smoke test
benchmarking/
  evaluation/                     existing AIME 2024 / 2025 evaluation (aime24_eval.py, aime25_eval.py)
  common/                         modules shared by both INT8 benchmarks (configs, data, CUDA Graph helpers, reports)
  desktop_6144/                   RTX 4070 Ti SUPER thinking benchmark (aime24_thinking_local.py)
  explorer_h200_32k/              H200 runners: B (aime24_b_int8_thinking.py), D (aime24_d_int8_fp32experts_thinking.py)
slurm/                            Slurm jobs: training, evaluation, H200 benchmarks, Explorer env build
envs/                             pinned environments used for the reported runs
notebooks/                        baseline notebooks
results/                          small final summaries and run metadata (see results/README.md)
```

Not in Git: model weights, `experts.pt`, checkpoints, Hugging Face caches, raw generations and job logs (see `.gitignore`). Run outputs go to `results/<run>/`, `runs/<run>/` and `logs/`, which are ignored, except the summary folders already committed under `results/`.

## Setup

### Python path (needed by every command)

The scripts import each other across folders by module name, for example `from aime24_eval import build_prompt` or `import aime24_bench`. All Python files are kept byte-for-byte as they ran, so the sha256 values in the run logs can be checked against them; see [Provenance](#provenance). Run every command **from the repository root** with these folders on `PYTHONPATH`:

```bash
# bash (Explorer, Linux)
export PYTHONPATH="$PWD/training:$PWD/benchmarking/evaluation:$PWD/benchmarking/common:$PWD/quantization/runtime${PYTHONPATH:+:$PYTHONPATH}"
```
```powershell
# PowerShell (Windows desktop)
$env:PYTHONPATH = "$PWD\training;$PWD\benchmarking\evaluation;$PWD\benchmarking\common;$PWD\quantization\runtime"
```

The Slurm scripts in `slurm/` set this themselves. Submit them from the repository root (`sbatch slurm/<script>.sbatch`); they stop with a message if submitted from elsewhere.

### Environments

| Used for | Environment | Versions recorded by the runs |
|---|---|---|
| Sleep training, AIME evaluation, notebooks | `requirements.txt` (see [Requirements and installation](#requirements-and-installation)) | not recorded for the training runs |
| H200 benchmarks (Explorer) | `~/envs/pydl`, built by `slurm/create_dl_env_v2.sbatch` from `envs/explorer-pydl-requirements-lock.txt` | Python 3.12, torch 2.8.0+cu128, transformers 5.24.0, datasets 5.2.0; driver 570.86.15 |
| W8A8 compression and desktop benchmark (Windows) | `envs/desktop-win-cu128-requirements.txt` (conda env, Python 3.12) | torch 2.11.0+cu128, transformers 5.21.0, datasets 5.2.0, llmcompressor 0.15.0, compressed-tensors 0.20.1 |

The two transformers versions run SDPA decode differently. Compare configurations only within one machine and protocol.

### Checkpoints and data (supplied separately, not in Git)

| What | Put it at | Files and sha256 | Made by |
|---|---|---|---|
| Qwen3-4B BF16 | Hugging Face cache (`HF_HOME`) | `Qwen/Qwen3-4B` revision `1cfa9a7208912126459214e8b04321603b3df60c` | downloaded |
| AIME 2024 | Hugging Face cache | `HuggingFaceH4/aime_2024`, train split, 30 problems | downloaded |
| W8A8 checkpoint (B, D) | `checkpoints/qwen3_4b_w8a8/` | `model.safetensors` `36a6450b34fe5e9bc5462483a6e1860987e7469375bb23d626b1a6d830393d34` (4.41 GB), `config.json` `995777da…`, tokenizer files, `generation_config.json`, `chat_template.jinja`, `recipe.yaml`, `quantization_info.json` | `quantization/compression/quantize_w8a8.py` |
| Stage 2 Sleep experts (C, D) | `checkpoints/latest_experts/` | `experts.pt` `e553912057a8808e6af0b046c665eca8c9212ab297c12d7213191bf832538ba2` (0.24 GB, 108 FP32 tensors), `expert_config.json` `43ba60977b034a28f55901537b395f249e87768bc4ab5840f4f683114d59924b` (5 experts, rank 64, top-2, alpha 128, layers 0–35) | Sleep Stage 2 (`runs/<run-name>/experts/`), provided by Yogesh |

**The same expert files were used by every Sleep configuration:** desktop C, desktop D and H200 D. All three runs logged the same `experts.pt` sha256. The same W8A8 `model.safetensors` was used by desktop B/D and H200 B/D.

Check the files before running:
```bash
sha256sum checkpoints/qwen3_4b_w8a8/model.safetensors checkpoints/latest_experts/experts.pt checkpoints/latest_experts/expert_config.json
```
```powershell
Get-FileHash checkpoints\qwen3_4b_w8a8\model.safetensors, checkpoints\latest_experts\experts.pt, checkpoints\latest_experts\expert_config.json
```

To move them to Explorer, use the transfer node, e.g. `scp -r -o HostName=xfer.discovery.neu.edu checkpoints/qwen3_4b_w8a8 <user>@login.explorer.northeastern.edu:<repo>/checkpoints/`.

The INT8 benchmarks run offline (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`), so cache the model revision and the dataset once with internet access. These commands only download; on Explorer, run them with `HF_HOME=/scratch/$USER/hf_cache`:
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B', revision='1cfa9a7208912126459214e8b04321603b3df60c')"
python -c "from datasets import load_dataset; load_dataset('HuggingFaceH4/aime_2024', split='train')"
```

## Requirements and installation

You need an NVIDIA GPU with bfloat16 support. The training and evaluation scripts were run on an H200 or A100.

The Python packages for training, evaluation and the notebooks are listed in `requirements.txt`:

| Used by | Packages |
|---|---|
| Scripts | `torch`, `transformers`, `datasets` |
| Notebooks | the same, plus `accelerate` (for `device_map="auto"`), `pandas`, `matplotlib`, `ipykernel` |

Only `transformers` has a minimum version: Qwen3 needs 4.51.0 or newer, and older versions fail with `KeyError: 'qwen3'` ([Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B)).

### On Explorer (scripts)

The Slurm jobs load `anaconda3/2024.06` and `cuda/12.8.0` and activate the conda env `~/envs/pydl`. Clone the repository (step 1 of [Running on Explorer](#running-on-explorer)), then create the env in one of two ways:

- **Simple (training and evaluation):** run this on the login node from inside the repository folder:
  ```bash
  module load anaconda3/2024.06
  eval "$(conda shell.bash hook)"
  conda create -y -p ~/envs/pydl python=3.12
  conda activate ~/envs/pydl
  pip install -r requirements.txt
  ```
- **Pinned (the env the H200 INT8 benchmarks ran in):** run `mkdir -p logs && sbatch slurm/create_dl_env_v2.sbatch` from the repository root. It installs every package at the version in `envs/explorer-pydl-requirements-lock.txt`, a `pip freeze` of that env. The H200 runners' preflight requires `torch==2.8.0+cu128`.

On Linux, `pip` installs PyTorch with CUDA included, so no extra step is needed. If you use an env somewhere else, change the `conda activate` line in the `.sbatch` files.

### Locally (notebooks)

On Windows, `pip install torch` gives a CPU-only build, so install the CUDA build first. Get the right command for your system from [pytorch.org](https://pytorch.org/get-started/locally/). For CUDA 12.8 it is:

```powershell
conda create -y -n qwen3-bench python=3.12
conda activate qwen3-bench
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

`pip install -r requirements.txt` keeps the CUDA build that's already installed. Then open a notebook in VS Code and pick this env as the kernel. To use Jupyter in the browser instead, also run `pip install jupyterlab`.

### Locally (W8A8 compression and the desktop benchmark)

```powershell
conda create -y -n cs5130-llmc python=3.12
conda activate cs5130-llmc
pip install -r envs/desktop-win-cu128-requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

### Versions used

`gsm8k_comparison.ipynb` was run with Python 3.12.15, PyTorch 2.10.0 (CUDA 12.8 build), transformers 5.22.2, datasets 5.1.0 and accelerate 1.15.0. The versions in `~/envs/pydl` on Explorer when the training scripts ran weren't recorded. The INT8 benchmark versions are in the [Environments](#environments) table.

## Baseline notebooks

These were the first experiments. Each notebook in `notebooks/` compares Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B on one dataset, loading one model at a time. The saved outputs are kept in the notebooks, so the results can be read without running them.

| Notebook | Dataset | Questions | Max new tokens | Scores |
|---|---|---|---|---|
| `aime24_benchmark.ipynb` | [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) | all 30 | 2,048 | accuracy, parsing failures |
| `gsm8k_comparison.ipynb` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) test | first 100 (change `num_questions`, up to 1,319) | 512 | accuracy, missing answers, truncations |
| `gsmplus_benchmark.ipynb` | [GSM-Plus](https://huggingface.co/datasets/qintongli/GSM-Plus) test | 100 random problems (seed 42), one random variation each | 512 | accuracy, parsing failures |
| `squad_benchmark.ipynb` | [SQuAD 1.1](https://huggingface.co/datasets/rajpurkar/squad) validation | 100 random (seed 42) | 128 | Exact Match, F1 |

All four use greedy decoding, thinking off, batch size 1 and bfloat16. Besides the scores, each one measures generation latency, throughput (generated tokens per second) and peak GPU memory, and plots the three models side by side.

To run one, open it in Jupyter or VS Code with a GPU kernel and run the cells in order.

**These numbers can't be compared with the AIME scripts below.** The notebooks use greedy decoding, thinking off and at most 2,048 new tokens. The scripts follow the Qwen3-4B model card: sampled decoding, thinking on, and up to 32,768 tokens in total.

## AIME 2024 benchmark

`benchmarking/evaluation/aime24_eval.py` benchmarks Qwen3-4B on the 30 problems of [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024). Each answer counts as correct only if the integer in the model's final `\boxed{}` matches the official answer exactly.

| File | What it does |
|---|---|
| `benchmarking/evaluation/aime24_eval.py` | Loads the model, generates answers, scores them, saves the results |
| `slurm/run_aime24.sbatch` | Slurm job: `gpu` partition, 1 H200 (A100 or V100 also work), env `~/envs/pydl` |

### Settings (from the model card)

| | Thinking mode (default) | Non-thinking (`--no-thinking`) |
|---|---|---|
| temperature / top_p / top_k / min_p | 0.6 / 0.95 / 20 / 0 | 0.7 / 0.8 / 20 / 0 |
| Prompt | the problem, then: "Please reason step by step, and put your final answer within \boxed{}." | same |
| Max length | 32,768 tokens in total (prompt + answer) | same |

The model card says not to use greedy decoding, so runs are sampled. A different `--seed` gives slightly different scores.

### Running on Explorer

1. From the Explorer login node, clone the repository into your home directory. You can also upload the folder with OnDemand **Files → Upload** or `scp`.
   ```bash
   cd ~ && git clone https://github.com/mtakefront/sleep-inspired-continual-learning.git
   ```
2. Go into the folder and create the log folder. Slurm writes the job logs there, and jobs fail without it. All `sbatch` commands below are run from this folder.
   ```bash
   cd ~/sleep-inspired-continual-learning && mkdir -p logs
   ```
   If `~/envs/pydl` doesn't exist yet, create it now (see [On Explorer (scripts)](#on-explorer-scripts)).
3. Run a quick test first: 2 problems with short answers, about 10 minutes:
   ```bash
   sbatch --time=00:30:00 slurm/run_aime24.sbatch --limit 2 --max-new-tokens 2048 --run-name smoke
   ```
4. Run the full benchmark:
   ```bash
   sbatch slurm/run_aime24.sbatch
   ```
5. Watch it:
   ```bash
   squeue -u $USER
   ```
   ```bash
   tail -f logs/qwen3-aime24.*.out
   ```

**If the job hits the 8-hour limit:** submit the same command again. Finished problems are saved and skipped.

### Useful options

Add any of these after `slurm/run_aime24.sbatch`:

| Option | Effect |
|---|---|
| `--num-samples 4` | 4 attempts per problem. Reports avg@4, maj@4 (majority vote) and pass@4 (any attempt correct). |
| `--no-thinking` | Non-thinking mode |
| `--limit N` | Only the first N problems |
| `--max-new-tokens N` | Cap the answer length |
| `--batch-size N` | Problems per batch. By default it's set from free GPU memory. |
| `--run-name NAME` | Name of the results folder |
| `--experts DIR` | Load trained Sleep experts (see the Sleep sections below). Results go to a separate folder from the baseline. |

To use a different GPU, put the option before the script name: `sbatch --gres=gpu:a100:1 slurm/run_aime24.sbatch`.

To run it without Slurm, set the [Python path](#python-path-needed-by-every-command) and run `python benchmarking/evaluation/aime24_eval.py` with the same options.

### Results

Each run writes to `results/<run-name>/`:

| File | Contents |
|---|---|
| `generations.jsonl` | For every attempt: the full output, the extracted answer, correct or not, token count, whether the answer was cut off |
| `summary.json` | Overall accuracy and a breakdown per problem |

The job log ends with a table: one row per problem, then the overall scores.

## AIME 2025 benchmark

| File | What it does |
|---|---|
| `benchmarking/evaluation/aime25_eval.py` | The same benchmark on AIME 2025. It imports `aime24_eval.py`, which is in the same folder. |
| `slurm/run_aime25.sbatch` | Slurm job for AIME 2025, same settings as `slurm/run_aime24.sbatch` |

[MathArena/aime_2025](https://huggingface.co/datasets/MathArena/aime_2025) has 30 problems: AIME 2025 I (problems 1–15) and AIME 2025 II (problems 16–30). The model, prompt, sampling settings, scoring and options are the same as for AIME 2024, including `--no-thinking`, `--num-samples`, `--experts` and resubmitting to resume.

1. Quick test:
   ```bash
   sbatch --time=00:30:00 slurm/run_aime25.sbatch --limit 2 --max-new-tokens 2048 --run-name smoke
   ```
2. Full run, with thinking on or off:
   ```bash
   sbatch slurm/run_aime25.sbatch
   ```
   ```bash
   sbatch slurm/run_aime25.sbatch --no-thinking
   ```
3. Sleep Stage 1 experts:
   ```bash
   sbatch slurm/run_aime25.sbatch --experts runs/sleep_stage1_v2/experts
   ```

**Differences from AIME 2024**
- Results go to `results/aime25/<run-name>/`, so a run never resumes into an AIME 2024 folder with the same name.
- Problems are labeled `I-1` … `I-15` and `II-1` … `II-15`.
- `summary.json` and the log also show a separate score for each contest, e.g. `AIME 2025-I avg@1 %`.

**Caution:** the Sleep training data (DeepScaleR) has been checked for overlap with AIME 2024 only, not with AIME 2025.

## Sleep Stage 1: memory consolidation

This implements Stage 1 of *Language Models Need Sleep* (Behrouz et al., arXiv 2606.03979) on Qwen3-4B.

| File | What it does |
|---|---|
| `training/sleep_experts.py` | Adds 5 low-rank experts (rank 64) and a router to every MLP. The original weights stay frozen. |
| `training/sleep_stage1.py` | Generates teacher data, then trains the experts with distillation plus Learning to Imitate |
| `slurm/run_sleep_stage1.sbatch` | Slurm job: `gpu` partition, 1 H200 (`--gres=gpu:a100:1` for an A100) |

**Steps** (from the repository root on Explorer, after `mkdir -p logs`)
1. Quick test, about 15 minutes:
   ```bash
   sbatch --time=00:45:00 slurm/run_sleep_stage1.sbatch --steps 2 --batch-size 4 --gen-len 256 --run-name sleep_smoke2
   ```
2. Leak check: teacher data for 64 problems at full length, no training. About 15–25 minutes on an H200. The last line shows the leak rate.
   ```bash
   sbatch --time=01:00:00 slurm/run_sleep_stage1.sbatch --teacher-only --steps 1 --batch-size 64 --run-name leak_check
   ```
3. Full run: 100 steps × 32 problems, in `runs/sleep_stage1_v2/`. If it hits the time limit, submit the same command again.
   ```bash
   sbatch slurm/run_sleep_stage1.sbatch
   ```
4. Benchmark the trained experts. Results go to `results/Qwen3-4B_thinking_n1_sleep_stage1_v2/`, separate from the baseline.
   ```bash
   sbatch slurm/run_aime24.sbatch --experts runs/sleep_stage1_v2/experts
   ```

**Leaks.** The teacher sometimes writes "the reference solution says…" or "the answer is supposed to be…". The student never sees a reference, so it must not learn to say that. Any teacher answer matching these phrases is marked `"leak": true` in `teacher_data.jsonl` and skipped. Extra problems from a pool (`--pool-factor`, 4× by default) take its place. In the first version, 56% of answers leaked.

**Outputs** go to `runs/<run-name>/`:

| File | Contents |
|---|---|
| `teacher_data.jsonl` | The teacher's answers, generated once, each marked as leaked or not |
| `teacher_stats.json` | How many answers were generated, leaked, and used; how many hit the length cap |
| `train_log.jsonl` | One line per step: learning rate, distillation loss, rewards, gradient norm, time |
| `checkpoint.pt` | Saved every 5 steps, for resuming |
| `experts/` | The final trained experts |

**Choices the paper doesn't specify** (all can be changed with command-line options):
- training data: DeepScaleR, with AIME 2024 overlaps removed
- the teacher's privileged information: a reference solution in a system message, with the same user message as the student
- leaked teacher answers are skipped
- JSD divergence
- λ = 0.5, α = 0.5, γ = 0.5, z₀ = 0.5
- answers capped at 2,048 tokens
- top-2 routing
- the original model as the Yes/No semantic judge

**One change from the paper:** the learning rate is 1e-4 (5-step warmup, then cosine decay to 1e-5) instead of Table 5's 5e-6. With 5e-6, the distillation loss stayed flat for 68 steps in the first full run. To use the paper's value, add `--lr 5e-6`.

## Sleep Stage 2: dreaming

Stage 2 (paper Section 3.4) starts from the Stage 1 experts. The model writes synthetic practice problems ("dreams"), keeps the ones that help, and trains on them. The paper tests dreaming on SQuAD and ARC, not on math, so this math version is our adaptation.

| File | What it does |
|---|---|
| `training/sleep_stage2.py` | Dreams, tests each dream, and updates the experts on the rewarded dreams |
| `slurm/run_sleep_stage2.sbatch` | Slurm job: `gpu` partition, 1 A100 (`--gres=gpu:h200:1` for an H200) |
| `training/sleep_experts.py` | Also has the random-expert switch and the hand-written LoRA used to test dreams |

**One round, for each task**
1. **Task:** one of the 3,200 Stage 1 problems with an integer answer that the model solves sometimes (1–6 of 8 attempts). No new DeepScaleR problems are used.
2. **Before:** 8 attempts at the problem, counting the correct answers.
3. **Dream:** the model writes 6 new practice problems on the same ideas, each with a worked solution. Every router also turns on one random extra expert. Dreams that break the format, have no `\boxed{}` answer, or copy the original problem are dropped.
4. **Select:** keep the 2 dreams with the largest gradient (the paper's importance score), plus 1 random dream.
5. **Test each kept dream:** fine-tune a small LoRA (rank 16) on it, then make 8 attempts again with the same random seed. **Reward 1 if more are correct than before.** Then reset the LoRA, so the next dream starts from the same model.

**After each round (ReST-EM):** the experts train on every rewarded dream in two ways: original problem → the dream (to dream better), and practice problem → its solution (to learn the math). The default is 2 rounds of 32 tasks.

**Steps**
1. Quick test, about 20–30 minutes. It uses short answers with thinking off, so it checks that everything runs, not the results:
   ```bash
   sbatch --time=01:00:00 slurm/run_sleep_stage2.sbatch --rounds 1 --tasks-per-round 2 --dreams 3 --tau-samples 4 --no-thinking --tau-len 768 --dream-len 384 --run-name sleep_stage2_smoke
   ```
2. Full run, in `runs/sleep_stage2/`. Rough estimate: about 5 minutes per task, so about 6 hours on an A100. If it hits the time limit, submit the same command again.
   ```bash
   sbatch slurm/run_sleep_stage2.sbatch
   ```
3. Benchmark:
   ```bash
   sbatch slurm/run_aime24.sbatch --experts runs/sleep_stage2/experts
   ```

**Outputs** go to `runs/<run-name>/`:

| File | Contents |
|---|---|
| `round_N/screen.jsonl` | Correct attempts for each problem checked as a possible task |
| `round_N/tasks.jsonl` | For each task: the before score, every dream (text, valid, copy, importance, after score, reward) |
| `round_N/round_stats.json` | Dreams valid, tested and rewarded; the update's loss |
| `round_N/experts/` | The experts after round N |
| `experts/` | The final experts |

**Our choices** (the paper doesn't specify these for math; all can be changed with command-line options): what a dream is, the before/after test, 6 dreams with 2 + 1 kept, 8 attempts of up to 2,048 tokens, dreams of up to 1,024 tokens with thinking off, LoRA rank 16 with 5 steps at lr 1e-3, ReST-EM at lr 2e-5 for 2 epochs, and the gradient size as the importance score.

**Know before reading the results:** with 8 attempts, a dream can look helpful by luck. Stage 2 could also undo some Stage 1 gains, so compare base, Stage 1 and Stage 2 on AIME with the same settings.

**Experts used by the INT8 benchmarks.** C and D use one Stage 2 expert checkpoint (`experts.pt` sha256 `e5539120…`, see [Checkpoints](#checkpoints-and-data-supplied-separately-not-in-git)). Yogesh provided it as `latest_experts/`. To use your own Stage 2 output, copy `runs/sleep_stage2/experts/` (`experts.pt` + `expert_config.json`) to `checkpoints/latest_experts/`. The H200 runners stop (`BLOCKER.json`) when `experts.pt` or `model.safetensors` differs from the reported files. To use other files, pass the new hashes with `--experts-sha256`, `--expert-config-sha256-prefix` and `--w8a8-sha256`.

## W8A8 checkpoint creation (compression)

`quantization/compression/quantize_w8a8.py` makes `checkpoints/qwen3_4b_w8a8/` with LLM Compressor 0.15.0:
- **Recipe (`recipe.yaml`):** `GPTQModifier`, scheme `W8A8`, targets every decoder `Linear` (252 layers: q/k/v/o/gate/up/down × 36), `lm_head` ignored, `dampening_frac` 0.01, block size 128, `actorder` static.
- **Quantization:** INT8 weights, symmetric, one scale per output channel. INT8 activations, symmetric, one scale per token, computed at run time.
- **No SmoothQuant:** it would rescale `post_attention_layernorm`, whose output also feeds the Sleep experts.
- **Calibration:** 128 DeepScaleR problems with reference solutions (max 1,024 tokens, 70,153 tokens in total, seed 0), formatted with the evaluation chat template. AIME 2024 and 2025 problems are removed (word 8-gram overlap and exact match). The rows used are listed in `quantization_info.json`.
- **Backbone only:** the Sleep experts are attached at inference time from their own checkpoint.

```powershell
conda activate cs5130-llmc
$env:PYTHONPATH = "$PWD\training;$PWD\benchmarking\evaluation;$PWD\benchmarking\common;$PWD\quantization\runtime"
python quantization/compression/quantize_w8a8.py --revision 1cfa9a7208912126459214e8b04321603b3df60c --out checkpoints/qwen3_4b_w8a8
```

The reported run took 282 s on the RTX 4070 Ti SUPER (peak 3.55 GB reserved). The calibration data `agentica-org/DeepScaleR-Preview-Dataset` is downloaded on first use. The command needs `training/` and `benchmarking/evaluation/` on the path: it reuses `sleep_stage1.decontaminate` and `aime24_eval.build_prompt`.

**The benchmarks did not re-run this step.** They all used the one existing checkpoint (`model.safetensors` sha256 `36a6450b…`). A new GPTQ run has not been checked to reproduce that file bit for bit. To reproduce the reported numbers, use the original checkpoint.

## W8A8 INT8 runtime

`quantization/runtime/` loads the checkpoint and runs its 252 projections in INT8. It does not use compressed-tensors' dequantize-to-BF16 path:
- **`w8a8_int_mm.W8A8Linear`:** quantizes the activations per token, then runs `torch._int_mm` (INT8 × INT8 → INT32) and rescales.
  - `_int_mm` needs more than 16 rows, so inputs with fewer rows are zero-padded to 17.
  - `lm_head` and the embeddings stay BF16.
- **`w8a8_int_mm_smoke_local.build_model()`:** builds the BF16 `Qwen/Qwen3-4B@1cfa9a72` skeleton, replaces the 252 projections with `W8A8Linear` from `model.safetensors`, and checks that the other 146 tensors match the skeleton.
- **End-to-end smoke test** (one prompt, 32 new tokens; it needs a CUDA GPU and the W8A8 checkpoint):
  ```bash
  python quantization/runtime/w8a8_int_mm_smoke_local.py --w8a8 checkpoints/qwen3_4b_w8a8 --experts checkpoints/latest_experts
  ```

Both benchmarks verify that INT8 really runs. They profile the decode step, count INT8 GEMM kernels (252 expected) and check per-module host counters of `torch._int_mm` calls. The details per protocol are below.

## The two INT8 benchmark protocols

| | Desktop (`benchmarking/desktop_6144/`) | Explorer H200 (`benchmarking/explorer_h200_32k/`) |
|---|---|---|
| Runner | `aime24_thinking_local.py` | `aime24_b_int8_thinking.py` (B), `aime24_d_int8_fp32experts_thinking.py` (D) |
| Configs run | B → A → D → C, one process, one config on the GPU at a time | B (job 12500310), D (job 12507228), one Slurm job each |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER (16 GB), Windows 11 | NVIDIA H200 (150.1 GB), Slurm `gpu-short`, 4 CPUs, 32 GB RAM |
| Software | torch 2.11.0+cu128, transformers 5.21.0 | torch 2.8.0+cu128, transformers 5.24.0 |
| Model | `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c` | same |
| Data | AIME 2024 (HuggingFaceH4/aime_2024, train), all 30, dataset order | same |
| Prompt | `aime24_eval.build_prompt`: problem, blank line, "Please reason step by step, and put your final answer within \boxed{}.", Qwen3 chat template, `enable_thinking=True` | same; the dataset sha256 (`64ee8780…`) and chat-template sha256 (`a55ee1b1…`) recorded by both protocols are identical |
| Sampling | T 0.6, top_p 0.95, top_k 20, min_p 0. A custom sampler outside the CUDA graph, in the same order as transformers' warpers (temperature → top-k → top-p), then multinomial | T 0.6, top_p 0.95, top_k 20, min_p 0 through `model.generate` (`aime24_eval.generate_batch`) |
| Token limit | **6,144 new tokens** | **32,768 total context**: `max_new_tokens` = 32,768 − 416 (longest prompt) = 32,352 |
| Batch size | 1 | 19 (two batches: ids 60–78 and 79–89). B: `aime24_eval.auto_batch_size` chose 19; D: `--batch-size 19` to match B |
| Seeds | seed 0, one sample per question; a per-question `torch.Generator('cuda')` seeded with `0 * 100003 + dataset index` | seed 0, one sample per question; `torch.manual_seed(0 * 100003 + b)` per batch, b ∈ {0, 19} |
| Execution | SDPA, static KV cache (prompt + 6,144), eager prefill, **CUDA Graph decode step** | SDPA, **batched eager `model.generate`**, dynamic KV cache, left padding, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Sleep experts | C, D: `sleep_experts.load_experts`, **FP32** expert compute (unchanged forward); BF16 (C) or W8A8 (D) backbone | D: same experts, **FP32** compute (router, A, B in FP32, matmul precision highest, no TF32), W8A8 backbone |
| Scoring | `aime24_eval.extract_answer` / `is_correct`: last `\boxed{}` after `</think>`, whole-text fallback when `</think>` is missing; no answer = incorrect | same; also reports strict accuracy (no fallback) |
| INT8 checks | **Before every question:** graph logits == eager logits; every W8A8 module ran `_int_mm` in eager; the profiler counts 252 INT8 GEMMs per graph replay (up to 3 captures). **Once per config:** eager vs graph sampled generation (256 tokens) identical. | **Once:** strict validation (eager + batched decode with 252 INT8 GEMM kernels and 252 `_int_mm` calls per step, short generation, full-size 32,768 × 19 KV memory check). **Before every batch:** profiled eager decode step, up to 3 captures. **During every batch:** 252 `_int_mm` calls per step and no BF16 fallback, otherwise the run stops. |
| INT8 count policy | Kernel count off but logits equal = "INT8 verification incomplete" (warning, continue); unequal logits or a module without `_int_mm` = stop | same rule |
| Timing | TTFT: request start (template, tokenization, copy, cache reset, prefill, first sample) to the first token. TPOT = (E2E − TTFT)/(n − 1). Throughput = tokens / E2E summed over questions. Batch 1, so per-question latencies. | TTFT: `generate()` start to the batch's first token, shared by the rows. E2E: to the step that produced the row's EOS. Throughput = all tokens / batch wall time (batched). |

Model load, warm-up, CUDA Graph capture and all INT8 checks are outside the timed regions in both protocols.

### Desktop benchmark (RTX 4070 Ti SUPER, 6,144 new tokens)

Needs `checkpoints/qwen3_4b_w8a8/` (B, D), `checkpoints/latest_experts/` (C, D), the cached model revision and dataset, and the `cs5130-llmc` env. From the repository root in PowerShell:

```powershell
conda activate cs5130-llmc
$env:PYTHONPATH = "$PWD\training;$PWD\benchmarking\evaluation;$PWD\benchmarking\common;$PWD\quantization\runtime"
$env:HF_HUB_OFFLINE = "1"; $env:HF_DATASETS_OFFLINE = "1"
# smoke test: config B, first question, 64 new tokens, untimed
python benchmarking/desktop_6144/aime24_thinking_local.py --smoke --configs B --w8a8 checkpoints/qwen3_4b_w8a8 --experts checkpoints/latest_experts --out results/smoke/thinking_local_B
```

Full run, in the same PowerShell window (it uses the settings above): B, A, D, C, 30 questions each. The reported run took about 7 h.

```powershell
python benchmarking/desktop_6144/aime24_thinking_local.py --w8a8 checkpoints/qwen3_4b_w8a8 --experts checkpoints/latest_experts --out results/aime24_thinking_local_6144
```

- **Resume:** run the same command with the same `--out`; saved questions are skipped. Each question is appended to `<out>/<config>/generations.jsonl` as soon as it finishes.
- **Reports:** `<out>/CURRENT_SUMMARY.md` and `.json` are rewritten after every question. `<out>/summaries/` gets a snapshot every 10 questions per config. `--report-only` rebuilds the reports from saved records.
- **Options:** `--configs` picks a subset, in the given order.
- **Fixed settings:** `--max-new-tokens` must stay 6144 except with `--smoke`.
- **Windows:** closing the console window kills the run. The reported run was started as a detached process with `Invoke-CimMethod Win32_Process Create`.

### H200 benchmark (Explorer, 32,768-token context)

Needs `checkpoints/qwen3_4b_w8a8/` (B and D), `checkpoints/latest_experts/` (D), the model and dataset cached in `$HF_HOME` (default `/scratch/$USER/hf_cache`), and `~/envs/pydl` with `torch==2.8.0+cu128`. From the repository root on the login node:

```bash
mkdir -p logs
sbatch slurm/smoke_aime24_b_int8_h200.sbatch                 # optional: preflight + strict INT8 validation only
sbatch slurm/run_aime24_b_int8_h200.sbatch                   # config B, seed 0, 30 questions
sbatch slurm/run_aime24_d_int8_fp32experts_h200.sbatch       # config D, seed 0, 30 questions
```

- **Checkpoint locations:** override with environment variables, e.g. `W8A8_DIR=/path/to/qwen3_4b_w8a8 EXPERTS_DIR=/path/to/latest_experts sbatch slurm/run_aime24_d_int8_fp32experts_h200.sbatch`.
- **Account:** add `--account=<account>` if you don't use your default Slurm account.
- **Preflight:** each job checks the GPU (H200, sm90) and the torch version, and tests `torch._int_mm` for exactness. The runner then checks the W8A8 (and expert) sha256 and that the inputs match `benchmarking/explorer_h200_32k/aime24_expected_inputs.json`, and runs the strict INT8 validation before any timed generation.
- **Outputs:** `results/aime24_b_int8_think_ctx32768_h200/` and `results/aime24_d_int8_fp32experts_think_ctx32768_h200/`. Reports are in `reports/`, per-question records in `runs/<run-id>/generations.jsonl`, and the job's state in `control/STATUS` and `control/status.log`.
- **Resubmitting:** the same command resumes from saved records.
- **If the runner fails:** the job keeps the GPU and waits. `touch <out>/control/RELAUNCH` relaunches it after a fix; `touch <out>/control/STOP` releases the GPU.
- **Run time:** the reported B and D jobs ran for 1 h 34 min 30 s and 1 h 36 min 30 s on one H200.

## Results

The verified summaries are in `results/` (see `results/README.md` for the file list, provenance and redactions). Numbers below are copied from those files. The local benchmark is the desktop protocol and the cluster benchmark is the Explorer protocol; hardware and software are listed in "The two INT8 benchmark protocols". Every run answered all 30 questions once. Differences of one or two questions are within sampling noise.

### Local benchmark: thinking mode, 6,144 new tokens, batch 1, CUDA Graph decode

Source: `results/local_6144/CURRENT_SUMMARY.md`. All four configs finished 30/30 on 2026-12-08 (11:08–18:07 Boston time).

| Metric | A: BF16 Base | B: W8A8 Base | C: BF16 Sleep | D: W8A8 Sleep |
|---|---|---|---|---|
| 1. Accuracy (%) | 16.7 (5/30) | 16.7 (5/30) | 40.0 (12/30) | 33.3 (10/30) |
| 2. TTFT (ms) | 61.6 | 145.8 | 77.3 | 151.8 |
| 3. TPOT (ms) | 34.19 | 36.17 | 35.72 | 37.71 |
| 4. E2E latency (s, mean) | 207.8 | 218.6 | 192.2 | 202.9 |
| 5. Throughput (tok/s) | 29.24 | 27.63 | 27.98 | 26.50 |
| 6. Peak VRAM (GB) | 9.448 | 5.782 | 9.697 | 6.030 |
| 7. Model size on disk (GB) | 8.04 | 4.41 | 8.28 | 4.65 |
| 8. Mean output tokens | 6076.1 | 6040.3 | 5377.8 | 5378.3 |
| 9. Truncation rate (%) | 90.0 | 90.0 | 60.0 | 63.3 |
| Thinking closed (%) | 20.0 | 13.3 | 43.3 | 40.0 |
| Answer extracted (%) | 16.7 | 16.7 | 43.3 | 36.7 |
| INT8 verification | n/a | verified 30/30 | n/a | verified 30/30 |

- **Pairwise, same 30 questions:**
  - A vs B: 4 solved by both, 1 only by A, 1 only by B.
  - A vs C: 3 both, 2 only A, 9 only C.
  - B vs D: 4 both, 1 only B, 6 only D.
  - C vs D: 10 both, 2 only C, 0 only D.
- **The 6,144-token cap dominates this protocol.** 90% of A and B outputs hit it. Correct answers in capped outputs come from `aime24_eval`'s whole-text fallback: A ids 74 and 75, B ids 67 and 74, C id 67, D none (the "CAP" rows of the per-question table).
- **Model size:** C = A + `experts.pt`; D = B + `experts.pt`.
- **Checks:**
  - Eager vs CUDA Graph sampled generation (256 tokens) was identical for every config.
  - Experts were active in C and D: all 36 expert layers ran, and turning the experts off changed the logits.

### Cluster benchmark: thinking mode, 32,768-token context, batch sizes 19 and 11, batched eager

Source: the cumulative reports in `results/cluster_32k/*/reports/`. B ran as job 12500310 (2026-12-08 13:31–15:05 Boston time), D as job 12507228 (17:12–18:49). A and C were not run under this protocol.

| Metric | B: W8A8 Base | D: W8A8 Sleep |
|---|---|---|
| 1. Accuracy (%) | 70.0 (21/30) | 63.3 (19/30) |
| 2. TTFT (ms) | 199.9 | 223.1 |
| 3. TPOT (ms) | 72.97 | 82.41 |
| 4. E2E latency (s, mean) | 1133.1 | 910.4 |
| 5. Throughput (tok/s, batched) | 77.10 | 57.03 |
| 6. Peak VRAM (GB, whole batch of 19) | 83.181 | 76.120 |
| 7. Model size on disk (GB) | 4.41 | 4.65 |
| 8. Mean output tokens | 14214.8 | 10556.6 |
| 9. Truncation rate (%) | 0.0 | 0.0 |
| Thinking not closed / answers from fallback | 0 / 0 | 0 / 0 |
| Strict accuracy (%) | 70.0 | 63.3 |
| INT8 verification | verified: ids 60–78; **incomplete: ids 79–89** | verified: ids 60–78; **incomplete: ids 79–89** |

- **Pairwise (from the per-question tables):** 17 solved by both, 4 only by B (ids 75, 76, 80, 87), 2 only by D (ids 70, 85).
- **INT8 verification incomplete, second batch (ids 79–89, 11 questions) in both runs:**
  - The profiler counted fewer than 252 INT8 GEMM kernels in all 3 captures (B: 250, 249, 248; D: 249, 247, 246).
  - In the same captures, `aten::_int_mm` ran 252 times, all 252 W8A8 modules ran on `_int_mm` with 0 BF16 fallbacks, and the profiled logits equalled the unprofiled ones.
  - The batch's host-side counter check (252 `_int_mm` calls per step) would have stopped the run if it failed; the run completed.
  - This matches the profiler under-count seen in earlier runs on another GPU model. The kernel count itself was not confirmed for these 11 questions.
  - Evidence: `diagnostics/int8_check_*.json`.
- **Stale text in the saved cluster reports:** the "Differences" paragraph was fixed text in the runner and describes the GPU and Slurm settings of an earlier variant of the runner, not these runs. The saved reports are left unchanged; the GPU these runs used is recorded in each run's `meta.json`.
- **Smoke test:** the cluster smoke job 12500036 (validation only) passed before the B run.

**Do not compare across protocols:** the token limits (6,144 new vs 32,768 context), batch sizes, execution paths, GPUs and software versions all differ.

## Provenance

How the committed code relates to the code that produced the results. Hashes are sha256; "logged" means recorded at launch in the job's `control/status.log` (H200) or in the run's `protocol.json` (desktop).

| File in this repo | Came from | Status |
|---|---|---|
| `training/*.py`, `benchmarking/evaluation/*.py`, `notebooks/*`, `requirements.txt` | `origin/main` (3c49d1a), moved only | byte-identical; the Explorer and desktop copies have the same hashes (`aime24_eval.py` `7315a1c2`, `sleep_experts.py` `78be122e`, logged by both H200 jobs) |
| `slurm/run_aime24.sbatch`, `run_aime25.sbatch`, `run_sleep_stage1.sbatch`, `run_sleep_stage2.sbatch` | `origin/main`, moved | **edited:** new script paths in comments and `python` lines, a repo-root check and the `PYTHONPATH` export; nothing else |
| `benchmarking/desktop_6144/aime24_thinking_local.py` | desktop | **edited, report labels only:** `HEADER` and the summary title now read "Local benchmark" without the GPU name; otherwise identical to the file that ran (mtime before launch). The run's `protocol.json` logs `code_sha256` `e5e5f8ed…`, a hash of the source of the timed/sampling/graph functions; recomputing it from this checkout gives the same value |
| `benchmarking/common/aime24_bench.py`, `aime24_graph_bench.py`, `aime24_graph_test.py`, `aime24_graph_ab30.py`, `bf16_smoke_test.py`; `quantization/runtime/*.py` | desktop = Explorer (same hashes) | byte-identical; the hashes match those logged by both H200 jobs (`687ddbaa`, `6260bcf9`, `0f057a87`, `5452ffd6`, `0f79db45`, `c41df870`, `02e0d3c8`) |
| `benchmarking/common/aime24_ab30_timed.py` | Explorer H200 job directories | byte-identical to the version logged by both H200 jobs (`d79f90b3`); the H200 runners import only `Tee` from it. The desktop copy (`8ea89e70`) differs only in the INT8-incomplete policy of its own no-thinking driver and is not included |
| `benchmarking/explorer_h200_32k/aime24_b_int8_thinking.py` | Explorer (logged `dd5ac1f4`) | **edited, one line**, and committed with LF line endings: the original had CRLF, which the repo's `.gitattributes` (`eol=lf`) normalizes. The fingerprint hash of `w8a8_int_mm.py` is now read via `inspect.getfile(W8A8Linear)` instead of a file next to the runner. Same value, so run fingerprints and run directories are unchanged. **Report output also edited:** titles start with "Cluster benchmark", the GPU-model row and GPU names are gone from the reports, and the "Differences" text no longer names GPUs and gives the job script's resources. None of this is in `runner_sha256`; existing `meta.json` files are not rewritten, new run directories get the new "Differences" text |
| `benchmarking/explorer_h200_32k/aime24_d_int8_fp32experts_thinking.py` | Explorer (logged `218af403`) | **edited, the same one line and the same report-output changes** |
| `benchmarking/explorer_h200_32k/aime24_expected_inputs.json` | Explorer = desktop | byte-identical (`5beaa0f2`) |
| `slurm/run_aime24_b_int8_h200.sbatch`, `run_aime24_d_int8_fp32experts_h200.sbatch`, `smoke_aime24_b_int8_h200.sbatch` | Explorer (`145b47b0`, `3f0d6003`, `0f24feb2`) | **edited:** scratch paths → repo-relative paths, `W8A8_DIR` / `EXPERTS_DIR`; log paths → `logs/`; account line removed; comments updated (A100 → H200). Resources, preflight, recovery logic and Python arguments unchanged. The smoke script's unreachable done-threshold now reads 30 instead of 120 (it runs `--validate-only`, which saves no records) |
| `slurm/create_dl_env_v2.sbatch` | desktop | **edited:** lock-file default → `envs/explorer-pydl-requirements-lock.txt`, log → `logs/` |
| `envs/explorer-pydl-requirements-lock.txt` | Explorer `~/envs/pydl/requirements-lock.txt` (final `pip freeze`, 2026-12-06) | copied; the env's torch / transformers / datasets match the versions the H200 jobs logged |
| `envs/desktop-win-cu128-requirements.txt` | desktop `requirements-llmc-win.txt` | copied; torch / transformers match the desktop run's `protocol.json` |
| `quantization/compression/quantize_w8a8.py` | desktop | byte-identical (`bf769695`) to the copy saved next to the reported checkpoint. The checkpoint does not record the script's hash, so the link is by location and time (script 02:08, checkpoint 02:13 on 2026-12-06) |
| `quantization/compression/recipe.yaml`, `quantization_info.json` | the reported checkpoint directory | copied, CRLF → LF |
| `results/**` | desktop run directory (`results/local_6144/`) and Explorer job directories (`results/cluster_32k/`) | copied; private paths replaced by `<W8A8_DIR>` / `<EXPERTS_DIR>`; numbers unchanged |

**Not verified:**
- **Expert checkpoint:** which training run (code version, job, settings) produced the Stage 2 `experts.pt` (`e5539120…`). It arrived without a training log.
- **Explorer training runs:** which versions of `sleep_stage1.py` / `sleep_stage2.py` produced it; the repo versions are assumed.
- **Recompression:** that re-running `quantize_w8a8.py` reproduces `36a6450b…` bit for bit.
- **Desktop W8A8 hash:** the desktop runner records the W8A8 path but not its hash. The file used (`36a6450b…`) was checked by hand before the launch and again when this branch was prepared.
- **The edited sbatch files** have passed `bash -n` but have not been submitted; the originals ran.

**Not included** (development, diagnostics or earlier protocols, not needed by the documented commands):
- **No-thinking A/B pipelines and their Slurm scripts:** `aime24_ab30_explorer.py`, `run_aime24_ab30_graph32k*.sbatch`. The no-thinking drivers' own CLIs in `benchmarking/common/` (`aime24_bench.py`, `aime24_graph_*.py`, `aime24_ab30_timed.py`) are kept only as libraries. Their `fingerprint()` path still expects `w8a8_int_mm.py` next to `aime24_bench.py`, so their W8A8 command lines are not supported in this layout.
- **Pilots and diagnostics:** `aime24_long_*.py`, `w8a8_decode_diag.py`, `w8a8_cuda_graph_proto.py`, `graph_vs_eager_check.py`, `replay_check_diag_local.py`, the layer and padding tests, `int8_smoke_test_local.py`, `bf16_smoke_test_local.py`.
- **The W8A16 experiment:** `quantize_w8a16.py`.
- **The A100 4-seed B variant:** its sbatch never produced results.
- **Private notes and logs:** `HANDOFF.md`, `explorer_commands.txt`, and the `create-dl-env.*.out` logs.

## Notes

- **Cut-off answers:** an answer counts as "truncated" if it hits the length limit before finishing. It usually has no `\boxed{}` and is scored wrong. A high truncated count means the length limit is too low.
- **V100 GPUs** don't support bfloat16, so the script uses float16 there. Long outputs can occasionally come out corrupted in float16, so prefer an H200 or A100.
- **P100s** (on `courses-gpu`) are not supported by the env's PyTorch build. The script stops with a clear message if it lands on one.
- **Explorer login nodes** kill processes that import torch. Run torch code only inside jobs.
- **sbatch rejects CRLF line endings.** The repo stores text files with LF (`.gitattributes`). Keep it that way when editing on Windows.
