# CS5130: Benchmarking Qwen3 and adding Sleep

This project has two parts:

1. **Baseline benchmarks** (`Benchmark_notebooks/`): the first experiments. They compare Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B on AIME 2024, GSM8K, GSM-Plus and SQuAD.
2. **Qwen3-4B on AIME, with and without Sleep** (the scripts in the main folder): a benchmark of [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) on AIME 2024 and AIME 2025 with the model card's settings, and our implementation of Stage 1 (memory consolidation) and Stage 2 (dreaming) of *Language Models Need Sleep* (Behrouz et al., arXiv 2606.03979). The trained Sleep experts are benchmarked with the same AIME scripts, so their scores can be compared with the base model's.

## Repository layout

```
Benchmark_notebooks/       baseline notebooks, run locally in Jupyter or VS Code
  aime24_benchmark.ipynb
  gsm8k_comparison.ipynb
  gsmplus_benchmark.ipynb
  squad_benchmark.ipynb
aime24_eval.py             AIME 2024 benchmark for Qwen3-4B
aime25_eval.py             AIME 2025 benchmark (imports aime24_eval.py)
sleep_experts.py           low-rank experts and router added to the MLPs; probe LoRA for Stage 2
sleep_stage1.py            Sleep Stage 1: memory consolidation
sleep_stage2.py            Sleep Stage 2: dreaming
run_*.sbatch               Slurm jobs for the Explorer cluster, one per script
requirements.txt           Python packages for the scripts and the notebooks
```

Run outputs (`results/`, `runs/`, `logs/`) are not in the repository.

## Requirements and installation

You need an NVIDIA GPU with bfloat16 support. The scripts were run on an H200 or A100.

The Python packages are listed in `requirements.txt`:

| Used by | Packages |
|---|---|
| Scripts | `torch`, `transformers`, `datasets` |
| Notebooks | the same, plus `accelerate` (for `device_map="auto"`), `pandas`, `matplotlib`, `ipykernel` |

Only `transformers` has a minimum version: Qwen3 needs 4.51.0 or newer, and older versions fail with `KeyError: 'qwen3'` ([Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B)).

### On Explorer (scripts)

The Slurm jobs load `anaconda3/2024.06` and `cuda/12.8.0` and activate the conda env `~/envs/pydl`. To create that env, clone the repository (step 1 of [Running on Explorer](#running-on-explorer)), then run this on the login node from inside the repository folder:

```bash
module load anaconda3/2024.06
eval "$(conda shell.bash hook)"
conda create -y -p ~/envs/pydl python=3.12
conda activate ~/envs/pydl
pip install -r requirements.txt
```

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

### Versions used

`gsm8k_comparison.ipynb` was run with Python 3.12.15, PyTorch 2.10.0 (CUDA 12.8 build), transformers 5.22.2, datasets 5.1.0 and accelerate 1.15.0. The versions in `~/envs/pydl` on Explorer, where the scripts ran, weren't recorded.

## Baseline notebooks

These were the first experiments. Each notebook compares Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B on one dataset, loading one model at a time. The saved outputs are kept in the notebooks, so the results can be read without running them.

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

`aime24_eval.py` benchmarks Qwen3-4B on the 30 problems of [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024). Each answer counts as correct only if the integer in the model's final `\boxed{}` matches the official answer exactly.

| File | What it does |
|---|---|
| `aime24_eval.py` | Loads the model, generates answers, scores them, saves the results |
| `run_aime24.sbatch` | Slurm job: `gpu` partition, 1 H200 (A100 or V100 also work), env `~/envs/pydl` |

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
2. Go into the folder and create the log folder. Slurm writes the job logs there, and jobs fail without it.
   ```bash
   cd ~/sleep-inspired-continual-learning && mkdir -p logs
   ```
   If `~/envs/pydl` doesn't exist yet, create it now (see [On Explorer (scripts)](#on-explorer-scripts)).
3. Run a quick test first: 2 problems with short answers, about 10 minutes:
   ```bash
   sbatch --time=00:30:00 run_aime24.sbatch --limit 2 --max-new-tokens 2048 --run-name smoke
   ```
4. Run the full benchmark:
   ```bash
   sbatch run_aime24.sbatch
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

Add any of these after `run_aime24.sbatch`:

| Option | Effect |
|---|---|
| `--num-samples 4` | 4 attempts per problem. Reports avg@4, maj@4 (majority vote) and pass@4 (any attempt correct). |
| `--no-thinking` | Non-thinking mode |
| `--limit N` | Only the first N problems |
| `--max-new-tokens N` | Cap the answer length |
| `--batch-size N` | Problems per batch. By default it's set from free GPU memory. |
| `--run-name NAME` | Name of the results folder |
| `--experts DIR` | Load trained Sleep experts (see the Sleep sections below). Results go to a separate folder from the baseline. |

To use a different GPU, put the option before the script name: `sbatch --gres=gpu:a100:1 run_aime24.sbatch`.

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
| `aime25_eval.py` | The same benchmark on AIME 2025. It imports `aime24_eval.py`, so keep both in the same folder. |
| `run_aime25.sbatch` | Slurm job for AIME 2025, same settings as `run_aime24.sbatch` |

[MathArena/aime_2025](https://huggingface.co/datasets/MathArena/aime_2025) has 30 problems: AIME 2025 I (problems 1–15) and AIME 2025 II (problems 16–30). The model, prompt, sampling settings, scoring and options are the same as for AIME 2024, including `--no-thinking`, `--num-samples`, `--experts` and resubmitting to resume.

1. Quick test:
   ```bash
   sbatch --time=00:30:00 run_aime25.sbatch --limit 2 --max-new-tokens 2048 --run-name smoke
   ```
2. Full run, with thinking on or off:
   ```bash
   sbatch run_aime25.sbatch
   ```
   ```bash
   sbatch run_aime25.sbatch --no-thinking
   ```
3. Sleep Stage 1 experts:
   ```bash
   sbatch run_aime25.sbatch --experts runs/sleep_stage1_v2/experts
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
| `sleep_experts.py` | Adds 5 low-rank experts (rank 64) and a router to every MLP. The original weights stay frozen. |
| `sleep_stage1.py` | Generates teacher data, then trains the experts with distillation plus Learning to Imitate |
| `run_sleep_stage1.sbatch` | Slurm job: `gpu` partition, 1 H200 (`--gres=gpu:a100:1` for an A100) |

**Steps**
1. Quick test, about 15 minutes:
   ```bash
   sbatch --time=00:45:00 run_sleep_stage1.sbatch --steps 2 --batch-size 4 --gen-len 256 --run-name sleep_smoke2
   ```
2. Leak check: teacher data for 64 problems at full length, no training. About 15–25 minutes on an H200. The last line shows the leak rate.
   ```bash
   sbatch --time=01:00:00 run_sleep_stage1.sbatch --teacher-only --steps 1 --batch-size 64 --run-name leak_check
   ```
3. Full run: 100 steps × 32 problems, in `runs/sleep_stage1_v2/`. If it hits the time limit, submit the same command again.
   ```bash
   sbatch run_sleep_stage1.sbatch
   ```
4. Benchmark the trained experts. Results go to `results/Qwen3-4B_thinking_n1_sleep_stage1_v2/`, separate from the baseline.
   ```bash
   sbatch run_aime24.sbatch --experts runs/sleep_stage1_v2/experts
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
| `sleep_stage2.py` | Dreams, tests each dream, and updates the experts on the rewarded dreams |
| `run_sleep_stage2.sbatch` | Slurm job: `gpu` partition, 1 A100 (`--gres=gpu:h200:1` for an H200) |
| `sleep_experts.py` | Also has the random-expert switch and the hand-written LoRA used to test dreams |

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
   sbatch --time=01:00:00 run_sleep_stage2.sbatch --rounds 1 --tasks-per-round 2 --dreams 3 --tau-samples 4 --no-thinking --tau-len 768 --dream-len 384 --run-name sleep_stage2_smoke
   ```
2. Full run, in `runs/sleep_stage2/`. Rough estimate: about 5 minutes per task, so about 6 hours on an A100. If it hits the time limit, submit the same command again.
   ```bash
   sbatch run_sleep_stage2.sbatch
   ```
3. Benchmark:
   ```bash
   sbatch run_aime24.sbatch --experts runs/sleep_stage2/experts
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

## Notes

- **Cut-off answers:** an answer counts as "truncated" if it hits the length limit before finishing. It usually has no `\boxed{}` and is scored wrong. A high truncated count means the length limit is too low.
- **V100 GPUs** don't support bfloat16, so the script uses float16 there. Long outputs can occasionally come out corrupted in float16, so prefer an H200 or A100.
- **P100s** (on `courses-gpu`) are not supported by the env's PyTorch build. The script stops with a clear message if it lands on one.
