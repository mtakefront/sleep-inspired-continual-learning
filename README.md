<div align="center">

# Sleep-Inspired Continual Learning & Efficient LLM Inference

**Memory consolidation, synthetic dreaming, and hardware-aware benchmarking of Qwen3-4B**

[![Model](https://img.shields.io/badge/Model-Qwen3--4B-6158D5)](https://huggingface.co/Qwen/Qwen3-4B)
[![PyTorch](https://img.shields.io/badge/PyTorch-Training%20%26%20Inference-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Precision](https://img.shields.io/badge/Precision-BF16%20%7C%20W8A8-2563EB)](#w8a8-quantization-and-inference)
[![Benchmark](https://img.shields.io/badge/Benchmark-AIME24-0D9488)](#experimental-results)
[![Paper](https://img.shields.io/badge/Research-Language%20Models%20Need%20Sleep-B31B1B)](https://arxiv.org/abs/2606.03979v2)

**Mehmet Önal · Yogesh Satish Jethani**  
Northeastern University · CS 5130 — Applied Programming and Data Processing for AI

[Overview](#overview) · [Architecture](#system-architecture) · [Results](#experimental-results) · [Repository](#repository-structure) · [Quick start](#2-run-the-end-to-end-pipeline) · [Reproduction](#getting-started)

</div>

---

## Overview

How can a language model improve its mathematical reasoning while reducing the amount of computation spent generating an answer? And can those improvements survive INT8 quantization?

This project adapts the framework introduced in [*Language Models Need Sleep*](https://arxiv.org/abs/2606.03979v2) to Qwen3-4B. Rather than updating the entire model, we expand its frozen backbone with trainable low-rank expert modules, consolidate mathematical knowledge through teacher–student learning, and refine the resulting model using self-generated practice problems.

We then evaluate reasoning quality and inference efficiency in two complementary environments: a local, fixed-output-budget benchmark and a longer-context, batched benchmark on Northeastern's Explorer HPC cluster. A custom W8A8 runtime allows us to investigate the effects of integer arithmetic independently of the Sleep experts.

### Key findings — local AIME24

| BF16 reasoning accuracy | W8A8 reasoning accuracy | Mean output length (BF16) | Peak VRAM (Stage 2) |
| :---: | :---: | :---: | :---: |
| **16.7% → 40.0%** | **16.7% → 33.3%** | **−11.5%** | **−37.8%** with W8A8 |

*30 questions, one sampled response per question, 6,144 generated tokens maximum. The memory comparison is between BF16 and W8A8 Stage 2. These are observed results under this specific protocol, not general performance guarantees.*

## Research contributions

- **Parameter-efficient expansion:** approximately 59 million trainable parameters added to a frozen 4B backbone through routed residual experts.
- **Two-stage learning:** consolidation through privileged-information distillation and imitation, followed by a synthetic mathematical dreaming loop.
- **True integer inference:** GPTQ-based W8A8 compression with a custom `torch._int_mm` runtime covering 252 decoder projections.
- **End-to-end benchmarking:** answer correctness, truncation, output length, latency, throughput, and memory, with distinct local and cluster execution protocols.
- **Validation and reproducibility:** checkpoint fingerprints, numerical checks, profiler diagnostics, resumable evaluations, and recorded environment dependencies.

## System architecture

```mermaid
flowchart TD
    A[Qwen3-4B frozen backbone] --> B[Stage 1: expand with low-rank experts]
    DS[DeepScaleR problems and solutions] --> C[Teacher: reference solution available]
    A --> C
    B --> D[Student: problem only]
    C --> E[GKD and Learning to Imitate]
    D --> E
    E --> F[Stage 1 expert checkpoint]
    F --> G[Stage 2: synthetic dreaming]
    DS -->|Reuse Stage 1 seeds| G
    G --> H[Dream selection and isolated LoRA tests]
    H --> I[Rewarded dreams and ReST-EM]
    I --> J[Stage 2 expert checkpoint]
    A --> K[GPTQ W8A8 compression]
    A --> L[BF16 backbone]
    K --> M[W8A8 backbone]
    J --> N[Attach FP32 experts]
    L --> N
    M --> N
    L --> O[AIME evaluation and inference benchmarking]
    M --> O
    N --> O
    O --> P[Local: fixed output budget]
    O --> Q[Explorer: longer context]
```

### Parameter expansion

The original Qwen3 feed-forward block remains intact. A trainable residual branch is attached to each decoder MLP. A token-dependent router assigns normalized weights to low-rank experts, and the combined expert output is added to the frozen MLP output.

```mermaid
flowchart LR
    X[Hidden state] --> M[Frozen Qwen3 MLP]
    X --> R[Router: top-2 gates]
    X --> E[5 low-rank experts: A, SiLU, B]
    R --> W[Weighted expert sum]
    E --> W
    M --> S[Residual addition]
    W -->|Scale = alpha / rank| S
    S --> Y[Expanded MLP output]
```

| Component | Configuration |
| --- | --- |
| Backbone | Qwen3-4B, frozen during Sleep training |
| Decoder layers with experts | 36 |
| Experts per layer | 5 |
| Expert rank | 64 |
| Standard routing | Top-2 per token |
| Scaling | Alpha = 128; alpha / rank = 2 |
| Expert activation | SiLU |
| Expert arithmetic | FP32, output converted to backbone activation dtype |
| Additional trainable parameters | Approximately 59M |

The expert output starts at zero, preserving the base model's initial behavior. The router selects the top-2 contributions; the current implementation calculates expert intermediates using dense tensor operations rather than a sparse expert-dispatch kernel. Consequently, top-2 routing is not a guarantee of proportional compute savings.

Implementation: [`training/sleep_experts.py`](training/sleep_experts.py).

## Training methodology

### Stage 1 — Memory consolidation

A teacher and student share the same frozen model weights. The teacher operates with the experts disabled and receives a worked reference solution as privileged context. The student has the experts enabled and receives only the mathematical problem.

| Objective | Mechanism |
| --- | --- |
| Generalized Knowledge Distillation (GKD) | Align next-token distributions using Jensen–Shannon divergence by default, with a mixture of student-generated and teacher-generated responses. |
| Learning to Imitate (LTI) | Continue a sampled teacher prefix and optimize a reward combining semantic agreement and token-level similarity. |
| Combined objective | 0.5 × GKD loss + 0.5 × imitation loss (default). |

The default training setup targets 3,200 examples across 100 steps of 32 problems, with AdamW and a learning rate of 1e-4 (the paper's 5e-6 did not reduce the loss in our first run). Teacher outputs that explicitly refer to the privileged solution are filtered and replaced before training. Checkpoints enable interrupted runs to resume.

Implementation: [`training/sleep_stage1.py`](training/sleep_stage1.py).

### Stage 2 — Dreaming and self-improvement

Stage 2 starts from the consolidated experts and uses Stage 1 problems as seeds to generate new practice material. It does not introduce a new pool of DeepScaleR training problems.

```mermaid
flowchart LR
    A[Select a partially solved seed problem] --> B[Generate synthetic problems and solutions]
    B --> C[Filter invalid or copied dreams]
    C --> D[Select by gradient importance and diversity]
    D --> E[Temporary LoRA adaptation]
    E --> F{More correct answers?}
    F -->|Yes| G[Reward = 1]
    F -->|No| H[Reward = 0]
    G --> I[ReST-EM expert update]
    H --> J[Discard for update]
    I --> K[Updated dream generator and reasoner]
    K --> A
```

The default implementation generates six candidate dreams per task, retains up to two high-importance dreams and one random candidate, and measures improvement over eight attempts before and after temporary LoRA adaptation. Each probe is reset before evaluating the next dream. Rewarded synthetic examples train the experts both to generate useful dreams and to solve the resulting practice problems.

This mathematical dreaming loop is our adaptation of the paper's offline self-improvement method. Default settings are two rounds of 32 tasks; these are code defaults, not a verified training-log record of the final checkpoint.

Implementation: [`training/sleep_stage2.py`](training/sleep_stage2.py).

## W8A8 quantization and inference

The quantized checkpoint compresses the **backbone**, not the Sleep experts. The same expert checkpoint can therefore be attached to both BF16 and W8A8 variants.

| Component | Precision / method |
| --- | --- |
| Weight quantization | Symmetric INT8, static per-output-channel scales |
| Activation quantization | Symmetric INT8, dynamic per-token scales |
| Matrix multiplication | INT8 × INT8 → INT32 accumulation via `torch._int_mm` |
| Quantized projections | 252: attention and MLP projections across 36 layers |
| Calibration | GPTQ with 128 DeepScaleR examples |
| Embeddings and language modeling head | BF16 |
| Sleep experts | FP32 |

The runtime converts activations to INT8, performs integer matrix multiplication, and rescales the accumulator to the original activation dtype. Small input matrices are padded to satisfy the integer kernel's minimum row requirement. SmoothQuant is intentionally omitted to avoid altering the normalized inputs consumed by the existing expert branch.

The benchmark performs numerical parity checks, verifies expert activation, and inspects integer kernel counts and runtime counters. A profiler-only count discrepancy can be recorded as incomplete verification; failed numerical or required runtime checks stop the run. Quantization does not imply a faster decode step, especially when per-token conversion and padding add overhead.

- [Checkpoint compression](quantization/compression/quantize_w8a8.py)
- [Quantization recipe](quantization/compression/recipe.yaml)
- [Calibration metadata](quantization/compression/quantization_info.json)
- [Custom W8A8 linear layer](quantization/runtime/w8a8_int_mm.py)
- [Runtime smoke test](quantization/runtime/w8a8_int_mm_smoke_local.py)

## Datasets and evaluation

| Dataset | Purpose |
| --- | --- |
| [DeepScaleR](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) | Stage 1 supervised context, Stage 2 seed tasks, and quantization calibration |
| [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) | Primary reasoning and inference benchmark: 30 competition problems |
| GSM8K, GSM-Plus, SQuAD 1.1 | Initial baseline studies across Qwen3-0.6B, 1.7B and 4B |

The baseline notebooks use non-thinking greedy decoding and separate shorter token limits. They are exploratory experiments and are not directly comparable with the final thinking-mode AIME benchmarks. Stage 1 filters overlaps with AIME24; the quantization calibration code filters both AIME24 and AIME25. AIME25 training-data decontamination is not established.

### Benchmark configurations

| ID | Backbone | Sleep checkpoint |
| :---: | --- | --- |
| A | BF16 | None (Base) |
| B | W8A8 | None (Base) |
| C | BF16 | Stage 2, FP32 experts |
| D | W8A8 | Stage 2, FP32 experts |

The general BF16 evaluator also supports Stage 1 checkpoints, enabling the intermediate consolidation comparison on Explorer.

### Execution protocols

| Setting | Local | Explorer HPC |
| --- | --- | --- |
| Primary dataset | AIME24 | AIME24 |
| Number of problems | 30 | 30 |
| Token budget | 6,144 new tokens | 32,768 total context tokens |
| Sampling | Thinking, T=0.6, top-p=0.95, top-k=20 | Same nominal sampling settings |
| Execution | Batch 1; eager prefill, CUDA Graph decode, static KV cache | Batched eager generation, dynamic KV cache |
| Reported repetitions | 1 seed; 30 responses | 4 seeds; 120 responses per configuration |

Accuracy measures exact normalized integer answer correctness, using the final boxed answer. Missing answers are incorrect. Truncation tracks responses that reach the generation limit without completing normally. TTFT is time to first token, TPOT is average time per subsequent output token, and E2E latency is end-to-end generation time. Timing excludes model loading, warm-up and validation. The two environments must be interpreted separately because they differ in token budget, batching, sampling implementation and timing scope.

### Comparison with the paper's setup

Compared with the experimental setup in Table 2 of *Language Models Need Sleep* (presentation slide 7):

| Setting | Paper | This project |
| --- | --- | --- |
| Model | Qwen3-1.7B and Qwen3-8B | Qwen3-4B |
| Benchmarks | AIME24, AIME25, HMMT25 | AIME24; AIME25 evaluator available, no final scores |
| Scoring | Average of 16 attempts (avg@16) | 1 attempt per problem (local); 4 seeds (Explorer) |
| Compared against | Base, SFT, GRPO, OPSD | Base model |
| Training data | Not specified | DeepScaleR |
| Learning rate | 5e-6 | 1e-4 (5e-6 did not reduce the loss) |

Different models and scoring protocols limit direct numerical comparison with the paper.

## Experimental results

### 1. Local benchmark — fixed generation budget

*Source: final project presentation, slide 8. AIME24, 30 problems, one attempt per problem, 6,144 new tokens.*

| Metric | BF16 Base | BF16 Stage 2 | W8A8 Base | W8A8 Stage 2 |
| --- | ---: | ---: | ---: | ---: |
| Accuracy ↑ | 16.7% (5/30) | **40.0% (12/30)** | 16.7% (5/30) | **33.3% (10/30)** |
| Truncation ↓ | 90.0% | **60.0%** | 90.0% | **63.3%** |
| Mean output tokens ↓ | 6,076 | **5,378** | 6,040 | **5,378** |
| Mean E2E latency (s) ↓ | 207.8 | **192.2** | 218.6 | **202.9** |
| Peak VRAM (GB) ↓ | 9.448 | 9.697 | **5.782** | 6.030 |
| TTFT (ms) ↓ | 61.6 | 77.3 | 145.8 | 151.8 |
| TPOT (ms) ↓ | 34.19 | 35.72 | 36.17 | 37.71 |

**Accuracy — BF16**

```text
Base     16.7%  ████████
Stage 2  40.0%  ████████████████████
```

**Accuracy — W8A8**

```text
Base     16.7%  ████████
Stage 2  33.3%  █████████████████
```

Stage 2 improved correctness by 23.3 percentage points for BF16 and 16.7 points for W8A8 (calculated from exact answer counts). It also reduced average output length by 11.5% and 11.0%, respectively. Both variants completed the benchmark with lower mean end-to-end latency despite higher TTFT and TPOT.

W8A8 reduced peak memory by 38.8% for the base checkpoint and 37.8% for Stage 2 compared with the corresponding BF16 configurations. The observed decode latency did not improve with quantization; the main quantization benefit in this setting was lower memory usage.

### 2. Explorer HPC — longer-context benchmark

*Source: Yogesh Satish Jethani's Explorer runs, four seeds per configuration (120 responses each); also final project presentation, slide 9. Accuracy, truncation and mean output tokens use all four seeds; throughput is for one seed. The per-seed outputs of these runs are not committed to this repository.*

| Metric | BF16 Base | BF16 Stage 1 | BF16 Stage 2 | W8A8 Base | W8A8 Stage 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accuracy (avg@4, four seeds, %) ↑ | 72.5 | 75.0 | 73.3 | 72 | 74 |
| Truncation (%) ↓ | 5.8 (7/120) | 2.5 (3/120) | 3.33 (4/120) | 6.67 (8/120) | 5 (6/120) |
| Mean output tokens ↓ | 14,371 | 11,189 | 9,971 | 14,790 | 10,857 |
| Time per 30 problems (min) ↓ | 121.7 | 109.0 | 105.0 | 138.3 | 131.9 |
| Throughput (tok/s, one seed) ↑ | 59.1 | 51.3 | 52.7 | 50.6 | 51.8 |
| Model size (GB) ↓ | 8.04 | 8.28 | 8.28 | 4.41 | 4.65 |

Across the four seeds, Stage 2 produces substantially shorter outputs in both precision settings (30.6% for BF16 and 26.6% for W8A8). Accuracy does not improve monotonically from Stage 1 to Stage 2 in BF16. Model size is distinct from peak runtime VRAM.

The committed [`results/cluster_32k/`](results/cluster_32k/) folder holds a separate single-seed (seed 0) W8A8 run of configurations B and D (accuracy 70.0% and 63.3%). It is not the source of the table above.


### What the experiments support

- Sleep adaptation can improve reasoning within a constrained generation budget in the measured local setting.
- Shorter outputs can reduce total generation latency even when individual decode steps become slower.
- INT8 backbone compression can preserve a portion of the observed Sleep improvement while reducing memory use.
- The longer-context, four-seed results suggest a quality–efficiency trade-off across training stages: similar accuracy with shorter outputs after Stage 2. Four seeds on 30 problems do not establish statistical significance.

## Repository structure

```text
sleep-inspired-continual-learning/
├── training/
│   ├── sleep_experts.py                # Residual experts and LoRA probes
│   ├── sleep_stage1.py                 # Consolidation and knowledge seeding
│   └── sleep_stage2.py                 # Synthetic dreaming and updates
├── quantization/
│   ├── compression/                   # GPTQ recipe and calibration
│   └── runtime/                       # W8A8 integer inference
├── benchmarking/
│   ├── evaluation/                    # AIME24 and AIME25 evaluators
│   ├── common/                        # Shared benchmark utilities
│   ├── desktop_6144/                  # Fixed-budget local runner
│   └── explorer_h200_32k/             # Longer-context cluster runners
├── notebooks/                        # Initial model-scale benchmarks
├── envs/                             # Environment dependency files
├── slurm/                            # Training and benchmarking jobs; pipeline.sh chains them
├── results/                          # Benchmark output and metadata
├── pipeline.py                       # One-command end-to-end pipeline
├── requirements.txt
└── README.md
```

## Getting started

### 1. Clone and configure the environment

```bash
git clone https://github.com/mtakefront/sleep-inspired-continual-learning.git
cd sleep-inspired-continual-learning
conda create -n qwen3-sleep python=3.12 -y
conda activate qwen3-sleep
```

Install a CUDA-enabled PyTorch build suitable for your system, then install the general dependencies:

```bash
pip install -r requirements.txt
```

For the reported local W8A8 environment, use the dedicated Windows dependency file in a separate Python 3.12 environment:

```powershell
pip install -r envs/desktop-win-cu128-requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

For Explorer, the cluster environment is defined in [`envs/explorer-pydl-requirements-lock.txt`](envs/explorer-pydl-requirements-lock.txt). The supplied Slurm jobs expect `~/envs/pydl`; configure this path or create it with the environment job below. Run GPU workloads in allocated jobs, not on the login node.

All commands are intended to be run from the repository root. The pipeline below and the Slurm jobs set the cross-folder module path themselves, and `python pipeline.py run SCRIPT [ARGS...]` runs any single script with it. To call a script directly with `python`, put the shared modules on `PYTHONPATH` first:

```bash
export PYTHONPATH="$PWD/training:$PWD/benchmarking/evaluation:$PWD/benchmarking/common:$PWD/quantization/runtime${PYTHONPATH:+:$PYTHONPATH}"
```

Windows PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\training;$PWD\benchmarking\evaluation;$PWD\benchmarking\common;$PWD\quantization\runtime"
```

### 2. Run the end-to-end pipeline

[`pipeline.py`](pipeline.py) runs every stage in order with one command: environment check → Stage 1 → Stage 2 → expert export → W8A8 quantization → INT8 runtime check → local benchmark → AIME24 evaluation.

```bash
python pipeline.py --smoke     # short end-to-end check on one GPU; outputs under runs/smoke/
python pipeline.py             # full pipeline
```

- **No manual steps between stages.** Each stage reads the previous stage's output. The export step copies the Stage 2 experts to `checkpoints/latest_experts/` and records their sha256.
- **Resumable.** Steps whose outputs exist are skipped (`--force` reruns them), and the training and benchmark scripts resume interrupted work. After a failure the pipeline prints the exact command to resume, for example `python pipeline.py --from bench-local`.
- **Logged.** Each step writes `logs/pipeline/<time>/<step>.log`, plus a `summary.json` with the status and duration of every step.
- **Separate environments.** `--quant-python` runs the quantization step with the LLM Compressor environment; `--python` selects the training and benchmark interpreter.
- **Start from existing checkpoints.** `python pipeline.py --experts checkpoints/latest_experts --w8a8 checkpoints/qwen3_4b_w8a8` skips training and quantization.
- **Other options.** `--steps` and `--from` select steps; `--dry-run` prints the commands without running them; `--stage1-args`, `--stage2-args`, `--bench-args` and `--eval-args` pass extra arguments to the scripts.

On Explorer, [`slurm/pipeline.sh`](slurm/pipeline.sh) submits training and the BF16 evaluations as one chain of dependent Slurm jobs. Stage 2 starts only after Stage 1 succeeds, and each evaluation starts only after the checkpoint it needs exists:

```bash
bash slurm/pipeline.sh             # DRY_RUN=1 prints the sbatch commands without submitting
```

The sections below run the same stages individually.

### 3. Train the Sleep experts

On Explorer, after configuring the Slurm environment:

```bash
mkdir -p logs
sbatch slurm/create_dl_env_v2.sbatch  # if the pinned cluster environment is not ready
# Submit training after environment creation completes.
sbatch slurm/run_sleep_stage1.sbatch
# Submit Stage 2 after Stage 1 finishes and its experts are available.
sbatch slurm/run_sleep_stage2.sbatch
```

The default Stage 1 and Stage 2 expert directories are `runs/sleep_stage1_v2/experts/` and `runs/sleep_stage2/experts/`. For inference, the benchmarks read the Stage 2 `experts.pt` and `expert_config.json` from `checkpoints/latest_experts/`; `python pipeline.py --steps export` copies them there.

### 4. Evaluate BF16 models

```bash
# Baseline smoke test
sbatch --time=00:30:00 slurm/run_aime24.sbatch --limit 2 --max-new-tokens 2048 --run-name smoke
# Full baseline and trained expert evaluations
sbatch slurm/run_aime24.sbatch --num-samples 4
sbatch slurm/run_aime24.sbatch --num-samples 4 --experts runs/sleep_stage1_v2/experts
sbatch slurm/run_aime24.sbatch --num-samples 4 --experts runs/sleep_stage2/experts
# Additional evaluator (see decontamination caveat above)
sbatch slurm/run_aime25.sbatch
```

### 5. Build the W8A8 checkpoint

With the dedicated compression environment active:

```bash
python quantization/compression/quantize_w8a8.py --revision 1cfa9a7208912126459214e8b04321603b3df60c --out checkpoints/qwen3_4b_w8a8
```

The benchmark uses a specific W8A8 checkpoint and expert checkpoint. Regenerating them may not produce identical files or results. Cache Qwen3-4B at the pinned revision and AIME24 before running the offline benchmarking scripts:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B', revision='1cfa9a7208912126459214e8b04321603b3df60c')"
python -c "from datasets import load_dataset; load_dataset('HuggingFaceH4/aime_2024', split='train')"
```

### 6. Run the fixed-budget local benchmark

```bash
python quantization/runtime/w8a8_int_mm_smoke_local.py --w8a8 checkpoints/qwen3_4b_w8a8 --experts checkpoints/latest_experts
python benchmarking/desktop_6144/aime24_thinking_local.py --w8a8 checkpoints/qwen3_4b_w8a8 --experts checkpoints/latest_experts --out results/aime24_thinking_local_6144
```

The local runner supports `--configs` to select configurations, `--smoke` for a short validation run, and `--report-only` to rebuild reports. Resubmitting with the same output directory skips completed questions.

### 7. Run the Explorer W8A8 benchmark

```bash
mkdir -p logs
sbatch slurm/smoke_aime24_b_int8_h200.sbatch
sbatch slurm/run_aime24_b_int8_h200.sbatch
sbatch slurm/run_aime24_d_int8_fp32experts_h200.sbatch
```

These committed job scripts run seed 0 only; they produced the single-seed run in `results/cluster_32k/`. The four-seed Explorer results above were produced in separate runs. To run four seeds with these scripts, configure the Python runner with `--seeds 0 1 2 3` and sufficient cluster allocations. Do not label a single completed seed as avg@4.

For the cluster jobs, keep the original verified checkpoint hashes or configure the runner to accept the hashes of your own checkpoints. Consult the runner arguments and Slurm configuration before submitting jobs with different resources or files.

## Reproducibility and limitations

- **Separate protocols:** fixed new-token and total-context limits, different batching and runtime implementations prevent direct local-versus-cluster speed comparisons.
- **Sample size:** the local results represent 30 sampled generations per configuration and do not establish statistical significance or a universal minimum token requirement.
- **Checkpoint provenance:** the final expert checkpoint was supplied without a complete training log; the exact training run cannot be reconstructed from the repository alone.
- **Data overlap:** AIME24 overlap filtering is implemented; complete AIME25 training decontamination and broader pretraining contamination are not established.
- **INT8 execution:** a profiler count warning is not equivalent to complete verification. Runtime logs should be retained with any benchmark claims.
- **Explorer aggregates:** the Explorer table reports four-seed results; their per-seed outputs are not committed, so the table cannot be recomputed from this repository. The committed `results/cluster_32k/` files are a separate seed-0 run.
- **Artifacts:** large weights, expert checkpoints, caches and raw generations are supplied or generated separately rather than committed to Git. Pinned dependency files and checkpoint hashes support reproducibility but do not guarantee bitwise-identical retraining.

## References

- Behrouz et al. (2026). [*Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories*](https://arxiv.org/abs/2606.03979v2).
- Qwen. [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B).
- Agentica. [DeepScaleR-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset).
- Hugging Face H4. [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024).

---

<div align="center">

**Mehmet Önal & Yogesh Satish Jethani**  
Northeastern University · Fall 2026  
CS 5130 — Model Optimization & Efficient Inference Systems

</div>
