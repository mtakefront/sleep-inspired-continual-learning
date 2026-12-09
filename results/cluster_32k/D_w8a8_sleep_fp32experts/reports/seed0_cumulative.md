# Seed 0, cumulative: D W8A8 INT8 + latest Sleep experts (FP32), thinking

AIME24 (HuggingFaceH4/aime_2024), seed 0, 30 of 30 question(s) in this view: ['60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88', '89']. Config D: W8A8 INT8 + latest Sleep experts (FP32): W8A8 checkpoint <W8A8_DIR>. Thinking mode, aime24_eval prompt (instruction "Please reason step by step, and put your final answer within \boxed{}."), sampling {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0}, context budget 32768 tokens (max_new_tokens = 32768 - longest prompt = 32352), aime24_eval.generate_batch (batched eager model.generate, dynamic KV cache, SDPA).

| Metric | D: W8A8 INT8 + latest Sleep experts (FP32) |
|---|---|
| 1. Accuracy (%) (aime24_eval rule) | 63.3 |
| 2. TTFT (ms) | 223.1 |
| 3. TPOT (ms) | 82.41 (n=30) |
| 4. E2E Latency (s) | 910.4 |
| 5. Throughput (tok/s, batched) | 57.03 |
| 6. Peak VRAM (GB) | 76.12 |
| 7. Model Size (GB) | 4.65 |
| 8. Avg. Output Tokens | 10556.6 |
| 9. Truncation Rate (%) | 0.0 |

Tracked separately:

| | |
|---|---|
| Missing answers (aime24_eval rule) | 0 |
| Answers taken from the full text (no </think>, aime24_eval fallback) | 0 |
| Thinking block not closed | 0 |
| Strict accuracy (answer only after </think>) (%) / missing | 63.3 / 0 |
| INT8 verification incomplete (seed, b, first id) | [(0, 19, '79')] |
| GPU models (records) | {'NVIDIA H200 (150.1 GB)': 30} |
| Batch sizes (records) / batches | {19: 30} / 2 |

| id | gold | pred | ok | strict pred | tokens | trunc | </think> | prompt tok | batch (b, size) | seed value | E2E s | INT8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 60 | 204 | 204 | OK | 204 | 2785 |  | yes | 156 | 0, 19 | 0 | 215 | verified |
| 61 | 113 | 113 | OK | 113 | 8277 |  | yes | 130 | 0, 19 | 0 | 635 | verified |
| 62 | 371 | 169 | x | 169 | 15760 |  | yes | 99 | 0, 19 | 0 | 1356 | verified |
| 63 | 385 | 16 | x | 16 | 16061 |  | yes | 104 | 0, 19 | 0 | 1391 | verified |
| 64 | 110 | 155 | x | 155 | 6318 |  | yes | 88 | 0, 19 | 0 | 485 | verified |
| 65 | 104 | 104 | OK | 104 | 18515 |  | yes | 175 | 0, 19 | 0 | 1695 | verified |
| 66 | 721 | 721 | OK | 721 | 8672 |  | yes | 120 | 0, 19 | 0 | 666 | verified |
| 67 | 25 | 25 | OK | 25 | 4996 |  | yes | 73 | 0, 19 | 0 | 384 | verified |
| 68 | 809 | 809 | OK | 809 | 4565 |  | yes | 121 | 0, 19 | 0 | 351 | verified |
| 69 | 116 | 116 | OK | 116 | 2598 |  | yes | 148 | 0, 19 | 0 | 200 | verified |
| 70 | 104 | 104 | OK | 104 | 9417 |  | yes | 100 | 0, 19 | 0 | 726 | verified |
| 71 | 294 | 294 | OK | 294 | 2721 |  | yes | 77 | 0, 19 | 0 | 210 | verified |
| 72 | 540 | 540 | OK | 540 | 2344 |  | yes | 71 | 0, 19 | 0 | 181 | verified |
| 73 | 197 | 2025 | x | 2025 | 14749 |  | yes | 117 | 0, 19 | 0 | 1242 | verified |
| 74 | 480 | 480 | OK | 480 | 7099 |  | yes | 107 | 0, 19 | 0 | 545 | verified |
| 75 | 73 | 234 | x | 234 | 11858 |  | yes | 135 | 0, 19 | 0 | 944 | verified |
| 76 | 468 | 312 | x | 312 | 24911 |  | yes | 76 | 0, 19 | 0 | 2637 | verified |
| 77 | 601 | 601 | OK | 601 | 11234 |  | yes | 109 | 0, 19 | 0 | 885 | verified |
| 78 | 23 | 23 | OK | 23 | 9268 |  | yes | 220 | 0, 19 | 0 | 714 | verified |
| 79 | 321 | 321 | OK | 321 | 4863 |  | yes | 83 | 19, 19 | 19 | 402 | INT8 verification incomplete |
| 80 | 211 | 24 | x | 24 | 23957 |  | yes | 170 | 19, 19 | 19 | 2125 | INT8 verification incomplete |
| 81 | 315 | 15 | x | 15 | 14708 |  | yes | 202 | 19, 19 | 19 | 1218 | INT8 verification incomplete |
| 82 | 236 | 236 | OK | 236 | 6228 |  | yes | 99 | 19, 19 | 19 | 518 | INT8 verification incomplete |
| 83 | 45 | 45 | OK | 45 | 5814 |  | yes | 162 | 19, 19 | 19 | 481 | INT8 verification incomplete |
| 84 | 33 | 33 | OK | 33 | 4138 |  | yes | 167 | 19, 19 | 19 | 342 | INT8 verification incomplete |
| 85 | 80 | 80 | OK | 80 | 9621 |  | yes | 85 | 19, 19 | 19 | 799 | INT8 verification incomplete |
| 86 | 55 | 55 | OK | 55 | 2443 |  | yes | 84 | 19, 19 | 19 | 202 | INT8 verification incomplete |
| 87 | 699 | 446 | x | 446 | 30358 |  | yes | 94 | 19, 19 | 19 | 2916 | INT8 verification incomplete |
| 88 | 127 | 8 | x | 8 | 24600 |  | yes | 416 | 19, 19 | 19 | 2198 | INT8 verification incomplete |
| 89 | 902 | 2 | x | 2 | 7819 |  | yes | 124 | 19, 19 | 19 | 650 | INT8 verification incomplete |

Definitions: Accuracy = aime24_eval.is_correct(aime24_eval.extract_answer(output)) / evaluated. TTFT = generate() call start (tokenized batch already on the GPU) to the first token of the batch (prefill + first sample), shared by the batch rows, mean over records. E2E = generate() start to the step that produced the record's EOS (or its last token), mean. TPOT = mean of (E2E - TTFT) / (tokens - 1). Throughput = generated tokens / wall time of the whole batches in this view (batched, all rows). Peak VRAM = max torch.cuda.max_memory_allocated during a timed batch (whole batch, 1 GB = 1e9 B). Model size = W8A8 model.safetensors on disk. Output tokens = aime24_eval num_tokens (through the first EOS, thinking included). Truncation = aime24_eval truncated (no EOS within max_new_tokens). INT8 checks, warm-up and loading are outside the timed generate calls; the profiler is off during them.

Differences from Yogesh's aime24_eval run:

- Backbone: W8A8 INT8 checkpoint (model.safetensors sha256 36a6450b...) on the Qwen/Qwen3-4B@1cfa9a72 skeleton, the 252 projections run as w8a8_int_mm.W8A8Linear (torch._int_mm INT8 x INT8 -> INT32, per-token dynamic activation quantization), lm_head and embeddings BF16. aime24_eval loads BF16 Qwen/Qwen3-4B (default revision, not pinned).
- Tokenizer, chat template and generation_config: Qwen/Qwen3-4B@1cfa9a72 (aime24_eval: the cached default revision).
- Generation: aime24_eval.generate_batch itself (batched eager model.generate, dynamic KV cache, SDPA, left padding, temperature 0.6 / top_p 0.95 / top_k 20 / min_p 0, EOS = generation_config eos + pad, decode with skip_special_tokens). model.generate is wrapped only to add a StoppingCriteria that records a timestamp after every step (one CUDA sync per step); it never stops a sequence and does not touch the logits.
- max_new_tokens = 32768 - longest prompt over all 30 problems, the same for every seed and resume. aime24_eval takes the longest prompt over the generations still to run, so its value can change when it resumes (identical on a fresh full run).
- Batch size: aime24_eval.auto_batch_size on the allocated A100 after loading (free memory, 32768-token sequences). Batches are re-planned over the remaining questions of a seed at every launch, as aime24_eval does on resume. Batch composition, and so the sampled tokens, depend on the GPU variant (40 vs 80 GB give different batch sizes).
- Seeds: separate runs with seed 0, 1, 2, 3 and one sample each; seed value = seed * 100003 + b (b = offset of the batch in the launch's remaining-question list), torch.manual_seed inside generate_batch, as aime24_eval. aime24_eval's avg@4 is --num-samples 4 under one seed (the 4 samples of a problem share one batch and RNG stream).
- Scoring: aime24_eval.extract_answer / is_correct is the primary accuracy (falls back to the full text when </think> is missing). Strict accuracy (no answer without </think>) is reported separately.
- Allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (as run_sleep_stage2.sbatch; run_aime24.sbatch leaves it unset) against fragmentation of the growing KV cache; numerics unchanged.
- Hardware / Slurm: one A100 (40 or 80 GB), gpu partition, 4 h, 64G RAM; run_aime24.sbatch defaults to an H200, 32G, 8 h.
- Timing: batched eager generation. Not comparable with the batch-1 CUDA Graph C/D runs.
- Config D (this copy of the B runner): the latest Sleep experts (latest_e5539120) added with sleep_experts.load_experts, parameters and expert compute in FP32 (output cast to BF16), on all 36 MLPs of the same W8A8 backbone; batch size fixed to B's (19) so the batches (ids 60-78, 79-89) and seed values (0, 19) match H200 B job 12500310; model size = W8A8 model.safetensors + experts.pt.
