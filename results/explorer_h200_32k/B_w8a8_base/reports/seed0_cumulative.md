# Seed 0, cumulative: B W8A8 INT8 base, thinking

AIME24 (HuggingFaceH4/aime_2024), seed 0, 30 of 30 question(s) in this view: ['60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88', '89']. Config B: W8A8 INT8 base (no experts): W8A8 checkpoint <W8A8_DIR>. Thinking mode, aime24_eval prompt (instruction "Please reason step by step, and put your final answer within \boxed{}."), sampling {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0}, context budget 32768 tokens (max_new_tokens = 32768 - longest prompt = 32352), aime24_eval.generate_batch (batched eager model.generate, dynamic KV cache, SDPA).

| Metric | B: W8A8 INT8 base (no experts) |
|---|---|
| 1. Accuracy (%) (aime24_eval rule) | 70.0 |
| 2. TTFT (ms) | 199.9 |
| 3. TPOT (ms) | 72.97 (n=30) |
| 4. E2E Latency (s) | 1133.1 |
| 5. Throughput (tok/s, batched) | 77.1 |
| 6. Peak VRAM (GB) | 83.181 |
| 7. Model Size (GB) | 4.41 |
| 8. Avg. Output Tokens | 14214.8 |
| 9. Truncation Rate (%) | 0.0 |

Tracked separately:

| | |
|---|---|
| Missing answers (aime24_eval rule) | 0 |
| Answers taken from the full text (no </think>, aime24_eval fallback) | 0 |
| Thinking block not closed | 0 |
| Strict accuracy (answer only after </think>) (%) / missing | 70.0 / 0 |
| INT8 verification incomplete (seed, b, first id) | [(0, 19, '79')] |
| GPU models (records) | {'NVIDIA H200 (150.1 GB)': 30} |
| Batch sizes (records) / batches | {19: 30} / 2 |

| id | gold | pred | ok | strict pred | tokens | trunc | </think> | prompt tok | batch (b, size) | seed value | E2E s | INT8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 60 | 204 | 204 | OK | 204 | 3702 |  | yes | 156 | 0, 19 | 0 | 229 | verified |
| 61 | 113 | 113 | OK | 113 | 12665 |  | yes | 130 | 0, 19 | 0 | 888 | verified |
| 62 | 371 | 365 | x | 365 | 26220 |  | yes | 99 | 0, 19 | 0 | 2661 | verified |
| 63 | 385 | 16 | x | 16 | 27464 |  | yes | 104 | 0, 19 | 0 | 2873 | verified |
| 64 | 110 | 134 | x | 134 | 10743 |  | yes | 88 | 0, 19 | 0 | 715 | verified |
| 65 | 104 | 104 | OK | 104 | 13169 |  | yes | 175 | 0, 19 | 0 | 937 | verified |
| 66 | 721 | 721 | OK | 721 | 19239 |  | yes | 120 | 0, 19 | 0 | 1627 | verified |
| 67 | 25 | 25 | OK | 25 | 5623 |  | yes | 73 | 0, 19 | 0 | 346 | verified |
| 68 | 809 | 809 | OK | 809 | 13014 |  | yes | 121 | 0, 19 | 0 | 922 | verified |
| 69 | 116 | 116 | OK | 116 | 5493 |  | yes | 148 | 0, 19 | 0 | 338 | verified |
| 70 | 104 | 107 | x | 107 | 27480 |  | yes | 100 | 0, 19 | 0 | 2876 | verified |
| 71 | 294 | 294 | OK | 294 | 7395 |  | yes | 77 | 0, 19 | 0 | 459 | verified |
| 72 | 540 | 540 | OK | 540 | 5981 |  | yes | 71 | 0, 19 | 0 | 368 | verified |
| 73 | 197 | 8603 | x | 8603 | 22055 |  | yes | 117 | 0, 19 | 0 | 2013 | verified |
| 74 | 480 | 480 | OK | 480 | 9404 |  | yes | 107 | 0, 19 | 0 | 605 | verified |
| 75 | 73 | 73 | OK | 73 | 6497 |  | yes | 135 | 0, 19 | 0 | 400 | verified |
| 76 | 468 | 468 | OK | 468 | 9147 |  | yes | 76 | 0, 19 | 0 | 585 | verified |
| 77 | 601 | 601 | OK | 601 | 17652 |  | yes | 109 | 0, 19 | 0 | 1428 | verified |
| 78 | 23 | 23 | OK | 23 | 9841 |  | yes | 220 | 0, 19 | 0 | 640 | verified |
| 79 | 321 | 321 | OK | 321 | 10475 |  | yes | 83 | 19, 19 | 19 | 681 | INT8 verification incomplete |
| 80 | 211 | 211 | OK | 211 | 28546 |  | yes | 170 | 19, 19 | 19 | 2379 | INT8 verification incomplete |
| 81 | 315 | 15 | x | 15 | 11207 |  | yes | 202 | 19, 19 | 19 | 728 | INT8 verification incomplete |
| 82 | 236 | 236 | OK | 236 | 11511 |  | yes | 99 | 19, 19 | 19 | 749 | INT8 verification incomplete |
| 83 | 45 | 45 | OK | 45 | 14428 |  | yes | 162 | 19, 19 | 19 | 959 | INT8 verification incomplete |
| 84 | 33 | 33 | OK | 33 | 6592 |  | yes | 167 | 19, 19 | 19 | 429 | INT8 verification incomplete |
| 85 | 80 | 240 | x | 240 | 30715 |  | yes | 85 | 19, 19 | 19 | 2655 | INT8 verification incomplete |
| 86 | 55 | 55 | OK | 55 | 5508 |  | yes | 84 | 19, 19 | 19 | 359 | INT8 verification incomplete |
| 87 | 699 | 699 | OK | 699 | 19628 |  | yes | 94 | 19, 19 | 19 | 1405 | INT8 verification incomplete |
| 88 | 127 | 7 | x | 7 | 27469 |  | yes | 416 | 19, 19 | 19 | 2247 | INT8 verification incomplete |
| 89 | 902 | 2 | x | 2 | 7582 |  | yes | 124 | 19, 19 | 19 | 493 | INT8 verification incomplete |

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
