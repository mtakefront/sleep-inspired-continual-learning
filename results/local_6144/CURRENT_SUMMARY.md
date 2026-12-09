# AIME24 local benchmark - current summary (2026-12-08 18:07:24 Boston time)

**RTX 4070 Ti SUPER (local desktop), thinking mode, max_new_tokens 6144, batch size 1, seed 0.** Sampling T 0.6, top_p 0.95, top_k 20, min_p 0; per-question seed = 100003*seed + dataset index. CUDA Graph decode, static KV cache (prompt + 6144), SDPA. Experts: latest_experts (experts.pt sha256 e553912057a8808e...), FP32 expert compute.

Run order: B -> A -> D -> C. Completed: B 30/30, A 30/30, D 30/30, C 30/30

## Per-config (all completed questions of that config)

| Metric | B: W8A8 Base | A: BF16 Base | D: W8A8 Sleep | C: BF16 Sleep |
|---|---|---|---|---|
| Accuracy (%) - single-seed accuracy (seed 0) | 16.7 | 16.7 | 33.3 | 40.0 |
| TTFT (ms) | 145.8 | 61.6 | 151.8 | 77.3 |
| TPOT (ms) | 36.17 | 34.19 | 37.71 | 35.72 |
| E2E latency (s, mean) | 218.6 | 207.8 | 202.9 | 192.2 |
| Throughput (tok/s) | 27.63 | 29.24 | 26.5 | 27.98 |
| Peak VRAM (GB) | 5.782 | 9.448 | 6.03 | 9.697 |
| Model size on disk (GB) | 4.41 | 8.04 | 4.65 | 8.28 |
| Mean output tokens | 6040.3 | 6076.1 | 5378.3 | 5377.8 |
| Truncation rate (%) | 90.0 | 90.0 | 63.3 | 60.0 |
| Completed questions | 30 | 30 | 30 | 30 |
| Correct | 5 | 5 | 10 | 12 |
| Thinking closed (%) | 13.3 | 20.0 | 40.0 | 43.3 |
| Answer extracted (%) | 16.7 | 16.7 | 36.7 | 43.3 |
| INT8 verification | {'verified': 30} | {'n/a (BF16)': 30} | {'verified': 30} | {'n/a (BF16)': 30} |

## Pairwise comparisons (only question IDs completed by both)

### A: BF16 Base vs B: W8A8 Base - 30 common questions

Correct: A 5/30 (16.7%), B 5/30 (16.7%); both 4, only A 1, only B 1. TPOT 34.19 vs 36.17 ms; E2E 207.8 vs 218.6 s; throughput 29.24 vs 27.63 tok/s; mean tokens 6076.1 vs 6040.3; truncation 90.0 vs 90.0%.

### A: BF16 Base vs C: BF16 Sleep - 30 common questions

Correct: A 5/30 (16.7%), C 12/30 (40.0%); both 3, only A 2, only C 9. TPOT 34.19 vs 35.72 ms; E2E 207.8 vs 192.2 s; throughput 29.24 vs 27.98 tok/s; mean tokens 6076.1 vs 5377.8; truncation 90.0 vs 60.0%.

### B: W8A8 Base vs D: W8A8 Sleep - 30 common questions

Correct: B 5/30 (16.7%), D 10/30 (33.3%); both 4, only B 1, only D 6. TPOT 36.17 vs 37.71 ms; E2E 218.6 vs 202.9 s; throughput 27.63 vs 26.5 tok/s; mean tokens 6040.3 vs 5378.3; truncation 90.0 vs 63.3%.

### C: BF16 Sleep vs D: W8A8 Sleep - 30 common questions

Correct: C 12/30 (40.0%), D 10/30 (33.3%); both 10, only C 2, only D 0. TPOT 35.72 vs 37.71 ms; E2E 192.2 vs 202.9 s; throughput 27.98 vs 26.5 tok/s; mean tokens 5377.8 vs 5378.3; truncation 60.0 vs 63.3%.

## Per-question

| id | B | A | D | C | gold |
|---|---|---|---|---|---|
| 60 | 204 OK 4724 | 204 OK 5373 | 204 OK 2791 | 204 OK 2416 | 204 |
| 61 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 113 |
| 62 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 371 |
| 63 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 385 |
| 64 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 138 x 4727 | 110 |
| 65 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 104 OK 5781 | 104 |
| 66 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 721 |
| 67 | 25 OK 6144 CAP | None x 6144 CAP | 25 OK 3110 | 25 OK 6144 CAP | 25 |
| 68 | None x 6144 CAP | None x 6144 CAP | 809 OK 5979 | 809 OK 4030 | 809 |
| 69 | 116 OK 5421 | 116 OK 5700 | 116 OK 2848 | 116 OK 2495 | 116 |
| 70 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 104 |
| 71 | None x 6144 CAP | None x 6144 CAP | 294 OK 3065 | 294 OK 4640 | 294 |
| 72 | None x 6144 CAP | None x 6144 CAP | 540 OK 5036 | 540 OK 4294 | 540 |
| 73 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 197 |
| 74 | 480 OK 6144 CAP | 480 OK 6144 CAP | None x 6144 CAP | None x 6144 CAP | 480 |
| 75 | None x 6144 CAP | 73 OK 6144 CAP | None x 6144 CAP | None x 6144 CAP | 73 |
| 76 | None x 6144 CAP | None x 6144 CAP | 468 OK 4171 | 468 OK 4649 | 468 |
| 77 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 601 |
| 78 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 23 |
| 79 | None x 6144 CAP | None x 6144 CAP | 321 OK 5396 | 321 OK 4186 | 321 |
| 80 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 211 |
| 81 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 315 |
| 82 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 236 OK 5959 | 236 |
| 83 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 45 |
| 84 | 33 OK 5175 | 33 OK 5323 | 33 OK 3227 | 33 OK 4601 | 33 |
| 85 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 80 |
| 86 | None x 6144 CAP | None x 6144 CAP | 55 OK 3050 | 55 OK 2963 | 55 |
| 87 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 699 |
| 88 | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | None x 6144 CAP | 127 |
| 89 | None x 6144 CAP | None x 6144 CAP | 2 x 5939 | None x 6144 CAP | 902 |

Definitions: accuracy = correct / completed (no extracted answer = incorrect; Yogesh's extract_answer, fallback to the whole text when </think> is missing). TTFT = request start (chat template + tokenization, copy to GPU, static-cache reset, eager prefill, first sample) to the first token on the host, mean. TPOT = mean over questions of (E2E - TTFT) / (tokens - 1). E2E = request start to the last token on the host, mean. Throughput = total generated tokens / total E2E. Peak VRAM = max torch.cuda.max_memory_allocated during the timed request, 1 GB = 1e9 B. Model size = weight files on disk (A: BF16 shards; B: W8A8 model.safetensors; C = A + experts.pt; D = B + experts.pt). Truncation = 6144 tokens without EOS. Model load, warm-up, graph capture and checks are untimed.
