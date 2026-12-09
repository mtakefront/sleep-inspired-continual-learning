# C: BF16 Sleep - final summary, 30/30 questions (2026-12-08 18:07:24)

**RTX 4070 Ti SUPER (local desktop), thinking mode, max_new_tokens 6144, batch size 1, seed 0.**

| Metric | C: BF16 Sleep |
|---|---|
| Accuracy (%) - single-seed accuracy (seed 0) | 40.0 |
| TTFT (ms) | 77.3 |
| TPOT (ms) | 35.72 |
| E2E latency (s, mean) | 192.2 |
| Throughput (tok/s) | 27.98 |
| Peak VRAM (GB) | 9.697 |
| Model size on disk (GB) | 8.28 |
| Mean output tokens | 5377.8 |
| Truncation rate (%) | 60.0 |
| Completed questions | 30 |
| Correct | 12 |
| Thinking closed (%) | 43.3 |
| Answer extracted (%) | 43.3 |
| INT8 verification | {'n/a (BF16)': 30} |

Definitions: accuracy = correct / completed (no extracted answer = incorrect; Yogesh's extract_answer, fallback to the whole text when </think> is missing). TTFT = request start (chat template + tokenization, copy to GPU, static-cache reset, eager prefill, first sample) to the first token on the host, mean. TPOT = mean over questions of (E2E - TTFT) / (tokens - 1). E2E = request start to the last token on the host, mean. Throughput = total generated tokens / total E2E. Peak VRAM = max torch.cuda.max_memory_allocated during the timed request, 1 GB = 1e9 B. Model size = weight files on disk (A: BF16 shards; B: W8A8 model.safetensors; C = A + experts.pt; D = B + experts.pt). Truncation = 6144 tokens without EOS. Model load, warm-up, graph capture and checks are untimed.
