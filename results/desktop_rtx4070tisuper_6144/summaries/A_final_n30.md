# A: BF16 Base - final summary, 30/30 questions (2026-12-08 14:45:44)

**RTX 4070 Ti SUPER (local desktop), thinking mode, max_new_tokens 6144, batch size 1, seed 0.**

| Metric | A: BF16 Base |
|---|---|
| Accuracy (%) - single-seed accuracy (seed 0) | 16.7 |
| TTFT (ms) | 61.6 |
| TPOT (ms) | 34.19 |
| E2E latency (s, mean) | 207.8 |
| Throughput (tok/s) | 29.24 |
| Peak VRAM (GB) | 9.448 |
| Model size on disk (GB) | 8.04 |
| Mean output tokens | 6076.1 |
| Truncation rate (%) | 90.0 |
| Completed questions | 30 |
| Correct | 5 |
| Thinking closed (%) | 20.0 |
| Answer extracted (%) | 16.7 |
| INT8 verification | {'n/a (BF16)': 30} |

Definitions: accuracy = correct / completed (no extracted answer = incorrect; Yogesh's extract_answer, fallback to the whole text when </think> is missing). TTFT = request start (chat template + tokenization, copy to GPU, static-cache reset, eager prefill, first sample) to the first token on the host, mean. TPOT = mean over questions of (E2E - TTFT) / (tokens - 1). E2E = request start to the last token on the host, mean. Throughput = total generated tokens / total E2E. Peak VRAM = max torch.cuda.max_memory_allocated during the timed request, 1 GB = 1e9 B. Model size = weight files on disk (A: BF16 shards; B: W8A8 model.safetensors; C = A + experts.pt; D = B + experts.pt). Truncation = 6144 tokens without EOS. Model load, warm-up, graph capture and checks are untimed.
