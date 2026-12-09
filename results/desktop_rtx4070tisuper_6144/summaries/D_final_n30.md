# D: W8A8 Sleep - final summary, 30/30 questions (2026-12-08 16:29:45)

**RTX 4070 Ti SUPER (local desktop), thinking mode, max_new_tokens 6144, batch size 1, seed 0.**

| Metric | D: W8A8 Sleep |
|---|---|
| Accuracy (%) - single-seed accuracy (seed 0) | 33.3 |
| TTFT (ms) | 151.8 |
| TPOT (ms) | 37.71 |
| E2E latency (s, mean) | 202.9 |
| Throughput (tok/s) | 26.5 |
| Peak VRAM (GB) | 6.03 |
| Model size on disk (GB) | 4.65 |
| Mean output tokens | 5378.3 |
| Truncation rate (%) | 63.3 |
| Completed questions | 30 |
| Correct | 10 |
| Thinking closed (%) | 40.0 |
| Answer extracted (%) | 36.7 |
| INT8 verification | {'verified': 30} |

Definitions: accuracy = correct / completed (no extracted answer = incorrect; Yogesh's extract_answer, fallback to the whole text when </think> is missing). TTFT = request start (chat template + tokenization, copy to GPU, static-cache reset, eager prefill, first sample) to the first token on the host, mean. TPOT = mean over questions of (E2E - TTFT) / (tokens - 1). E2E = request start to the last token on the host, mean. Throughput = total generated tokens / total E2E. Peak VRAM = max torch.cuda.max_memory_allocated during the timed request, 1 GB = 1e9 B. Model size = weight files on disk (A: BF16 shards; B: W8A8 model.safetensors; C = A + experts.pt; D = B + experts.pt). Truncation = 6144 tokens without EOS. Model load, warm-up, graph capture and checks are untimed.
