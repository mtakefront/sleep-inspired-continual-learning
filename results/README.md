# Results: final summaries and run metadata

These folders hold small, final summaries copied from the saved run outputs. The two protocols are kept apart and **must not be compared with each other** (see the main README, "The two INT8 benchmark protocols").

Not included: raw generations (`generations.jsonl`, `tokens.jsonl`), job logs, checkpoints and experts. They are kept outside Git.

## What was changed when copying

- **Paths only.** Private absolute paths were replaced with `<W8A8_DIR>` (the W8A8 checkpoint folder) and `<EXPERTS_DIR>` (the Stage 2 expert folder). Nothing else was changed: no number, hash or label.
- **Stale report text.** The H200 reports' "Differences from Yogesh's aime24_eval run" paragraph is fixed text in the runner, written for the A100 variant. It mentions an A100 and seeds 0–3. The records themselves show an NVIDIA H200 and seed 0 only. That text was left as saved.

## `desktop_rtx4070tisuper_6144/`: RTX 4070 Ti SUPER, thinking mode, 6,144 new tokens, batch 1, seed 0

Configs A, B, C and D, 30/30 each. The run was one process on 2026-12-08, 11:08:52–18:07:25 Boston time, in the order B → A → D → C. Runner: `benchmarking/desktop_6144/aime24_thinking_local.py`.

| File | Contents |
|---|---|
| `CURRENT_SUMMARY.md` / `.json` | Final 4-config table (the 9 metrics plus thinking closed, answer extracted and INT8 status), pairwise comparisons on common question IDs, the per-question table, and metric definitions |
| `summaries/{A,B,C,D}_final_n30.md` / `.json` | Per-config final metrics at 30 questions |
| `protocol.json` | Protocol of the run: dataset and chat-template sha256, prompt, sampling, seed scheme, execution, model revision, `experts.pt` sha256, `code_sha256` and environment |
| `{A,B,C,D}/meta.json` | Per-config load report (252 W8A8 modules, expert layers and dtypes) and model size |
| `{A,B,C,D}/verification.json` | Eager vs CUDA Graph sampled-generation check (256 tokens) and, for C and D, expert activity |
| `experts_check.json`, `model_sizes.json`, `STATUS.json` | Expert file check, model sizes on disk, and the final run state |

**Single-seed accuracy (seed 0):** A 5/30, B 5/30, C 12/30, D 10/30.

INT8 status: B and D verified on 30/30 questions. The profiler counted 252 INT8 GEMMs per graph replay, graph logits equalled eager logits, and every W8A8 module ran `torch._int_mm`.

## `explorer_h200_32k/`: NVIDIA H200, thinking mode, 32,768-token context, batch 19, seed 0

Configs B and D only, 30/30 each. Runners: `benchmarking/explorer_h200_32k/`.

| Folder | Job | Slurm (Boston time) |
|---|---|---|
| `B_w8a8_base/` | 12500310, node d4053 | submitted 11:35:43, ran 13:31:10–15:05:40 on 2026-12-08, COMPLETED |
| `D_w8a8_sleep_fp32experts/` | 12507228, node d4052 | submitted 15:44:44, ran 17:12:38–18:49:08 on 2026-12-08, COMPLETED |
| `B_smoke_validation/` | 12500036, H200 NVL | 11:27:45–11:31:22, validation only, PASSED |

Files in each config folder:

| File | Contents |
|---|---|
| `reports/seed0_cumulative.md` / `.json` | The 9-metric table, tracked extras (strict accuracy, fallback answers, INT8 status), the per-question table and definitions |
| `reports/seed0_summary_aime24_eval_format.json` | The same results in `aime24_eval`'s `summary.json` format |
| `reports/seeds_summary.json` | Completed seeds. Only seed 0 was run, so this is not avg@4. |
| `runs/<run-id>/meta.json` | Run fingerprint: code hashes (`runner_sha256`, `build_model_sha256`, `aime24_eval.py`, `w8a8_int_mm.py`), W8A8 and expert hashes, inputs and settings |
| `runs/<run-id>/validation/*.json` | Strict initial INT8 validation on the allocated GPU (PASSED) |
| `diagnostics/int8_check_*.json` | The per-batch check of the second batch (ids 79–89), which ended "INT8 verification incomplete" |
| `inputs_check.json`, `parser_selftest.json`, `model_size.json` | Input-hash check, parser self-test and model size |

**Single-seed accuracy (seed 0):** B 21/30 (70.0%), D 19/30 (63.3%). No output was truncated, every thinking block was closed, and no answer came from the fallback.

**INT8 status, partly verified:**
- **Questions 60–78 (first batch):** verified.
- **Questions 79–89 (second batch, 11 questions), both B and D:** "INT8 verification incomplete".
  - The profiler counted fewer than 252 INT8 GEMM kernels in all three captures (B: 250, 249, 248; D: 249, 247, 246).
  - In those captures, `aten::_int_mm` was called 252 times and all 252 W8A8 modules ran on `_int_mm` with no BF16 fallback.
  - The profiled logits equalled the unprofiled logits.
