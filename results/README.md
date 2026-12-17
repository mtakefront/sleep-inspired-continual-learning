# Results: final summaries and run metadata

These folders hold small, final summaries copied from the saved run outputs. The two protocols are kept apart and **must not be compared with each other** (see the main README, "Execution protocols").

Not included: raw generations (`generations.jsonl`, `tokens.jsonl`), job logs, checkpoints and experts. They are kept outside Git.

## What was changed when copying

- **Paths only.** Private absolute paths were replaced with `<W8A8_DIR>` (the W8A8 checkpoint folder) and `<EXPERTS_DIR>` (the Stage 2 expert folder). Nothing else was changed: no number, hash or label.
- **Stale report text.** The cluster reports' "Differences from Yogesh's aime24_eval run" paragraph was fixed text in the runner and describes the GPU and Slurm settings of an earlier variant of the runner, not these runs. That text was left as saved; the GPU these runs used is recorded in each run's `meta.json`.
- **Folder names.** The folders are named by benchmark (`local_6144/`, `cluster_32k/`); no file inside was changed by the renaming.

## Local benchmark (`local_6144/`): thinking mode, 6,144 new tokens, batch 1

Configs A, B, C and D, 30/30 each. The run was one process on 2026-12-08, 11:08:52–18:07:25 Boston time, in the order B → A → D → C. Runner: `benchmarking/desktop_6144/aime24_thinking_local.py`.

| File | Contents |
|---|---|
| `CURRENT_SUMMARY.md` / `.json` | Final 4-config table (the 9 metrics plus thinking closed, answer extracted and INT8 status), pairwise comparisons on common question IDs, the per-question table, and metric definitions |
| `summaries/{A,B,C,D}_final_n30.md` / `.json` | Per-config final metrics at 30 questions |
| `protocol.json` | Protocol of the run: dataset and chat-template sha256, prompt, sampling settings, execution, model revision, `experts.pt` sha256, `code_sha256` and environment |
| `{A,B,C,D}/meta.json` | Per-config load report (252 W8A8 modules, expert layers and dtypes) and model size |
| `{A,B,C,D}/verification.json` | Eager vs CUDA Graph sampled-generation check (256 tokens) and, for C and D, expert activity |
| `experts_check.json`, `model_sizes.json`, `STATUS.json` | Expert file check, model sizes on disk, and the final run state |

**Accuracy (%):** A 16.7 (5/30), B 16.7 (5/30), C 40.0 (12/30), D 33.3 (10/30).

INT8 status: B and D verified on 30/30 questions. The profiler counted 252 INT8 GEMMs per graph replay, graph logits equalled eager logits, and every W8A8 module ran `torch._int_mm`.

## Cluster benchmark (`cluster_32k/`): thinking mode, 32,768-token context, batch sizes 19 and 11

**Single-seed run (seed 0).** This folder is not the source of the Explorer table in the main README. That table reports Yogesh Satish Jethani's four-seed Explorer runs (120 responses per configuration), whose per-seed outputs are not committed here.

Configs B and D only, 30/30 each. Runners: `aime24_b_int8_thinking.py` (B) and `aime24_d_int8_fp32experts_thinking.py` (D); paths and commands are in the main README.

| Folder | Job | Slurm (Boston time) |
|---|---|---|
| `B_w8a8_base/` | 12500310, node d4053 | submitted 11:35:43, ran 13:31:10–15:05:40 on 2026-12-08, COMPLETED |
| `D_w8a8_sleep_fp32experts/` | 12507228, node d4052 | submitted 15:44:44, ran 17:12:38–18:49:08 on 2026-12-08, COMPLETED |
| `B_smoke_validation/` | 12500036 | 11:27:45–11:31:22, validation only, PASSED |

Files in each config folder:

| File | Contents |
|---|---|
| `reports/` | The cumulative report (`.md` / `.json`: the 9-metric table, tracked extras such as strict accuracy, fallback answers and INT8 status, the per-question table and definitions), the same results in `aime24_eval`'s `summary.json` format, and a run-completion summary |
| `runs/<run-id>/meta.json` | Run fingerprint: code hashes (`runner_sha256`, `build_model_sha256`, `aime24_eval.py`, `w8a8_int_mm.py`), W8A8 and expert hashes, inputs and settings |
| `runs/<run-id>/validation/*.json` | Strict initial INT8 validation on the allocated GPU (PASSED) |
| `diagnostics/int8_check_*.json` | The per-batch check of the second batch (ids 79–89), which ended "INT8 verification incomplete" |
| `inputs_check.json`, `parser_selftest.json`, `model_size.json` | Input-hash check, parser self-test and model size |

**Accuracy (%):** B 70.0 (21/30), D 63.3 (19/30). No output was truncated, every thinking block was closed, and no answer came from the fallback.

**INT8 status, partly verified:**
- **Questions 60–78 (first batch):** verified.
- **Questions 79–89 (second batch, 11 questions), both B and D:** "INT8 verification incomplete".
  - The profiler counted fewer than 252 INT8 GEMM kernels in all three captures (B: 250, 249, 248; D: 249, 247, 246).
  - In those captures, `aten::_int_mm` was called 252 times and all 252 W8A8 modules ran on `_int_mm` with no BF16 fallback.
  - The profiled logits equalled the unprofiled logits.
