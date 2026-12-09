#!/usr/bin/env python3
"""
All 30 AIME24 questions, A (BF16 base) and B (W8A8 INT8 base), no Sleep experts, CUDA Graph decode with a
static KV cache (prompt + 6144), no-thinking, greedy, batch 1 -- with per-request timing (TTFT, E2E).

Timed request (profiler off; model load, warm-up and graph capture are outside):
  start   CUDA synchronized, peak-memory counter reset, perf_counter
  request tokenize the prompt (chat template) and copy it to the GPU, reset the static cache, eager prefill,
          argmax, then one CUDA graph replay per further token; every token is checked on the host for the
          stopping rule (EOS or max_new_tokens)
  TTFT    start -> first generated token available on the host
  E2E     start -> last generated token available on the host
Per question the raw values are saved at once (ttft_s, e2e_s, generated_tokens, ...). TPOT per question =
(E2E - TTFT) / (tokens - 1), only for outputs with more than one token.

Same code path as aime24_graph_bench (setup_graph, replay_check, validate). Full-generation validation once
per run directory; untimed replay check before every timed question (B: 252 INT8 GEMM kernels per replay).
Replay check policy: graph logits != eager logits stops the run; a wrong INT8 GEMM count in all profiler
captures (logits equal) logs a warning, keeps the diagnostics, marks the record "INT8 verification
incomplete" and continues.
Three fixed groups of 10 in dataset order; per group A on all 10, then B on the same 10; then the group's
reports and the cumulative reports (questions completed by both) are written, including the presentation
table (rows 1-9; columns A, B, C, D with C and D pending).

  python aime24_ab30_timed.py
"""

import argparse
import gc
import hashlib
import inspect
import json
import os
import platform
import statistics
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import torch

import aime24_bench as ab
import aime24_graph_bench as gb
import aime24_graph_test as gt
from aime24_graph_ab30 import ab_report

CONFIGS = ["A", "B"]
COLUMNS = {"A": "A: BF16 Base", "B": "B: W8A8 Base", "C": "C: BF16 Sleep", "D": "D: W8A8 Sleep"}
TIMING_VERSION = 1


@torch.inference_mode()
def timed_request(model, cache, tok, problem, max_new, eos, step, seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    enc = ab.encode(tok, problem).to("cuda")
    gt.reset(cache, 0)
    logits = model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
    nxt = logits.argmax(-1, keepdim=True)
    ids, t_first = [], None
    while True:
        tid = int(nxt)                                  # host sync: the token is available
        if t_first is None:
            t_first = time.perf_counter()
        ids.append(tid)
        if tid in eos or len(ids) >= max_new:
            break
        nxt = step(nxt).argmax(-1, keepdim=True)
    t_end = time.perf_counter()
    return ids, t_first - t0, t_end - t0, enc


def model_sizes(args):
    from huggingface_hub import try_to_load_from_cache
    idx = Path(try_to_load_from_cache(args.bf16, "model.safetensors.index.json", revision=args.revision))
    shards = sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values()))
    bf16 = sum(os.path.getsize(idx.parent / s) for s in shards)
    w8a8 = os.path.getsize(Path(args.w8a8) / "model.safetensors")
    return {"A": {"bytes": bf16, "GB": round(bf16 / 1e9, 2), "files": [str(idx.parent / s) for s in shards]},
            "B": {"bytes": w8a8, "GB": round(w8a8 / 1e9, 2), "files": [str(Path(args.w8a8) / "model.safetensors")]}}


def fingerprints(args, tok, allq):
    env = {"gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
           "platform": platform.system(), "cuda": torch.version.cuda, "torch": torch.__version__,
           "transformers": version("transformers")}
    inputs = {"dataset": args.dataset, "split": args.split,
              "dataset_sha256": ab.sha256_text(ab.jdump([(q["id"], q["problem"], q["gold"]) for q in allq])),
              "instruction": ab.INSTRUCTION, "parser": ab.BOXED, "chat_template_sha256": ab.sha256_text(tok.chat_template or ""),
              "tokenizer_vocab": len(tok)}
    args._w8a8_sha = ab.sha256_file(Path(args.w8a8) / "model.safetensors")
    graph_src = "".join(inspect.getsource(f) for f in (gt.reset, gt.run_static, gt.capture_decode_step, gb.setup_graph))
    fps, rdirs = {}, {}
    for c in CONFIGS:
        fp = ab.fingerprint(c, args, None, env, inputs)
        fp["settings"].update(kv_cache="static, prompt + max_new_tokens", execution="cuda_graph_decode_step")
        fp["graph"] = {"version": gb.GRAPH_VERSION, "code_sha256": ab.sha256_text(graph_src)}
        fp["timing"] = {"version": TIMING_VERSION, "code_sha256": ab.sha256_text(inspect.getsource(timed_request))}
        fps[c], rdirs[c] = fp, ab.run_dir_for(c, fp, args)
    return fps, rdirs


def prior_with_timing(paths):
    """Prior records usable here must carry the request timestamps; count them (none are imported otherwise)."""
    out = {}
    for p in paths:
        for f in Path(p).glob("runs/*/generations.jsonl"):
            recs = ab.read_jsonl(f).values()
            out[str(f)] = {"records": len(recs), "with_ttft_e2e": sum("ttft_s" in r and "e2e_s" in r for r in recs)}
    return out


def run_group_config(c, args, tok, grp, qval, rdir, fp):
    rdir.mkdir(parents=True, exist_ok=True)
    meta_p, ver_p, gen_p = rdir / "meta.json", rdir / "verification.json", rdir / "generations.jsonl"
    if meta_p.exists() and json.loads(meta_p.read_text(encoding="utf-8"))["fingerprint"] != json.loads(ab.jdump(fp)):
        raise SystemExit(f"{rdir}: meta.json fingerprint differs; not touching it")
    pending = [q for q in grp if q["id"] not in ab.read_jsonl(gen_p)]
    if not pending:
        print(f"[{c}] group already done", flush=True)
        return
    t0 = time.time()
    model, w8a8, experts, info = ab.build(c, args)
    print(f"[{c}] loaded in {time.time() - t0:.0f} s; pending ids {[q['id'] for q in pending]}", flush=True)
    if not meta_p.exists():
        meta_p.write_text(json.dumps({"fingerprint": json.loads(ab.jdump(fp)), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "load": info}, indent=2), encoding="utf-8")
    _, timed_cls = ab.bf16_expert_classes()
    gcfg = model.generation_config
    eos = set(gcfg.eos_token_id if isinstance(gcfg.eos_token_id, list) else [gcfg.eos_token_id])
    if not (ver_p.exists() and json.loads(ver_p.read_text(encoding="utf-8")).get("passed")):
        v = gb.validate(c, model, experts, tok, qval, args.max_new_tokens, eos, args.seed, timed_cls)
        ver_p.write_text(json.dumps(v, indent=2), encoding="utf-8")
        print(f"[{c}] validation on id {qval['id']}: {'PASSED' if v['passed'] else 'FAILED'} (eager {v['eager_static_tokens']} tok, "
              f"graph {v['graph_tokens']} tok, identical {v['identical_tokens']}, pred {v['pred']}, replay check "
              f"{v['replay_check']['passed']}, INT8 GEMMs per replay {v['replay_check']['replay_kernels']['by_class'].get('int8_gemm', 0)})",
              flush=True)
        if not v["passed"]:
            raise SystemExit(f"{c}: validation failed, see {ver_p}")

    for q in pending:
        cache = ids_buf = g = logits_buf = graph_step = None
        try:
            enc = ab.encode(tok, q["problem"]).to("cuda")
            cache, ids_buf, g, logits_buf, graph_step, cap_s = gb.setup_graph(model, enc, args.max_new_tokens)
            chk = gb.replay_check(c, model, experts, cache, enc, g, ids_buf, logits_buf, timed_cls)      # untimed
            att = chk["profile_attempts"]
            print(f"[{c}] id {q['id']}: replay check graph==eager {chk['graph_logits_equal_eager']} | " + "; ".join(
                f"attempt {a['attempt']}: total {a['total']}, int8 {a['by_class'].get('int8_gemm', 0)}, "
                f"bf16 {a['by_class'].get('bf16_gemm', 0)}, launch->first {a.get('first_kernel_after_launch_ms')} ms, "
                f"last->sync end {a.get('sync_end_after_last_kernel_ms')} ms" for a in att), flush=True)
            if len(att) > 1 or not chk["passed"]:      # anomaly: keep every capture's ordered kernel list
                dp = Path(args.out) / "diagnostics" / f"replay_check_{c}_id{q['id']}_{time.strftime('%Y%m%d-%H%M%S')}.json"
                dp.parent.mkdir(parents=True, exist_ok=True)
                dp.write_text(json.dumps({"config": c, "id": q["id"], "job": os.environ.get("SLURM_JOB_ID"),
                                          "static_cache_len": enc["input_ids"].shape[1] + args.max_new_tokens,
                                          "replay_check": chk}), encoding="utf-8")
                print(f"[{c}] id {q['id']}: replay check diagnostics saved to {dp}", flush=True)
            summary = [{k: v for k, v in a.items() if k != "kernels"} for a in att]
            expected = ab.N_PROJ if ab.CONFIGS[c]["w8a8"] else 0
            int8_ok = chk["replay_kernels"]["by_class"].get("int8_gemm", 0) == expected
            other_ok = chk["graph_logits_equal_eager"] and chk.get("graph_vs_experts_off_max_abs_logit_diff", 1) > 0
            if not other_ok or (not chk["passed"] and int8_ok):     # graph logits differ from eager: stop
                raise SystemExit(f"{c} id {q['id']}: replay check failed after {len(att)} profiler capture(s): "
                                 f"graph==eager {chk['graph_logits_equal_eager']}, attempts {json.dumps(summary)}")
            if not int8_ok:                             # logits equal eager, INT8 count off in every capture: warn, go on
                print(f"[{c}] id {q['id']}: WARNING: INT8 verification incomplete: {expected} INT8 GEMMs expected, "
                      f"{len(att)} profiler capture(s) counted {[a['by_class'].get('int8_gemm', 0) for a in att]}; "
                      f"graph==eager logits True; diagnostics {dp}; continuing", flush=True)
            gt.run_static(model, cache, enc, 16, eos, graph_step, args.seed)                            # warm-up
            ids, ttft, e2e, enc_t = timed_request(model, cache, tok, q["problem"], args.max_new_tokens, eos, graph_step, args.seed)
            n_in = enc_t["input_ids"].shape[1]
            rec = {"id": q["id"], "index": q["index"], **gt.record(ids, e2e, q["gold"], tok, eos, args.max_new_tokens, n_in),
                   "ttft_s": round(ttft, 6), "e2e_s": round(e2e, 6), "decode_s": round(e2e - ttft, 6),
                   "tpot_ms": round(1000 * (e2e - ttft) / (len(ids) - 1), 4) if len(ids) > 1 else None,
                   "prompt_sha256": hashlib.sha256(str(enc_t["input_ids"][0].tolist()).encode()).hexdigest(),
                   "static_cache_len": n_in + args.max_new_tokens, "graph_capture_s": round(cap_s, 3),
                   "replay_int8_gemm_kernels": chk["replay_kernels"]["by_class"].get("int8_gemm", 0),
                   "replay_kernels_total": chk["replay_kernels"]["total"], "replay_check_attempts": summary,
                   "int8_verification": "verified" if int8_ok else "INT8 verification incomplete",
                   "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
            if ab.CONFIGS[c]["w8a8"]:
                rec["int8_check"] = rec["replay_int8_gemm_kernels"] == ab.N_PROJ
            with open(gen_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(f"[{c}] id {q['id']}: pred {rec['pred']} gold {q['gold']} {'OK' if rec['correct'] else '--'} | "
                  f"{rec['generated_tokens']} tok{' CAP' if rec['hit_cap'] else ''}"
                  f"{' LOOP(' + str(rec['repeat_period']) + ')' if rec['repeat_period'] else ''} | TTFT {1000 * ttft:.1f} ms, "
                  f"TPOT {rec['tpot_ms']} ms, E2E {e2e:.1f} s, {rec['peak_vram_allocated_GB']} GB | capture {rec['graph_capture_s']} s",
                  flush=True)
        except SystemExit:
            raise
        except Exception:
            print(f"[{c}] id {q['id']}: ERROR", flush=True)
            traceback.print_exc()
        finally:
            cache = ids_buf = g = logits_buf = graph_step = None
            gc.collect()
            torch.cuda.empty_cache()
    del model, w8a8, experts
    gc.collect()
    torch.cuda.empty_cache()


def presentation(args, rdirs, qs, title, stem, sizes):
    recs = {c: ab.read_jsonl(rdirs[c] / "generations.jsonl") for c in CONFIGS}
    both = [q for q in qs if all(q["id"] in recs[c] for c in CONFIGS)]
    cols = {}
    for c in CONFIGS:
        R = [recs[c][q["id"]] for q in both]
        if not R:
            continue
        tp = [r["tpot_ms"] for r in R if r["tpot_ms"] is not None]
        e2e, tok = sum(r["e2e_s"] for r in R), sum(r["generated_tokens"] for r in R)
        caps = [r["graph_capture_s"] for r in R]
        cols[c] = {"questions": len(R), "accuracy_%": round(100 * sum(r["correct"] for r in R) / len(R), 1),
                   "ttft_ms": round(1000 * statistics.mean(r["ttft_s"] for r in R), 1),
                   "tpot_ms": round(statistics.mean(tp), 2) if tp else None, "tpot_samples": len(tp),
                   "e2e_s": round(e2e / len(R), 1), "throughput_tok_s": round(tok / e2e, 2),
                   "peak_vram_GB": max(r["peak_vram_allocated_GB"] for r in R), "model_size_GB": sizes[c]["GB"],
                   "avg_output_tokens": round(tok / len(R), 1),
                   "truncation_rate_%": round(100 * sum(r["hit_cap"] for r in R) / len(R), 1),
                   "missing_final_answers": sum(not r["final_answer_extracted"] for r in R),
                   "missing_final_answers_%": round(100 * sum(not r["final_answer_extracted"] for r in R) / len(R), 1),
                   "graph_capture_s_mean_min_max": [round(statistics.mean(caps), 3), min(caps), max(caps)]}
    rows = [("1. Accuracy (%)", lambda s: s["accuracy_%"]),
            ("2. TTFT (ms)", lambda s: s["ttft_ms"]),
            ("3. TPOT (ms)", lambda s: f"{s['tpot_ms']} (n={s['tpot_samples']})"),
            ("4. E2E Latency (s)", lambda s: s["e2e_s"]),
            ("5. Throughput (tok/s)", lambda s: s["throughput_tok_s"]),
            ("6. Peak VRAM (GB)", lambda s: s["peak_vram_GB"]),
            ("7. Model Size (GB)", lambda s: s["model_size_GB"]),
            ("8. Avg. Output Tokens", lambda s: s["avg_output_tokens"]),
            ("9. Truncation Rate (%)", lambda s: s["truncation_rate_%"])]
    md = [f"# {title}", "", f"AIME24, {len(both)} question(s) completed by both A and B: {[q['id'] for q in both]}. "
          f"CUDA Graph decode, static KV cache = prompt + {args.max_new_tokens}, no-thinking, greedy, batch size 1, "
          f"max_new_tokens {args.max_new_tokens}.", "",
          "| Metric | " + " | ".join(COLUMNS.values()) + " |", "|---|---|---|---|---|"]
    for name, fn in rows:
        md.append(f"| {name} | " + " | ".join(str(fn(cols[c])) if c in cols else "pending" for c in COLUMNS) + " |")
    md += ["", "Tracked separately:", "", "| | " + " | ".join(COLUMNS.values()) + " |", "|---|---|---|---|---|",
           "| Missing final answers | " + " | ".join(f"{cols[c]['missing_final_answers']} ({cols[c]['missing_final_answers_%']}%)"
                                                   if c in cols else "pending" for c in COLUMNS) + " |",
           "| Graph capture (s), mean [min, max] | " + " | ".join(
               f"{cols[c]['graph_capture_s_mean_min_max'][0]} [{cols[c]['graph_capture_s_mean_min_max'][1]}, "
               f"{cols[c]['graph_capture_s_mean_min_max'][2]}]" if c in cols else "pending" for c in COLUMNS) + " |",
           "", "Definitions: Accuracy = correct / evaluated questions. TTFT = request start (prompt tokenization, copy "
           "to GPU, static-cache reset, prefill) to the first generated token on the host, mean over questions. "
           "TPOT = mean over questions of (E2E - TTFT) / (output tokens - 1), outputs with one token excluded (n = "
           "samples). E2E = request start to the last generated token on the host, mean. Throughput = total generated "
           "tokens / total E2E. Peak VRAM = max torch.cuda.max_memory_allocated during the timed request (weights, "
           "static KV cache, graph pool, activations), 1 GB = 1e9 bytes. Model size = saved weight files on disk "
           "(A: BF16 safetensors shards of Qwen/Qwen3-4B@" + args.revision[:8] + "; B: W8A8 model.safetensors; C and D "
           "will add experts.pt, 0.24 GB). Truncation = output reached max_new_tokens without EOS. Model loading, "
           "warm-up and graph capture are outside the timed request; profiler off during timed runs."]
    rep = Path(args.out) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{stem}.json").write_text(json.dumps({"title": title, "question_ids": [q["id"] for q in both], "columns": cols,
                                                  "model_sizes": sizes}, indent=2), encoding="utf-8")
    (rep / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:16]), flush=True)
    print(f"Presentation table: {rep / (stem + '.md')}", flush=True)


class Tee:
    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)
        self.f.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.f.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validate-id", type=int, default=67)
    ap.add_argument("--group-size", type=int, default=10)
    ap.add_argument("--only-groups", nargs="+", type=int, help="dry runs: run only these groups (1-based)")
    ap.add_argument("--bf16", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    ap.add_argument("--w8a8", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--dataset", default="HuggingFaceH4/aime_2024")
    ap.add_argument("--split", default="train")
    ap.add_argument("--prior", nargs="+", default=["results/aime24_graph_6144", "results/aime24_graph_ab30_6144"])
    ap.add_argument("--out", default="results/aime24_ab30_timed_6144")
    ap.add_argument("--log", help="also append stdout/stderr to this file (UTF-8)")
    args = ap.parse_args()
    args.experts = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        logf = open(args.log, "a", encoding="utf-8")
        sys.stdout, sys.stderr = Tee(sys.stdout, logf), Tee(sys.stderr, logf)
        print(f"===== start {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()}: {' '.join(sys.argv)}", flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.bf16, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    allq = ab.load_questions(args.dataset, args.split)
    by_id = {q["id"]: q for q in allq}
    groups = [allq[i:i + args.group_size] for i in range(0, len(allq), args.group_size)]
    sizes = model_sizes(args)
    fps, rdirs = fingerprints(args, tok, allq)
    prior = prior_with_timing(args.prior)
    print("[prior] " + json.dumps(prior), flush=True)
    print(f"[prior] records with TTFT/E2E timestamps: {sum(v['with_ttft_e2e'] for v in prior.values())}; "
          f"records without them are not reused; every missing pair runs with the timed request", flush=True)
    print(f"[sizes] A {sizes['A']['GB']} GB, B {sizes['B']['GB']} GB", flush=True)
    for c in CONFIGS:
        print(f"[{c}] run directory: {rdirs[c]}", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "model_sizes.json").write_text(json.dumps(sizes, indent=2), encoding="utf-8")

    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    for gi, grp in enumerate(groups, 1):
        if args.only_groups and gi not in args.only_groups:
            continue
        ids = f"{grp[0]['id']}-{grp[-1]['id']}"
        print(f"=== group {gi} (ids {ids}) started", flush=True)
        for c in CONFIGS:
            run_group_config(c, args, tok, grp, by_id[args.validate_id], rdirs[c], fps[c])
        done = [q for q in grp if all(q["id"] in ab.read_jsonl(rdirs[c] / "generations.jsonl") for c in CONFIGS)]
        print(f"=== group {gi} (ids {ids}): {len(done)}/{len(grp)} questions complete in A and B", flush=True)
        ab_report(args, rdirs, grp, f"Group {gi} (AIME24 ids {ids}): A BF16 vs B W8A8", f"group{gi}_ids{ids}")
        presentation(args, rdirs, grp, f"Group {gi} (AIME24 ids {ids}): presentation table", f"group{gi}_ids{ids}_presentation", sizes)
        ab_report(args, rdirs, allq, "Cumulative: A BF16 vs B W8A8 (questions completed by both)", "cumulative")
        presentation(args, rdirs, allq, "Cumulative presentation table (questions completed by both A and B)", "cumulative_presentation", sizes)
    print("=== all groups finished", flush=True)


if __name__ == "__main__":
    main()
