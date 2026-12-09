#!/usr/bin/env python3
"""
Local AIME24 thinking-mode benchmark: configs B, A, D, C in that order, one config on the GPU at a time,
in one process (each next config starts as soon as the previous one has saved its 30 records).

Protocol (same for every config):
  HuggingFaceH4/aime_2024 train, all 30 problems, dataset order. Yogesh's prompt (aime24_eval.build_prompt:
  problem, blank line, MATH_INSTRUCTION; Qwen3 chat template, enable_thinking=True). Sampling T 0.6, top_p 0.95,
  top_k 20, min_p 0 (aime24_eval.SAMPLING["thinking"]); max_new_tokens 6144 generated tokens; batch 1; one
  sample per question; per-question torch.Generator (CUDA) seeded with seed * 100003 + dataset index, seed 0
  (aime24_eval's scheme at batch size 1) -> the same stream on resume and in every config. Scoring:
  aime24_eval.extract_answer / is_correct (last \\boxed after </think>, whole text if </think> is missing);
  no extracted answer = incorrect.
Execution (same for every config): SDPA, static KV cache (prompt + 6144), eager prefill, decode step replayed as
  a CUDA graph (aime24_graph_bench.setup_graph); sampling outside the graph from the graph's logits buffer.
  Sleep experts: Yogesh's LowRankExperts in FP32 (sleep_experts.load_experts, forward unchanged), on the BF16 (C)
  or W8A8 (D) backbone. W8A8: w8a8_int_mm.W8A8Linear (torch._int_mm), checkpoint checkpoints/qwen3_4b_w8a8.
Checks: once per config, eager vs graph sampled generation (same seed, 256 tokens) must give identical tokens;
  C/D: all expert layers called, non-zero output, logits differ with experts off. Before every timed question
  (untimed): graph logits == eager logits; C/D experts-on != experts-off; B/D: every W8A8Linear ran torch._int_mm in
  eager and the profiler counts 252 INT8 GEMMs per replay (up to 3 captures). A count mismatch with equal logits
  = "INT8 verification incomplete" (warning, continue); unequal logits or a W8A8 module that did not run
  _int_mm = failure (stop).

  python aime24_thinking_local.py --out results/aime24_thinking_local_6144_<ts>
  python aime24_thinking_local.py --smoke --configs B --out results/smoke/...   (64 tokens, 1 question)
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
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

import aime24_bench as ab
import aime24_graph_bench as gb
import aime24_graph_test as gt
from aime24_eval import MATH_INSTRUCTION, SAMPLING, build_prompt, extract_answer, final_response, is_correct

ORDER = ["B", "A", "D", "C"]
NAMES = {"A": "A: BF16 Base", "B": "B: W8A8 Base", "C": "C: BF16 Sleep", "D": "D: W8A8 Sleep"}
PAIRS = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
BENCH_MAX_NEW = 6144
SAMPLE = SAMPLING["thinking"]
SEED_STRIDE = 100003
VALIDATE_TOKENS = 256
VALIDATE_SEED = 12345
WARMUP_SEED = 999
THINK_END = "</think>"
HEADER = "RTX 4070 Ti SUPER (local desktop), thinking mode, max_new_tokens 6144, batch size 1, seed 0"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ------------------------------------------------------------------------------- sampling ---
def sample_next(logits, gen):
    """logits [1, V] -> token [1, 1]: temperature, top-k, top-p (HF warper order and rules), min_p 0 = off."""
    x = logits.float() / SAMPLE["temperature"]
    v, i = x.topk(SAMPLE["top_k"], dim=-1)                       # descending
    p = v.softmax(-1)
    more_likely = p.cumsum(-1) - p                               # mass of the strictly earlier tokens
    v = v.masked_fill(more_likely >= SAMPLE["top_p"], float("-inf"))   # HF: drop if ascending cumsum <= 1 - top_p
    j = torch.multinomial(v.softmax(-1), 1, generator=gen)
    return i.gather(-1, j)


def encode(tok, problem):
    return tok(build_prompt(tok, problem, True), return_tensors="pt").to("cuda")


@torch.inference_mode()
def sampled_run(model, cache, enc, n, eos, step, gen):
    gt.reset(cache, 0)
    nxt = sample_next(model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :], gen)
    ids = []
    while True:
        ids.append(int(nxt))
        if ids[-1] in eos or len(ids) >= n:
            return ids
        nxt = sample_next(step(nxt), gen)


@torch.inference_mode()
def timed_request(model, cache, tok, problem, max_new, eos, step, gen):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    enc = encode(tok, problem)
    gt.reset(cache, 0)
    logits = model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
    nxt = sample_next(logits, gen)
    ids, t_first = [], None
    while True:
        tid = int(nxt)                                           # host sync: token available
        if t_first is None:
            t_first = time.perf_counter()
        ids.append(tid)
        if tid in eos or len(ids) >= max_new:
            break
        nxt = sample_next(step(nxt), gen)
    t_end = time.perf_counter()
    return ids, t_first - t0, t_end - t0, enc


# --------------------------------------------------------------------------------- models ---
def build(c, args):
    from transformers import AutoModelForCausalLM
    from sleep_experts import ExpandedMLP, LowRankExperts, load_experts
    from w8a8_int_mm import W8A8Linear
    cf = ab.CONFIGS[c]
    info = {}
    if cf["w8a8"]:
        from w8a8_int_mm_smoke_local import build_model
        _, model, info["w8a8_assembly"] = build_model(SimpleNamespace(w8a8=args.w8a8, bf16=args.bf16, revision=args.revision))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.bf16, revision=args.revision, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa")
    if cf["experts"]:
        info["expert_config"] = load_experts(model, args.experts)   # Yogesh's loader; raises on key mismatch
    model.to("cuda")
    model.eval()
    experts = [m for m in model.modules() if isinstance(m, LowRankExperts)]
    w8a8 = [m for m in model.modules() if isinstance(m, W8A8Linear)]
    plain = [n for n, m in model.named_modules() if type(m) is nn.Linear and ".mlp.experts." not in n]
    info.update(attn_implementation=model.config._attn_implementation, w8a8_modules=len(w8a8),
                plain_linear_outside_experts=len(plain),
                w8a8_weight_dtypes=dict(Counter(str(m.weight.dtype) for m in w8a8)),
                expert_layers=len(experts), expanded_mlps=sum(isinstance(m, ExpandedMLP) for m in model.modules()),
                expert_param_dtypes=dict(Counter(str(p.dtype) for m in experts for p in m.parameters())),
                gpu_mem_after_load_GB=round(torch.cuda.memory_allocated() / 1e9, 3))
    n_layers = len(info["expert_config"]["layers"]) if cf["experts"] else 0
    ok = (info["attn_implementation"] == "sdpa" and len(w8a8) == (ab.N_PROJ if cf["w8a8"] else 0)
          and len(plain) == (1 if cf["w8a8"] else ab.N_PROJ + 1) and len(experts) == n_layers
          and (not cf["experts"] or (n_layers > 0 and set(info["expert_param_dtypes"]) == {"torch.float32"}))
          and (not cf["w8a8"] or set(info["w8a8_weight_dtypes"]) == {"torch.int8"}))
    if not ok:
        raise Blocker(f"{c}: unexpected model structure {json.dumps(info)}")
    return model, w8a8, experts, info


class Blocker(Exception):
    pass


@torch.inference_mode()
def expert_activity(model, experts, enc):
    """Eager prompt forward: every expert layer called once, output non-zero and finite; logits change with experts off."""
    from sleep_experts import experts_off
    stats = []

    def hook(m, inp, out):
        stats.append((float(out.float().pow(2).mean().sqrt()), bool(torch.isfinite(out).all()), str(out.dtype),
                      str(m.A.dtype)))
    hs = [m.register_forward_hook(hook) for m in experts]
    try:
        on = model(**enc, use_cache=False, logits_to_keep=1).logits.float()
    finally:
        for h in hs:
            h.remove()
    with experts_off(model):
        off = model(**enc, use_cache=False, logits_to_keep=1).logits.float()
    r = {"layers_called": len(stats), "expected_layers": len(experts), "min_output_rms": min(s[0] for s in stats),
         "max_output_rms": max(s[0] for s in stats), "all_finite": all(s[1] for s in stats),
         "expert_param_dtypes": sorted({s[3] for s in stats}), "expert_output_dtypes": sorted({s[2] for s in stats}),
         "on_vs_off_max_abs_logit_diff": float((on - off).abs().max())}
    r["passed"] = (r["layers_called"] == r["expected_layers"] and r["min_output_rms"] > 0 and r["all_finite"]
                   and r["expert_param_dtypes"] == ["torch.float32"] and r["on_vs_off_max_abs_logit_diff"] > 0)
    return r


def validate(c, model, experts, tok, q, eos):
    enc = encode(tok, q["problem"])
    cache, ids_buf, g, logits_buf, graph_step, cap_s = gb.setup_graph(model, enc, VALIDATE_TOKENS)
    eager_step = lambda nxt: model(input_ids=nxt, past_key_values=cache, use_cache=True).logits[:, -1, :]
    t = time.perf_counter()
    ids_e = sampled_run(model, cache, enc, VALIDATE_TOKENS, eos, eager_step, torch.Generator("cuda").manual_seed(VALIDATE_SEED))
    te = time.perf_counter() - t
    t = time.perf_counter()
    ids_g = sampled_run(model, cache, enc, VALIDATE_TOKENS, eos, graph_step, torch.Generator("cuda").manual_seed(VALIDATE_SEED))
    tg = time.perf_counter() - t
    r = {"question_id": q["id"], "tokens": VALIDATE_TOKENS, "sample_seed": VALIDATE_SEED, "eager_tokens": len(ids_e),
         "graph_tokens": len(ids_g), "identical_sampled_tokens": ids_e == ids_g,
         "first_divergence": next((k for k, (a, b) in enumerate(zip(ids_e, ids_g)) if a != b), None),
         "eager_s": round(te, 2), "graph_s": round(tg, 2), "graph_capture_s": round(cap_s, 3)}
    if experts:
        r["expert_activity"] = expert_activity(model, experts, enc)
    r["passed"] = r["identical_sampled_tokens"] and (not experts or r["expert_activity"]["passed"])
    del g, logits_buf, cache
    gc.collect()
    torch.cuda.empty_cache()
    return r


def replay_check(c, model, w8a8, experts, cache, enc, g, ids_buf, logits_buf):
    """gb.replay_check plus the eager INT8 execution check and the incomplete-verification policy."""
    for m in w8a8:
        m.reset_stats()
    chk = gb.replay_check(c, model, experts, cache, enc, g, ids_buf, logits_buf, None)
    expected = ab.N_PROJ if ab.CONFIGS[c]["w8a8"] else 0
    att = [{k: v for k, v in a.items() if k != "kernels"} for a in chk["profile_attempts"]]
    counts = [a["by_class"].get("int8_gemm", 0) for a in att]
    eager_int8 = (len(w8a8) == expected and all(m.stats["int_mm_calls"] >= 1 and m.stats["bf16_fallback_calls"] == 0
                                                for m in w8a8))
    hard = [] if chk["graph_logits_equal_eager"] else ["graph logits != eager logits"]
    if experts and not chk["graph_vs_experts_off_max_abs_logit_diff"] > 0:
        hard.append("experts inactive (graph logits == experts-off logits)")
    if not eager_int8:
        hard.append("a W8A8Linear did not run torch._int_mm in eager (or fell back to BF16)")
    if hard:
        status = "FAILED: " + "; ".join(hard)
    elif counts[-1] == expected:
        status = "verified"
    else:
        status = "INT8 verification incomplete"
    return chk, {"int8_verification": status if ab.CONFIGS[c]["w8a8"] or hard else ("n/a (BF16)" if counts[-1] == 0 else status),
                 "graph_logits_equal_eager": chk["graph_logits_equal_eager"], "eager_int8_all_modules": eager_int8 if w8a8 else None,
                 "replay_int8_gemm_counts": counts, "replay_kernels_total": chk["replay_kernels"]["total"],
                 "graph_vs_experts_off_max_abs_logit_diff": chk.get("graph_vs_experts_off_max_abs_logit_diff"),
                 "attempts": att, "hard_failure": bool(hard)}


# ----------------------------------------------------------------------------------- run ---
def log_line(out, msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(out / "progress.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def set_status(out, **kw):
    p = out / "STATUS.json"
    st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    st.update(kw, pid=os.getpid(), updated=now())
    p.write_text(json.dumps(st, indent=2), encoding="utf-8")


def run_config(c, args, tok, allq, out, protocol, sizes):
    cdir = out / c
    cdir.mkdir(parents=True, exist_ok=True)
    meta_p, ver_p, gen_p = cdir / "meta.json", cdir / "verification.json", cdir / "generations.jsonl"
    if meta_p.exists():
        old = json.loads(meta_p.read_text(encoding="utf-8"))["protocol"]
        if old != json.loads(json.dumps(protocol)):
            raise Blocker(f"{c}: {meta_p} protocol differs from this run; not resuming into it")
    pending = [q for q in allq if q["id"] not in ab.read_jsonl(gen_p)]
    if not pending:
        log_line(out, f"[{c}] already complete (30/30)")
        return
    set_status(out, active_config=c, state="loading", config_started=now())
    t0 = time.time()
    model, w8a8, experts, info = build(c, args)
    log_line(out, f"[{c}] loaded in {time.time() - t0:.0f} s; {json.dumps({k: v for k, v in info.items() if k != 'w8a8_assembly'})}; "
                  f"pending {len(pending)}")
    if not meta_p.exists():
        meta_p.write_text(json.dumps({"protocol": protocol, "config": NAMES[c], "created": now(), "load": info,
                                      "model_size": sizes[c]}, indent=2), encoding="utf-8")
    gcfg = model.generation_config
    eos = set(gcfg.eos_token_id if isinstance(gcfg.eos_token_id, list) else [gcfg.eos_token_id]) | {tok.pad_token_id}
    if not (ver_p.exists() and json.loads(ver_p.read_text(encoding="utf-8")).get("passed")):
        v = validate(c, model, experts, tok, allq[0], eos)
        ver_p.write_text(json.dumps(v, indent=2), encoding="utf-8")
        log_line(out, f"[{c}] validation: {'PASSED' if v['passed'] else 'FAILED'} (eager vs graph {VALIDATE_TOKENS} sampled tokens "
                      f"identical {v['identical_sampled_tokens']}, eager {v['eager_s']} s, graph {v['graph_s']} s"
                      + (f"; experts {json.dumps(v['expert_activity'])}" if experts else "") + ")")
        if not v["passed"]:
            raise Blocker(f"{c}: validation failed, see {ver_p}")
    set_status(out, state="running")
    n_done = len(allq) - len(pending)
    for q in pending:
        cache = ids_buf = g = logits_buf = graph_step = None
        try:
            enc = encode(tok, q["problem"])
            cache, ids_buf, g, logits_buf, graph_step, cap_s = gb.setup_graph(model, enc, args.max_new_tokens)
            chk, v = replay_check(c, model, w8a8, experts, cache, enc, g, ids_buf, logits_buf)
            if len(v["attempts"]) > 1 or v["hard_failure"]:
                dp = out / "diagnostics" / f"replay_check_{c}_id{q['id']}_{time.strftime('%Y%m%d-%H%M%S')}.json"
                dp.parent.mkdir(parents=True, exist_ok=True)
                dp.write_text(json.dumps({"config": c, "id": q["id"], "replay_check": chk, "policy": v}), encoding="utf-8")
            log_line(out, f"[{c}] id {q['id']}: replay check {v['int8_verification']} | graph==eager {v['graph_logits_equal_eager']} "
                          f"| int8 per capture {v['replay_int8_gemm_counts']} | eager int8 all modules {v['eager_int8_all_modules']}"
                          + (f" | experts on-off diff {v['graph_vs_experts_off_max_abs_logit_diff']:.4g}" if experts else ""))
            if v["hard_failure"]:
                raise Blocker(f"{c} id {q['id']}: {v['int8_verification']}")
            sampled_run(model, cache, enc, 16, eos, graph_step, torch.Generator("cuda").manual_seed(WARMUP_SEED))  # warm-up
            seed_q = args.seed * SEED_STRIDE + q["index"]
            gen = torch.Generator("cuda").manual_seed(seed_q)
            ids, ttft, e2e, enc_t = timed_request(model, cache, tok, q["problem"], args.max_new_tokens, eos, graph_step, gen)
            peak_a, peak_r = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            text = tok.decode(ids, skip_special_tokens=True)
            pred = extract_answer(text)
            closed = THINK_END in text
            eos_end = ids[-1] in eos
            rec = {"config": c, "config_name": NAMES[c], "seed": args.seed, "sample_seed": seed_q, "id": q["id"],
                   "index": q["index"], "gold": q["gold"], "pred": pred, "correct": bool(is_correct(pred, q["gold"])),
                   "final_answer_extracted": pred is not None, "thinking_closed": closed,
                   "answer_source": None if pred is None else ("after_think" if closed else "fallback_no_think_close"),
                   "generated_tokens": len(ids), "hit_cap": len(ids) >= args.max_new_tokens and not eos_end,
                   "ended_with_eos": eos_end, "prompt_tokens": enc_t["input_ids"].shape[1],
                   "ttft_s": round(ttft, 6), "e2e_s": round(e2e, 6), "decode_s": round(e2e - ttft, 6),
                   "tpot_ms": round(1000 * (e2e - ttft) / (len(ids) - 1), 4) if len(ids) > 1 else None,
                   "tokens_per_s": round(len(ids) / e2e, 3), "peak_vram_allocated_GB": round(peak_a / 1e9, 3),
                   "peak_vram_reserved_GB": round(peak_r / 1e9, 3), "static_cache_len": enc_t["input_ids"].shape[1] + args.max_new_tokens,
                   "graph_capture_s": round(cap_s, 3), "replay_check": {k: v[k] for k in v if k != "attempts"},
                   "replay_check_attempts": v["attempts"], "repeat_period": ab.repeat_period(ids),
                   "prompt_sha256": hashlib.sha256(str(enc_t["input_ids"][0].tolist()).encode()).hexdigest(),
                   "finished": now(), "text": text, "token_ids": ids}
            with open(gen_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            n_done += 1
            log_line(out, f"[{c}] id {q['id']} ({n_done}/{len(allq)}): pred {pred} gold {q['gold']} {'OK' if rec['correct'] else '--'} | "
                          f"{len(ids)} tok{' CAP' if rec['hit_cap'] else ''} | think closed {closed} | TTFT {1000 * ttft:.0f} ms, "
                          f"TPOT {rec['tpot_ms']} ms, E2E {e2e:.1f} s | peak {rec['peak_vram_allocated_GB']} GB | {v['int8_verification']}")
            set_status(out, done={k: len(ab.read_jsonl(out / k / "generations.jsonl")) for k in args.configs}, last=f"{c} id {q['id']}")
            write_reports(args, out, allq, sizes, c if n_done % 10 == 0 or n_done == len(allq) else None)
        finally:
            cache = ids_buf = g = logits_buf = graph_step = None
            gc.collect()
            torch.cuda.empty_cache()
    del model, w8a8, experts
    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------- reports ---
def metrics(R, size_gb):
    if not R:
        return None
    tp = [r["tpot_ms"] for r in R if r["tpot_ms"] is not None]
    e2e, tok = sum(r["e2e_s"] for r in R), sum(r["generated_tokens"] for r in R)
    return {"completed": len(R), "correct": sum(r["correct"] for r in R),
            "accuracy_%": round(100 * sum(r["correct"] for r in R) / len(R), 1),
            "ttft_ms": round(1000 * statistics.mean(r["ttft_s"] for r in R), 1),
            "tpot_ms": round(statistics.mean(tp), 2) if tp else None,
            "e2e_s": round(e2e / len(R), 1), "throughput_tok_s": round(tok / e2e, 2),
            "peak_vram_GB": max(r["peak_vram_allocated_GB"] for r in R), "model_size_GB": size_gb,
            "avg_output_tokens": round(tok / len(R), 1),
            "truncation_rate_%": round(100 * sum(r["hit_cap"] for r in R) / len(R), 1),
            "thinking_closed_%": round(100 * sum(r["thinking_closed"] for r in R) / len(R), 1),
            "answer_extracted_%": round(100 * sum(r["final_answer_extracted"] for r in R) / len(R), 1),
            "total_e2e_s": round(e2e, 1),
            "int8_verification": dict(Counter(r["replay_check"]["int8_verification"] for r in R))}


ROWS = [("Accuracy (%) - single-seed accuracy (seed 0)", "accuracy_%"), ("TTFT (ms)", "ttft_ms"), ("TPOT (ms)", "tpot_ms"),
        ("E2E latency (s, mean)", "e2e_s"), ("Throughput (tok/s)", "throughput_tok_s"), ("Peak VRAM (GB)", "peak_vram_GB"),
        ("Model size on disk (GB)", "model_size_GB"), ("Mean output tokens", "avg_output_tokens"),
        ("Truncation rate (%)", "truncation_rate_%"), ("Completed questions", "completed"), ("Correct", "correct"),
        ("Thinking closed (%)", "thinking_closed_%"), ("Answer extracted (%)", "answer_extracted_%"),
        ("INT8 verification", "int8_verification")]


def table(cols, order):
    md = ["| Metric | " + " | ".join(NAMES[c] for c in order) + " |", "|---|" + "---|" * len(order)]
    for name, k in ROWS:
        md.append(f"| {name} | " + " | ".join("pending" if cols.get(c) is None else
                                               ("n/a" if cols[c][k] is None else str(cols[c][k])) for c in order) + " |")
    return md


DEFS = ("Definitions: accuracy = correct / completed (no extracted answer = incorrect; Yogesh's extract_answer, fallback "
        "to the whole text when </think> is missing). TTFT = request start (chat template + tokenization, copy to GPU, "
        "static-cache reset, eager prefill, first sample) to the first token on the host, mean. TPOT = mean over questions "
        "of (E2E - TTFT) / (tokens - 1). E2E = request start to the last token on the host, mean. Throughput = total "
        "generated tokens / total E2E. Peak VRAM = max torch.cuda.max_memory_allocated during the timed request, "
        "1 GB = 1e9 B. Model size = weight files on disk (A: BF16 shards; B: W8A8 model.safetensors; C = A + experts.pt; "
        "D = B + experts.pt). Truncation = 6144 tokens without EOS. Model load, warm-up, graph capture and checks are untimed.")


def write_reports(args, out, allq, sizes, milestone=None):
    recs = {c: ab.read_jsonl(out / c / "generations.jsonl") for c in args.configs}
    cols = {c: metrics([recs[c][q["id"]] for q in allq if q["id"] in recs[c]], sizes[c]["GB"]) for c in args.configs}
    md = [f"# AIME24 local benchmark - current summary ({now()} Boston time)", "", f"**{HEADER}.** Sampling T 0.6, top_p 0.95, "
          f"top_k 20, min_p 0; per-question seed = 100003*seed + dataset index. CUDA Graph decode, static KV cache "
          f"(prompt + 6144), SDPA. Experts: {args.experts} (experts.pt sha256 {args.experts_sha[:16]}...), FP32 expert compute.",
          "", f"Run order: {' -> '.join(args.configs)}. Completed: " + ", ".join(f"{c} {len(recs[c])}/30" for c in args.configs),
          "", "## Per-config (all completed questions of that config)", ""] + table(cols, ORDER) + [""]
    pair_json = {}
    md += ["## Pairwise comparisons (only question IDs completed by both)", ""]
    for x, y in PAIRS:
        if x not in recs or y not in recs:
            continue
        ids = [q["id"] for q in allq if q["id"] in recs[x] and q["id"] in recs[y]]
        if not ids:
            md.append(f"- {NAMES[x]} vs {NAMES[y]}: no common questions yet")
            continue
        px = metrics([recs[x][i] for i in ids], sizes[x]["GB"])
        py = metrics([recs[y][i] for i in ids], sizes[y]["GB"])
        both = sum(recs[x][i]["correct"] and recs[y][i]["correct"] for i in ids)
        ox = sum(recs[x][i]["correct"] and not recs[y][i]["correct"] for i in ids)
        oy = sum(recs[y][i]["correct"] and not recs[x][i]["correct"] for i in ids)
        pair_json[f"{x}_vs_{y}"] = {"ids": ids, x: px, y: py, "both_correct": both, f"only_{x}": ox, f"only_{y}": oy}
        md += [f"### {NAMES[x]} vs {NAMES[y]} - {len(ids)} common questions", "",
               f"Correct: {x} {px['correct']}/{len(ids)} ({px['accuracy_%']}%), {y} {py['correct']}/{len(ids)} ({py['accuracy_%']}%); "
               f"both {both}, only {x} {ox}, only {y} {oy}. TPOT {px['tpot_ms']} vs {py['tpot_ms']} ms; E2E {px['e2e_s']} vs "
               f"{py['e2e_s']} s; throughput {px['throughput_tok_s']} vs {py['throughput_tok_s']} tok/s; mean tokens "
               f"{px['avg_output_tokens']} vs {py['avg_output_tokens']}; truncation {px['truncation_rate_%']} vs {py['truncation_rate_%']}%.", ""]
    md += ["## Per-question", "", "| id | " + " | ".join(ORDER) + " | gold |", "|---|" + "---|" * (len(ORDER) + 1)]
    for q in allq:
        cells = []
        for c in ORDER:
            r = recs.get(c, {}).get(q["id"])
            cells.append("" if r is None else f"{r['pred']} {'OK' if r['correct'] else 'x'} {r['generated_tokens']}{' CAP' if r['hit_cap'] else ''}")
        md.append(f"| {q['id']} | " + " | ".join(cells) + f" | {q['gold']} |")
    md += ["", DEFS]
    data = {"header": HEADER, "updated": now(), "configs": cols, "pairs": pair_json, "experts_sha256": args.experts_sha}
    (out / "CURRENT_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "CURRENT_SUMMARY.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    if milestone:
        n = cols[milestone]["completed"]
        sd = out / "summaries"
        sd.mkdir(exist_ok=True)
        kind = "final" if n == len(allq) else "partial"
        smd = [f"# {NAMES[milestone]} - {kind} summary, {n}/{len(allq)} questions ({now()})", "", f"**{HEADER}.**", ""]
        smd += table({milestone: cols[milestone]}, [milestone]) + ["", DEFS]
        (sd / f"{milestone}_{kind}_n{n}.md").write_text("\n".join(smd) + "\n", encoding="utf-8")
        (sd / f"{milestone}_{kind}_n{n}.json").write_text(json.dumps(cols[milestone], indent=2), encoding="utf-8")
        log_line(out, f"[{milestone}] {kind} summary written ({n}/{len(allq)}): {json.dumps(cols[milestone])}")


# ---------------------------------------------------------------------------------- main ---
def model_sizes(args):
    from huggingface_hub import try_to_load_from_cache
    idx = Path(try_to_load_from_cache(args.bf16, "model.safetensors.index.json", revision=args.revision))
    shards = sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values()))
    bf16 = sum(os.path.getsize(idx.parent / s) for s in shards)
    w8a8 = os.path.getsize(Path(args.w8a8) / "model.safetensors")
    ep = Path(args.experts) / "experts.pt"
    exp = os.path.getsize(ep) if ep.is_file() else None
    b = {"A": bf16, "B": w8a8, "C": exp and bf16 + exp, "D": exp and w8a8 + exp}
    return {c: {"bytes": v, "GB": v and round(v / 1e9, 2)} for c, v in b.items()}


class Tee:
    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        if self.stream:
            self.stream.write(s)
        self.f.write(s)
        self.f.flush()
        return len(s)

    def flush(self):
        if self.stream:
            self.stream.flush()
        self.f.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--max-new-tokens", type=int, default=BENCH_MAX_NEW)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experts", default="latest_experts")
    ap.add_argument("--bf16", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    ap.add_argument("--w8a8", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--dataset", default="HuggingFaceH4/aime_2024")
    ap.add_argument("--split", default="train")
    ap.add_argument("--smoke", action="store_true", help="untimed smoke test: first question only, 64 new tokens")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "worker.log", "a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, logf)
    sys.stderr = Tee(sys.stderr, logf)
    print(f"===== start {now()} pid {os.getpid()}: {' '.join(sys.argv)}", flush=True)
    if args.smoke:
        args.max_new_tokens = 64
    elif args.max_new_tokens != BENCH_MAX_NEW:
        raise SystemExit(f"benchmark cap must be {BENCH_MAX_NEW}, got {args.max_new_tokens}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.bf16, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    allq = ab.load_questions(args.dataset, args.split)
    if len(allq) != 30:
        raise SystemExit(f"expected 30 AIME24 problems, got {len(allq)}")
    if args.smoke:
        allq = allq[:1]
    args.experts_sha = ab.sha256_file(Path(args.experts) / "experts.pt") if (Path(args.experts) / "experts.pt").is_file() else "missing"
    sizes = model_sizes(args)
    protocol = {"dataset": args.dataset, "split": args.split,
                "dataset_sha256": ab.sha256_text(ab.jdump([(q["id"], q["problem"], q["gold"]) for q in allq])),
                "prompt": "aime24_eval.build_prompt(problem + '\\n\\n' + MATH_INSTRUCTION, enable_thinking=True)",
                "instruction": MATH_INSTRUCTION, "chat_template_sha256": ab.sha256_text(tok.chat_template or ""),
                "sampling": SAMPLE, "do_sample": True, "max_new_tokens": args.max_new_tokens, "batch_size": 1,
                "seed": args.seed, "seed_scheme": f"torch.Generator('cuda').manual_seed(seed * {SEED_STRIDE} + dataset index)",
                "scoring": "aime24_eval.extract_answer / is_correct", "attention": "sdpa",
                "execution": "static KV cache (prompt + max_new_tokens), eager prefill, CUDA graph decode step, sampling outside the graph",
                "bf16": f"{args.bf16}@{args.revision}", "w8a8": str(Path(args.w8a8).resolve()),
                "experts": str(Path(args.experts).resolve()), "experts_sha256": args.experts_sha,
                "expert_compute": "FP32 (sleep_experts.LowRankExperts.forward, unchanged)",
                "code_sha256": ab.sha256_text("".join(inspect.getsource(f) for f in (
                    sample_next, encode, timed_request, gt.reset, gt.capture_decode_step, gb.setup_graph))),
                "env": {"gpu": torch.cuda.get_device_name(0), "platform": platform.system(), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "transformers": version("transformers")}}
    if args.report_only:
        write_reports(args, out, allq, sizes)
        return
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if sizes:   # always set
        (out / "model_sizes.json").write_text(json.dumps(sizes, indent=2), encoding="utf-8")
    free, total = torch.cuda.mem_get_info()
    log_line(out, f"start pid {os.getpid()} | {HEADER} | configs {args.configs} | max_new_tokens {args.max_new_tokens} | "
                  f"GPU {protocol['env']['gpu']} free {free / 1e9:.2f}/{total / 1e9:.2f} GB | experts sha256 {args.experts_sha}")
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # keep the PC awake
    exp_ok, exp_err = True, None
    try:
        from transformers import AutoConfig
        mcfg = AutoConfig.from_pretrained(args.bf16, revision=args.revision)
        exp_summary = ab.validate_experts(args.experts, mcfg.hidden_size, mcfg.num_hidden_layers)
        (out / "experts_check.json").write_text(json.dumps(exp_summary, indent=2), encoding="utf-8")
        log_line(out, f"experts file check passed: {json.dumps({k: v for k, v in exp_summary.items() if k != 'config'})}")
    except (SystemExit, Exception) as e:
        exp_ok, exp_err = False, f"{type(e).__name__}: {e}"
        log_line(out, f"experts file check FAILED: {exp_err} (B and A still run; D and C blocked)")
    set_status(out, state="starting", configs=args.configs, done={c: 0 for c in args.configs})
    try:
        for c in args.configs:
            if ab.CONFIGS[c]["experts"] and not exp_ok:
                raise Blocker(f"{c}: expert checkpoint {args.experts} invalid: {exp_err}")
            run_config(c, args, tok, allq, out, protocol, sizes)
            done = len(ab.read_jsonl(out / c / "generations.jsonl"))
            log_line(out, f"[{c}] finished: {done}/{len(allq)} saved")
            if done != len(allq):
                raise Blocker(f"{c}: only {done}/{len(allq)} saved after the config loop")
        set_status(out, state="finished", active_config=None)
        log_line(out, "ALL CONFIGS FINISHED")
    except Blocker as e:
        set_status(out, state="blocked", blocker=str(e))
        (out / "BLOCKER.json").write_text(json.dumps({"time": now(), "blocker": str(e)}, indent=2), encoding="utf-8")
        log_line(out, f"BLOCKER: {e}")
        sys.exit(2)
    except BaseException as e:
        set_status(out, state="error", error=f"{type(e).__name__}: {e}")
        log_line(out, f"ERROR: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        sys.exit(1)


if __name__ == "__main__":
    main()
