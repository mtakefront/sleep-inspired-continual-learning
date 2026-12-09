#!/usr/bin/env python3
"""
AIME24 benchmark for four inference configurations of Qwen3-4B:
  A  BF16 backbone, no experts
  B  W8A8 INT8 backbone (w8a8_int_mm.W8A8Linear on torch._int_mm), no experts
  C  BF16 backbone + Sleep experts (BF16)
  D  W8A8 INT8 backbone + the same Sleep experts (BF16)

Protocol (identical for every configuration; same as Benchmark_notebooks/aime24_benchmark.ipynb):
HuggingFaceH4/aime_2024, user message = problem + "\\n" + INSTRUCTION, Qwen3 chat template with
enable_thinking=False, tokenizer of the BF16 model revision, greedy decoding, batch size 1, a fixed
seed before each question, and the notebook's parser (last \\boxed{}, 1-3 digit integer).

Per configuration and question: one record appended to generations.jsonl as soon as it finishes.
Runs live in <out>/runs/<config>-<tag>-<hash>/ where the hash covers hardware, software versions,
model/checkpoint hashes, implementation, protocol and settings (not the question list). A run with
the same hash is resumed and its finished questions are reused; anything else gets a new directory.
A and B do not depend on --experts, so they are reused across expert checkpoints; C and D are rerun.

Before timing, each run is verified once with the profiler (prefill and one decode step):
INT8 x INT8 -> INT32 torch._int_mm for all 252 projections (B, D), experts called in BF16 and
changing the logits (C, D). Timed generation runs without the profiler.

Usage (local pilot):
  python aime24_bench.py --experts checkpoints/original_stage2 --ids 61 62 63 64
Validate a new expert checkpoint only:
  python aime24_bench.py --experts <dir> --validate-only
"""

import argparse
import copy
import gc
import hashlib
import inspect
import json
import os
import platform
import re
import sys
import time
import traceback
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

BENCH_VERSION = 1
INSTRUCTION = "Solve the problem and put your final integer answer from 0 to 999 in \\boxed{}."
BOXED = r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}"
CONFIGS = {"A": dict(w8a8=False, experts=False), "B": dict(w8a8=True, experts=False),
           "C": dict(w8a8=False, experts=True), "D": dict(w8a8=True, experts=True)}
PAIRS = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
N_PROJ = 252


# ---------------------------------------------------------------- protocol: prompt and parser ---
def encode(tok, problem):
    msg = [{"role": "user", "content": problem + "\n" + INSTRUCTION}]
    return tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                   return_dict=True, return_tensors="pt")


def parse_answer(text):
    """-> (integer answer or None, a \\boxed was present). Only the final \\boxed counts."""
    if "\\boxed" not in text:
        return None, False
    found = re.findall(BOXED, "\\boxed" + text.rsplit("\\boxed", 1)[-1])
    if not found:
        return None, True
    a = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", found[-1].strip()).strip()
    return (int(a) if re.fullmatch(r"[0-9]{1,3}", a) else None), True


# ---------------------------------------------------------------------------------- helpers ---
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def jdump(obj):
    return json.dumps(obj, sort_keys=True, default=list)


def read_jsonl(p):
    recs = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                recs[r["id"]] = r
            except (json.JSONDecodeError, KeyError):
                print(f"  skipping an unreadable line in {p}", flush=True)
    return recs


def load_questions(name, split):
    from datasets import load_dataset
    ds = load_dataset(name, split=split)
    return [{"index": i, "id": int(r["id"]), "problem": r["problem"], "gold": int(r["answer"])} for i, r in enumerate(ds)]


# ------------------------------------------------------------------ expert checkpoint checks ---
def validate_experts(exp_dir, hidden, n_layers):
    """Check expert_config.json and experts.pt (keys, shapes, dtypes, finiteness) without a model."""
    exp_dir = Path(exp_dir)
    cfg_p, st_p = exp_dir / "expert_config.json", exp_dir / "experts.pt"
    for p in (cfg_p, st_p):
        if not p.is_file():
            raise SystemExit(f"Expert checkpoint: missing {p}")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    errs = []
    need = {"num_experts", "rank", "top_k", "alpha", "layers"}
    if set(cfg) != need:
        errs.append(f"config keys {sorted(cfg)} != {sorted(need)}")
    else:
        E, r, k, layers = cfg["num_experts"], cfg["rank"], cfg["top_k"], cfg["layers"]
        if not all(isinstance(v, int) and v >= 1 for v in (E, r, k)):
            errs.append("num_experts, rank and top_k must be positive integers")
        elif k > E:
            errs.append(f"top_k {k} > num_experts {E}")
        if not (isinstance(cfg["alpha"], (int, float)) and cfg["alpha"] > 0):
            errs.append("alpha must be a positive number")
        if not (layers and all(isinstance(i, int) and 0 <= i < n_layers for i in layers) and len(set(layers)) == len(layers)):
            errs.append(f"layers must be unique integers in [0, {n_layers})")
    if errs:
        raise SystemExit("Expert config invalid: " + "; ".join(errs))

    state = torch.load(st_p, map_location="cpu", weights_only=True)
    if not (isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values())):
        raise SystemExit("experts.pt is not a flat dict of tensors")
    E, r = cfg["num_experts"], cfg["rank"]
    want = {f"model.layers.{i}.mlp.experts.{n}": s for i in cfg["layers"]
            for n, s in (("router.weight", (E, hidden)), ("A", (E, hidden, r)), ("B", (E, r, hidden)))}
    missing, unexpected = sorted(set(want) - set(state)), sorted(set(state) - set(want))
    bad_shape = [f"{k} {tuple(state[k].shape)} != {want[k]}" for k in want if k in state and tuple(state[k].shape) != want[k]]
    bad_dtype = [k for k, v in state.items() if not v.is_floating_point()]
    non_finite = [k for k, v in state.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if missing or unexpected or bad_shape or bad_dtype or non_finite:
        raise SystemExit(f"Expert tensors invalid: missing={missing[:3]} ({len(missing)}) unexpected={unexpected[:3]} "
                         f"({len(unexpected)}) shapes={bad_shape[:3]} dtypes={bad_dtype[:3]} non_finite={non_finite[:3]}")
    b_zero = [k for k, v in state.items() if k.endswith(".B") and not v.any()]
    if len(b_zero) == len(cfg["layers"]):
        raise SystemExit("All expert B matrices are zero: the experts would not change the model (untrained?)")
    return {"dir": str(exp_dir), "config": cfg, "tensors": len(state),
            "params": sum(v.numel() for v in state.values()),
            "dtypes": dict(Counter(str(v.dtype) for v in state.values())),
            "layers_with_zero_B": len(b_zero),
            "experts.pt_sha256": sha256_file(st_p), "expert_config.json_sha256": sha256_file(cfg_p)}


# --------------------------------------------------------------------------- model assembly ---
def bf16_expert_classes():
    from bf16_smoke_test import NativeDtypeExperts

    class TimedBF16Experts(NativeDtypeExperts):
        """NativeDtypeExperts' math (BF16, no FP32 upcast) with only a host-side call counter, so the
        timed runs have no stats kernels or GPU syncs. Verified bit-identical before timing."""

        def forward(self, x):
            xc = x.to(self.A.dtype)
            probs = self.router(xc).softmax(-1)
            if self.top_k < self.num_experts:
                top_v, top_i = probs.topk(self.top_k, dim=-1)
                gates = torch.zeros_like(probs).scatter(-1, top_i, top_v / top_v.sum(-1, keepdim=True))
            else:
                gates = probs
            h = F.silu(torch.einsum("...d,edr->...er", xc, self.A))
            out = torch.einsum("...er,erd->...d", gates.unsqueeze(-1) * h, self.B) * self.scale
            self.calls += 1
            return out.to(x.dtype)

    return NativeDtypeExperts, TimedBF16Experts


def build(cfg_name, args):
    from transformers import AutoModelForCausalLM
    from sleep_experts import load_experts
    from w8a8_int_mm import W8A8Linear
    c = CONFIGS[cfg_name]
    info = {}
    if c["w8a8"]:
        from w8a8_int_mm_smoke_local import build_model
        _, model, info["w8a8_assembly"] = build_model(SimpleNamespace(w8a8=args.w8a8, bf16=args.bf16, revision=args.revision))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.bf16, revision=args.revision, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa")
        model.eval()
    info["model_commit"] = getattr(model.config, "_commit_hash", None)
    if c["experts"]:
        load_experts(model, args.experts)              # Yogesh's loader; raises on key mismatch
    model.to("cuda")
    experts = []
    if c["experts"]:
        from bf16_smoke_test import experts_to_bf16
        experts = experts_to_bf16(model)               # BF16 params, NativeDtypeExperts (with stats)
    w8a8 = [m for m in model.modules() if isinstance(m, W8A8Linear)]
    plain = [n for n, m in model.named_modules() if type(m) is nn.Linear and ".mlp.experts." not in n]
    info.update(w8a8_modules=len(w8a8), plain_linear_outside_experts=len(plain),
                w8a8_weight_dtypes=dict(Counter(str(m.weight.dtype) for m in w8a8)),
                expert_param_dtypes=dict(Counter(str(p.dtype) for m in experts for p in m.parameters())),
                expert_layers=len(experts), gpu_mem_after_load_GB=round(torch.cuda.memory_allocated() / 1e9, 3))
    want_plain = 1 if c["w8a8"] else N_PROJ + 1       # lm_head (+ 252 projections when BF16)
    ok = (len(w8a8) == (N_PROJ if c["w8a8"] else 0) and len(plain) == want_plain
          and (not c["experts"] or (len(experts) == len(json.loads((Path(args.experts) / "expert_config.json")
                                                                    .read_text(encoding="utf-8"))["layers"])
                                    and set(info["expert_param_dtypes"]) == {"torch.bfloat16"}))
          and (not c["w8a8"] or set(info["w8a8_weight_dtypes"]) == {"torch.int8"}))
    if not ok:
        raise SystemExit(f"{cfg_name}: unexpected model structure {info}")
    return model, w8a8, experts, info


# ------------------------------------------------------------------------------ verification ---
@torch.inference_mode()
def profile_forward(model, w8a8, experts, **inputs):
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    from bf16_smoke_test import reset_stats
    from w8a8_int_mm_smoke_local import aggregate, kernel_class
    for m in w8a8:
        m.reset_stats()
    for m in experts:
        reset_stats(m)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = model(**inputs, use_cache=True)
        torch.cuda.synchronize()
    ev = prof.events()
    ops = Counter(e.name for e in ev if e.device_type == DeviceType.CPU and e.name in ("aten::_int_mm", "aten::mm", "aten::bmm", "aten::addmm"))
    cuda = [e for e in ev if e.device_type == DeviceType.CUDA]
    rep = {"input_tokens": int(inputs["input_ids"].shape[1]), "aten_op_calls": dict(ops),
           "kernel_launches_by_class": dict(Counter(kernel_class(e.name) for e in cuda)),
           "int8_gemm_kernels": dict(Counter(e.name[:120] for e in cuda if kernel_class(e.name) == "int8_gemm"))}
    if w8a8:
        rep["w8a8"] = aggregate(w8a8)
    if experts:
        sel = torch.stack([m.sel_counts for m in experts]).sum(0)
        rep["experts"] = {"layers_called": sum(m.calls > 0 for m in experts),
                          "calls_per_layer_min_max": [min(m.calls for m in experts), max(m.calls for m in experts)],
                          "selections_per_expert": sel.tolist(),
                          "output_rms": float((torch.stack([m.out_sq for m in experts]).sum()
                                               / (len(experts) * rep["input_tokens"] * model.config.hidden_size)).sqrt()),
                          "runtime_dtypes": experts[0].dtypes}
    return out, rep


def phase_ok(cfg_name, rep, model, experts):
    c, fails = CONFIGS[cfg_name], []
    n_int_mm = rep["aten_op_calls"].get("aten::_int_mm", 0)
    if c["w8a8"]:
        w = rep["w8a8"]
        if not (n_int_mm == N_PROJ and w["modules_on_int_mm"] == N_PROJ and w["int_mm_calls"] == N_PROJ
                and w["bf16_fallback_calls"] == 0 and rep["int8_gemm_kernels"]
                and w["io_dtypes(x_q, W, acc, s_x)"] == [("torch.int8", "torch.int8", "torch.int32", "torch.bfloat16")]):
            fails.append("INT8 matmul check failed")
    elif n_int_mm:
        fails.append("unexpected torch._int_mm calls")
    if c["experts"]:
        e, k = rep["experts"], experts[0].top_k
        if not (e["layers_called"] == len(experts) and e["calls_per_layer_min_max"] == [1, 1] and e["output_rms"] > 0
                and sum(e["selections_per_expert"]) == len(experts) * rep["input_tokens"] * k
                and set(e["runtime_dtypes"].values()) == {"torch.bfloat16"}):
            fails.append("expert activity check failed")
    return fails


def verify(cfg_name, model, w8a8, experts, enc, timed_cls):
    """Profiled prefill and one decode step (after a warm-up); experts on/off; timed-path equality."""
    with torch.inference_mode():
        w = model(**enc, use_cache=True)
        for _ in range(2):
            w = model(input_ids=w.logits[:, -1:].argmax(-1), past_key_values=w.past_key_values, use_cache=True)
        del w
    out, pre = profile_forward(model, w8a8, experts, **enc)
    _, dec = profile_forward(model, w8a8, experts, input_ids=out.logits[:, -1:].argmax(-1), past_key_values=out.past_key_values)
    rep = {"prefill": pre, "decode_step": dec}
    fails = [f"prefill: {f}" for f in phase_ok(cfg_name, pre, model, experts)] + \
            [f"decode: {f}" for f in phase_ok(cfg_name, dec, model, experts)]
    ref = out.logits.float()
    del out
    if experts:
        from sleep_experts import ExpandedMLP
        mlps = [m for m in model.modules() if isinstance(m, ExpandedMLP)]
        with torch.inference_mode():
            for m in mlps:
                m.experts_on = False
            off = model(**enc).logits.float()
            for m in mlps:
                m.experts_on = True
            for m in experts:
                m.__class__ = timed_cls
            timed = model(**enc).logits.float()
        rep["experts_on_vs_off"] = {"max_abs_logit_diff": float((ref - off).abs().max()),
                                    "next_token_argmax_agreement": float((ref.argmax(-1) == off.argmax(-1)).float().mean())}
        rep["timed_expert_path_bit_identical"] = bool(torch.equal(ref, timed))
        if rep["experts_on_vs_off"]["max_abs_logit_diff"] == 0:
            fails.append("experts do not change the logits")
        if not rep["timed_expert_path_bit_identical"]:
            fails.append("timed expert forward differs from the verified forward")
    rep["passed"], rep["failures"] = not fails, fails
    return rep


# --------------------------------------------------------------------------------- the runs ---
def fingerprint(cfg_name, args, exp_summary, env, inputs):
    c = CONFIGS[cfg_name]
    fp = {"bench_version": BENCH_VERSION, "config": cfg_name, "env": env, "inputs": inputs,
          "settings": {"max_new_tokens": args.max_new_tokens, "decoding": "greedy", "seed": args.seed,
                       "batch_size": 1, "dtype": "bfloat16", "attn": "sdpa", "thinking": False},
          "backbone": {"bf16_model": args.bf16, "revision": args.revision}}
    if c["w8a8"]:
        from w8a8_int_mm_smoke_local import build_model
        d = Path(args.w8a8)
        fp["backbone"]["w8a8"] = {"model.safetensors_sha256": args._w8a8_sha, "config.json_sha256": sha256_file(d / "config.json"),
                                  "w8a8_int_mm.py_sha256": sha256_file(Path(__file__).with_name("w8a8_int_mm.py")),
                                  "build_model_sha256": sha256_text(inspect.getsource(build_model))}
    if c["experts"]:
        _, timed_cls = bf16_expert_classes()
        fp["experts"] = {k: exp_summary[k] for k in ("experts.pt_sha256", "expert_config.json_sha256", "config")}
        fp["experts"]["forward_sha256"] = sha256_text(inspect.getsource(timed_cls.forward))
    return fp


def run_dir_for(cfg_name, fp, args):
    tag = "bf16" if cfg_name in "AC" else "w8a8"
    if CONFIGS[cfg_name]["experts"]:
        tag += "+" + re.sub(r"[^A-Za-z0-9_.-]", "_", Path(args.experts).resolve().name)
    return Path(args.out) / "runs" / f"{cfg_name}-{tag}-{hashlib.sha256(jdump(fp).encode()).hexdigest()[:12]}"


def run_config(cfg_name, args, tok, questions, rdir, fp):
    rdir.mkdir(parents=True, exist_ok=True)
    meta_p, ver_p, gen_p = rdir / "meta.json", rdir / "verification.json", rdir / "generations.jsonl"
    if meta_p.exists():
        if json.loads(meta_p.read_text(encoding="utf-8"))["fingerprint"] != json.loads(jdump(fp)):
            raise SystemExit(f"{rdir}: meta.json fingerprint differs; not touching it")
    done = read_jsonl(gen_p)
    todo = [q for q in questions if q["id"] not in done]
    verified = ver_p.exists() and json.loads(ver_p.read_text(encoding="utf-8")).get("passed")
    print(f"[{cfg_name}] {rdir.name}: {len(questions) - len(todo)}/{len(questions)} questions already done"
          f"{', verified' if verified else ''}", flush=True)
    if not todo and verified:
        return

    t0 = time.time()
    model, w8a8, experts, info = build(cfg_name, args)
    if info["model_commit"] not in (None, args.revision):
        raise SystemExit(f"Loaded model commit {info['model_commit']} != {args.revision}")
    if not meta_p.exists():
        meta_p.write_text(json.dumps({"fingerprint": json.loads(jdump(fp)), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "experts_dir": args.experts if CONFIGS[cfg_name]["experts"] else None,
                                      "load": info}, indent=2), encoding="utf-8")
    print(f"[{cfg_name}] loaded in {time.time() - t0:.0f} s, {info['gpu_mem_after_load_GB']} GB", flush=True)
    _, timed_cls = bf16_expert_classes()

    enc0 = encode(tok, questions[0]["problem"]).to("cuda")
    if not verified:
        rep = verify(cfg_name, model, w8a8, experts, enc0, timed_cls)
        rep["load"] = info
        ver_p.write_text(json.dumps(rep, indent=2, default=list), encoding="utf-8")
        print(f"[{cfg_name}] verification {'PASSED' if rep['passed'] else 'FAILED ' + str(rep['failures'])}", flush=True)
        if not rep["passed"]:
            raise SystemExit(f"{cfg_name}: verification failed, see {ver_p}")
    for m in experts:
        m.__class__ = timed_cls
        m.calls = 0

    gcfg = copy.deepcopy(model.generation_config)
    gcfg.update(do_sample=False, temperature=None, top_p=None, top_k=None, min_p=None,
                max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    eos = set(gcfg.eos_token_id if isinstance(gcfg.eos_token_id, list) else [gcfg.eos_token_id])
    with torch.inference_mode():                                   # warm-up, not recorded
        model.generate(**enc0, generation_config=_with(gcfg, max_new_tokens=16))
    for q in todo:
        enc = encode(tok, q["problem"]).to("cuda")
        n_in = enc["input_ids"].shape[1]
        for m in w8a8:
            m.reset_stats()
        for m in experts:
            m.calls = 0
        torch.manual_seed(args.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**enc, generation_config=gcfg)
        torch.cuda.synchronize()
        lat = time.perf_counter() - t
        ids = out[0, n_in:].tolist()
        text = tok.decode(ids, skip_special_tokens=True)
        pred, boxed = parse_answer(text)
        n = len(ids)
        eos_end = bool(ids) and ids[-1] in eos
        rec = {"id": q["id"], "index": q["index"], "gold": q["gold"], "pred": pred, "correct": pred == q["gold"],
               "final_answer_extracted": pred is not None, "boxed_present": boxed,
               "generated_tokens": n, "hit_cap": n >= args.max_new_tokens and not eos_end, "ended_with_eos": eos_end,
               "latency_s": round(lat, 3), "tokens_per_s": round(n / lat, 3),
               "peak_vram_allocated_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3),
               "peak_vram_reserved_GB": round(torch.cuda.max_memory_reserved() / 1e9, 3),
               "prompt_tokens": n_in, "prompt_sha256": hashlib.sha256(str(enc["input_ids"][0].tolist()).encode()).hexdigest()}
        if w8a8:   # host-side counters, no GPU work: every projection on torch._int_mm, KV cache used
            calls = {m.stats["calls"] for m in w8a8}
            rec["int8_check"] = (calls == {n} and all(m.stats["int_mm_calls"] == n and m.stats["bf16_fallback_calls"] == 0
                                                      and m.stats["real_rows"] == n_in + n - 1 for m in w8a8))
        if experts:
            rec["expert_calls_per_layer_min_max"] = [min(m.calls for m in experts), max(m.calls for m in experts)]
            rec["experts_check"] = rec["expert_calls_per_layer_min_max"] == [n, n]
        rec["repeat_period"] = repeat_period(ids)
        rec.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), text=text, token_ids=ids)
        with open(gen_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"[{cfg_name}] id {q['id']}: pred {pred} gold {q['gold']} {'OK' if rec['correct'] else '--'} | "
              f"{n} tok{' CAP' if rec['hit_cap'] else ''}{' LOOP(' + str(rec['repeat_period']) + ')' if rec['repeat_period'] else ''}"
              f" | {lat:.1f} s, {n / lat:.2f} tok/s, "
              f"{rec['peak_vram_allocated_GB']} GB{'' if rec.get('int8_check', True) and rec.get('experts_check', True) else ' | CHECK FAILED'}",
              flush=True)
    del model, w8a8, experts
    gc.collect()
    torch.cuda.empty_cache()


def _with(gcfg, **kw):
    g = copy.deepcopy(gcfg)
    g.update(**kw)
    return g


# ----------------------------------------------------------------------------------- report ---
def repeat_period(ids, window=1024, max_period=512):
    """Smallest P such that the last `window` generated tokens equal the P-shifted ones (an exact
    greedy loop), else None. Computed from the saved token IDs at report time."""
    return next((p for p in range(1, max_period + 1) if len(ids) >= window + p and ids[-window:] == ids[-window - p:-p]), None)


def tail_distinct_lines(text, n=60):
    lines = [l for l in text.splitlines() if l.strip()][-n:]
    return round(len(set(lines)) / len(lines), 2) if lines else None


def summarize(recs, n_dataset, max_new):
    if not recs:
        return None
    lat, tok = sum(r["latency_s"] for r in recs), sum(r["generated_tokens"] for r in recs)
    return {"n": len(recs), "correct": sum(r["correct"] for r in recs),
            "accuracy_%": round(100 * sum(r["correct"] for r in recs) / len(recs), 1),
            "final_answer_extracted": sum(r["final_answer_extracted"] for r in recs),
            "hit_cap": sum(r["hit_cap"] for r in recs),
            "hit_cap_without_final_answer": sum(r["hit_cap"] and not r["final_answer_extracted"] for r in recs),
            "repetition_loops": sum(repeat_period(r["token_ids"]) is not None for r in recs),
            "mean_generated_tokens": round(tok / len(recs), 1), "mean_latency_s": round(lat / len(recs), 1),
            "tokens_per_s": round(tok / lat, 2), "peak_vram_GB": max(r["peak_vram_allocated_GB"] for r in recs),
            "checks_passed": all(r.get("int8_check", True) and r.get("experts_check", True) for r in recs),
            "est_full_run_h_upper": round(n_dataset * max_new / (tok / lat) / 3600, 2),
            "est_full_run_h_at_pilot_mean": round(n_dataset * lat / len(recs) / 3600, 2)}


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(rx, ry):
    ids = sorted(set(rx) & set(ry))
    if not ids:
        return None
    X, Y = [rx[i] for i in ids], [ry[i] for i in ids]
    lx, ly = sum(r["latency_s"] for r in X), sum(r["latency_s"] for r in Y)
    tx, ty = sum(r["generated_tokens"] for r in X), sum(r["generated_tokens"] for r in Y)
    return {"paired_questions": len(ids),
            "correct_x_y": [sum(r["correct"] for r in X), sum(r["correct"] for r in Y)],
            "only_x_correct": sum(a["correct"] and not b["correct"] for a, b in zip(X, Y)),
            "only_y_correct": sum(b["correct"] and not a["correct"] for a, b in zip(X, Y)),
            "same_extracted_answer": sum(a["pred"] == b["pred"] for a, b in zip(X, Y)),
            "identical_outputs": sum(a["token_ids"] == b["token_ids"] for a, b in zip(X, Y)),
            "first_divergent_token": {i: first_divergence(a["token_ids"], b["token_ids"]) for i, a, b in zip(ids, X, Y)},
            "hit_cap_x_y": [sum(r["hit_cap"] for r in X), sum(r["hit_cap"] for r in Y)],
            "tokens_per_s_x_y": [round(tx / lx, 2), round(ty / ly, 2)], "speed_ratio_y_over_x": round((ty / ly) / (tx / lx), 3),
            "peak_vram_GB_x_y": [max(r["peak_vram_allocated_GB"] for r in X), max(r["peak_vram_allocated_GB"] for r in Y)]}


def report(args, rdirs, questions, n_dataset, label):
    ids = [q["id"] for q in questions]
    recs = {c: {i: r for i, r in read_jsonl(d / "generations.jsonl").items() if i in ids} for c, d in rdirs.items()}
    out = {"question_ids": ids, "max_new_tokens": args.max_new_tokens, "runs": {c: str(d) for c, d in rdirs.items()},
           "experts": args.experts, "verification_passed": {}, "summary": {}, "comparisons": {}, "per_question": {}}
    for c, d in rdirs.items():
        v = d / "verification.json"
        out["verification_passed"][c] = json.loads(v.read_text(encoding="utf-8")).get("passed") if v.exists() else None
        out["summary"][c] = summarize(list(recs[c].values()), n_dataset, args.max_new_tokens)
    for x, y in PAIRS:
        if x in recs and y in recs:
            out["comparisons"][f"{x} vs {y}"] = compare(recs[x], recs[y])
    keep = ("pred", "correct", "generated_tokens", "hit_cap", "final_answer_extracted", "latency_s", "tokens_per_s",
            "peak_vram_allocated_GB")
    for i in ids:
        out["per_question"][i] = {c: (lambda r: r and {**{k: r[k] for k in keep}, "repeat_period": repeat_period(r["token_ids"]),
                                                       "tail_distinct_line_frac": tail_distinct_lines(r["text"])})(recs[c].get(i))
                                  for c in rdirs}
    rep_dir = Path(args.out) / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / f"{label}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    names = {"A": "BF16", "B": "W8A8", "C": "BF16+experts", "D": "W8A8+experts"}
    cols = ["n", "correct", "final_answer_extracted", "hit_cap", "hit_cap_without_final_answer", "repetition_loops", "mean_generated_tokens",
            "mean_latency_s", "tokens_per_s", "peak_vram_GB", "checks_passed", "est_full_run_h_upper"]
    md = [f"# AIME24 benchmark: {label}", "", f"Questions: {ids}; max_new_tokens {args.max_new_tokens}; greedy; no thinking; batch 1", "",
          "| config | verified | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for c in rdirs:
        s = out["summary"][c]
        md.append(f"| {c} {names[c]} | {out['verification_passed'][c]} | " + " | ".join(str(s[k]) if s else "-" for k in cols) + " |")
    md += ["", "## Comparisons (x vs y)", ""]
    for k, v in out["comparisons"].items():
        md.append(f"- **{k}**: {json.dumps(v)}")
    md += ["", "## Per question", "", "| id | " + " | ".join(rdirs) + " |", "|" + "---|" * (len(rdirs) + 1)]
    for i in ids:
        cells = []
        for c in rdirs:
            r = out["per_question"][i][c]
            cells.append("-" if not r else f"{r['pred']} {'OK' if r['correct'] else 'x'} {r['generated_tokens']}t"
                                           f"{' CAP' if r['hit_cap'] else ''}"
                                           f"{' LOOP(' + str(r['repeat_period']) + ')' if r['repeat_period'] else ''}"
                                           f" {r['latency_s']}s {r['peak_vram_allocated_GB']}GB")
        md.append(f"| {i} | " + " | ".join(cells) + " |")
    (rep_dir / f"{label}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    print(f"\nReport: {rep_dir / (label + '.md')}", flush=True)


# ------------------------------------------------------------------------------------- main ---
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experts", help="expert checkpoint directory (experts.pt + expert_config.json); needed for C and D")
    ap.add_argument("--configs", nargs="+", default=list("ABCD"), choices=list("ABCD"))
    ap.add_argument("--ids", nargs="+", type=int, help="AIME24 question IDs (default: all 30)")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    ap.add_argument("--w8a8", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--dataset", default="HuggingFaceH4/aime_2024")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="results/aime24_bench")
    ap.add_argument("--validate-only", action="store_true", help="validate the expert checkpoint and exit")
    ap.add_argument("--report-only", action="store_true", help="rebuild the report from saved results")
    ap.add_argument("--order", choices=["config", "question"], default="config",
                    help="config: each configuration over all questions (one model load each); "
                         "question: A-D on one question before the next (one model load per pair)")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoTokenizer
    mcfg = AutoConfig.from_pretrained(args.bf16, revision=args.revision)
    exp_summary = None
    if args.experts:
        exp_summary = validate_experts(args.experts, mcfg.hidden_size, mcfg.num_hidden_layers)
        print("Expert checkpoint OK:", json.dumps({k: v for k, v in exp_summary.items() if k != "config"}), flush=True)
    if args.validate_only:
        return
    if any(CONFIGS[c]["experts"] for c in args.configs) and not exp_summary:
        raise SystemExit("--experts is required for configurations C and D")
    out_root = Path(args.out).resolve()
    for p in [Path(args.w8a8)] + ([Path(args.experts)] if args.experts else []):
        if out_root == p.resolve() or p.resolve() in out_root.parents:
            raise SystemExit("--out must not be inside a checkpoint directory")

    tok = AutoTokenizer.from_pretrained(args.bf16, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    allq = load_questions(args.dataset, args.split)
    by_id = {q["id"]: q for q in allq}
    if args.ids and (bad := [i for i in args.ids if i not in by_id]):
        raise SystemExit(f"Unknown question IDs {bad}; valid: {min(by_id)}-{max(by_id)}")
    questions = [by_id[i] for i in args.ids] if args.ids else allq

    env = {"gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
           "platform": platform.system(), "cuda": torch.version.cuda, "torch": torch.__version__,
           "transformers": version("transformers")}
    inputs = {"dataset": args.dataset, "split": args.split,
              "dataset_sha256": sha256_text(jdump([(q["id"], q["problem"], q["gold"]) for q in allq])),
              "instruction": INSTRUCTION, "parser": BOXED, "chat_template_sha256": sha256_text(tok.chat_template or ""),
              "tokenizer_vocab": len(tok)}
    if any(CONFIGS[c]["w8a8"] for c in args.configs):
        print("Hashing the W8A8 checkpoint ...", flush=True)
        args._w8a8_sha = sha256_file(Path(args.w8a8) / "model.safetensors")
    fps = {c: fingerprint(c, args, exp_summary, env, inputs) for c in args.configs}
    rdirs = {c: run_dir_for(c, fps[c], args) for c in args.configs}
    qset = "all" if not args.ids else "ids" + "-".join(map(str, args.ids))
    exp_tag = f"{Path(args.experts).resolve().name}-{exp_summary['experts.pt_sha256'][:8]}" if exp_summary else "no-experts"
    gpu_tag = re.sub(r"[^A-Za-z0-9]+", "", env["gpu"].replace("NVIDIA", ""))[:24]
    label = f"{exp_tag}_{gpu_tag}_{qset}_{args.max_new_tokens}"

    if args.report_only:
        report(args, rdirs, questions, len(allq), label)
    elif args.order == "config":
        for c in args.configs:
            run_config(c, args, tok, questions, rdirs[c], fps[c])
        report(args, rdirs, questions, len(allq), label)
    else:   # every configuration on one question, then the next; report after each fully completed question
        if os.name == "nt":   # keep Windows from sleeping while this process runs (reset when it exits)
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        for q in questions:
            for c in args.configs:
                try:
                    run_config(c, args, tok, [q], rdirs[c], fps[c])
                except Exception:      # log, free the GPU and go on; verification failures still exit
                    print(f"[{c}] id {q['id']}: ERROR", flush=True)
                    traceback.print_exc()
                    gc.collect()
                    torch.cuda.empty_cache()
            done = [x for x in questions if all(x["id"] in read_jsonl(rdirs[c] / "generations.jsonl") for c in args.configs)]
            print(f"=== question {q['id']} {'complete in all configurations' if q in done else 'INCOMPLETE'}; "
                  f"{len(done)}/{len(questions)} questions complete", flush=True)
            if q in done:
                report(args, rdirs, done, len(allq), label)


if __name__ == "__main__":
    main()
