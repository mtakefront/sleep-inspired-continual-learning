#!/usr/bin/env python3
"""
Config D = W8A8 INT8 Qwen3-4B + latest Sleep experts in FP32: a minimal copy of aime24_b_int8_thinking.py (config B, H200
job 12500310). Only additions: the experts are added with Yogesh's sleep_experts.load_experts (unmodified; parameters FP32,
forward upcasts to FP32, output cast back to BF16); quantization is the backbone only. Extra strict validation: experts.pt /
expert_config.json sha256, loaded params == file (FP32, exact), 36 LowRankExperts called in FP32 (router in / weight / out,
A, B FP32, output BF16, matmul precision highest, no TF32), experts change the logits (on != off). Every timed batch also
requires 36 expert calls per layer per generated step. Everything else (prompt, sampling, seeds, batches, max_new_tokens,
INT8 policy, records, reports) is the B runner's code unchanged. Results go to a separate D run directory.

Original B docstring follows.
Explorer H200 job: config B = W8A8 INT8 Qwen3-4B base (no Sleep experts), AIME24 thinking mode, run through Yogesh's own
evaluator code path so its accuracy compares with his BF16 base run (aime24_eval.py / run_aime24.sbatch).

Reused from aime24_eval (imported, unmodified): load_problems (dataset order), build_prompt (problem + "\\n\\n" +
MATH_INSTRUCTION, Qwen3 chat template, enable_thinking=True), SAMPLING["thinking"] (0.6 / 0.95 / 20 / 0),
CONTEXT_LENGTH 32768, auto_batch_size, generate_batch (torch.manual_seed(seed), left-padded batch, model.generate with
do_sample, SDPA, dynamic KV cache, EOS = generation_config eos + pad, truncated = no EOS), extract_answer / is_correct
(last \\boxed after the last </think>, full-text fallback when </think> is missing), summarize.

Differences from aime24_eval (also written into every report, see DIFFERENCES):
  - backbone: the W8A8 checkpoint on the Qwen/Qwen3-4B@1cfa9a72 skeleton, projections replaced by w8a8_int_mm.W8A8Linear
    (torch._int_mm); tokenizer / template / generation_config pinned to that revision
  - max_new_tokens = 32768 - longest prompt over all 30 problems, fixed (aime24_eval: over the generations still to run)
  - seeds 0..3 as separate seeded runs with one sample each (aime24_eval's avg@4: --num-samples 4 under one seed)
  - model.generate is wrapped to add a no-op StoppingCriteria that timestamps every step (TTFT / TPOT / E2E)
INT8 policy: strict initial validation (structure, eager prefill + decode with 252 torch._int_mm and INT8 GEMM kernels,
batched decode step with 252 INT8 GEMM kernels, short sampled generation, full-size KV memory check). Before every timed
batch (untimed): one profiled eager decode step, up to 3 profiler captures; profiled logits != unprofiled logits or a
wrong torch._int_mm / host count stops the run; an INT8 GEMM kernel count != 252 in all 3 captures with equal logits is
recorded as "INT8 verification incomplete" and the run continues. During each timed batch the W8A8 host counters must show
252 torch._int_mm calls per generated step and no fallback, otherwise the run stops without saving that batch.

Usage (config D):
  python aime24_d_int8_fp32experts_thinking.py --w8a8 <dir> --experts <experts dir> --seeds 0 1 2 3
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
import aime24_eval as y
from aime24_ab30_timed import Tee
from w8a8_int_mm import W8A8Linear
from w8a8_int_mm_smoke_local import aggregate, build_model
from sleep_experts import ExpandedMLP, LowRankExperts, load_experts

PROTOCOL_VERSION = 1
SAMPLING = y.SAMPLING["thinking"]
PROFILE_ATTEMPTS = 3
GB = 1e9
COLUMN = "D: W8A8 INT8 + latest Sleep experts (FP32)"
EXPERT_CALLS = {"n": 0}                                                   # LowRankExperts forward calls (all layers)
N_EXPERT_LAYERS = 36                                                       # checked against the loaded model in build()
DIFFERENCES = [
    "Backbone: W8A8 INT8 checkpoint (model.safetensors sha256 36a6450b...) on the Qwen/Qwen3-4B@1cfa9a72 skeleton, the 252 "
    "projections run as w8a8_int_mm.W8A8Linear (torch._int_mm INT8 x INT8 -> INT32, per-token dynamic activation "
    "quantization), lm_head and embeddings BF16. aime24_eval loads BF16 Qwen/Qwen3-4B (default revision, not pinned).",
    "Tokenizer, chat template and generation_config: Qwen/Qwen3-4B@1cfa9a72 (aime24_eval: the cached default revision).",
    "Generation: aime24_eval.generate_batch itself (batched eager model.generate, dynamic KV cache, SDPA, left padding, "
    "temperature 0.6 / top_p 0.95 / top_k 20 / min_p 0, EOS = generation_config eos + pad, decode with skip_special_tokens). "
    "model.generate is wrapped only to add a StoppingCriteria that records a timestamp after every step (one CUDA sync "
    "per step); it never stops a sequence and does not touch the logits.",
    "max_new_tokens = 32768 - longest prompt over all 30 problems, the same for every seed and resume. aime24_eval takes "
    "the longest prompt over the generations still to run, so its value can change when it resumes (identical on a "
    "fresh full run).",
    "Batch size: aime24_eval.auto_batch_size on the allocated GPU after loading (free memory, 32768-token sequences). "
    "Batches are re-planned over the remaining questions of a seed at every launch, as aime24_eval does on resume. Batch "
    "composition, and so the sampled tokens, depend on the GPU memory (different memory sizes give different batch sizes).",
    "Seeds: separate runs with seed 0, 1, 2, 3 and one sample each; seed value = seed * 100003 + b (b = offset of the batch "
    "in the launch's remaining-question list), torch.manual_seed inside generate_batch, as aime24_eval. aime24_eval's "
    "avg@4 is --num-samples 4 under one seed (the 4 samples of a problem share one batch and RNG stream).",
    "Scoring: aime24_eval.extract_answer / is_correct is the primary accuracy (falls back to the full text when </think> "
    "is missing). Strict accuracy (no answer without </think>) is reported separately.",
    "Allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (as run_sleep_stage2.sbatch; run_aime24.sbatch leaves it "
    "unset) against fragmentation of the growing KV cache; numerics unchanged.",
    "Hardware / Slurm: one GPU of the type run_aime24.sbatch requests (checked by the job script's preflight), gpu-short "
    "partition, 2 h, 32G RAM; run_aime24.sbatch: gpu partition, 32G, 8 h.",
    "Timing: batched eager generation. Not comparable with the batch-1 CUDA Graph C/D runs.",
    "Config D (this copy of the B runner): the latest Sleep experts (latest_e5539120) added with sleep_experts.load_experts, "
    "parameters and expert compute in FP32 (output cast to BF16), on all 36 MLPs of the same W8A8 backbone; batch size fixed "
    "to B's (19) so the batches (ids 60-78, 79-89) and seed values (0, 19) match cluster B job 12500310; model size = W8A8 "
    "model.safetensors + experts.pt.",
]


def blocker(args, what, detail):
    b = {"blocker": what, "detail": detail, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "job": os.environ.get("SLURM_JOB_ID")}
    (Path(args.out) / "BLOCKER.json").write_text(json.dumps(b, indent=2, default=str), encoding="utf-8")
    print(f"BLOCKER: {what}: {json.dumps(detail, default=str)[:3000]}", flush=True)
    sys.exit(3)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def gpu():
    return {"gpu": torch.cuda.get_device_name(0), "gpu_total_GB": round(torch.cuda.get_device_properties(0).total_memory / GB, 1)}


def token_id(tok, s):
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids) != 1:
        raise SystemExit(f"{s} is not one token: {ids}")
    return ids[0]


def strict_pred(text):
    """Answer only from the text after the last </think>; none if the thinking block never closed."""
    return y.normalize_answer(y.last_boxed(text.rsplit("</think>", 1)[1])) if "</think>" in text else None


def parser_selftest(tok):
    full = "<think>\nTry 12, so \\boxed{12}? No.\n</think>\n\nThe answer is \\boxed{345}."
    trunc = "<think>\nTry 12, so \\boxed{12}? Hmm"
    dec = [tok.decode(tok.encode(t, add_special_tokens=False), skip_special_tokens=True) for t in (full, trunc)]
    r = {"decoded_keeps_think_tags": dec[0] == full and dec[1] == trunc,
         "aime24_eval": [y.extract_answer(t) for t in dec], "strict": [strict_pred(t) for t in dec]}
    r["passed"] = r["decoded_keeps_think_tags"] and r["aime24_eval"] == [345, 12] and r["strict"] == [345, None]
    return r


def read_recs(p):
    recs = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                recs[(r["seed"], r["id"])] = r
            except (json.JSONDecodeError, KeyError):
                print(f"  skipping an unreadable line in {p}", flush=True)
    return recs


def append_jsonl(p, rows):
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ------------------------------------------------------------------------------------------------ model ---
def build(args):
    _, model, info = build_model(SimpleNamespace(w8a8=args.w8a8, bf16=args.bf16, revision=args.revision))
    model.to("cuda")
    ecfg = load_experts(model, args.experts)                              # Yogesh's loader, unmodified; raises on key mismatch
    experts = [m for m in model.modules() if isinstance(m, LowRankExperts)]
    def count_call(mod, inp):                                             # returns None: inputs unchanged
        EXPERT_CALLS["n"] += 1

    for m in experts:
        m.register_forward_pre_hook(count_call)
    w8a8 = [m for m in model.modules() if isinstance(m, W8A8Linear)]
    plain = [n for n, m in model.named_modules() if type(m) is nn.Linear]
    routers = [f"model.layers.{i}.mlp.experts.router" for i in ecfg["layers"]]
    expert_params = {n: str(p.dtype) for n, p in model.named_parameters() if ".mlp.experts." in n}
    info.update(w8a8_modules=len(w8a8), plain_linear=plain[:3] + ["..."] + plain[-2:], plain_linear_count=len(plain),
                w8a8_weight_dtypes=dict(Counter(str(m.weight.dtype) for m in w8a8)),
                mlp_classes=dict(Counter(type(l.mlp).__name__ for l in model.model.layers)),
                inner_mlp_classes=dict(Counter(type(l.mlp.mlp).__name__ for l in model.model.layers if isinstance(l.mlp, ExpandedMLP))),
                expert_modules=len(experts), expert_config=ecfg, expert_param_dtypes=dict(Counter(expert_params.values())),
                expert_param_count=sum(p.numel() for m in experts for p in m.parameters()),
                attn_implementation=getattr(model.config, "_attn_implementation", None),
                model_commit=getattr(model.config, "_commit_hash", None),
                gpu_mem_after_load_GB=round(torch.cuda.memory_allocated() / GB, 3))
    n_layers = model.config.num_hidden_layers
    ok = (len(w8a8) == ab.N_PROJ and sorted(plain) == sorted(["lm_head"] + routers) and set(info["w8a8_weight_dtypes"]) == {"torch.int8"}
          and info["mlp_classes"] == {"ExpandedMLP": n_layers} and info["inner_mlp_classes"] == {"Qwen3MLP": n_layers}
          and len(experts) == len(ecfg["layers"]) == n_layers and set(info["expert_param_dtypes"]) == {"torch.float32"}
          and info["attn_implementation"] == "sdpa")
    return model, w8a8, experts, info, ok


@torch.inference_mode()
def experts_checks(args, model, experts, enc1):
    """Strict D checks: loaded expert params == experts.pt exactly (FP32); every LowRankExperts runs in FP32 (router input,
    weight and output FP32, A / B FP32, output BF16); FP32 matmul precision 'highest', no TF32, no autocast; experts on != off."""
    state = torch.load(Path(args.experts) / "experts.pt", map_location="cpu", weights_only=True)
    sd = model.state_dict()
    mism = [k for k, v in state.items() if k not in sd or sd[k].dtype != torch.float32 or not torch.equal(sd[k].cpu(), v.float())]
    seen = {"router_in": set(), "router_w": set(), "router_out": set(), "A": set(), "B": set(), "out": set(), "layers": set()}
    hooks = []
    def router_hook(mod, inp, out):                                       # returns None: observes only, never replaces outputs
        seen["router_in"].add(str(inp[0].dtype))
        seen["router_w"].add(str(mod.weight.dtype))
        seen["router_out"].add(str(out.dtype))

    def expert_hook(mod, inp, out):
        seen["A"].add(str(mod.A.dtype))
        seen["B"].add(str(mod.B.dtype))
        seen["out"].add(str(out.dtype))
        seen["layers"].add(id(mod))

    for m in experts:
        hooks.append(m.router.register_forward_hook(router_hook))
        hooks.append(m.register_forward_hook(expert_hook))
    on = model(**enc1).logits.float()
    for h in hooks:
        h.remove()
    mlps = [m for m in model.modules() if isinstance(m, ExpandedMLP)]
    for m in mlps:
        m.experts_on = False
    off = model(**enc1).logits.float()
    for m in mlps:
        m.experts_on = True
    again = model(**enc1).logits.float()
    r = {"experts.pt_tensors": len(state), "params_equal_file_fp32": not mism, "mismatched": mism[:5],
         "runtime_dtypes": {k: sorted(v) for k, v in seen.items() if k != "layers"}, "layers_called": len(seen["layers"]),
         "float32_matmul_precision": torch.get_float32_matmul_precision(), "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
         "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "autocast_enabled": torch.is_autocast_enabled(),
         "on_vs_off_max_abs_logit_diff": float((on - off).abs().max()),
         "on_vs_off_next_token_agreement": float((on[:, -1].argmax(-1) == off[:, -1].argmax(-1)).float().mean()),
         "on_repeat_bit_identical": bool(torch.equal(on, again))}
    f32 = ["torch.float32"]
    r["passed"] = (r["params_equal_file_fp32"] and len(state) == 3 * len(experts) and r["layers_called"] == len(experts)
                   and r["runtime_dtypes"]["router_in"] == f32 and r["runtime_dtypes"]["router_w"] == f32
                   and r["runtime_dtypes"]["router_out"] == f32 and r["runtime_dtypes"]["A"] == f32 and r["runtime_dtypes"]["B"] == f32
                   and r["runtime_dtypes"]["out"] == ["torch.bfloat16"] and r["float32_matmul_precision"] == "highest"
                   and not r["cuda_matmul_allow_tf32"] and not r["autocast_enabled"] and r["on_vs_off_max_abs_logit_diff"] > 0
                   and r["on_repeat_bit_identical"])
    return r


class StepClock:
    """StoppingCriteria that only records when each generated token exists (after a CUDA sync); never stops anything."""

    def __init__(self):
        self.t = []

    def __call__(self, input_ids, scores, **kw):
        torch.cuda.synchronize()
        self.t.append(time.perf_counter())
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def instrument(model):
    """Wrap model.generate (called by aime24_eval.generate_batch) to time every step and keep the raw output ids."""
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except ImportError:
        from transformers.generation import StoppingCriteria, StoppingCriteriaList
    clock_cls = type("StepClock", (StepClock, StoppingCriteria), {})
    orig, last = model.generate, {}

    def generate(*a, **kw):
        if "stopping_criteria" in kw:
            raise RuntimeError("unexpected stopping_criteria from the caller")
        clock = clock_cls()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig(*a, **kw, stopping_criteria=StoppingCriteriaList([clock]))
        torch.cuda.synchronize()
        last.clear()
        last.update(t0=t0, t1=time.perf_counter(), steps=clock.t, out=out.cpu(), prompt_len=kw["input_ids"].shape[1],
                    gen_kwargs={k: v for k, v in kw.items() if k not in ("input_ids", "attention_mask")})
        return out

    model.generate = generate
    return last


# ------------------------------------------------------------------------------------- INT8 checks ---
@torch.inference_mode()
def decode_step(model, w8a8, enc, profiled):
    """Eager prefill of the (left-padded) batch, then one decode step; profiled with ab.profile_forward or not."""
    am = enc["attention_mask"]
    out = model(input_ids=enc["input_ids"], attention_mask=am, position_ids=(am.long().cumsum(-1) - 1).clamp(min=0), use_cache=True)
    am2 = torch.cat([am, am.new_ones(am.shape[0], 1)], -1)
    inp = dict(input_ids=out.logits[:, -1:].argmax(-1), attention_mask=am2, position_ids=am2.long().sum(-1, keepdim=True) - 1,
               past_key_values=out.past_key_values)
    del out
    if profiled:
        o, rep = ab.profile_forward(model, w8a8, [], **inp)
        return o.logits.float(), rep
    return model(**inp, use_cache=True).logits.float(), None


def op_check(rep):
    """Exact checks that do not depend on the profiler catching every GPU kernel: 252 aten::_int_mm ops (CPU events) and the
    W8A8Linear host counters (every projection on torch._int_mm, no fallback, INT8 x INT8 -> INT32)."""
    w, fails = rep["w8a8"], []
    if rep["aten_op_calls"].get("aten::_int_mm", 0) != ab.N_PROJ:
        fails.append(f"aten::_int_mm ops {rep['aten_op_calls'].get('aten::_int_mm', 0)} != {ab.N_PROJ}")
    if not (w["modules_on_int_mm"] == ab.N_PROJ and w["int_mm_calls"] == ab.N_PROJ and w["bf16_fallback_calls"] == 0
            and [tuple(x) for x in w["io_dtypes(x_q, W, acc, s_x)"]] == [("torch.int8", "torch.int8", "torch.int32", "torch.bfloat16")]):
        fails.append(f"W8A8 host counters {w}")
    return fails


def int8_decode_check(model, w8a8, enc):
    """Policy: up to PROFILE_ATTEMPTS fresh profiler captures of the same decode step until 252 INT8 GEMM kernels."""
    ref, _ = decode_step(model, w8a8, enc, False)
    attempts = []
    for k in range(PROFILE_ATTEMPTS):
        logits, rep = decode_step(model, w8a8, enc, True)
        a = {"attempt": k + 1, "logits_equal_unprofiled": bool(torch.equal(logits, ref)),
             "int8_gemm_kernels": rep["kernel_launches_by_class"].get("int8_gemm", 0),
             "op_and_host_check_failures": op_check(rep),
             "aten_op_calls": rep["aten_op_calls"], "kernel_launches_by_class": rep["kernel_launches_by_class"],
             "int8_gemm_kernel_names": rep["int8_gemm_kernels"], "w8a8": rep["w8a8"]}
        attempts.append(a)
        if not a["logits_equal_unprofiled"] or a["op_and_host_check_failures"] or a["int8_gemm_kernels"] == ab.N_PROJ:
            break
    a = attempts[-1]
    if not a["logits_equal_unprofiled"]:
        status = "STOP: profiled decode logits differ from the unprofiled run"
    elif a["op_and_host_check_failures"]:
        status = f"STOP: {a['op_and_host_check_failures']}"
    elif a["int8_gemm_kernels"] == ab.N_PROJ:
        status = "verified"
    else:
        status = "INT8 verification incomplete"
    return {"status": status, "batch_rows": int(enc["input_ids"].shape[0]), "padded_prompt_tokens": int(enc["input_ids"].shape[1]),
            "attempts": attempts}


def host_counter_check(w8a8, steps):
    agg = aggregate(w8a8)
    agg["generated_steps"] = steps
    agg["passed"] = (agg["int_mm_calls"] == ab.N_PROJ * steps and agg["bf16_fallback_calls"] == 0
                     and agg["modules_on_int_mm"] == ab.N_PROJ and agg["calls_per_module_min_max"] == [steps, steps])
    return agg


@torch.inference_mode()
def full_size_memory_check(model, bs):
    """KV cache of bs x (32768 - 1) positions, then one decode step to 32768 (left-padded mask): the largest cache the
    run can reach. Peak reserved memory must stay under 95% of the GPU."""
    from transformers import DynamicCache
    cfg = model.config
    L = y.CONTEXT_LENGTH - 1
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    free()
    torch.cuda.reset_peak_memory_stats()
    try:
        cache = DynamicCache(config=cfg)
    except TypeError:
        cache = DynamicCache()
    for i in range(cfg.num_hidden_layers):
        k = torch.zeros(bs, cfg.num_key_value_heads, L, hd, dtype=torch.bfloat16, device="cuda")
        cache.update(k, torch.zeros_like(k), i)
        del k
    am = torch.ones(bs, L + 1, dtype=torch.long, device="cuda")
    if bs > 1:
        am[1:, :8] = 0
    logits = model(input_ids=torch.full((bs, 1), 100, device="cuda"), attention_mask=am,
                   position_ids=am.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True).logits
    torch.cuda.synchronize()
    total = torch.cuda.get_device_properties(0).total_memory
    r = {"batch_size": bs, "cache_positions": int(cache.get_seq_length()), "logits_finite": bool(torch.isfinite(logits).all()),
         "kv_cache_GB": round(2 * cfg.num_hidden_layers * bs * cfg.num_key_value_heads * (L + 1) * hd * 2 / GB, 2),
         "peak_allocated_GB": round(torch.cuda.max_memory_allocated() / GB, 2), "peak_reserved_GB": round(torch.cuda.max_memory_reserved() / GB, 2),
         "gpu_total_GB": round(total / GB, 2)}
    r["passed"] = r["cache_positions"] == y.CONTEXT_LENGTH and r["logits_finite"] and torch.cuda.max_memory_reserved() < 0.95 * total
    del cache, logits, am
    free()
    return r


def validate(args, tok, model, w8a8, experts, info, prompts, problems, think_start, stash, vdir):
    """Strict initial validation on the allocated GPU (every launch). Any failure: BLOCKER, exit 3."""
    v = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "job": os.environ.get("SLURM_JOB_ID"), **gpu(), "model": info}
    fails = [] if v["model"].pop("_ok") else ["model structure (252 INT8 W8A8Linear, plain Linear = lm_head + 36 FP32 routers, "
                                              "36 ExpandedMLP(Qwen3MLP + LowRankExperts FP32), sdpa)"]
    enc1 = tok([prompts[problems[0]["id"]]], return_tensors="pt").to("cuda")
    rep = ab.verify("B", model, w8a8, [], enc1, None)                    # eager prefill + decode: 252 torch._int_mm each (experts on)
    v["eager_batch1_prefill_decode"] = rep
    if not rep["passed"]:
        fails.append(f"eager batch-1 INT8 check: {rep['failures']}")
    free()
    ex = experts_checks(args, model, experts, enc1)
    v["experts_fp32"] = ex
    if not ex["passed"]:
        fails.append(f"experts check (file match / FP32 runtime / on != off): {ex}")
    print(f"[experts] {ex['experts.pt_tensors']} tensors == experts.pt (FP32): {ex['params_equal_file_fp32']}; layers called "
          f"{ex['layers_called']}; runtime dtypes {ex['runtime_dtypes']}; matmul precision {ex['float32_matmul_precision']}, tf32 "
          f"{ex['cuda_matmul_allow_tf32']}; on vs off max |dlogit| {ex['on_vs_off_max_abs_logit_diff']:.4g}, next-token agreement "
          f"{ex['on_vs_off_next_token_agreement']}: {'PASSED' if ex['passed'] else 'FAILED'}", flush=True)
    free()
    bs = args.batch_size or y.auto_batch_size(model, y.CONTEXT_LENGTH, len(problems))
    first = [prompts[p["id"]] for p in problems[:bs]]
    enc = tok(first, return_tensors="pt", padding=True).to("cuda")
    chk = int8_decode_check(model, w8a8, enc)
    v["batched_decode_int8"] = chk
    if chk["status"] != "verified":                                       # strict: no "incomplete" at validation
        fails.append(f"batched decode INT8 check ({bs} rows): {chk['status']}")
    del enc
    free()
    for m in w8a8:
        m.reset_stats()
    EXPERT_CALLS["n"] = 0
    outs = y.generate_batch(tok, model, first, args.validate_tokens, SAMPLING, seed=0)
    steps = stash["out"].shape[1] - stash["prompt_len"]
    hc = host_counter_check(w8a8, steps)
    hc["expert_calls"], hc["expert_calls_expected"] = EXPERT_CALLS["n"], len(experts) * steps
    hc["passed"] = hc["passed"] and EXPERT_CALLS["n"] == len(experts) * steps
    firsts = stash["out"][:, stash["prompt_len"]].tolist()
    v["short_generation"] = {"rows": len(first), "max_new_tokens": args.validate_tokens, "steps": steps, "clock_steps": len(stash["steps"]),
                             "first_token_is_think": [t == think_start for t in firsts], "num_tokens": [o["num_tokens"] for o in outs],
                             "aime24_eval_pred": [y.extract_answer(o["text"]) for o in outs], "strict_pred": [strict_pred(o["text"]) for o in outs],
                             "gen_kwargs": {k: (v_ if isinstance(v_, (int, float, str, bool, type(None))) else str(v_))
                                            for k, v_ in stash["gen_kwargs"].items()},
                             "host_counter": hc, "text_head": outs[0]["text"][:300]}
    sg = v["short_generation"]
    if not (all(sg["first_token_is_think"]) and hc["passed"] and sg["clock_steps"] == steps
            and sg["gen_kwargs"].get("do_sample") is True and sg["gen_kwargs"].get("temperature") == SAMPLING["temperature"]
            and sg["gen_kwargs"].get("top_p") == SAMPLING["top_p"] and sg["gen_kwargs"].get("top_k") == SAMPLING["top_k"]):
        fails.append("short sampled generation: thinking start / host INT8 counters / step clock / sampling settings")
    free()
    mem = full_size_memory_check(model, bs)
    v["full_size_memory"] = mem
    if not mem["passed"]:
        fails.append(f"full-size KV memory check failed at batch size {bs}")
    v["planned_batch_size"], v["passed"], v["failures"] = bs, not fails, fails
    vdir.mkdir(parents=True, exist_ok=True)
    p = vdir / f"validation_job{os.environ.get('SLURM_JOB_ID')}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    p.write_text(json.dumps(v, indent=2, default=str), encoding="utf-8")
    print(f"[validation] {'PASSED' if not fails else 'FAILED'} on {v['gpu']} ({v['gpu_total_GB']} GB): eager batch-1 INT8 "
          f"{rep['passed']}; batched decode ({bs} rows) {chk['status']}, INT8 GEMM kernels {chk['attempts'][-1]['int8_gemm_kernels']}; "
          f"short generation {steps} steps, first token <think> {sum(sg['first_token_is_think'])}/{len(first)}, torch._int_mm "
          f"{hc['int_mm_calls']} = 252 x {steps}: {hc['passed']}; full-size KV ({mem['cache_positions']} positions x {bs}) "
          f"{mem['kv_cache_GB']} GB, peak reserved {mem['peak_reserved_GB']} / {mem['gpu_total_GB']} GB -> {p}", flush=True)
    if fails:
        blocker(args, "initial validation failed", {"failures": fails, "file": str(p)})
    return bs


# ----------------------------------------------------------------------------------------- the runs ---
def run_batch(args, tok, model, w8a8, stash, seed, b, batch, bs, n_jobs, prompts, plen, longest, max_new, rdir, think_start):
    ids = [p["id"] for p in batch]
    seed_value = seed * 100003 + b                                        # aime24_eval: args.seed * 100003 + b
    texts = [prompts[i] for i in ids]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    chk = int8_decode_check(model, w8a8, enc)                             # untimed, profiler only here
    del enc
    free()
    tag = f"seed{seed}_b{b}_ids{ids[0]}-{ids[-1]}"
    if chk["status"] != "verified" or len(chk["attempts"]) > 1:
        dp = Path(args.out) / "diagnostics" / f"int8_check_{tag}_{time.strftime('%Y%m%d-%H%M%S')}.json"
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(json.dumps({"seed": seed, "ids": ids, **gpu(), "check": chk}, indent=2, default=str), encoding="utf-8")
        print(f"  INT8 check {tag}: {chk['status']} after {len(chk['attempts'])} capture(s), kernels "
              f"{[a['int8_gemm_kernels'] for a in chk['attempts']]} (diagnostics {dp})", flush=True)
    if chk["status"].startswith("STOP"):
        raise SystemExit(f"INT8 check before batch {tag}: {chk['status']}")
    if chk["status"] != "verified":
        print(f"  WARNING: INT8 verification incomplete for batch {tag}; continuing (policy)", flush=True)
    for m in w8a8:
        m.reset_stats()
    EXPERT_CALLS["n"] = 0
    torch.cuda.reset_peak_memory_stats()
    outs = y.generate_batch(tok, model, texts, max_new, SAMPLING, seed=seed_value)    # timed inside the wrapper
    peak_a, peak_r = torch.cuda.max_memory_allocated() / GB, torch.cuda.max_memory_reserved() / GB
    P, t0, t1, T = stash["prompt_len"], stash["t0"], stash["t1"], stash["steps"]
    steps = stash["out"].shape[1] - P
    hc = host_counter_check(w8a8, steps)
    hc["expert_calls"], hc["expert_calls_expected"] = EXPERT_CALLS["n"], N_EXPERT_LAYERS * steps
    hc["passed"] = hc["passed"] and EXPERT_CALLS["n"] == N_EXPERT_LAYERS * steps
    if not hc["passed"] or len(T) != steps:
        dp = Path(args.out) / "diagnostics" / f"host_counter_{tag}_{time.strftime('%Y%m%d-%H%M%S')}.json"
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(json.dumps({"host_counter": hc, "clock_steps": len(T), "steps": steps}, indent=2, default=str), encoding="utf-8")
        raise SystemExit(f"batch {tag}: W8A8 host counters do not show 252 torch._int_mm calls per step ({dp}); batch not saved")
    wall, gen_tok = t1 - t0, sum(o["num_tokens"] for o in outs)
    recs, toks = [], []
    for i, (p, o) in enumerate(zip(batch, outs)):
        n = o["num_tokens"]
        row = stash["out"][i, P:P + n].tolist()
        e2e, ttft = T[n - 1] - t0, T[0] - t0
        pred = y.extract_answer(o["text"])
        sp = strict_pred(o["text"])
        recs.append({
            "seed": seed, "id": p["id"], "sample": 0, "gold": p["answer"], "pred": pred, "correct": y.is_correct(pred, p["answer"]),
            "num_tokens": n, "truncated": o["truncated"], "output": o["text"],
            "pred_strict_after_think": sp, "correct_strict": y.is_correct(sp, p["answer"]),
            "thinking_closed": "</think>" in o["text"], "answer_from_fallback": "</think>" not in o["text"] and pred is not None,
            "first_token_is_think": bool(row and row[0] == think_start),
            "seed_value": seed_value, "batch_offset_b": b, "batch_ids": ids, "batch_size": bs, "launch_jobs": n_jobs,
            "prompt_tokens": plen[p["id"]], "padded_prompt_tokens": P, "longest_prompt_tokens": longest, "max_new_tokens": max_new,
            "context_budget": y.CONTEXT_LENGTH,
            "ttft_s": round(ttft, 4), "e2e_s": round(e2e, 3), "tpot_ms": round(1000 * (e2e - ttft) / (n - 1), 3) if n > 1 else None,
            "batch_wall_s": round(wall, 3), "batch_generated_tokens": gen_tok, "batch_steps": steps,
            "batch_throughput_tok_s": round(gen_tok / wall, 2),
            "peak_vram_allocated_GB": round(peak_a, 3), "peak_vram_reserved_GB": round(peak_r, 3), **gpu(),
            "int8_verification": chk["status"], "int8_gemm_kernels_per_capture": [a["int8_gemm_kernels"] for a in chk["attempts"]],
            "int8_host_counter": {k: hc[k] for k in ("int_mm_calls", "bf16_fallback_calls", "generated_steps", "expert_calls", "passed")},
            "experts": args.experts, "experts.pt_sha256": args._exp_sha, "expert_dtype": "float32",
            "job": os.environ.get("SLURM_JOB_ID"), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        toks.append({"seed": seed, "id": p["id"], "token_ids": row})
    append_jsonl(rdir / "generations.jsonl", recs)                        # saved at once, whole batch
    append_jsonl(rdir / "tokens.jsonl", toks)
    for r in recs:
        print(f"[D] seed {seed} id {r['id']}: pred {r['pred']} gold {r['gold']} {'OK' if r['correct'] else 'x'} | {r['num_tokens']} tok"
              f"{' TRUNC' if r['truncated'] else ''}{'' if r['thinking_closed'] else ' NO </think>'}"
              f"{' (fallback answer)' if r['answer_from_fallback'] else ''} | prompt {r['prompt_tokens']} | TTFT {1000 * r['ttft_s']:.0f} ms, "
              f"TPOT {r['tpot_ms']} ms, E2E {r['e2e_s']:.0f} s | INT8 {r['int8_verification']}", flush=True)
    print(f"[D] seed {seed} batch b={b} ({len(ids)} rows, seed value {seed_value}, max_new {max_new}): {steps} steps in {wall:.0f} s, "
          f"{gen_tok} tokens, {gen_tok / wall:.1f} tok/s, peak {peak_a:.2f} GB allocated / {peak_r:.2f} GB reserved | {gpu()['gpu']}", flush=True)


def metrics(R, size_gb):
    tp = [r["tpot_ms"] for r in R if r["tpot_ms"] is not None]
    batches = {(r["job"], r["seed"], r["batch_offset_b"], tuple(r["batch_ids"])): r for r in R}
    n = len(R)
    return {"questions": n, "accuracy_%": round(100 * sum(r["correct"] for r in R) / n, 1),
            "accuracy_strict_%": round(100 * sum(r["correct_strict"] for r in R) / n, 1),
            "ttft_ms": round(1000 * statistics.mean(r["ttft_s"] for r in R), 1),
            "tpot_ms": round(statistics.mean(tp), 2) if tp else None, "tpot_samples": len(tp),
            "e2e_s": round(statistics.mean(r["e2e_s"] for r in R), 1),
            "throughput_tok_s": round(sum(b["batch_generated_tokens"] for b in batches.values()) / sum(b["batch_wall_s"] for b in batches.values()), 2),
            "peak_vram_GB": max(r["peak_vram_allocated_GB"] for r in R), "model_size_GB": size_gb,
            "avg_output_tokens": round(statistics.mean(r["num_tokens"] for r in R), 1),
            "truncation_rate_%": round(100 * sum(r["truncated"] for r in R) / n, 1),
            "missing_answers": sum(r["pred"] is None for r in R), "missing_answers_strict": sum(r["pred_strict_after_think"] is None for r in R),
            "thinking_not_closed": sum(not r["thinking_closed"] for r in R), "answers_from_fallback": sum(r["answer_from_fallback"] for r in R),
            "int8_verification_incomplete": sorted({(r["seed"], r["batch_offset_b"], r["batch_ids"][0]) for r in R if r["int8_verification"] != "verified"}),
            "batch_sizes": dict(Counter(r["batch_size"] for r in R)),
            "batches": len(batches)}


ROWS = [("1. Accuracy (%) (aime24_eval rule)", lambda s: s["accuracy_%"]), ("2. TTFT (ms)", lambda s: s["ttft_ms"]),
        ("3. TPOT (ms)", lambda s: f"{s['tpot_ms']} (n={s['tpot_samples']})"), ("4. E2E Latency (s)", lambda s: s["e2e_s"]),
        ("5. Throughput (tok/s, batched)", lambda s: s["throughput_tok_s"]), ("6. Peak VRAM (GB)", lambda s: s["peak_vram_GB"]),
        ("7. Model Size (GB)", lambda s: s["model_size_GB"]), ("8. Avg. Output Tokens", lambda s: s["avg_output_tokens"]),
        ("9. Truncation Rate (%)", lambda s: s["truncation_rate_%"])]


def report(args, recs, problems, seed, title, stem, size_gb):
    R = [recs[(seed, p["id"])] for p in problems if (seed, p["id"]) in recs]
    if not R:
        return
    m = metrics(R, size_gb)
    md = [f"# {title}", "", f"AIME24 ({args.dataset}), seed {seed}, {len(R)} of {len(problems)} question(s) in this view: "
          f"{[r['id'] for r in R]}. Config {COLUMN}: W8A8 checkpoint {args.w8a8}. Thinking mode, aime24_eval prompt (instruction "
          f"\"{y.MATH_INSTRUCTION}\"), sampling {SAMPLING}, context budget {y.CONTEXT_LENGTH} tokens (max_new_tokens = "
          f"{y.CONTEXT_LENGTH} - longest prompt = {R[0]['max_new_tokens']}), aime24_eval.generate_batch (batched eager "
          f"model.generate, dynamic KV cache, SDPA).", "", f"| Metric | {COLUMN} |", "|---|---|"]
    md += [f"| {name} | {fn(m)} |" for name, fn in ROWS]
    md += ["", "Tracked separately:", "", "| | |", "|---|---|",
           f"| Missing answers (aime24_eval rule) | {m['missing_answers']} |",
           f"| Answers taken from the full text (no </think>, aime24_eval fallback) | {m['answers_from_fallback']} |",
           f"| Thinking block not closed | {m['thinking_not_closed']} |",
           f"| Strict accuracy (answer only after </think>) (%) / missing | {m['accuracy_strict_%']} / {m['missing_answers_strict']} |",
           f"| INT8 verification incomplete (seed, b, first id) | {m['int8_verification_incomplete']} |",
           f"| Batch sizes (records) / batches | {m['batch_sizes']} / {m['batches']} |"]
    gpus = sorted({r["gpu"] for r in R})
    if len(gpus) > 1:                                                     # timings never pooled across GPU models
        md += ["", "Timings by GPU type (records from different GPU types are not pooled):"]
        for gi, g in enumerate(gpus, 1):
            mg = metrics([r for r in R if r["gpu"] == g], size_gb)
            md += ["", f"**GPU type {gi}**: {mg['questions']} question(s), batch sizes {mg['batch_sizes']}", "", f"| Metric | {COLUMN} |", "|---|---|"]
            md += [f"| {name} | {fn(mg)} |" for name, fn in ROWS[1:6]]
    md += ["", "| id | gold | pred | ok | strict pred | tokens | trunc | </think> | prompt tok | batch (b, size) | seed value | E2E s | INT8 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['id']} | {r['gold']} | {r['pred']} | {'OK' if r['correct'] else 'x'} | {r['pred_strict_after_think']} | {r['num_tokens']} | "
           f"{'yes' if r['truncated'] else ''} | {'yes' if r['thinking_closed'] else 'NO'} | {r['prompt_tokens']} | {r['batch_offset_b']}, "
           f"{r['batch_size']} | {r['seed_value']} | {round(r['e2e_s'])} | {r['int8_verification']} |" for r in R]
    md += ["", "Definitions: Accuracy = aime24_eval.is_correct(aime24_eval.extract_answer(output)) / evaluated. TTFT = generate() call "
           "start (tokenized batch already on the GPU) to the first token of the batch (prefill + first sample), shared by the batch "
           "rows, mean over records. E2E = generate() start to the step that produced the record's EOS (or its last token), mean. "
           "TPOT = mean of (E2E - TTFT) / (tokens - 1). Throughput = generated tokens / wall time of the whole batches in this view "
           "(batched, all rows). Peak VRAM = max torch.cuda.max_memory_allocated during a timed batch (whole batch, 1 GB = 1e9 B). "
           "Model size = W8A8 model.safetensors on disk. Output tokens = aime24_eval num_tokens (through the first EOS, thinking "
           "included). Truncation = aime24_eval truncated (no EOS within max_new_tokens). INT8 checks, warm-up and loading are outside "
           "the timed generate calls; the profiler is off during them.", "", "Differences from Yogesh's aime24_eval run:", ""]
    md += [f"- {d}" for d in DIFFERENCES]
    rep = Path(args.out) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{stem}.json").write_text(json.dumps({"title": title, "seed": seed, "ids": [r["id"] for r in R], "metrics": m,
                                                  "differences_from_aime24_eval": DIFFERENCES}, indent=2), encoding="utf-8")
    (rep / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Report: {rep / (stem + '.md')} (seed {seed}, {len(R)} questions)", flush=True)


def seeds_summary(args, recs, problems, seeds, meta):
    """Seed accuracies only for complete seeds; avg@4 only when seeds 0-3 all have 30 results."""
    done = [s for s in seeds if all((s, p["id"]) in recs for p in problems)]
    out = {"seeds_complete": done, "questions_completed_per_seed": {s: sum((s, p["id"]) in recs for p in problems) for s in seeds}}
    rep = Path(args.out) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        rs = [recs[(s, p["id"])] for p in problems if (s, p["id"]) in recs]
        if rs:                                                            # aime24_eval's own summary format, per seed
            summ = y.summarize(problems, rs, 1, {**meta, "seed": s})
            (rep / f"seed{s}_summary_aime24_eval_format.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    if done:
        out["label"] = "avg@4" if set(done) >= {0, 1, 2, 3} else f"mean over {len(done)} complete seed(s) {done} (not avg@4)"
        R = [recs[(s, p["id"])] for s in done for p in problems]
        out["accuracy_%"] = round(100 * sum(r["correct"] for r in R) / len(R), 2)
        out["per_seed_accuracy_%"] = {s: round(100 * sum(recs[(s, p["id"])]["correct"] for p in problems) / len(problems), 2) for s in done}
    (rep / "seeds_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w8a8", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--w8a8-sha256", default="36a6450b34fe5e9bc5462483a6e1860987e7469375bb23d626b1a6d830393d34",
                    help="recorded sha256 of model.safetensors")
    ap.add_argument("--bf16", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    ap.add_argument("--dataset", default="HuggingFaceH4/aime_2024")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3], help="in this order; a seed starts after the previous is complete")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = aime24_eval.auto_batch_size on this GPU")
    ap.add_argument("--validate-tokens", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=10)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--out", default="results/aime24_d_int8_fp32experts_think_ctx32768")
    ap.add_argument("--expect-inputs", help="JSON with the dataset / chat-template / vocab hashes of the A/B runs")
    ap.add_argument("--log")
    ap.add_argument("--experts", required=True, help="Sleep expert checkpoint directory (experts.pt + expert_config.json)")
    ap.add_argument("--experts-sha256", default="e553912057a8808e6af0b046c665eca8c9212ab297c12d7213191bf832538ba2",
                    help="recorded sha256 of experts.pt (latest_e5539120)")
    ap.add_argument("--expert-config-sha256-prefix", default="43ba6097", help="recorded sha256 prefix of expert_config.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.log:
        logf = open(args.log, "a", encoding="utf-8")
        sys.stdout, sys.stderr = Tee(sys.stdout, logf), Tee(sys.stderr, logf)
    print(f"===== start {time.strftime('%Y-%m-%d %H:%M:%S')} job {os.environ.get('SLURM_JOB_ID')} host {platform.node()} "
          f"pid {os.getpid()}: {' '.join(sys.argv)}", flush=True)
    print(f"[env] {gpu()['gpu']} ({gpu()['gpu_total_GB']} GB, sm{''.join(map(str, torch.cuda.get_device_capability(0)))}), torch "
          f"{torch.__version__} (CUDA {torch.version.cuda}), transformers {version('transformers')}, datasets {version('datasets')}, "
          f"PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}", flush=True)
    old = out / "BLOCKER.json"
    if old.exists():
        old.rename(old.with_name(f"BLOCKER.{int(old.stat().st_mtime)}.json"))

    # phase 0: checkpoint, tokenizer, parser, dataset and prompts
    w8a8_sha = ab.sha256_file(Path(args.w8a8) / "model.safetensors")
    print(f"[w8a8] {args.w8a8}/model.safetensors sha256 {w8a8_sha} (recorded {args.w8a8_sha256}): "
          f"{'MATCH' if w8a8_sha == args.w8a8_sha256 else 'MISMATCH'}", flush=True)
    if w8a8_sha != args.w8a8_sha256:
        blocker(args, "W8A8 checkpoint sha256 differs from the recorded value", {"computed": w8a8_sha, "recorded": args.w8a8_sha256})
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.bf16, revision=args.revision)
    tok.padding_side = "left"                                             # as aime24_eval.load_model
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    think_start = token_id(tok, "<think>")
    st = parser_selftest(tok)
    (out / "parser_selftest.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    print(f"[parser] aime24_eval.extract_answer + strict rule on the real tokenizer: {'PASSED' if st['passed'] else 'FAILED'} {json.dumps(st)}", flush=True)
    if not st["passed"]:
        blocker(args, "parser self-test failed", st)
    problems = y.load_problems(args.dataset, args.split)                  # aime24_eval order and normalization
    allq = ab.load_questions(args.dataset, args.split)
    prompts = {p["id"]: y.build_prompt(tok, p["problem"], True) for p in problems}
    plen = {i: len(tok(t)["input_ids"]) for i, t in prompts.items()}       # as aime24_eval: tok(prompt)
    longest = max(plen.values())
    max_new = y.CONTEXT_LENGTH - longest
    tok_w = AutoTokenizer.from_pretrained(args.w8a8)
    chk = {"problems": len(problems), "same_order_as_bench_loader": [p["id"] for p in problems] == [str(q["id"]) for q in allq],
           "gold_equal": [p["answer"] for p in problems] == [q["gold"] for q in allq],
           "thinking_prompts_ok": all(not ("<think>" in t or "</think>" in t) and t.endswith("<|im_start|>assistant\n") for t in prompts.values()),
           "w8a8_dir_tokenizer_same_ids": all(tok_w(t)["input_ids"] == tok(t)["input_ids"] for t in prompts.values()),
           "prompt_tokens": plen, "longest_prompt_tokens": longest, "max_new_tokens": max_new}
    inputs = {"dataset_sha256": ab.sha256_text(ab.jdump([(q["id"], q["problem"], q["gold"]) for q in allq])),
              "chat_template_sha256": ab.sha256_text(tok.chat_template or ""), "tokenizer_vocab": len(tok)}
    if args.expect_inputs:
        exp = json.loads(Path(args.expect_inputs).read_text(encoding="utf-8"))
        chk["inputs"], chk["inputs_match"] = inputs, {k: inputs[k] for k in exp["inputs"]} == exp["inputs"]
    (out / "inputs_check.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print(f"[inputs] {len(problems)} problems, aime24_eval order == bench loader: {chk['same_order_as_bench_loader']}, gold equal "
          f"{chk['gold_equal']}; dataset/template/vocab match the A/B runs: {chk.get('inputs_match')}; thinking prompts ok "
          f"{chk['thinking_prompts_ok']}; W8A8-dir tokenizer gives the same ids: {chk['w8a8_dir_tokenizer_same_ids']}; prompt tokens "
          f"{min(plen.values())}..{longest} -> max_new_tokens = {y.CONTEXT_LENGTH} - {longest} = {max_new}", flush=True)
    if not (len(problems) == 30 and chk["same_order_as_bench_loader"] and chk["gold_equal"] and chk["thinking_prompts_ok"]
            and chk["w8a8_dir_tokenizer_same_ids"] and chk.get("inputs_match") is not False):
        blocker(args, "inputs check failed", {k: v for k, v in chk.items() if k != "prompt_tokens"})
    try:                                                                  # expert checkpoint: hashes, keys, shapes, finite, B != 0
        exp_summary = ab.validate_experts(args.experts, 2560, 36)
    except SystemExit as e:
        blocker(args, "expert checkpoint invalid", str(e))
    args._exp_sha = exp_summary["experts.pt_sha256"]
    exp_ok = (args._exp_sha == args.experts_sha256 and exp_summary["expert_config.json_sha256"].startswith(args.expert_config_sha256_prefix)
              and exp_summary["dtypes"] == {"torch.float32": 108})
    print(f"[experts] {args.experts}: experts.pt sha256 {args._exp_sha} (recorded {args.experts_sha256}), expert_config.json sha256 "
          f"{exp_summary['expert_config.json_sha256']} (recorded {args.expert_config_sha256_prefix}...), {exp_summary['tensors']} tensors "
          f"{exp_summary['dtypes']}, config {exp_summary['config']}: {'MATCH' if exp_ok else 'MISMATCH'}", flush=True)
    if not exp_ok:
        blocker(args, "expert checkpoint hash / dtype mismatch", exp_summary)
    exp_bytes = os.path.getsize(Path(args.experts) / "experts.pt")
    w_bytes = os.path.getsize(Path(args.w8a8) / "model.safetensors")
    size_gb = round((w_bytes + exp_bytes) / GB, 2)                        # backbone + experts.pt
    (out / "model_size.json").write_text(json.dumps({"files": [str(Path(args.w8a8) / "model.safetensors"), str(Path(args.experts) / "experts.pt")],
                                                     "bytes": {"w8a8": w_bytes, "experts": exp_bytes}, "GB": size_gb}), encoding="utf-8")

    from w8a8_int_mm_smoke_local import build_model as bm
    runner_src = "".join(inspect.getsource(f) for f in (strict_pred, StepClock, instrument, decode_step, op_check, int8_decode_check,
                                                        host_counter_check, run_batch, build, experts_checks))
    fp = {"protocol": {"name": "d_int8_fp32experts_think_aime24_eval_path", "version": PROTOCOL_VERSION, "runner_sha256": ab.sha256_text(runner_src),
                       "aime24_eval.py_sha256": ab.sha256_file(Path(y.__file__))},
          "w8a8": {"model.safetensors_sha256": w8a8_sha, "config.json_sha256": ab.sha256_file(Path(args.w8a8) / "config.json"),
                   "w8a8_int_mm.py_sha256": ab.sha256_file(Path(inspect.getfile(W8A8Linear))),
                   "build_model_sha256": ab.sha256_text(inspect.getsource(bm)), "skeleton": f"{args.bf16}@{args.revision}"},
          "inputs": {"dataset": args.dataset, "split": args.split, **inputs, "instruction": y.MATH_INSTRUCTION, "thinking": True},
          "settings": {"sampling": SAMPLING, "context": y.CONTEXT_LENGTH, "max_new_tokens": max_new,
                       "batch_size": "aime24_eval.auto_batch_size per launch" if not args.batch_size else args.batch_size,
                       "seed": "seed * 100003 + b",
                       "experts": {k: exp_summary[k] for k in ("experts.pt_sha256", "expert_config.json_sha256", "config")}
                       | {"dtype": "float32 (sleep_experts.LowRankExperts / load_experts, unmodified)",
                          "forward_sha256": ab.sha256_text(inspect.getsource(LowRankExperts.forward)),
                          "load_experts_sha256": ab.sha256_text(inspect.getsource(load_experts))}},
          "env": {"capability": list(torch.cuda.get_device_capability(0)), "gpu_family": "A100" if "A100" in gpu()["gpu"] else gpu()["gpu"],
                  "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": version("transformers")}}
    rdir = out / "runs" / f"D-w8a8+{Path(args.experts).name}-{hashlib.sha256(ab.jdump(fp).encode()).hexdigest()[:12]}"
    existing = sorted(d.name for d in (out / "runs").glob("D-*") if d.is_dir())
    if existing and rdir.name not in existing:                            # never mix protocols or start a parallel run dir
        blocker(args, "fingerprint differs from the existing run directory; saved records not reused",
                {"computed": rdir.name, "existing": existing, "fingerprint": fp})
    rdir.mkdir(parents=True, exist_ok=True)
    if not (rdir / "meta.json").exists():
        (rdir / "meta.json").write_text(json.dumps({"fingerprint": fp, "differences_from_aime24_eval": DIFFERENCES}, indent=2), encoding="utf-8")
    recs = read_recs(rdir / "generations.jsonl")
    meta = {"model": f"W8A8 INT8 {args.w8a8} on {args.bf16}@{args.revision}", "dataset": args.dataset, "thinking": True,
            "sampling": SAMPLING, "run_name": rdir.name, "experts": args.experts, "max_new_tokens": max_new}
    print(f"[D] run directory {rdir}; saved records reused: {len(recs)}", flush=True)
    todo = [s for s in args.seeds if any((s, p["id"]) not in recs for p in problems)]
    if not todo:
        print(f"=== nothing left to run: {json.dumps(seeds_summary(args, recs, problems, args.seeds, meta))}", flush=True)
        return

    # phase 1: model and strict validation on this GPU
    try:
        model, w8a8, experts, info, ok = build(args)
    except Exception:
        blocker(args, "model / expert build raised", traceback.format_exc())
    info["_ok"] = ok
    if len(experts) != N_EXPERT_LAYERS:
        blocker(args, f"{len(experts)} LowRankExperts loaded, expected {N_EXPERT_LAYERS}", info)
    gcfg = model.generation_config
    eos = gcfg.eos_token_id if isinstance(gcfg.eos_token_id, list) else [gcfg.eos_token_id]
    print(f"[D] built: {len(w8a8)} W8A8Linear ({info['w8a8_weight_dtypes']}), plain Linear {info['plain_linear']}, MLPs "
          f"{info['mlp_classes']}, expert modules {info['expert_modules']}, attn {info['attn_implementation']}, generation_config eos "
          f"{eos} pad {gcfg.pad_token_id}, tokenizer pad {tok.pad_token_id}, {info['gpu_mem_after_load_GB']} GB", flush=True)
    stash = instrument(model)
    try:
        bs0 = validate(args, tok, model, w8a8, experts, info, prompts, problems, think_start, stash, rdir / "validation")
    except SystemExit:
        raise
    except Exception:
        blocker(args, "initial validation raised", traceback.format_exc())
    free()
    if args.validate_only:
        return

    # phase 2: seed-major; per seed aime24_eval's loop over the remaining questions in batches
    groups = [problems[i:i + args.group_size] for i in range(0, len(problems), args.group_size)]
    mem_ok = {bs0}
    for si, seed in enumerate(args.seeds):
        if si and any((args.seeds[si - 1], p["id"]) not in recs for p in problems):
            print(f"=== seed {args.seeds[si - 1]} not complete; not starting seed {seed}", flush=True)
            break
        jobs = [p for p in problems if (seed, p["id"]) not in recs]
        if not jobs:
            continue
        free()
        bs = args.batch_size or y.auto_batch_size(model, y.CONTEXT_LENGTH, len(jobs))
        if bs not in mem_ok:
            mem = full_size_memory_check(model, bs)
            print(f"[memory] batch size {bs}: {json.dumps(mem)}", flush=True)
            if not mem["passed"]:
                blocker(args, f"full-size KV memory check failed at batch size {bs}", mem)
            mem_ok.add(bs)
        print(f"=== seed {seed}: {len(jobs)} question(s) to run, batch size {bs} (aime24_eval.auto_batch_size), "
              f"max_new_tokens {max_new}, batches at b = {list(range(0, len(jobs), bs))}", flush=True)
        for b in range(0, len(jobs), bs):
            batch = jobs[b:b + bs]
            try:
                run_batch(args, tok, model, w8a8, stash, seed, b, batch, bs, len(jobs), prompts, plen, longest, max_new, rdir, think_start)
            except SystemExit as e:
                blocker(args, f"stopped at seed {seed} batch b={b} ids {[p['id'] for p in batch]}", str(e))
            except Exception:                                             # save the exact error and stop: no blind retries
                tb = traceback.format_exc()
                dp = out / "diagnostics" / f"error_seed{seed}_b{b}_{time.strftime('%Y%m%d-%H%M%S')}.json"
                dp.parent.mkdir(parents=True, exist_ok=True)
                dp.write_text(json.dumps({"seed": seed, "b": b, "ids": [p["id"] for p in batch], "job": os.environ.get("SLURM_JOB_ID"), **gpu(),
                                          "traceback": tb, "cuda_memory": {"allocated_GB": round(torch.cuda.memory_allocated() / GB, 3),
                                                                           "reserved_GB": round(torch.cuda.memory_reserved() / GB, 3)}},
                                         indent=2), encoding="utf-8")
                blocker(args, f"error at seed {seed} batch b={b} (diagnostics {dp})", tb)
            free()
            recs = read_recs(rdir / "generations.jsonl")
            for gi, grp in enumerate(groups, 1):                          # group report once its 10 questions are done
                ids_s = f"{grp[0]['id']}-{grp[-1]['id']}"
                stem = f"seed{seed}_group{gi}_ids{ids_s}"
                if all((seed, p["id"]) in recs for p in grp) and not (out / "reports" / f"{stem}.md").exists():
                    report(args, recs, grp, seed, f"Cluster benchmark - seed {seed}, group {gi} (AIME24 ids {ids_s}): D W8A8 INT8 + latest Sleep experts (FP32), thinking", stem, size_gb)
            report(args, recs, problems, seed, f"Cluster benchmark - seed {seed}, cumulative: D W8A8 INT8 + latest Sleep experts (FP32), thinking", f"seed{seed}_cumulative", size_gb)
            seeds_summary(args, recs, problems, args.seeds, meta)
        s = seeds_summary(args, recs, problems, args.seeds, meta)
        print(f"=== seed {seed} finished; seeds complete {s['seeds_complete']}; {s.get('label', '')} {s.get('per_seed_accuracy_%', '')}", flush=True)
    print(f"=== done: {json.dumps(seeds_summary(args, recs, problems, args.seeds, meta))}", flush=True)


if __name__ == "__main__":
    main()
