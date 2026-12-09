#!/usr/bin/env python3
"""
End-to-end local smoke test: every W8A8 backbone projection on torch._int_mm
(w8a8_int_mm.W8A8Linear) + Yogesh's Stage 2 experts in BF16 (bf16_smoke_test helpers).

Model assembly (no compressed-tensors runtime and no dequantized weight copies):
  1. the original BF16 Qwen3-4B (same revision) is loaded on the CPU as the architecture skeleton
  2. every projection the W8A8 checkpoint stores as INT8 (".weight" I8 + ".weight_scale") is
     replaced by a W8A8Linear holding those saved tensors; its BF16 weight is dropped
  3. all other tensors of the W8A8 checkpoint (embeddings, norms) are loaded over the skeleton
  4. the Stage 2 experts are added (sleep_experts.load_experts), the model moves to the GPU, and
     the experts switch to BF16 (bf16_smoke_test.experts_to_bf16)
Then prefill and one decode step are profiled separately, and a short batch-1 generation with
the KV cache counts INT8 projection calls, padding and expert calls.

Example:
  python w8a8_int_mm_smoke_local.py --w8a8 checkpoints/qwen3_4b_w8a8 --experts checkpoints/original_stage2
"""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from aime24_eval import SAMPLING, build_prompt, extract_answer, generate_batch
from bf16_smoke_test import experts_to_bf16, param_report, reset_stats
from sleep_experts import ExpandedMLP, load_experts
from w8a8_int_mm import INT_MM_MIN_ROWS, W8A8Linear


def build_model(args):
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    qcfg = json.loads((Path(args.w8a8) / "config.json").read_text())["quantization_config"]
    g = qcfg["config_groups"]["group_0"]
    w, a = g["weights"], g["input_activations"]
    if not (qcfg["format"] == "int-quantized" and w["num_bits"] == 8 and w["type"] == "int" and w["strategy"] == "channel"
            and w["symmetric"] and a["num_bits"] == 8 and a["type"] == "int" and a["strategy"] == "token"
            and a["symmetric"] and a["dynamic"]):
        raise SystemExit(f"Checkpoint scheme is not what W8A8Linear implements: {g}")

    tok = AutoTokenizer.from_pretrained(args.w8a8)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.bf16, revision=args.revision, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    model.eval()

    info = {"replaced": [], "other_tensors_loaded": 0, "other_tensors_identical_to_skeleton": 0, "unmatched": []}
    with safe_open(str(Path(args.w8a8) / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
        qnames = sorted(k[:-len(".weight")] for k in keys if k.endswith(".weight") and f.get_slice(k).get_dtype() == "I8")
        for n in qnames:
            parent_name, attr = n.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            old = getattr(parent, attr)
            w_q, s_w = f.get_tensor(n + ".weight"), f.get_tensor(n + ".weight_scale")
            if not (type(old) is nn.Linear and old.bias is None and tuple(old.weight.shape) == tuple(w_q.shape)):
                raise SystemExit(f"{n}: unexpected module {type(old).__name__} {tuple(old.weight.shape)}")
            setattr(parent, attr, W8A8Linear(w_q, s_w, name=n))
            info["replaced"].append(n)
        quant_keys = {n + s for n in qnames for s in (".weight", ".weight_scale")}
        sd = model.state_dict()
        rest = {}
        for k in keys:
            if k in quant_keys:
                continue
            if k not in sd:
                info["unmatched"].append(k)
                continue
            t = f.get_tensor(k)
            info["other_tensors_identical_to_skeleton"] += bool(torch.equal(sd[k], t))
            rest[k] = t
        model.load_state_dict(rest, strict=False)
        info["other_tensors_loaded"] = len(rest)
    info["projection_types"] = dict(Counter(n.rsplit(".", 1)[1] for n in info["replaced"]))
    info["replaced"] = len(info["replaced"])
    return tok, model, info


GEMM = re.compile(r"gemm|gemv|xmma|cutlass|matmul", re.I)


def kernel_class(name):
    n = name.lower()
    if GEMM.search(n):
        if "_s8" in n or "imma" in n or "int8" in n or "i8i8" in n:
            return "int8_gemm"
        if "bf16" in n:
            return "bf16_gemm"
        if "sgemm" in n:
            return "fp32_gemm"
        return "other_gemm"
    return "non_gemm"


@torch.inference_mode()
def profile_step(model, w8a8, experts, **inputs):
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    for m in w8a8:
        m.reset_stats()
    for m in experts:
        reset_stats(m)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = model(**inputs, use_cache=True)
        torch.cuda.synchronize()
    ops = Counter(e.name for e in prof.events() if e.device_type == DeviceType.CPU and e.name in
                  ("aten::_int_mm", "aten::mm", "aten::bmm", "aten::addmm", "aten::linear", "aten::matmul",
                   "aten::cat", "aten::_scaled_dot_product_flash_attention",
                   "aten::_scaled_dot_product_efficient_attention", "aten::_scaled_dot_product_attention_math"))
    kern, us, cls_us, cls_n = Counter(), Counter(), Counter(), Counter()
    for e in prof.events():
        if e.device_type == DeviceType.CUDA:
            t = e.time_range.elapsed_us()
            kern[e.name] += 1
            us[e.name] += t
            cls_us[kernel_class(e.name)] += t
            cls_n[kernel_class(e.name)] += 1
    total = sum(us.values()) or 1
    st = aggregate(w8a8)
    return out, {
        "input_tokens": int(inputs["input_ids"].shape[1]),
        "aten_op_calls": dict(ops),
        "kernel_launches_by_class": dict(cls_n),
        "kernel_time_share_by_class": {k: round(v / total, 3) for k, v in cls_us.items()},
        "int8_gemm_kernels": {k[:150]: v for k, v in kern.items() if kernel_class(k) == "int8_gemm"},
        "bf16_gemm_kernels": {k[:150]: v for k, v in kern.items() if kernel_class(k) == "bf16_gemm"},
        "fp32_gemm_kernels": {k[:150]: v for k, v in kern.items() if kernel_class(k) == "fp32_gemm"},
        "gpu_kernel_time_ms": round(total / 1000, 3),
        "w8a8_projection_calls": st,
        "expert_calls_per_layer_min_max": [min(m.calls for m in experts), max(m.calls for m in experts)],
    }


def aggregate(w8a8):
    io = set()
    for m in w8a8:
        io |= m.stats["io"]
    return {"modules": len(w8a8),
            "modules_called": sum(m.stats["calls"] > 0 for m in w8a8),
            "modules_on_int_mm": sum(m.stats["int_mm_calls"] > 0 and m.stats["bf16_fallback_calls"] == 0 for m in w8a8),
            "int_mm_calls": sum(m.stats["int_mm_calls"] for m in w8a8),
            "bf16_fallback_calls": sum(m.stats["bf16_fallback_calls"] for m in w8a8),
            "padded_calls": sum(m.stats["padded_calls"] for m in w8a8),
            "real_rows": sum(m.stats["real_rows"] for m in w8a8),
            "padded_rows": sum(m.stats["padded_rows"] for m in w8a8),
            "calls_per_module_min_max": [min(m.stats["calls"] for m in w8a8), max(m.stats["calls"] for m in w8a8)],
            "io_dtypes(x_q, W, acc, s_x)": sorted(io)}


def memory_check(model, w8a8):
    torch.cuda.synchronize()
    lin_bf16 = [n for n, m in model.named_modules() if type(m) is nn.Linear and ".mlp.experts." not in n]
    return {"gpu_mem_allocated_GB": round(torch.cuda.memory_allocated() / 1e9, 3),
            "projection_weights": dict(Counter(f"{m.weight.dtype} on {m.weight.device.type}" for m in w8a8)),
            "projection_weight_GiB": round(sum(m.weight.numel() for m in w8a8) / 2**30, 3),
            "remaining_plain_linear_outside_experts": lin_bf16,
            "params": param_report(model)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w8a8", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--bf16", default="Qwen/Qwen3-4B", help="architecture skeleton; its projections are replaced")
    ap.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    ap.add_argument("--experts", default="checkpoints/original_stage2")
    ap.add_argument("--prompt", default="What is 17 * 23?")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/smoke/w8a8_int_mm_e2e")
    args = ap.parse_args()

    from importlib.metadata import version
    r = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": version("transformers"),
         "w8a8": args.w8a8, "skeleton": f"{args.bf16}@{args.revision}", "experts": args.experts,
         "prompt": args.prompt, "batch_size": 1, "thinking": False, "int_mm_min_rows": INT_MM_MIN_ROWS}

    t0 = time.time()
    tok, model, r["assembly"] = build_model(args)
    cfg = load_experts(model, args.experts)                 # raises on missing/unexpected expert keys
    model.to("cuda")
    experts = experts_to_bf16(model)
    w8a8 = [m for m in model.modules() if isinstance(m, W8A8Linear)]
    r["load_seconds"] = round(time.time() - t0, 1)
    state = torch.load(Path(args.experts) / "experts.pt", map_location="cpu", weights_only=True)
    msd = model.state_dict()
    r["expert_load_check"] = {"tensors": len(state), "expanded_layers": sum(isinstance(m, ExpandedMLP) for m in model.modules()),
                              "config_layers": len(cfg["layers"]),
                              "all_equal_to_file_after_bf16_cast": all(torch.equal(msd[k].cpu(), v.to(torch.bfloat16))
                                                                      for k, v in state.items())}
    del state, msd
    r["fallbacks"] = {m.name: m.fallback for m in w8a8 if m.fallback}
    r["memory_after_load"] = memory_check(model, w8a8)

    # --- prefill and one decode step, profiled separately ---------------------------------------
    enc = tok(build_prompt(tok, args.prompt, False), return_tensors="pt").to("cuda")
    with torch.inference_mode():          # warm-up (first calls choose kernels and allocate); not profiled
        w = model(**enc, use_cache=True)
        for _ in range(3):
            w = model(input_ids=w.logits[:, -1:].argmax(-1), past_key_values=w.past_key_values, use_cache=True)
        del w
    out, r["prefill"] = profile_step(model, w8a8, experts, **enc)
    nxt = out.logits[:, -1:].argmax(-1)
    _, r["decode_step"] = profile_step(model, w8a8, experts, input_ids=nxt, past_key_values=out.past_key_values)
    del out

    # --- short batch-1 generation with the KV cache ------------------------------------------------
    for m in w8a8:
        m.reset_stats()
    for m in experts:
        reset_stats(m)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    g = generate_batch(tok, model, [build_prompt(tok, args.prompt, False)], args.max_new_tokens,
                       SAMPLING["non_thinking"], seed=args.seed)[0]
    torch.cuda.synchronize()
    sec = time.time() - t0
    calls = [m.calls for m in experts]
    sel = torch.stack([m.sel_counts for m in experts]).sum(0).float()
    rows = aggregate(w8a8)["real_rows"] / len(w8a8)
    r["generation"] = {"generation_config_use_cache": model.generation_config.use_cache,
                       "rows_per_projection": rows,
                       # with a KV cache each projection sees the prompt once, then one row per new token
                       "kv_cache_used": rows == enc["input_ids"].shape[1] + g["num_tokens"] - 1,
                       "seconds": round(sec, 2),
                       "new_tokens": g["num_tokens"], "ms_per_token": round(1000 * sec / max(1, g["num_tokens"]), 1),
                       "truncated": g["truncated"], "boxed_answer": extract_answer(g["text"]),
                       "peak_gpu_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                       "w8a8_projection_calls": aggregate(w8a8), "output": g["text"]}
    r["expert_usage"] = {"layers_called": sum(c > 0 for c in calls), "calls_per_layer_min_max": [min(calls), max(calls)],
                         "selection_share_per_expert": [round(x, 3) for x in (sel / sel.sum()).tolist()],
                         "expert_param_dtypes": param_report(model)["experts"]["dtypes"],
                         "runtime_dtypes_experts": experts[0].dtypes}
    r["memory_after_generation"] = memory_check(model, w8a8)
    r["fallback_modules_after_generation"] = sorted(m.name for m in w8a8 if m.stats["bf16_fallback_calls"])

    print(json.dumps(r, indent=2, default=list))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke.json").write_text(json.dumps(r, indent=2, default=list))
    print(f"\nSaved {out_dir / 'smoke.json'}")


if __name__ == "__main__":
    main()
