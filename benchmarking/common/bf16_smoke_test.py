#!/usr/bin/env python3
"""
Phase 3 smoke test: Qwen3-4B + trained Sleep experts, backbone and experts in BF16.

A functional check, not a benchmark. It
  1. loads Qwen3-4B in BF16 and the experts with sleep_experts.load_experts (which
     fails on missing/unexpected expert keys), then compares every loaded expert
     tensor with the file;
  2. runs one prompt three ways (experts off, original FP32 experts, BF16 experts)
     and compares the logits;
  3. generates for 1-2 AIME 2024 problems with BF16 experts, counting expert calls
     and recording the dtypes seen at runtime.

sleep_experts.py is not modified. Its LowRankExperts.forward always upcasts to
float32 (x.float()), so for the BF16 run each experts module is switched to a
subclass whose forward is the same computation in the parameters' dtype.

Example:
  python bf16_smoke_test.py --experts checkpoints/original_stage2 --limit 2 --max-new-tokens 4096
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from aime24_eval import (SAMPLING, build_prompt, extract_answer, generate_batch, is_correct,
                         load_model, load_problems)
from sleep_experts import ExpandedMLP, LowRankExperts, experts_off, load_experts


class NativeDtypeExperts(LowRankExperts):
    """LowRankExperts.forward without the float32 upcast (inference only).
    Also records runtime dtypes, call counts, expert selections and output size."""

    def forward(self, x):
        if self.random_extra:
            raise RuntimeError("random_extra is a Stage 2 training feature")
        xc = x.to(self.A.dtype)
        probs = self.router(xc).softmax(-1)
        if self.top_k < self.num_experts:
            top_v, top_i = probs.topk(self.top_k, dim=-1)
            gates = torch.zeros_like(probs).scatter(-1, top_i, top_v / top_v.sum(-1, keepdim=True))
            self.sel_counts += torch.bincount(top_i.reshape(-1), minlength=self.num_experts)
        else:
            gates = probs
        h = F.silu(torch.einsum("...d,edr->...er", xc, self.A))
        out = torch.einsum("...er,erd->...d", gates.unsqueeze(-1) * h, self.B) * self.scale
        self.calls += 1
        self.out_sq += out.float().pow(2).sum()
        self.dtypes = {"input": str(x.dtype), "compute": str(xc.dtype), "router_probs": str(probs.dtype),
                       "expert_hidden": str(h.dtype), "output": str(out.dtype)}
        return out.to(x.dtype)


def reset_stats(m):
    m.calls = 0
    m.sel_counts = torch.zeros(m.num_experts, dtype=torch.long, device=m.A.device)
    m.out_sq = torch.zeros((), device=m.A.device)
    m.dtypes = None


def experts_to_bf16(model):
    mods = [m for m in model.modules() if isinstance(m, LowRankExperts)]
    for m in mods:
        m.to(torch.bfloat16)
        m.__class__ = NativeDtypeExperts
        reset_stats(m)
    return mods


def param_report(model):
    """Parameter count and bytes per dtype, split into backbone and experts."""
    rep = {part: {"dtypes": Counter(), "bytes": 0} for part in ("backbone", "experts")}
    for name, p in model.named_parameters():
        part = "experts" if ".mlp.experts." in name else "backbone"
        rep[part]["dtypes"][str(p.dtype)] += p.numel()
        rep[part]["bytes"] += p.numel() * p.element_size()
    for r in rep.values():
        r["dtypes"] = dict(r["dtypes"])
        r["MB"] = round(r.pop("bytes") / 2**20, 1)
    return rep


@torch.inference_mode()
def prompt_logits(model, enc):
    out = model(**enc).logits
    return out[0].float(), str(out.dtype)


def compare(a, b):
    d = (a - b).abs()
    return {"max_abs_diff": round(d.max().item(), 4), "mean_abs_diff": round(d.mean().item(), 5),
            "argmax_agreement": round((a.argmax(-1) == b.argmax(-1)).float().mean().item(), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--experts", default="checkpoints/original_stage2")
    ap.add_argument("--dataset", default="HuggingFaceH4/aime_2024")
    ap.add_argument("--limit", type=int, default=2, help="problems to generate for")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/smoke/bf16_original_stage2")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit(f"{torch.cuda.get_device_name(0)} has no BF16 support.")
    import transformers

    thinking = not args.no_thinking
    sampling = SAMPLING["thinking" if thinking else "non_thinking"]
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "torch_cuda": torch.version.cuda, "transformers": transformers.__version__,
              "model": args.model, "experts": args.experts, "thinking": thinking, "sampling": sampling,
              "max_new_tokens": args.max_new_tokens, "seed": args.seed}
    print(json.dumps(report, indent=2), flush=True)

    # --- 1. Load backbone (BF16) and experts; check the weights against the file -------------
    t0 = time.time()
    tok, model = load_model(args.model, torch.bfloat16)
    cfg = load_experts(model, args.experts)       # raises on missing/unexpected expert keys
    model.eval()
    report["load_seconds"] = round(time.time() - t0, 1)
    report["expert_config"] = cfg

    state = torch.load(Path(args.experts) / "experts.pt", map_location="cpu", weights_only=True)
    msd = model.state_dict()
    model_keys = {k for k in msd if ".mlp.experts." in k}
    mismatched = [k for k, v in state.items() if k not in msd or not torch.equal(msd[k].cpu(), v)]
    expanded = [m for m in model.modules() if isinstance(m, ExpandedMLP)]
    report["load_check"] = {
        "file_tensors": len(state), "model_expert_tensors": len(model_keys),
        "same_keys": set(state) == model_keys, "mismatched_tensors": mismatched[:5],
        "file_dtypes": dict(Counter(str(v.dtype) for v in state.values())),
        "file_params_M": round(sum(v.numel() for v in state.values()) / 1e6, 2),
        "mean_abs_B": round(torch.stack([v.abs().mean() for k, v in state.items() if k.endswith(".B")]).mean().item(), 6),
        "expanded_layers": len(expanded), "experts_on_all": all(m.experts_on for m in expanded),
    }
    del state, msd
    report["params_before_cast"] = param_report(model)

    # --- 2. Logits on one prompt: experts off / FP32 experts / BF16 experts ------------------
    problems = load_problems(args.dataset, "train", args.limit)
    prompts = [build_prompt(tok, p["problem"], thinking) for p in problems]
    enc = tok(prompts[0], return_tensors="pt").to("cuda")
    with experts_off(model):
        l_off, _ = prompt_logits(model, enc)
    l_fp32, _ = prompt_logits(model, enc)
    experts = experts_to_bf16(model)
    l_bf16, logits_dtype = prompt_logits(model, enc)
    report["logits_check"] = {"prompt_tokens": enc["input_ids"].shape[1], "logits_dtype": logits_dtype,
                              "bf16_experts_vs_fp32_experts": compare(l_bf16, l_fp32),
                              "bf16_experts_vs_experts_off": compare(l_bf16, l_off),
                              "fp32_experts_vs_experts_off": compare(l_fp32, l_off)}
    del l_off, l_fp32, l_bf16
    torch.cuda.empty_cache()

    report["params_after_cast"] = param_report(model)
    not_bf16 = [n for n, p in model.named_parameters() if p.dtype != torch.bfloat16]
    report["params_not_bf16"] = not_bf16[:10]

    # --- 3. Generate with BF16 experts; count expert calls, record runtime dtypes ------------
    for m in experts:
        reset_stats(m)
    mlps = [m.mlp for m in expanded]
    mlp_dtypes = set()

    def mlp_hook(mod, inp, out):
        mod._sq += out.float().pow(2).sum()
        mlp_dtypes.add(str(out.dtype))

    for m in mlps:
        m._sq = torch.zeros((), device="cuda")
    hooks = [m.register_forward_hook(mlp_hook) for m in mlps]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    outs = generate_batch(tok, model, prompts, args.max_new_tokens, sampling, seed=args.seed)
    torch.cuda.synchronize()
    gen_s = time.time() - t0
    for h in hooks:
        h.remove()

    calls = [m.calls for m in experts]
    sel = torch.stack([m.sel_counts for m in experts]).sum(0).float()
    ratio = [(e.out_sq / m._sq).sqrt().item() for e, m in zip(experts, mlps)]
    new_tokens = sum(o["num_tokens"] for o in outs)
    report["generation"] = {
        "batch_size": len(prompts), "seconds": round(gen_s, 1), "new_tokens": new_tokens,
        "tokens_per_s": round(new_tokens / gen_s, 1),
        "peak_gpu_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "model_footprint_GB": round(sum(t.numel() * t.element_size() for t in
                                        [*model.parameters(), *model.buffers()]) / 1e9, 2),
    }
    report["expert_usage"] = {
        "layers_called": sum(c > 0 for c in calls), "calls_per_layer_min_max": [min(calls), max(calls)],
        "selection_share_per_expert": [round(x, 3) for x in (sel / sel.sum()).tolist()],
        "expert_to_mlp_output_norm_ratio_mean_min_max":
            [round(sum(ratio) / len(ratio), 4), round(min(ratio), 4), round(max(ratio), 4)],
        "runtime_dtypes_experts": experts[0].dtypes, "runtime_dtypes_mlp": sorted(mlp_dtypes),
    }
    report["samples"] = []
    for p, o in zip(problems, outs):
        pred = extract_answer(o["text"])
        report["samples"].append({"id": p["id"], "gold": p["answer"], "pred": pred,
                                  "correct": is_correct(pred, p["answer"]), "num_tokens": o["num_tokens"],
                                  "truncated": o["truncated"], "output": o["text"]})

    printable = {k: v for k, v in report.items() if k != "samples"}
    print(json.dumps(printable, indent=2))
    for s in report["samples"]:
        print(f"\n=== problem {s['id']} | gold {s['gold']} | pred {s['pred']} | correct {s['correct']} | "
              f"{s['num_tokens']} tokens | truncated {s['truncated']}")
        print("--- first 600 chars ---\n" + s["output"][:600])
        print("--- last 600 chars ---\n" + s["output"][-600:])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_dir / 'smoke.json'}")


if __name__ == "__main__":
    main()
