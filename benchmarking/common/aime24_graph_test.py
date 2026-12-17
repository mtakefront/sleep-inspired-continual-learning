#!/usr/bin/env python3
"""
Do CUDA Graphs reduce real AIME24 answer time for C (BF16 + BF16 Sleep experts) and D (W8A8 INT8 +
the same BF16 experts)? Local test on one question per invocation; results in a separate directory.

Modes, same prompt/tokenizer/parser/no-thinking/greedy/batch 1/max_new_tokens as aime24_bench.py:
  1 dynamic        the current benchmark path: model.generate with the default dynamic KV cache
  2 static         ordinary execution, StaticCache sized prompt + max_new_tokens, greedy loop
  3 static_graph   the same StaticCache and loop; every single-token decode step is one CUDA graph
                   replay (captured once per configuration; capture time reported separately)
Modes 2 and 3 share the loop (eager prefill, argmax, stop at an EOS token or max_new_tokens), so they
differ only in eager forward vs graph replay. Timed runs have profiling off.

Separate check (not timed): experts active in eager and inside the graph (graph logits == eager
logits with experts on, != experts off; expert call/selection stats in eager), and for D the
profiler kernels of one graph replay (INT8 x INT8 -> INT32 GEMMs).

  python aime24_graph_test.py --experts checkpoints/original_stage2 --id 67
"""

import argparse
import copy
import gc
import json
import time
from collections import Counter
from pathlib import Path

import torch

import aime24_bench as ab
import w8a8_int_mm
from w8a8_int_mm_smoke_local import kernel_class


def reset(cache, n):
    for layer in cache.layers:
        layer.cumulative_length.fill_(n)


def record(ids, lat, gold, tok, eos, max_new, n_in):
    text = tok.decode(ids, skip_special_tokens=True)
    pred, boxed = ab.parse_answer(text)
    eos_end = bool(ids) and ids[-1] in eos
    return {"pred": pred, "gold": gold, "correct": pred == gold, "final_answer_extracted": pred is not None,
            "generated_tokens": len(ids), "hit_cap": len(ids) >= max_new and not eos_end, "ended_with_eos": eos_end,
            "repeat_period": ab.repeat_period(ids), "latency_s": round(lat, 3),
            "ms_per_token": round(1000 * lat / len(ids), 2), "tokens_per_s": round(len(ids) / lat, 3),
            "peak_vram_allocated_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "peak_vram_reserved_GB": round(torch.cuda.max_memory_reserved() / 1e9, 3),
            "prompt_tokens": n_in, "text": text, "token_ids": ids}


@torch.inference_mode()
def run_dynamic(model, enc, gcfg, seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    out = model.generate(**enc, generation_config=gcfg)
    torch.cuda.synchronize()
    return out[0, enc["input_ids"].shape[1]:].tolist(), time.perf_counter() - t


@torch.inference_mode()
def run_static(model, cache, enc, max_new, eos, step, seed):
    """Eager prefill into the static cache, then greedy decode with step(next_token) -> logits [1, V]."""
    torch.manual_seed(seed)
    reset(cache, 0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    logits = model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :]
    nxt = logits.argmax(-1, keepdim=True)
    ids = []
    while True:
        tid = int(nxt)                       # host check for the stopping rule (generate syncs per step too)
        ids.append(tid)
        if tid in eos or len(ids) >= max_new:
            break
        nxt = step(nxt).argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    return ids, time.perf_counter() - t


def capture_decode_step(model, cache, ids_buf, warmup=3):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            model(input_ids=ids_buf, past_key_values=cache, use_cache=True)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        logits_buf = model(input_ids=ids_buf, past_key_values=cache, use_cache=True).logits
    torch.cuda.synchronize()
    return g, logits_buf


@torch.inference_mode()
def check(cfg, model, experts, cache, enc, g, ids_buf, logits_buf, timed_cls):
    """Experts active (eager stats; graph == eager with experts, != without) and replay kernels."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    from bf16_smoke_test import NativeDtypeExperts, reset_stats
    from sleep_experts import ExpandedMLP
    P = enc["input_ids"].shape[1]
    reset(cache, 0)
    out = model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1)
    tok_in = out.logits[:, -1:].argmax(-1)
    mlps = [m for m in model.modules() if isinstance(m, ExpandedMLP)]

    def eager_step():
        reset(cache, P)
        return model(input_ids=tok_in, past_key_values=cache, use_cache=True).logits.float()

    on = eager_step()
    for m in mlps:
        m.experts_on = False
    off = eager_step()
    for m in mlps:
        m.experts_on = True
    reset(cache, P)
    ids_buf.copy_(tok_in)
    g.replay()
    graph = logits_buf.float().clone()
    for m in experts:                         # eager expert stats (stats class has a bincount, so eager only)
        m.__class__ = NativeDtypeExperts
        reset_stats(m)
    eager_step()
    sel = torch.stack([m.sel_counts for m in experts]).sum(0).tolist()
    r = {"experts_eager": {"layers_called": sum(m.calls == 1 for m in experts), "selections_per_expert": sel,
                           "output_rms": float((torch.stack([m.out_sq for m in experts]).sum()
                                                / (len(experts) * model.config.hidden_size)).sqrt()),
                           "runtime_dtypes": sorted(set(experts[0].dtypes.values()))},
         "graph_logits_equal_eager_experts_on": bool(torch.equal(graph, on)),
         "graph_vs_eager_experts_off_max_abs_diff": float((graph - off).abs().max()),
         "graph_vs_experts_off_argmax_same": bool(graph[:, -1].argmax(-1) == off[:, -1].argmax(-1))}
    for m in experts:
        m.__class__ = timed_cls
    reset(cache, P)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        g.replay()
        torch.cuda.synchronize()
    ev = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    r["graph_replay_kernels"] = {"total": len(ev), "by_class": dict(Counter(kernel_class(e.name) for e in ev)),
                                 "int8_gemm_kernels": dict(Counter(e.name[:110] for e in ev if kernel_class(e.name) == "int8_gemm"))}
    r["passed"] = (r["experts_eager"]["layers_called"] == len(experts) and r["experts_eager"]["output_rms"] > 0
                   and r["experts_eager"]["runtime_dtypes"] == ["torch.bfloat16"]
                   and r["graph_logits_equal_eager_experts_on"] and r["graph_vs_eager_experts_off_max_abs_diff"] > 0
                   and (r["graph_replay_kernels"]["by_class"].get("int8_gemm", 0) == 252 if cfg == "D"
                        else r["graph_replay_kernels"]["by_class"].get("int8_gemm", 0) == 0))
    return r


def first_div(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--configs", nargs="+", default=["C", "D"], choices=["C", "D"])
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    ap.add_argument("--w8a8", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--overnight", default="results/aime24_overnight_6144", help="mode-1 cross-check only")
    ap.add_argument("--out", default="results/aime24_graph_test")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoTokenizer, StaticCache
    mcfg = AutoConfig.from_pretrained(args.bf16, revision=args.revision)
    exp = ab.validate_experts(args.experts, mcfg.hidden_size, mcfg.num_hidden_layers)
    tok = AutoTokenizer.from_pretrained(args.bf16, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = {x["id"]: x for x in ab.load_questions("HuggingFaceH4/aime_2024", "train")}[args.id]
    enc = ab.encode(tok, q["problem"]).to("cuda")
    P = enc["input_ids"].shape[1]
    _, timed_cls = ab.bf16_expert_classes()
    out_dir = Path(args.out) / f"q{args.id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    R = {"question_id": args.id, "gold": q["gold"], "prompt_tokens": P, "max_new_tokens": args.max_new_tokens,
         "static_cache_len": P + args.max_new_tokens, "experts": {k: exp[k] for k in ("dir", "experts.pt_sha256")},
         "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "settings": "no-thinking, greedy, batch 1",
         "w8a8_int_mm.py_sha256": ab.sha256_file(Path(w8a8_int_mm.__file__)), "configs": {}}

    for cfg in args.configs:
        t0 = time.time()
        model, w8a8, experts, info = ab.build(cfg, args)      # experts in BF16 (NativeDtypeExperts)
        for m in experts:
            m.__class__ = timed_cls                             # the benchmark's timed expert path
            m.calls = 0
        C = {"load_s": round(time.time() - t0, 1), "build": {k: info[k] for k in ("w8a8_modules", "expert_layers",
                                                                                     "expert_param_dtypes", "w8a8_weight_dtypes")}}
        gcfg = copy.deepcopy(model.generation_config)
        gcfg.update(do_sample=False, temperature=None, top_p=None, top_k=None, min_p=None,
                    max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
        eos = set(gcfg.eos_token_id if isinstance(gcfg.eos_token_id, list) else [gcfg.eos_token_id])
        with torch.inference_mode():
            model.generate(**enc, generation_config=ab._with(gcfg, max_new_tokens=16))     # warm-up

        # mode 1: current benchmark path (dynamic cache), before any static cache or graph memory exists
        ids, lat = run_dynamic(model, enc, gcfg, args.seed)
        C["dynamic"] = record(ids, lat, q["gold"], tok, eos, args.max_new_tokens, P)
        print(f"[{cfg}] dynamic      {C['dynamic']['generated_tokens']} tok {lat:.1f} s pred {C['dynamic']['pred']}", flush=True)

        # mode 2: static cache, ordinary execution
        cache = StaticCache(config=model.config, max_cache_len=P + args.max_new_tokens)
        with torch.inference_mode():
            model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1)        # allocate + warm-up
            eager_step = lambda nxt: model(input_ids=nxt, past_key_values=cache, use_cache=True).logits[:, -1, :]
            run_static(model, cache, enc, 16, eos, eager_step, args.seed)                 # warm-up
        ids, lat = run_static(model, cache, enc, args.max_new_tokens, eos, eager_step, args.seed)
        C["static"] = record(ids, lat, q["gold"], tok, eos, args.max_new_tokens, P)
        print(f"[{cfg}] static       {C['static']['generated_tokens']} tok {lat:.1f} s pred {C['static']['pred']}", flush=True)

        # mode 3: CUDA graph of the decode step on the same static cache
        ids_buf = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        try:
            with torch.inference_mode():
                reset(cache, 0)
                model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                tc = time.perf_counter()
                g, logits_buf = capture_decode_step(model, cache, ids_buf)
                C["graph_capture_s"] = round(time.perf_counter() - tc, 3)
        except Exception as e:
            C["graph_capture_error"] = f"{type(e).__name__}: {e}"
            print(f"[{cfg}] CAPTURE FAILED: {C['graph_capture_error']}", flush=True)
            R["configs"][cfg] = C
            break

        def graph_step(nxt):
            ids_buf.copy_(nxt)
            g.replay()
            return logits_buf[:, -1, :]

        with torch.inference_mode():
            run_static(model, cache, enc, 16, eos, graph_step, args.seed)                 # warm-up
        ids, lat = run_static(model, cache, enc, args.max_new_tokens, eos, graph_step, args.seed)
        C["static_graph"] = record(ids, lat, q["gold"], tok, eos, args.max_new_tokens, P)
        print(f"[{cfg}] static_graph {C['static_graph']['generated_tokens']} tok {lat:.1f} s pred {C['static_graph']['pred']}"
              f" (capture {C['graph_capture_s']} s)", flush=True)

        # separate, untimed check
        C["check"] = check(cfg, model, experts, cache, enc, g, ids_buf, logits_buf, timed_cls)
        print(f"[{cfg}] check {'PASSED' if C['check']['passed'] else 'FAILED'}", flush=True)

        d, s, gr = C["dynamic"], C["static"], C["static_graph"]
        C["static_vs_graph"] = {"identical_tokens": s["token_ids"] == gr["token_ids"],
                                "speedup": round(s["latency_s"] / gr["latency_s"], 2)}
        C["dynamic_vs_static"] = {"identical_tokens": d["token_ids"] == s["token_ids"],
                                  "first_divergent_token": first_div(d["token_ids"], s["token_ids"]),
                                  "same_answer": d["pred"] == s["pred"],
                                  "generated_tokens": [d["generated_tokens"], s["generated_tokens"]]}
        C["dynamic_vs_graph_speedup"] = round(d["latency_s"] / gr["latency_s"], 2)
        runs = list(Path(args.overnight, "runs").glob(f"{cfg}-*"))
        if runs:
            prev = ab.read_jsonl(runs[0] / "generations.jsonl").get(args.id)
            C["dynamic_matches_overnight_run"] = None if prev is None else prev["token_ids"] == d["token_ids"]
        R["configs"][cfg] = C
        del g, logits_buf, cache, model, w8a8, experts
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "results.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    keys = ["pred", "correct", "final_answer_extracted", "generated_tokens", "hit_cap", "repeat_period", "latency_s",
            "ms_per_token", "peak_vram_allocated_GB"]
    lines = [f"# CUDA Graph test, AIME24 id {args.id} (gold {q['gold']}), {R['prompt_tokens']} prompt tokens, "
             f"max_new_tokens {args.max_new_tokens}, static cache {R['static_cache_len']}", "",
             "| config | mode | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 2)]
    for cfg, C in R["configs"].items():
        for mode in ("dynamic", "static", "static_graph"):
            if mode in C:
                lines.append(f"| {cfg} | {mode} | " + " | ".join(str(C[mode][k]) for k in keys) + " |")
    lines.append("")
    for cfg, C in R["configs"].items():
        lines.append(f"- {cfg}: " + json.dumps({k: C.get(k) for k in ("graph_capture_s", "graph_capture_error", "static_vs_graph",
                                                                        "dynamic_vs_static", "dynamic_vs_graph_speedup",
                                                                        "dynamic_matches_overnight_run")}))
        if "check" in C:
            lines.append(f"  - check: " + json.dumps(C["check"]))
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
