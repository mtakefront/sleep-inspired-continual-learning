#!/usr/bin/env python3
"""
AIME24 benchmark, configurations A-D, with a static KV cache (prompt + max_new_tokens) and the
single-token decode step replayed as a CUDA graph (aime24_graph_test.run_static / capture_decode_step).
Same prompt, tokenizer, parser, no-thinking, greedy, batch 1 as aime24_bench.py; results go to
their own run directories (fingerprint includes the cache mode and graph code), one JSONL record per
question as soon as it finishes, question-major order (A, B, C, D on a question, then the next).

Before the first timed question of a configuration (once per run directory):
  full-generation validation on question --validate-id: eager static and graph generations must give
  identical tokens and an extracted answer; plus the replay check below.
Before every timed question (untimed, profiler allowed): the freshly captured graph's logits equal
eager logits for one decode step; C/D: they differ with experts off; B/D: one replay runs 252 INT8
GEMM kernels (A/C: none). Timed generation runs with the profiler off.

  python aime24_graph_bench.py --experts checkpoints/original_stage2 --ids 80 63 60 83 68 67
"""

import argparse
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

import torch

import aime24_bench as ab
import aime24_graph_test as gt
from w8a8_int_mm_smoke_local import kernel_class

GRAPH_VERSION = 1
PROFILE_ATTEMPTS = 3          # replay check: fresh profiler captures until the INT8 GEMM count is as expected
PROFILE_PAD_S = 0.25          # idle seconds inside the profiling window before the replay and after its sync
CFG_NAMES = {"A": "BF16", "B": "W8A8", "C": "BF16+experts", "D": "W8A8+experts"}


@torch.inference_mode()
def replay_check(cfg, model, experts, cache, enc, g, ids_buf, logits_buf, timed_cls, expert_stats=False):
    from sleep_experts import ExpandedMLP
    P = enc["input_ids"].shape[1]
    gt.reset(cache, 0)
    tok_in = model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1:].argmax(-1)

    def eager_step():
        gt.reset(cache, P)
        return model(input_ids=tok_in, past_key_values=cache, use_cache=True).logits.float()

    on = eager_step()
    gt.reset(cache, P)
    ids_buf.copy_(tok_in)
    g.replay()
    graph = logits_buf.float().clone()
    r = {"graph_logits_equal_eager": bool(torch.equal(graph, on))}
    ok = r["graph_logits_equal_eager"]
    if experts:
        mlps = [m for m in model.modules() if isinstance(m, ExpandedMLP)]
        for m in mlps:
            m.experts_on = False
        off = eager_step()
        for m in mlps:
            m.experts_on = True
        r["graph_vs_experts_off_max_abs_logit_diff"] = float((graph - off).abs().max())
        ok &= r["graph_vs_experts_off_max_abs_logit_diff"] > 0
        if expert_stats:
            from bf16_smoke_test import NativeDtypeExperts, reset_stats
            for m in experts:
                m.__class__ = NativeDtypeExperts
                reset_stats(m)
            eager_step()
            r["experts_eager"] = {"layers_called": sum(m.calls == 1 for m in experts),
                                  "selections_per_expert": torch.stack([m.sel_counts for m in experts]).sum(0).tolist(),
                                  "output_rms": float((torch.stack([m.out_sq for m in experts]).sum()
                                                       / (len(experts) * model.config.hidden_size)).sqrt()),
                                  "runtime_dtypes": sorted(set(experts[0].dtypes.values()))}
            for m in experts:
                m.__class__ = timed_cls
            e = r["experts_eager"]
            ok &= e["layers_called"] == len(experts) and e["output_rms"] > 0 and e["runtime_dtypes"] == ["torch.bfloat16"]
    expected = ab.N_PROJ if ab.CONFIGS[cfg]["w8a8"] else 0
    attempts = []
    for k in range(PROFILE_ATTEMPTS):              # fresh profiler capture per attempt, same graph
        a, ev = profile_replay(g, cache, P)
        a["attempt"] = k + 1
        attempts.append(a)
        if a["by_class"].get("int8_gemm", 0) == expected:
            break
    r["replay_kernels"] = {"total": a["total"], "by_class": a["by_class"],
                           "int8_gemm_names": sorted({e.name[:110] for e in ev if kernel_class(e.name) == "int8_gemm"})}
    if len(attempts) == 1:                         # no anomaly: keep only the counts
        attempts[0].pop("kernels")
    r["profile_attempts"] = attempts
    ok &= a["by_class"].get("int8_gemm", 0) == expected
    r["passed"] = bool(ok)
    return r


def profile_replay(g, cache, P):
    """One profiler capture of one graph replay. CUDA is synchronized before the window opens and inside it
    after the replay; idle margins inside the window keep kernels near its edges from being cut off. Returns
    counts, GPU-vs-CPU timing offsets (same profiler time base, ms) and the ordered kernel list."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    gt.reset(cache, P)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        time.sleep(PROFILE_PAD_S)
        g.replay()
        torch.cuda.synchronize()
        time.sleep(PROFILE_PAD_S)
    evs = prof.events()
    ev = sorted((e for e in evs if e.device_type == DeviceType.CUDA), key=lambda e: e.time_range.start)
    launch = [e for e in evs if e.device_type == DeviceType.CPU and e.name == "cudaGraphLaunch"]
    sync = sorted((e for e in evs if e.device_type == DeviceType.CPU and e.name == "cudaDeviceSynchronize"
                   and launch and e.time_range.start >= launch[0].time_range.start), key=lambda e: e.time_range.start)
    a = {"total": len(ev), "by_class": dict(Counter(kernel_class(e.name) for e in ev))}
    if ev and launch and sync:                     # sync[0]: the explicit synchronize right after the replay
        a.update(gpu_span_ms=round((ev[-1].time_range.end - ev[0].time_range.start) / 1e3, 3),
                 first_kernel_after_launch_ms=round((ev[0].time_range.start - launch[0].time_range.start) / 1e3, 3),
                 sync_end_after_last_kernel_ms=round((sync[0].time_range.end - ev[-1].time_range.end) / 1e3, 3))
    a["kernels"] = [(e.name[:110], e.time_range.start, e.time_range.end) for e in ev]
    return a, ev


def setup_graph(model, enc, max_new):
    from transformers import StaticCache
    P = enc["input_ids"].shape[1]
    cache = StaticCache(config=model.config, max_cache_len=P + max_new)
    ids_buf = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    with torch.inference_mode():
        model(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1)      # allocate the cache
        torch.cuda.synchronize()
        t = time.perf_counter()
        g, logits_buf = gt.capture_decode_step(model, cache, ids_buf)
        cap_s = time.perf_counter() - t

    def graph_step(nxt):
        ids_buf.copy_(nxt)
        g.replay()
        return logits_buf[:, -1, :]

    return cache, ids_buf, g, logits_buf, graph_step, cap_s


def validate(cfg, model, experts, tok, q, max_new, eos, seed, timed_cls):
    """Full generation with eager static vs graph on one question: identical tokens + answer extracted."""
    enc = ab.encode(tok, q["problem"]).to("cuda")
    cache, ids_buf, g, logits_buf, graph_step, cap_s = setup_graph(model, enc, max_new)
    eager_step = lambda nxt: model(input_ids=nxt, past_key_values=cache, use_cache=True).logits[:, -1, :]
    ids_e, lat_e = gt.run_static(model, cache, enc, max_new, eos, eager_step, seed)
    ids_g, lat_g = gt.run_static(model, cache, enc, max_new, eos, graph_step, seed)
    pred, _ = ab.parse_answer(tok.decode(ids_g, skip_special_tokens=True))
    r = {"question_id": q["id"], "eager_static_tokens": len(ids_e), "graph_tokens": len(ids_g),
         "identical_tokens": ids_e == ids_g, "pred": pred, "gold": q["gold"], "answer_extracted": pred is not None,
         "eager_static_s": round(lat_e, 2), "graph_s": round(lat_g, 2), "graph_capture_s": round(cap_s, 3),
         "replay_check": replay_check(cfg, model, experts, cache, enc, g, ids_buf, logits_buf, timed_cls, expert_stats=True)}
    r["passed"] = r["identical_tokens"] and r["answer_extracted"] and r["replay_check"]["passed"]
    del g, logits_buf, cache
    gc.collect()
    torch.cuda.empty_cache()
    return r


def run_one(cfg, args, tok, q, qval, rdir, fp):
    rdir.mkdir(parents=True, exist_ok=True)
    meta_p, ver_p, gen_p = rdir / "meta.json", rdir / "verification.json", rdir / "generations.jsonl"
    if meta_p.exists() and json.loads(meta_p.read_text(encoding="utf-8"))["fingerprint"] != json.loads(ab.jdump(fp)):
        raise SystemExit(f"{rdir}: meta.json fingerprint differs; not touching it")
    if q["id"] in ab.read_jsonl(gen_p):
        print(f"[{cfg}] id {q['id']}: already done", flush=True)
        return
    t0 = time.time()
    model, w8a8, experts, info = ab.build(cfg, args)
    _, timed_cls = ab.bf16_expert_classes()
    for m in experts:
        m.__class__ = timed_cls
        m.calls = 0
    if not meta_p.exists():
        meta_p.write_text(json.dumps({"fingerprint": json.loads(ab.jdump(fp)), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "experts_dir": args.experts if ab.CONFIGS[cfg]["experts"] else None, "load": info},
                                     indent=2), encoding="utf-8")
    gcfg = model.generation_config
    eos = set(gcfg.eos_token_id if isinstance(gcfg.eos_token_id, list) else [gcfg.eos_token_id])
    print(f"[{cfg}] id {q['id']}: loaded in {time.time() - t0:.0f} s", flush=True)

    if not (ver_p.exists() and json.loads(ver_p.read_text(encoding="utf-8")).get("passed")):
        v = validate(cfg, model, experts, tok, qval, args.max_new_tokens, eos, args.seed, timed_cls)
        ver_p.write_text(json.dumps(v, indent=2), encoding="utf-8")
        print(f"[{cfg}] validation on id {qval['id']}: {'PASSED' if v['passed'] else 'FAILED'} "
              f"(eager {v['eager_static_tokens']} tok, graph {v['graph_tokens']} tok, identical {v['identical_tokens']}, "
              f"pred {v['pred']}, replay check {v['replay_check']['passed']})", flush=True)
        if not v["passed"]:
            raise SystemExit(f"{cfg}: validation failed, see {ver_p}")

    enc = ab.encode(tok, q["problem"]).to("cuda")
    n_in = enc["input_ids"].shape[1]
    cache, ids_buf, g, logits_buf, graph_step, cap_s = setup_graph(model, enc, args.max_new_tokens)
    chk = replay_check(cfg, model, experts, cache, enc, g, ids_buf, logits_buf, timed_cls)       # untimed
    if not chk["passed"]:
        raise SystemExit(f"{cfg} id {q['id']}: replay check failed {chk}")
    gt.run_static(model, cache, enc, 16, eos, graph_step, args.seed)                                # warm-up
    ids, lat = gt.run_static(model, cache, enc, args.max_new_tokens, eos, graph_step, args.seed)   # timed, profiler off
    rec = {"id": q["id"], "index": q["index"], **gt.record(ids, lat, q["gold"], tok, eos, args.max_new_tokens, n_in),
           "prompt_sha256": hashlib.sha256(str(enc["input_ids"][0].tolist()).encode()).hexdigest(),
           "static_cache_len": n_in + args.max_new_tokens, "graph_capture_s": round(cap_s, 3),
           "replay_int8_gemm_kernels": chk["replay_kernels"]["by_class"].get("int8_gemm", 0),
           "replay_kernels_total": chk["replay_kernels"]["total"], "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if ab.CONFIGS[cfg]["w8a8"]:
        rec["int8_check"] = rec["replay_int8_gemm_kernels"] == ab.N_PROJ
    if experts:
        rec["experts_check"] = chk["graph_vs_experts_off_max_abs_logit_diff"] > 0
        rec["graph_vs_experts_off_max_abs_logit_diff"] = chk["graph_vs_experts_off_max_abs_logit_diff"]
    with open(gen_p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(f"[{cfg}] id {q['id']}: pred {rec['pred']} gold {q['gold']} {'OK' if rec['correct'] else '--'} | "
          f"{rec['generated_tokens']} tok{' CAP' if rec['hit_cap'] else ''}"
          f"{' LOOP(' + str(rec['repeat_period']) + ')' if rec['repeat_period'] else ''} | {lat:.1f} s, "
          f"{rec['ms_per_token']} ms/tok, {rec['peak_vram_allocated_GB']} GB | capture {rec['graph_capture_s']} s", flush=True)
    del g, logits_buf, cache, model, w8a8, experts
    gc.collect()
    torch.cuda.empty_cache()


def vs_dynamic(args, rdirs, ids, label):
    """Graph run vs the earlier dynamic-cache run (full inference path change: cache mode + execution)."""
    rows, agg = [], {}
    for c, d in rdirs.items():
        prev = list(Path(args.overnight, "runs").glob(f"{c}-*"))
        dyn = ab.read_jsonl(prev[0] / "generations.jsonl") if prev else {}
        gra = ab.read_jsonl(d / "generations.jsonl")
        pairs = [(i, dyn[i], gra[i]) for i in ids if i in dyn and i in gra]
        for i, a, b in pairs:
            rows.append(f"| {i} | {c} | {a['pred']} {'OK' if a['correct'] else 'x'} | {b['pred']} {'OK' if b['correct'] else 'x'} | "
                        f"{'CHANGED' if a['pred'] != b['pred'] else 'same'} | {a['generated_tokens']} -> {b['generated_tokens']} | "
                        f"{a['latency_s']:.1f} -> {b['latency_s']:.1f} | "
                        f"{1000 * a['latency_s'] / a['generated_tokens']:.1f} -> {b['ms_per_token']} |")
        if pairs:
            la, lb = sum(a["latency_s"] for _, a, _ in pairs), sum(b["latency_s"] for _, _, b in pairs)
            ta, tb = sum(a["generated_tokens"] for _, a, _ in pairs), sum(b["generated_tokens"] for _, _, b in pairs)
            agg[c] = {"questions": len(pairs), "correct_dynamic": sum(a["correct"] for _, a, _ in pairs),
                      "correct_graph": sum(b["correct"] for _, _, b in pairs),
                      "changed_answers": sum(a["pred"] != b["pred"] for _, a, b in pairs),
                      "changed_token_counts": sum(a["generated_tokens"] != b["generated_tokens"] for _, a, b in pairs),
                      "tokens_dynamic_graph": [ta, tb], "answer_time_s_dynamic_graph": [round(la, 1), round(lb, 1)],
                      "ms_per_token_dynamic_graph": [round(1000 * la / ta, 1), round(1000 * lb / tb, 1)],
                      "answer_time_speedup": round(la / lb, 2)}
    md = [f"# Full inference path change: dynamic KV cache + eager (overnight run) -> static KV cache + CUDA Graph",
          "", "Both the cache mode and the execution changed, so answer/token differences are not attributable to "
              "CUDA Graphs alone.", "", "| config | " + " | ".join(next(iter(agg.values()), {}).keys()) + " |",
          "|" + "---|" * (len(next(iter(agg.values()), {})) + 1)]
    md += [f"| {c} {CFG_NAMES[c]} | " + " | ".join(str(x) for x in v.values()) + " |" for c, v in agg.items()]
    md += ["", "| id | config | dynamic answer | graph answer | answer | tokens | answer time s | ms/token |",
           "|---|---|---|---|---|---|---|---|"] + rows
    rep = Path(args.out) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{label}_vs_dynamic.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (rep / f"{label}_vs_dynamic.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print("\n".join(md), flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--configs", nargs="+", default=list("ABCD"), choices=list("ABCD"))
    ap.add_argument("--ids", nargs="+", type=int, required=True)
    ap.add_argument("--validate-id", type=int, default=67)
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    ap.add_argument("--w8a8", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--dataset", default="HuggingFaceH4/aime_2024")
    ap.add_argument("--split", default="train")
    ap.add_argument("--overnight", default="results/aime24_overnight_6144")
    ap.add_argument("--out", default="results/aime24_graph_6144")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoTokenizer
    mcfg = AutoConfig.from_pretrained(args.bf16, revision=args.revision)
    exp_summary = ab.validate_experts(args.experts, mcfg.hidden_size, mcfg.num_hidden_layers)
    tok = AutoTokenizer.from_pretrained(args.bf16, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    allq = ab.load_questions(args.dataset, args.split)
    by_id = {q["id"]: q for q in allq}
    questions = [by_id[i] for i in args.ids]
    env = {"gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
           "platform": platform.system(), "cuda": torch.version.cuda, "torch": torch.__version__,
           "transformers": version("transformers")}
    inputs = {"dataset": args.dataset, "split": args.split,
              "dataset_sha256": ab.sha256_text(ab.jdump([(q["id"], q["problem"], q["gold"]) for q in allq])),
              "instruction": ab.INSTRUCTION, "parser": ab.BOXED, "chat_template_sha256": ab.sha256_text(tok.chat_template or ""),
              "tokenizer_vocab": len(tok)}
    if any(ab.CONFIGS[c]["w8a8"] for c in args.configs):
        args._w8a8_sha = ab.sha256_file(Path(args.w8a8) / "model.safetensors")
    graph_src = "".join(inspect.getsource(f) for f in (gt.reset, gt.run_static, gt.capture_decode_step, setup_graph))
    fps, rdirs = {}, {}
    for c in args.configs:
        fp = ab.fingerprint(c, args, exp_summary, env, inputs)
        fp["settings"].update(kv_cache="static, prompt + max_new_tokens", execution="cuda_graph_decode_step")
        fp["graph"] = {"version": GRAPH_VERSION, "code_sha256": ab.sha256_text(graph_src)}
        fps[c], rdirs[c] = fp, ab.run_dir_for(c, fp, args)
    exp_tag = f"{Path(args.experts).resolve().name}-{exp_summary['experts.pt_sha256'][:8]}"
    gpu_tag = re.sub(r"[^A-Za-z0-9]+", "", env["gpu"].replace("NVIDIA", ""))[:24]
    label = f"graph_{exp_tag}_{gpu_tag}_ids{'-'.join(map(str, args.ids))}_{args.max_new_tokens}"

    if not args.report_only:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        for q in questions:
            for c in args.configs:
                try:
                    run_one(c, args, tok, q, by_id[args.validate_id], rdirs[c], fps[c])
                except Exception:
                    print(f"[{c}] id {q['id']}: ERROR", flush=True)
                    traceback.print_exc()
                    gc.collect()
                    torch.cuda.empty_cache()
            done = [x for x in questions if all(x["id"] in ab.read_jsonl(rdirs[c] / "generations.jsonl") for c in args.configs)]
            print(f"=== question {q['id']} {'complete in all configurations' if q in done else 'INCOMPLETE'}; "
                  f"{len(done)}/{len(questions)} questions complete", flush=True)
            if q in done:
                ab.report(args, rdirs, done, len(allq), label)
                vs_dynamic(args, rdirs, [x["id"] for x in done], label)
    else:
        done = [x for x in questions if all(x["id"] in ab.read_jsonl(rdirs[c] / "generations.jsonl") for c in args.configs)]
        ab.report(args, rdirs, done, len(allq), label)
        vs_dynamic(args, rdirs, [x["id"] for x in done], label)


if __name__ == "__main__":
    main()
