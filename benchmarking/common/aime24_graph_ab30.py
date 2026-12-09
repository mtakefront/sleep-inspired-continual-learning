#!/usr/bin/env python3
"""
All 30 AIME24 questions, configurations A (BF16) and B (W8A8 INT8), no Sleep experts, with the CUDA Graph
benchmark settings of aime24_graph_bench.py (static KV cache = prompt + 6144, no-thinking, greedy, batch 1).
Each (question, configuration) runs through aime24_graph_bench.run_one: same code path, full-generation
validation once per run directory, untimed replay check before every timed question (B: 252 INT8 GEMM
kernels in one replay), timed generation with the profiler off, one record saved per question at once.

Three fixed groups of 10 in dataset order; per group: A on the 10 questions, then B on the same 10, then
the group's A-vs-B report and the cumulative report (questions completed by both) are written.

Records from an earlier run (--reuse-from) are copied in only if that run directory's fingerprint equals
the current one and the question's prompt tokens and static cache length match.

  python aime24_graph_ab30.py
"""

import argparse
import gc
import hashlib
import inspect
import json
import os
import platform
import shutil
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

CONFIGS = ["A", "B"]
NAMES = {"A": "BF16", "B": "W8A8 INT8"}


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
    for c in CONFIGS:                                   # built exactly as in aime24_graph_bench.main
        fp = ab.fingerprint(c, args, None, env, inputs)
        fp["settings"].update(kv_cache="static, prompt + max_new_tokens", execution="cuda_graph_decode_step")
        fp["graph"] = {"version": gb.GRAPH_VERSION, "code_sha256": ab.sha256_text(graph_src)}
        fps[c], rdirs[c] = fp, ab.run_dir_for(c, fp, args)
    return fps, rdirs


def import_prior(args, tok, questions, fps, rdirs):
    """Copy matching records (and the passed validation) from the earlier run; returns a log of decisions."""
    log = []
    for c in CONFIGS:
        prior = Path(args.reuse_from) / "runs" / rdirs[c].name
        if not (prior / "meta.json").exists():
            log.append(f"{c}: no prior run directory with the current fingerprint ({prior})")
            continue
        if json.loads((prior / "meta.json").read_text(encoding="utf-8"))["fingerprint"] != json.loads(ab.jdump(fps[c])):
            log.append(f"{c}: prior meta.json fingerprint differs; nothing reused")
            continue
        rdirs[c].mkdir(parents=True, exist_ok=True)
        if not (rdirs[c] / "meta.json").exists():
            meta = json.loads((prior / "meta.json").read_text(encoding="utf-8"))
            meta["records_reused_from"] = str(prior)
            (rdirs[c] / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        pv = prior / "verification.json"
        if not (rdirs[c] / "verification.json").exists() and pv.exists() and json.loads(pv.read_text(encoding="utf-8")).get("passed"):
            v = json.loads(pv.read_text(encoding="utf-8"))
            v["reused_from"] = str(pv)
            (rdirs[c] / "verification.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
        have = ab.read_jsonl(rdirs[c] / "generations.jsonl")
        prev = ab.read_jsonl(prior / "generations.jsonl")
        for q in questions:
            if q["id"] in have or q["id"] not in prev:
                continue
            enc = ab.encode(tok, q["problem"])
            sha = hashlib.sha256(str(enc["input_ids"][0].tolist()).encode()).hexdigest()
            r = prev[q["id"]]
            if r["prompt_sha256"] == sha and r["static_cache_len"] == enc["input_ids"].shape[1] + args.max_new_tokens:
                r["reused_from"] = str(prior / "generations.jsonl")
                with open(rdirs[c] / "generations.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                log.append(f"{c}: id {q['id']} reused")
            else:
                log.append(f"{c}: id {q['id']} NOT reused (prompt tokens or cache length differ)")
    return log


def ab_report(args, rdirs, qs, title, stem):
    recs = {c: ab.read_jsonl(rdirs[c] / "generations.jsonl") for c in CONFIGS}
    both = [q for q in qs if all(q["id"] in recs[c] for c in CONFIGS)]
    out = {"title": title, "question_ids": [q["id"] for q in both], "max_new_tokens": args.max_new_tokens,
           "runs": {c: str(rdirs[c]) for c in CONFIGS}, "summary": {}, "graph_capture_s": {}, "paired": {}, "per_question": []}
    for c in CONFIGS:
        R = [recs[c][q["id"]] for q in both]
        if not R:
            continue
        lat, tok = sum(r["latency_s"] for r in R), sum(r["generated_tokens"] for r in R)
        out["summary"][c] = {
            "questions": len(R), "correct": sum(r["correct"] for r in R),
            "accuracy_%": round(100 * sum(r["correct"] for r in R) / len(R), 1),
            "missing_answers": sum(not r["final_answer_extracted"] for r in R),
            "cap_hits": sum(r["hit_cap"] for r in R),
            "cap_hits_without_answer": sum(r["hit_cap"] and not r["final_answer_extracted"] for r in R),
            "repetition_loops": sum(r.get("repeat_period") is not None for r in R),
            "generated_tokens_total": tok, "generated_tokens_mean": round(tok / len(R), 1),
            "answer_time_total_s": round(lat, 1), "answer_time_mean_s": round(lat / len(R), 1),
            "ms_per_token": round(1000 * lat / tok, 2), "peak_vram_GB": max(r["peak_vram_allocated_GB"] for r in R),
            "int8_replay_verified": all(r.get("int8_check") for r in R) if c == "B" else None,
            "reused_records": sum("reused_from" in r for r in R)}
        caps = [r["graph_capture_s"] for r in R]
        out["graph_capture_s"][c] = {"mean": round(statistics.mean(caps), 3), "min": min(caps), "max": max(caps), "n": len(caps)}
    if both:
        A = [recs["A"][q["id"]] for q in both]
        B = [recs["B"][q["id"]] for q in both]
        out["paired"] = {"questions": len(both), "both_correct": sum(a["correct"] and b["correct"] for a, b in zip(A, B)),
                         "only_A_correct": sum(a["correct"] and not b["correct"] for a, b in zip(A, B)),
                         "only_B_correct": sum(b["correct"] and not a["correct"] for a, b in zip(A, B)),
                         "neither_correct": sum(not a["correct"] and not b["correct"] for a, b in zip(A, B)),
                         "same_extracted_answer": sum(a["pred"] == b["pred"] for a, b in zip(A, B)),
                         "identical_token_sequences": sum(a["token_ids"] == b["token_ids"] for a, b in zip(A, B)),
                         "B_over_A_answer_time": round(sum(b["latency_s"] for b in B) / sum(a["latency_s"] for a in A), 3)}
        for q, a, b in zip(both, A, B):
            div = next((i for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"])) if x != y), None)
            out["per_question"].append({"id": q["id"], "gold": q["gold"], "first_divergent_token": div, **{
                c: {k: r[k] for k in ("pred", "correct", "final_answer_extracted", "hit_cap", "repeat_period", "generated_tokens",
                                      "latency_s", "ms_per_token", "peak_vram_allocated_GB", "graph_capture_s")} | {"reused": "reused_from" in r}
                for c, r in (("A", a), ("B", b))}})
    rep = Path(args.out) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{stem}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    keys = ["questions", "correct", "accuracy_%", "missing_answers", "cap_hits", "cap_hits_without_answer", "repetition_loops",
            "generated_tokens_total", "generated_tokens_mean", "answer_time_total_s", "answer_time_mean_s", "ms_per_token",
            "peak_vram_GB", "int8_replay_verified", "reused_records"]
    md = [f"# {title}", "", f"CUDA Graph decode, static KV cache = prompt + {args.max_new_tokens}, no-thinking, greedy, batch 1, "
          f"no Sleep experts. Questions completed by both: {out['question_ids']}", "",
          "| config | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    md += [f"| {c} {NAMES[c]} | " + " | ".join(str(s[k]) for k in keys) + " |" for c, s in out["summary"].items()]
    md += ["", "Graph capture time (one-time per question and configuration, not included in answer time):", "",
           "| config | mean s | min s | max s | n |", "|---|---|---|---|---|"]
    md += [f"| {c} | {v['mean']} | {v['min']} | {v['max']} | {v['n']} |" for c, v in out["graph_capture_s"].items()]
    md += ["", "Paired: " + json.dumps(out["paired"]), "",
           "| id | gold | A answer | A tokens | A time s | A ms/tok | A VRAM GB | B answer | B tokens | B time s | B ms/tok | B VRAM GB | first divergent token |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def cell(r):
        flag = (" CAP" if r["hit_cap"] else "") + (f" LOOP({r['repeat_period']})" if r["repeat_period"] else "") + (" (reused)" if r["reused"] else "")
        return (f"{r['pred']} {'OK' if r['correct'] else 'x'}{flag} | {r['generated_tokens']} | {r['latency_s']} | "
                f"{r['ms_per_token']} | {r['peak_vram_allocated_GB']}")

    md += [f"| {p['id']} | {p['gold']} | {cell(p['A'])} | {cell(p['B'])} | {p['first_divergent_token']} |" for p in out["per_question"]]
    (rep / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:len(out['summary']) + 6]), flush=True)
    print(f"Report: {rep / (stem + '.md')}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validate-id", type=int, default=67)
    ap.add_argument("--group-size", type=int, default=10)
    ap.add_argument("--bf16", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    ap.add_argument("--w8a8", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--dataset", default="HuggingFaceH4/aime_2024")
    ap.add_argument("--split", default="train")
    ap.add_argument("--reuse-from", default="results/aime24_graph_6144")
    ap.add_argument("--out", default="results/aime24_graph_ab30_6144")
    ap.add_argument("--plan-only", action="store_true", help="import matching prior records, print the plan, exit")
    args = ap.parse_args()
    args.experts = None                                  # A and B only

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.bf16, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    allq = ab.load_questions(args.dataset, args.split)                  # dataset order
    by_id = {q["id"]: q for q in allq}
    groups = [allq[i:i + args.group_size] for i in range(0, len(allq), args.group_size)]
    fps, rdirs = fingerprints(args, tok, allq)
    for line in import_prior(args, tok, allq, fps, rdirs):
        print("[reuse] " + line, flush=True)
    for c in CONFIGS:
        print(f"[{c}] run directory: {rdirs[c]}", flush=True)
    for gi, grp in enumerate(groups, 1):
        todo = {c: [q["id"] for q in grp if q["id"] not in ab.read_jsonl(rdirs[c] / "generations.jsonl")] for c in CONFIGS}
        print(f"[plan] group {gi} ids {grp[0]['id']}-{grp[-1]['id']}: to run A {todo['A']}, B {todo['B']}", flush=True)
    if args.plan_only:
        return

    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    for gi, grp in enumerate(groups, 1):
        ids = f"{grp[0]['id']}-{grp[-1]['id']}"
        print(f"=== group {gi} (ids {ids}) started", flush=True)
        for c in CONFIGS:
            for q in grp:
                try:
                    gb.run_one(c, args, tok, q, by_id[args.validate_id], rdirs[c], fps[c])
                except Exception:
                    print(f"[{c}] id {q['id']}: ERROR", flush=True)
                    traceback.print_exc()
                    gc.collect()
                    torch.cuda.empty_cache()
        done = [q for q in grp if all(q["id"] in ab.read_jsonl(rdirs[c] / "generations.jsonl") for c in CONFIGS)]
        print(f"=== group {gi} (ids {ids}): {len(done)}/{len(grp)} questions complete in A and B", flush=True)
        ab_report(args, rdirs, grp, f"Group {gi} (AIME24 ids {ids}): A BF16 vs B W8A8", f"group{gi}_ids{ids}")
        ab_report(args, rdirs, allq, "Cumulative: A BF16 vs B W8A8 (questions completed by both)", "cumulative")
    print("=== all groups finished", flush=True)


if __name__ == "__main__":
    main()
