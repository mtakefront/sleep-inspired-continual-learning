#!/usr/bin/env python3
"""
Benchmark Qwen/Qwen3-4B on AIME 2025 (30 problems: AIME I and AIME II, 15 each).

Model, prompt, sampling settings, scoring and output files are the same as in
aime24_eval.py, which this script imports. Only the dataset and the results
folder are different.
  - data: MathArena/aime_2025 (columns problem_idx 1-30, problem, answer).
          Problems 1-15 are AIME 2025 I, 16-30 are AIME 2025 II.
  - thinking mode (default):      temperature 0.6, top_p 0.95, top_k 20, min_p 0
  - non-thinking (--no-thinking): temperature 0.7, top_p 0.8,  top_k 20, min_p 0
  - 32,768-token context (prompt + generated tokens)

Results go to results/aime25/<run-name>/, apart from the AIME 2024 results, so a
run can never resume into an AIME 2024 folder:
  generations.jsonl  one line per (problem, sample), written as soon as it finishes
  summary.json       accuracy, a score for each contest (I and II), per-problem results
Re-running with the same --run-name skips work that is already saved, so a job
that hits its time limit can simply be resubmitted.

Examples:
  python aime25_eval.py                          # full run, thinking mode, 1 sample
  python aime25_eval.py --limit 2 --max-new-tokens 2048 --run-name smoke   # quick test
  python aime25_eval.py --no-thinking            # non-thinking mode
  python aime25_eval.py --num-samples 4          # avg@4, maj@4, pass@4
  python aime25_eval.py --experts runs/sleep_stage1_v2/experts             # Sleep Stage 1
"""

import argparse
import json
import math
import time
from pathlib import Path

from aime24_eval import (CONTEXT_LENGTH, SAMPLING, auto_batch_size, build_prompt, check_gpu,
                         extract_answer, generate_batch, is_correct, load_model, normalize_answer,
                         print_summary, summarize)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def problem_id(idx):
    """problem_idx 1-30 -> 'I-1' ... 'I-15', 'II-1' ... 'II-15'."""
    return f"I-{idx}" if idx <= 15 else f"II-{idx - 15}"


def load_problems(dataset_name, split, limit=None):
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    cols = {c.lower(): c for c in ds.column_names}
    for needed in ("problem", "answer"):
        if needed not in cols:
            raise SystemExit(f"Dataset is missing a '{needed}' column; found {ds.column_names}")
    problems = []
    for idx, row in enumerate(ds):
        if "problem_idx" in cols:
            pid = problem_id(int(row[cols["problem_idx"]]))
        elif "id" in cols:
            pid = str(row[cols["id"]])
        else:
            pid = str(idx)
        problems.append({"id": pid, "problem": row[cols["problem"]],
                         "answer": normalize_answer(row[cols["answer"]])})
    if len({p["id"] for p in problems}) != len(problems):
        raise SystemExit(f"{dataset_name} has repeated problem ids; can't resume safely")
    return problems[:limit] if limit else problems


def add_contest_scores(summary):
    """Accuracy for AIME 2025 I and II separately (only when the ids say which contest)."""
    n = summary["samples_per_problem"]
    for contest in ("I", "II"):
        rows = [p for p in summary["per_problem"] if p["id"].startswith(contest + "-")]
        samples = sum(p["samples"] for p in rows)
        if samples:
            correct = sum(p["correct"] for p in rows)
            summary[f"AIME 2025-{contest} avg@{n} %"] = round(100 * correct / samples, 2)
    return summary


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--dataset", default="MathArena/aime_2025")
    ap.add_argument("--split", default="train")
    ap.add_argument("--no-thinking", action="store_true", help="disable thinking mode")
    ap.add_argument("--num-samples", type=int, default=1, help="samples per problem")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="default: fill the 32,768-token context after the prompt")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = pick from free GPU memory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems (for testing)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--output-dir", default="results/aime25")
    ap.add_argument("--experts", default=None,
                    help="folder of trained Sleep experts (e.g. runs/sleep_stage1_v2/experts)")
    args = ap.parse_args()

    thinking = not args.no_thinking
    sampling = SAMPLING["thinking" if thinking else "non_thinking"]
    run_name = args.run_name or (f"{args.model.split('/')[-1]}_{'thinking' if thinking else 'nothink'}"
                                 f"_n{args.num_samples}")
    if args.experts and not args.run_name:   # never resume into the baseline's folder
        run_name += "_" + Path(args.experts).resolve().parent.name
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_path = out_dir / "generations.jsonl"

    problems = load_problems(args.dataset, args.split, args.limit)
    print(f"Loaded {len(problems)} problems from {args.dataset}")

    done = {}
    if gen_path.exists():
        with gen_path.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[(r["id"], r["sample"])] = r
        print(f"Resuming: {len(done)} generations already saved in {gen_path}")

    ids = {p["id"] for p in problems}
    jobs = [(p, s) for p in problems for s in range(args.num_samples) if (p["id"], s) not in done]
    meta = {"model": args.model, "dataset": args.dataset, "thinking": thinking, "sampling": sampling,
            "seed": args.seed, "run_name": run_name, "experts": args.experts}

    if jobs:
        import torch

        dtype = check_gpu()
        tok, model = load_model(args.model, dtype)
        if args.experts:
            from sleep_experts import count_expert_params, load_experts

            cfg = load_experts(model, args.experts)
            model.eval()
            print(f"Loaded Sleep experts from {args.experts}: {cfg['num_experts']} x rank {cfg['rank']}, "
                  f"{len(cfg['layers'])} layers, {count_expert_params(model) / 1e6:.1f}M params")
        prompts = {p["id"]: build_prompt(tok, p["problem"], thinking) for p in problems}
        longest_prompt = max(len(tok(prompts[p["id"]])["input_ids"]) for p, _ in jobs)
        max_new = args.max_new_tokens or (CONTEXT_LENGTH - longest_prompt)
        if longest_prompt + max_new > CONTEXT_LENGTH:
            print(f"WARNING: prompt + max_new_tokens exceeds the native {CONTEXT_LENGTH}-token context.")
        bs = args.batch_size or auto_batch_size(model, longest_prompt + max_new, len(jobs))
        meta.update(max_new_tokens=max_new, batch_size=bs, gpu=torch.cuda.get_device_name(0))
        print(f"{len(jobs)} generations to run | max_new_tokens={max_new} | batch_size={bs} | "
              f"sampling={sampling}")

        t0 = time.time()
        with gen_path.open("a") as f:
            for b in range(0, len(jobs), bs):
                batch = jobs[b:b + bs]
                tb = time.time()
                outs = generate_batch(tok, model, [prompts[p["id"]] for p, _ in batch], max_new,
                                      sampling, seed=args.seed * 100003 + b)
                for (p, s), o in zip(batch, outs):
                    pred = extract_answer(o["text"])
                    rec = {"id": p["id"], "sample": s, "gold": p["answer"], "pred": pred,
                           "correct": is_correct(pred, p["answer"]), "num_tokens": o["num_tokens"],
                           "truncated": o["truncated"], "output": o["text"]}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    done[(p["id"], s)] = rec
                ok = sum(done[(p["id"], s)]["correct"] for p, s in batch)
                print(f"  batch {b // bs + 1}/{math.ceil(len(jobs) / bs)}: {len(batch)} done, "
                      f"{ok} correct, {time.time() - tb:.0f}s (total {(time.time() - t0) / 60:.1f} min)",
                      flush=True)
    else:
        print("Nothing left to generate; recomputing the summary.")

    records = [r for (pid, _), r in done.items() if pid in ids]   # e.g. a later run with --limit
    summary = add_contest_scores(summarize(problems, records, args.num_samples, meta))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"\nSaved: {gen_path}\n       {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
