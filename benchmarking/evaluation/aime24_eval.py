#!/usr/bin/env python3
"""
Benchmark Qwen/Qwen3-4B on AIME 2024 (30 problems) with Hugging Face transformers.

Settings follow the Qwen3-4B model card:
  - thinking mode (default): temperature 0.6, top_p 0.95, top_k 20, min_p 0
  - non-thinking mode:       temperature 0.7, top_p 0.8,  top_k 20, min_p 0
  - no greedy decoding; prompt asks for the final answer in \\boxed{}
  - 32,768-token context (prompt + generated tokens)

Results go to results/<run-name>/:
  generations.jsonl  one line per (problem, sample), written as soon as it finishes
  summary.json       accuracy and per-problem results
Re-running with the same --run-name skips work that is already saved, so a job
that hits its time limit can simply be resubmitted.

Examples:
  python aime24_eval.py                          # full run, thinking mode, 1 sample
  python aime24_eval.py --limit 2 --max-new-tokens 2048 --run-name smoke   # quick test
  python aime24_eval.py --num-samples 4          # 4 samples per problem (avg@4, maj@4, pass@4)
  python aime24_eval.py --no-thinking            # non-thinking mode
"""

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
CONTEXT_LENGTH = 32768

SAMPLING = {
    "thinking": dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0),
    "non_thinking": dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0),
}


# ----------------------------------------------------------------------------
# Answer extraction and scoring (no torch needed, so these can be tested anywhere)
# ----------------------------------------------------------------------------
def final_response(text):
    """Text after the thinking block; the whole text if there is no closing </think>."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return text


def last_boxed(text):
    """Contents of the last \\boxed{...} (handles nested braces). None if absent."""
    start = text.rfind("\\boxed")
    while start != -1:
        i = start + len("\\boxed")
        while i < len(text) and text[i] == " ":
            i += 1
        if i < len(text) and text[i] == "{":
            depth, j = 0, i
            while j < len(text):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[i + 1 : j]
                j += 1
            return None  # unbalanced braces (usually a truncated output)
        # "\boxed 123" form
        m = re.match(r"\s*([-\d.,]+)", text[i:])
        if m:
            return m.group(1)
        start = text.rfind("\\boxed", 0, start)
    return None


def normalize_answer(ans):
    """AIME answers are integers 0-999. Returns an int when possible, else a cleaned string."""
    if ans is None:
        return None
    s = str(ans).strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\!", "").replace("\\,", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = s.rstrip(".")
    try:
        f = float(s)
        if math.isfinite(f) and f == int(f):
            return int(f)
    except ValueError:
        pass
    return s or None


def extract_answer(text):
    return normalize_answer(last_boxed(final_response(text)))


def is_correct(pred, gold):
    return pred is not None and normalize_answer(pred) == normalize_answer(gold)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_problems(dataset_name, split, limit=None):
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    cols = {c.lower(): c for c in ds.column_names}
    for needed in ("problem", "answer"):
        if needed not in cols:
            raise SystemExit(f"Dataset is missing a '{needed}' column; found {ds.column_names}")
    id_col = cols.get("id")
    problems = []
    for idx, row in enumerate(ds):
        problems.append({
            "id": str(row[id_col]) if id_col else str(idx),
            "problem": row[cols["problem"]],
            "answer": normalize_answer(row[cols["answer"]]),
            "url": row.get("url"),
        })
    return problems[:limit] if limit else problems


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def check_gpu():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible. Submit with the gpu partition and --gres=gpu:<type>:1.")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    if major < 7:
        raise SystemExit(f"{name} (sm_{major}{minor}) is too old for this PyTorch build. "
                         "Use an H200, A100 or V100 on the gpu partition.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {name} (sm_{major}{minor}), {total_gb:.0f} GB, dtype={str(dtype).replace('torch.', '')}")
    if dtype == torch.float16:
        print("NOTE: this GPU has no bfloat16; using float16, which can occasionally produce "
              "NaN/garbage on long generations.")
    return dtype


def load_model(model_name, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa")
    except TypeError:  # older transformers used torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, attn_implementation="sdpa")
    model.to("cuda").eval()
    torch.cuda.empty_cache()
    return tok, model


def auto_batch_size(model, seq_len, n_jobs):
    """Largest batch whose KV cache fits in free GPU memory (with headroom)."""
    import torch

    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    bytes_per = next(model.parameters()).element_size()
    kv_per_token = 2 * cfg.num_hidden_layers * kv_heads * head_dim * bytes_per
    free, _ = torch.cuda.mem_get_info()
    per_seq = seq_len * kv_per_token * 1.3  # 30% headroom for activations/logits
    bs = int((free * 0.85) // per_seq)
    return max(1, min(bs, n_jobs))


def build_prompt(tok, problem, thinking):
    messages = [{"role": "user", "content": f"{problem}\n\n{MATH_INSTRUCTION}"}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=thinking)


def generate_batch(tok, model, prompts, max_new_tokens, sampling, seed):
    import torch

    torch.manual_seed(seed)
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=True,
                      temperature=sampling["temperature"], top_p=sampling["top_p"],
                      top_k=sampling["top_k"], pad_token_id=tok.pad_token_id)
    if sampling.get("min_p"):
        gen_kwargs["min_p"] = sampling["min_p"]
    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)
    new_tokens = out[:, enc["input_ids"].shape[1]:]

    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    eos_ids.add(tok.pad_token_id)
    results = []
    for row in new_tokens.tolist():
        n = next((k + 1 for k, t in enumerate(row) if t in eos_ids), len(row))
        finished = n < len(row) or (len(row) and row[-1] in eos_ids)
        text = tok.decode(row[:n], skip_special_tokens=True)
        results.append({"text": text, "num_tokens": n, "truncated": not finished})
    return results


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def summarize(problems, records, num_samples, meta):
    by_id = {}
    for r in records:
        by_id.setdefault(r["id"], []).append(r)
    per_problem, n_correct, n_total = [], 0, 0
    maj_correct = pass_correct = 0
    for p in problems:
        rs = sorted(by_id.get(p["id"], []), key=lambda r: r["sample"])
        correct = [r["correct"] for r in rs]
        preds = [r["pred"] for r in rs if r["pred"] is not None]
        majority = Counter(map(str, preds)).most_common(1)[0][0] if preds else None
        maj_ok = majority is not None and is_correct(majority, p["answer"])
        n_correct += sum(correct)
        n_total += len(rs)
        maj_correct += maj_ok
        pass_correct += any(correct)
        per_problem.append({
            "id": p["id"], "gold": p["answer"], "preds": [r["pred"] for r in rs],
            "correct": sum(correct), "samples": len(rs), "majority": majority,
            "avg_tokens": round(sum(r["num_tokens"] for r in rs) / max(1, len(rs))),
            "truncated": sum(r["truncated"] for r in rs),
        })
    n = len(problems)
    summary = {
        **meta,
        "problems": n,
        "samples_per_problem": num_samples,
        "completed_generations": n_total,
        "expected_generations": n * num_samples,
        f"avg@{num_samples} (pass@1) %": round(100 * n_correct / max(1, n_total), 2),
        "truncated_generations": sum(x["truncated"] for x in per_problem),
        "avg_generated_tokens": round(sum(r["num_tokens"] for r in records) / max(1, len(records))),
        "per_problem": per_problem,
    }
    if num_samples > 1:
        summary[f"maj@{num_samples} %"] = round(100 * maj_correct / max(1, n), 2)
        summary[f"pass@{num_samples} %"] = round(100 * pass_correct / max(1, n), 2)
    return summary


def print_summary(s):
    print("\n" + "=" * 64)
    print(f"{s['model']} on {s['dataset']}  ({'thinking' if s['thinking'] else 'non-thinking'} mode)")
    print("=" * 64)
    print(f"{'id':>6} {'gold':>6} {'correct':>9} {'avg tok':>8} {'trunc':>6}  preds")
    for p in s["per_problem"]:
        preds = ", ".join("-" if x is None else str(x) for x in p["preds"])
        print(f"{p['id']:>6} {str(p['gold']):>6} {p['correct']:>4}/{p['samples']:<4} "
              f"{p['avg_tokens']:>8} {p['truncated']:>6}  {preds}")
    print("-" * 64)
    for k, v in s.items():
        if k.endswith("%"):
            print(f"{k:<24} {v}")
    print(f"{'generations done':<24} {s['completed_generations']}/{s['expected_generations']}")
    print(f"{'truncated':<24} {s['truncated_generations']}")
    print(f"{'avg generated tokens':<24} {s['avg_generated_tokens']}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--dataset", default="HuggingFaceH4/aime_2024")
    ap.add_argument("--split", default="train")
    ap.add_argument("--no-thinking", action="store_true", help="disable thinking mode")
    ap.add_argument("--num-samples", type=int, default=1, help="samples per problem")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="default: fill the 32,768-token context after the prompt")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = pick from free GPU memory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems (for testing)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--experts", default=None,
                    help="folder saved by sleep_stage1.py (e.g. runs/sleep_stage1/experts)")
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

    summary = summarize(problems, list(done.values()), args.num_samples, meta)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"\nSaved: {gen_path}\n       {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
