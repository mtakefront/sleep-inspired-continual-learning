#!/usr/bin/env python3
"""
Phase 4: W8A8 INT8 quantization of the Qwen3-4B backbone with LLM Compressor (GPTQ, no SmoothQuant).

  - scheme "W8A8" preset of compressed-tensors: INT8 weights (symmetric, one scale per output
    channel, static) and INT8 input activations (symmetric, one scale per token, computed at
    run time, so they need no calibration)
  - GPTQModifier rounds the weights with GPTQ, which needs a small calibration set. It only
    changes the quantized layers' weights.
  - no SmoothQuant: its Qwen3 mapping rescales post_attention_layernorm, whose output is also
    the input of the Sleep experts, so it would change what the experts see.
  - targets every nn.Linear in the decoder layers; lm_head stays BF16. The Sleep experts are
    not part of this model (they are attached at inference time from their own checkpoint).
  - calibration: DeepScaleR problems + reference solutions (the Stage 1 data source), with
    AIME 2024 and AIME 2025 removed by sleep_stage1.decontaminate (word 8-gram overlap) and by
    exact normalized match, formatted with the evaluation chat template (aime24_eval.build_prompt).

Example:
  python quantize_w8a8.py --revision 1cfa9a7208912126459214e8b04321603b3df60c --out checkpoints/qwen3_4b_w8a8
"""

import argparse
import json
import random
import time
from importlib.metadata import version
from pathlib import Path

import torch

from aime24_eval import build_prompt
from sleep_stage1 import _words, decontaminate

EXCLUDE = ["HuggingFaceH4/aime_2024", "MathArena/aime_2025"]


def calibration_rows(args):
    from datasets import load_dataset

    ds = load_dataset(args.calib_dataset, split="train")
    rows = [{"row": i, "problem": r["problem"], "solution": r["solution"]} for i, r in enumerate(ds)
            if r.get("problem") and r.get("solution") and len(r["solution"]) <= args.max_solution_chars]
    eval_texts = []
    for name in args.exclude:
        e = load_dataset(name, split="train")
        col = next(c for c in e.column_names if c.lower() == "problem")
        eval_texts += list(e[col])
    keep, dropped = decontaminate(rows, eval_texts)
    exact = {" ".join(_words(t)) for t in eval_texts}
    exact_hits = [r for r in keep if " ".join(_words(r["problem"])) in exact]
    keep = [r for r in keep if " ".join(_words(r["problem"])) not in exact]
    random.Random(args.seed).shuffle(keep)
    stats = {"pool": len(rows), "excluded_eval_sets": args.exclude, "eval_problems": len(eval_texts),
             "dropped_8gram": len(dropped), "dropped_exact": len(exact_hits)}
    return keep[:args.num_samples], stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", required=True, help="exact model commit, so BF16 and INT8 use the same weights")
    ap.add_argument("--out", default="checkpoints/qwen3_4b_w8a8")
    ap.add_argument("--calib-dataset", default="agentica-org/DeepScaleR-Preview-Dataset")
    ap.add_argument("--exclude", nargs="+", default=EXCLUDE)
    ap.add_argument("--num-samples", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-solution-chars", type=int, default=6000, help="same filter as sleep_stage1.py")
    ap.add_argument("--dampening-frac", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty; refusing to overwrite it.")

    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    rows, calib_stats = calibration_rows(args)
    texts = [build_prompt(tok, r["problem"], True) + r["solution"] for r in rows]
    enc = tok(texts, max_length=args.max_seq_len, truncation=True, add_special_tokens=False)
    lengths = [len(x) for x in enc["input_ids"]]
    calib = Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
    calib_stats.update(samples=len(rows), max_seq_len=args.max_seq_len, tokens=sum(lengths),
                       mean_tokens=round(sum(lengths) / len(lengths)), truncated=sum(n == args.max_seq_len for n in lengths),
                       seed=args.seed, deepscaler_rows=[r["row"] for r in rows])

    # On the CPU; the sequential pipeline moves one decoder layer at a time to the GPU.
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16)
    recipe = GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"], dampening_frac=args.dampening_frac)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    oneshot(model=model, dataset=calib, recipe=recipe, max_seq_length=args.max_seq_len,
            num_calibration_samples=len(rows))
    quant_s = time.time() - t0
    peak = {"max_allocated_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "max_reserved_GB": round(torch.cuda.max_memory_reserved() / 1e9, 2)}
    targeted = sorted(n for n, m in model.named_modules() if getattr(m, "quantization_scheme", None) is not None)

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)

    info = {
        "source_model": args.model, "source_revision": args.revision,
        "recipe": {"modifier": "GPTQModifier", "targets": "Linear", "scheme": "W8A8", "ignore": ["lm_head"],
                   "dampening_frac": args.dampening_frac, "smoothquant": False,
                   "why_no_smoothquant": "would rescale post_attention_layernorm, which also feeds the Sleep experts"},
        "calibration": calib_stats,
        "targeted_layers": len(targeted), "targeted_layer_types": sorted({n.rsplit(".", 1)[-1] for n in targeted}),
        "quantize_seconds": round(quant_s, 1), "peak_vram_during_oneshot": peak,
        "versions": {p: version(p) for p in ("llmcompressor", "compressed-tensors", "transformers", "torch")},
        "gpu": torch.cuda.get_device_name(0),
        "note": "Backbone only. Sleep experts are attached at inference time from a separate checkpoint.",
    }
    (out / "quantization_info.json").write_text(json.dumps(info, indent=2))
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(json.dumps({k: v for k, v in info.items() if k != "calibration"} |
                     {"calibration": {k: v for k, v in calib_stats.items() if k != "deepscaler_rows"}}, indent=2))
    print(f"Saved {out} ({size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
