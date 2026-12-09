#!/usr/bin/env python3
"""
Stage 1 of "Language Models Need Sleep" (Behrouz et al., arXiv 2606.03979):
memory consolidation for Qwen3-4B on math reasoning.

What happens (paper Section 3.2-3.3, settings from Table 5 and Appendix B):
  1. Expansion: 5 low-rank experts (rank 64) plus a router are added to every MLP.
     The original 4B weights are frozen; only the experts (about 59M parameters) train.
  2. Teacher data: the teacher (the original model, experts switched off) sees each
     training problem plus a reference solution (its "privileged" information, in a
     system message) and writes an answer. Answers that mention the reference or a
     known answer ("leaks") are flagged and not used; replacement problems are drawn
     from a larger pool until steps x batch_size clean answers exist. Saved to
     teacher_data.jsonl once, then reused.
  3. Knowledge seeding, every step, for a batch of problems:
       - Distillation (GKD): for a fraction `lam` of problems the student (model +
         experts, sees only the problem) writes its own answer (on-policy); the rest
         use the teacher's answer. On each answer, the student's next-token
         probabilities are pulled toward the teacher's (JSD by default).
       - Learning to Imitate: the teacher's answer is cut at a random point, the
         student writes the next `lti_len` tokens, and gets a reward:
           gamma * semantic (frozen judge = original model: "same content? Yes/No")
         + (1 - gamma) * absolute (1 - edit distance, 0 if too different).
         REINFORCE with the batch-mean reward as baseline.
       - loss = kd_weight * distillation + (1 - kd_weight) * imitation
  4. Saves runs/<run-name>/experts/, which aime24_eval.py loads with --experts.

The teacher's privileged information being a reference solution is this script's
reading of the paper; the paper does not spell out its math training data or
privileged context. Training problems overlapping AIME 2024 are removed first.

Resumable: re-running the same command continues teacher-data generation, then
training from the last checkpoint.

Learning rate: the paper's Table 5 gives 5e-6, but with that value the distillation
loss stayed flat for 68 steps in our first full run, so the default here is 1e-4
(usual for LoRA-style adapters) with a short warmup and cosine decay.

  python sleep_stage1.py                              # full run (100 steps x 32 problems)
  python sleep_stage1.py --steps 2 --batch-size 4 --gen-len 256 --run-name sleep_smoke
  python sleep_stage1.py --teacher-only --steps 1 --batch-size 64 --run-name leak_check
                                                      # teacher data only: check the leak rate
"""

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

from aime24_eval import MATH_INSTRUCTION, SAMPLING, build_prompt, extract_answer, is_correct

# Teacher = same user message as the student, plus this system message (the privileged
# information). Version 1 put the reference in the user message; 56% of its answers
# mentioned it, so version 2 data is kept apart (see TEACHER_VERSION checks).
TEACHER_VERSION = 2
TEACHER_SYSTEM = (
    "You are an expert competition mathematician. You have already studied a worked "
    "solution to the problem the user will give you:\n\n"
    "<worked_solution>\n{solution}\n</worked_solution>\n\n"
    "Use what you learned from it, but write your reasoning as a completely independent, "
    "first-time attempt. Never mention, quote or allude to a worked solution, a reference, "
    "a hint, or knowing the answer in advance. Derive every step yourself."
)
# A teacher answer matching this is a "leak" and is not used for training.
LEAK_RE = re.compile(
    r"reference|supposed to be|given answer|answer (?:is )?given|(?:provided|given|worked) solution"
    r"|solution (?:provided|given|says|said|mentions|uses|shows)", re.I)


def is_leak(text):
    return bool(LEAK_RE.search(text))


def teacher_prompt(tok, problem, solution, thinking):
    messages = [{"role": "system", "content": TEACHER_SYSTEM.format(solution=solution)},
                {"role": "user", "content": f"{problem}\n\n{MATH_INSTRUCTION}"}]  # = build_prompt's
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=thinking)

JUDGE_TEMPLATE = (
    "Passage A:\n{a}\n\nPassage B:\n{b}\n\n"
    "Do passages A and B express the same mathematical content and reasoning steps "
    "(wording may differ)? Answer with only Yes or No."
)


# ----------------------------------------------------------------------------
# Data (no torch needed)
# ----------------------------------------------------------------------------
def _words(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def _ngrams(words, n):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def decontaminate(train, eval_texts, n=8, threshold=0.5):
    """Drop training problems that share >= threshold of any eval problem's word 8-grams."""
    index, sizes = {}, []
    for j, text in enumerate(eval_texts):
        grams = _ngrams(_words(text), n)
        sizes.append(max(1, len(grams)))
        for g in grams:
            index.setdefault(g, set()).add(j)
    keep, dropped = [], []
    for ex in train:
        hits = {}
        for g in _ngrams(_words(ex["problem"]), n):
            for j in index.get(g, ()):
                hits[j] = hits.get(j, 0) + 1
        (dropped if any(c / sizes[j] >= threshold for j, c in hits.items()) else keep).append(ex)
    return keep, dropped


def load_training_problems(args):
    from datasets import load_dataset

    ds = load_dataset(args.train_dataset, split=args.train_split)
    rows = [{"problem": r["problem"], "solution": r["solution"], "answer": r.get("answer")}
            for r in ds
            if r.get("problem") and r.get("solution") and len(r["solution"]) <= args.max_solution_chars]
    eval_texts = []
    for name in args.decontam:
        e = load_dataset(name, split="train")
        col = next(c for c in e.column_names if c.lower() == "problem")
        eval_texts += list(e[col])
    rows, dropped = decontaminate(rows, eval_texts)
    random.Random(args.seed).shuffle(rows)
    need = args.steps * args.batch_size
    if len(rows) < need:
        raise SystemExit(f"Only {len(rows)} training problems left, need {need}.")
    # Pool: extra problems replace those whose teacher answer leaks. The same seed gives
    # the same order, so a bigger --pool-factor only appends problems (resume-safe).
    rows = rows[:min(len(rows), math.ceil(need * args.pool_factor))]
    for i, r in enumerate(rows):
        r["idx"] = i
    return rows, len(dropped)


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def abs_reward(student, teacher, z0):
    """Paper Eq. 4, with the distance divided by the longer length (so z0 is a fraction)."""
    m = max(len(student), len(teacher))
    if m == 0:
        return 1.0
    z = levenshtein(student, teacher) / m
    return 1.0 - z if z <= z0 else 0.0


def parse_layers(spec, n_layers):
    if spec == "all":
        return list(range(n_layers))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


# ----------------------------------------------------------------------------
# Model helpers
# ----------------------------------------------------------------------------
def generate_ids(model, id_lists, max_new, sampling, pad_id, eos_ids, batch_size):
    """Sample continuations for a list of token-id prompts. Returns new ids, cut after the first EOS."""
    import torch

    if not id_lists:
        return []
    dev = next(model.parameters()).device
    model.eval()
    kw = dict(max_new_tokens=max_new, do_sample=True, temperature=sampling["temperature"],
              top_p=sampling["top_p"], top_k=sampling["top_k"], pad_token_id=pad_id)
    if sampling.get("min_p"):
        kw["min_p"] = sampling["min_p"]
    outs = []
    for i in range(0, len(id_lists), batch_size):
        chunk = id_lists[i:i + batch_size]
        width = max(len(x) for x in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, x in enumerate(chunk):                      # left padding
            ids[j, width - len(x):] = torch.tensor(x)
            mask[j, width - len(x):] = 1
        with torch.inference_mode():
            gen = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), **kw)
        for row in gen[:, width:].tolist():
            n = next((k + 1 for k, t in enumerate(row) if t in eos_ids), len(row))
            outs.append(row[:n])
    return outs


def response_logits(model, prompt_ids, resp_ids):
    """Logits that predict each token of resp_ids, given prompt_ids. Shape (len(resp), vocab)."""
    import torch

    dev = next(model.parameters()).device
    ids = torch.tensor([list(prompt_ids) + list(resp_ids)], device=dev)
    out = model(input_ids=ids, logits_to_keep=len(resp_ids) + 1, use_cache=False)
    return out.logits[0, :-1]


def token_divergence(t_logits, s_logits, kind="jsd", beta=0.5):
    """Mean per-token divergence between teacher and student next-token distributions."""
    import torch
    import torch.nn.functional as F

    t = F.log_softmax(t_logits.float(), -1)
    s = F.log_softmax(s_logits.float(), -1)
    if kind == "fkl":                                       # KL(teacher || student)
        d = (t.exp() * (t - s)).sum(-1)
    elif kind == "rkl":                                     # KL(student || teacher)
        d = (s.exp() * (s - t)).sum(-1)
    else:                                                   # generalized JSD (GKD)
        m = torch.logsumexp(torch.stack([t + math.log(beta), s + math.log(1 - beta)]), 0)
        d = beta * (t.exp() * (t - m)).sum(-1) + (1 - beta) * (s.exp() * (s - m)).sum(-1)
    return d.mean()


class Judge:
    """Frozen semantic reward: the original model answers 'same content? Yes/No'."""

    def __init__(self, tok, model):
        self.tok, self.model = tok, model
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]

    def same(self, a, b):
        import torch
        from sleep_experts import experts_off

        msg = JUDGE_TEMPLATE.format(a=a, b=b)
        prompt = self.tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
        ids = torch.tensor([self.tok(prompt)["input_ids"]], device=next(self.model.parameters()).device)
        self.model.eval()
        with torch.inference_mode(), experts_off(self.model):
            logits = self.model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1]
        return float(logits[self.yes] > logits[self.no])


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------
def read_teacher_rows(path):
    rows = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("v") != TEACHER_VERSION:
                        raise SystemExit(f"{path} was made with an older teacher prompt. "
                                         "Use a new --run-name so old and new data don't mix.")
                    rows[r["idx"]] = r
    return rows


def select_clean(problems, rows, need, eos_ids=None):
    """Keep only leak-free, complete (non-truncated), and answer-verified teacher rollouts."""
    out = []
    for p in problems:
        r = rows.get(p["idx"])
        if not r or r.get("leak"):
            continue
        if eos_ids is not None and not (r["ids"] and r["ids"][-1] in eos_ids):
            continue
        if not is_correct(extract_answer(r["text"]), p["answer"]):
            continue
        out.append(p)
        if len(out) == need:
            break
    return out

def make_teacher_data(ctx, problems, path, need, args):
    """Generate teacher answers in pool order until `need` of them are leak-free.
    Returns (clean problems, {idx: answer ids}, stats)."""
    import torch
    from sleep_experts import experts_off

    rows = read_teacher_rows(path)
    todo = [p for p in problems if p["idx"] not in rows]
    print(f"Teacher data: {len(rows)} saved, {len(select_clean(problems, rows, need, ctx.eos_ids))}/{need} clean so far",
          flush=True)
    t0, k = time.time(), 0
    with path.open("a") as f, experts_off(ctx.model):
        while len(select_clean(problems, rows, need, ctx.eos_ids)) < need and k < len(todo):
            chunk = todo[k:k + ctx.gen_batch]
            k += len(chunk)
            torch.manual_seed(args.seed * 7919 + chunk[0]["idx"])
            outs = generate_ids(ctx.model, [ctx.teacher_ids[p["idx"]] for p in chunk], args.gen_len,
                                ctx.sampling, ctx.pad_id, ctx.eos_ids, ctx.gen_batch)
            for p, ids in zip(chunk, outs):
                text = ctx.tok.decode(ids, skip_special_tokens=True)
                r = {"idx": p["idx"], "v": TEACHER_VERSION, "leak": is_leak(text), "ids": ids, "text": text}
                f.write(json.dumps(r) + "\n")
                rows[p["idx"]] = r
            f.flush()
            leaks = sum(r["leak"] for r in rows.values())
            print(f"  teacher: {len(rows)} generated, {leaks} leaked ({100 * leaks / len(rows):.0f}%), "
                  f"{len(select_clean(problems, rows, need, ctx.eos_ids))}/{need} clean "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    clean = select_clean(problems, rows, need, ctx.eos_ids)
    kept = [rows[p["idx"]] for p in clean]
    leaks = sum(r["leak"] for r in rows.values())
    stats = {"generated": len(rows), "leaked": leaks, "clean_used": len(kept),
             "leak_pct": round(100 * leaks / max(1, len(rows)), 1),
             "kept_hit_length_cap_pct": round(100 * sum(not (r["ids"] and r["ids"][-1] in ctx.eos_ids)
                                                       for r in kept) / max(1, len(kept)), 1),
             "kept_with_boxed_pct": round(100 * sum("\\boxed" in r["text"] for r in kept) / max(1, len(kept)), 1)}
    if len(clean) < need:
        raise SystemExit(f"Only {len(clean)} clean teacher answers from the whole pool of {len(problems)} "
                         f"problems (need {need}). Rerun with a larger --pool-factor; saved answers are kept.")
    return clean, {p["idx"]: rows[p["idx"]]["ids"] for p in clean}, stats


def train_step(step, batch, teacher_out, ctx, opt, args):
    import torch

    model, dev = ctx.model, next(ctx.model.parameters()).device
    rng = random.Random(args.seed * 100003 + step)
    torch.manual_seed(args.seed * 100003 + step)
    s_prompts = [ctx.student_ids[p["idx"]] for p in batch]
    t_prompts = [ctx.teacher_ids[p["idx"]] for p in batch]
    t_out = [teacher_out[p["idx"]] for p in batch]
    gen = dict(sampling=ctx.sampling, pad_id=ctx.pad_id, eos_ids=ctx.eos_ids, batch_size=ctx.gen_batch)

    # 1. On-policy answers from the student for a fraction `lam` of the problems
    on = [i for i in range(len(batch)) if rng.random() < args.lam]
    ys = list(t_out)
    for i, y in zip(on, generate_ids(model, [s_prompts[i] for i in on], args.gen_len, **gen)):
        ys[i] = y

    # 2. Learning to Imitate (only run if lti_w > 0)
    lti, conts, r_abs, r_sem, rewards, baseline = [], [], [], [], [], 0.0
    if args.kd_weight < 1.0:
        for i, d in enumerate(t_out):
            if len(d) >= 64:
                cut = rng.randint(int(0.1 * len(d)), int(0.9 * len(d)))
                lti.append((i, cut, d[cut:cut + args.lti_len]))
        conts = generate_ids(model, [s_prompts[i] + t_out[i][:cut] for i, cut, _ in lti], args.lti_len, **gen)
        r_abs = [abs_reward(c, tgt, args.z0) for c, (_, _, tgt) in zip(conts, lti)]
        if args.gamma > 0:
            dec = lambda x: ctx.tok.decode(x, skip_special_tokens=True)
            r_sem = [ctx.judge.same(dec(tgt), dec(c)) for c, (_, _, tgt) in zip(conts, lti)]
        else:
            r_sem = [0.0] * len(lti)
        rewards = [args.gamma * a + (1 - args.gamma) * b for a, b in zip(r_sem, r_abs)]
        baseline = sum(rewards) / max(1, len(rewards))

    # 3. Losses (one sequence at a time; gradients accumulate over the batch)
    opt.zero_grad(set_to_none=True)
    kd_vals = []
    for i, y in enumerate(ys):
        if not y:
            continue
        model.eval()
        with torch.no_grad(), ctx.experts_off(model):
            t_logits = response_logits(model, t_prompts[i], y)
        model.train()
        d = token_divergence(t_logits, response_logits(model, s_prompts[i], y), args.divergence, args.jsd_beta)
        (args.kd_weight * d / len(batch)).backward()
        kd_vals.append(d.item())
        del t_logits, d
    lti_w = 1 - args.kd_weight
    if lti and lti_w > 0:
        model.train()
        for (i, cut, _), c, r in zip(lti, conts, rewards):
            adv = r - baseline
            if adv == 0 or not c:
                continue
            logits = response_logits(model, s_prompts[i] + t_out[i][:cut], c)
            logp = torch.log_softmax(logits.float(), -1).gather(
                -1, torch.tensor(c, device=dev)[:, None]).mean()
            (-lti_w * adv * logp / len(lti)).backward()
            del logits, logp
    grad_norm = torch.nn.utils.clip_grad_norm_(ctx.params, 1.0).item()
    opt.step()
    opt.zero_grad(set_to_none=True)

    mean = lambda v: round(sum(v) / len(v), 4) if v else None
    return {"step": step + 1, "kd": mean(kd_vals), "reward": mean(rewards), "r_abs": mean(r_abs),
            "r_sem": mean(r_sem), "on_policy": len(on), "on_policy_len": mean([len(ys[i]) for i in on]),
            "lti_items": len(lti), "grad_norm": round(grad_norm, 4)}


def lr_at(step, args, floor=0.1):
    """Linear warmup over warmup_steps, then cosine decay from lr to floor * lr."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    t = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps - 1)
    return args.lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--train-dataset", default="agentica-org/DeepScaleR-Preview-Dataset")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--decontam", nargs="+", default=["HuggingFaceH4/aime_2024"],
                    help="eval datasets (split 'train', column 'problem') to remove from training data")
    ap.add_argument("--max-solution-chars", type=int, default=6000)
    ap.add_argument("--pool-factor", type=float, default=4.0,
                    help="candidate problems = factor x steps x batch-size; extras replace leaked answers")
    ap.add_argument("--teacher-only", action="store_true",
                    help="only build the teacher data and print the leak rate, then stop")
    ap.add_argument("--no-thinking", action="store_true")
    # Table 5 / Appendix B
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32, help="problems per step")
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="peak learning rate (paper: 5e-6, which left the loss flat in our first run)")
    ap.add_argument("--warmup-steps", type=int, default=5, help="then cosine decay to 10%% of --lr")
    ap.add_argument("--num-experts", type=int, default=5)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128)
    # not given in the paper
    ap.add_argument("--top-k", type=int, default=2, help="experts used per token")
    ap.add_argument("--expert-layers", default="all", help="'all' or e.g. '0-17' or '0,4,8'")
    ap.add_argument("--gen-len", type=int, default=2048, help="max tokens for teacher and on-policy answers")
    ap.add_argument("--lam", type=float, default=0.5, help="fraction of on-policy (student-written) answers")
    ap.add_argument("--kd-weight", type=float, default=0.5, help="paper's alpha: distillation vs imitation")
    ap.add_argument("--gamma", type=float, default=0.5, help="semantic vs edit-distance reward")
    ap.add_argument("--z0", type=float, default=0.5, help="max normalized edit distance for a nonzero reward")
    ap.add_argument("--lti-len", type=int, default=256, help="tokens the student continues in imitation")
    ap.add_argument("--divergence", choices=["jsd", "fkl", "rkl"], default="jsd")
    ap.add_argument("--jsd-beta", type=float, default=0.5)
    # run
    ap.add_argument("--gen-batch", type=int, default=0, help="0 = from free GPU memory, max 64")
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default="sleep_stage1_v2")
    ap.add_argument("--output-dir", default="runs")
    args = ap.parse_args()

    out = Path(args.output_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    problems, n_dropped = load_training_problems(args)
    need = args.steps * args.batch_size
    print(f"Candidate problems: {len(problems)} for {need} training slots "
          f"(removed {n_dropped} overlapping {args.decontam})", flush=True)

    import torch
    from aime24_eval import auto_batch_size, check_gpu, load_model
    from sleep_experts import add_experts, count_expert_params, experts_off, save_experts

    thinking = not args.no_thinking
    dtype = check_gpu()
    tok, model = load_model(args.model, dtype)
    layers = parse_layers(args.expert_layers, model.config.num_hidden_layers)
    params = add_experts(model, args.num_experts, args.rank, args.top_k, args.lora_alpha, layers)
    print(f"Added experts to {len(layers)} layers: {count_expert_params(model) / 1e6:.1f}M trainable parameters",
          flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    class Ctx:
        pass

    ctx = Ctx()
    ctx.tok, ctx.model, ctx.params, ctx.experts_off = tok, model, params, experts_off
    ctx.sampling = SAMPLING["thinking" if thinking else "non_thinking"]
    ctx.pad_id = tok.pad_token_id
    eos = model.generation_config.eos_token_id
    ctx.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.pad_token_id}
    ctx.student_ids = {p["idx"]: tok(build_prompt(tok, p["problem"], thinking))["input_ids"] for p in problems}
    ctx.teacher_ids = {p["idx"]: tok(teacher_prompt(tok, p["problem"], p["solution"], thinking))["input_ids"]
                       for p in problems}
    longest = max(len(x) for x in ctx.teacher_ids.values())
    ctx.gen_batch = args.gen_batch or min(64, auto_batch_size(model, longest + args.gen_len, len(problems)))
    ctx.judge = Judge(tok, model)
    print(f"Longest teacher prompt {longest} tokens | gen_len {args.gen_len} | gen batch {ctx.gen_batch}",
          flush=True)

    if args.lam >= 1.0 and args.kd_weight >= 1.0:
        problems = problems[:need]
        teacher_out = {p["idx"]: [] for p in problems}
        print(f"Pure on-policy GKD: skipping teacher_data generation ({need} problems)", flush=True)
    else:
        problems, teacher_out, tstats = make_teacher_data(ctx, problems, out / "teacher_data.jsonl", need, args)
        (out / "teacher_stats.json").write_text(json.dumps(tstats, indent=2))
        print(f"Teacher data ready: {tstats['clean_used']} clean answers used | {tstats['leaked']} of "
              f"{tstats['generated']} generated leaked ({tstats['leak_pct']}%) and were skipped | of those used, "
              f"{tstats['kept_hit_length_cap_pct']}% hit the {args.gen_len}-token cap, "
              f"{tstats['kept_with_boxed_pct']}% contain \\boxed", flush=True)

    if args.teacher_only:
        print("--teacher-only: stopping before training.")
        return

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    ckpt_path, start = out / "checkpoint.pt", 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ck["experts"], strict=False)
        opt.load_state_dict(ck["optim"])
        start = ck["step"]
        print(f"Resuming training from step {start}", flush=True)

    def save_checkpoint(step):
        from sleep_experts import expert_state_dict

        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"step": step, "experts": expert_state_dict(model), "optim": opt.state_dict()}, tmp)
        os.replace(tmp, ckpt_path)

    t0 = time.time()
    with (out / "train_log.jsonl").open("a") as log:
        for step in range(start, args.steps):
            ts = time.time()
            lr = lr_at(step, args)
            for g in opt.param_groups:
                g["lr"] = lr
            batch = problems[step * args.batch_size:(step + 1) * args.batch_size]
            stats = train_step(step, batch, teacher_out, ctx, opt, args)
            stats["lr"] = lr
            stats["seconds"] = round(time.time() - ts)
            log.write(json.dumps(stats) + "\n")
            log.flush()
            print(f"step {stats['step']}/{args.steps}  lr {lr:.2e}  kd {stats['kd']}  reward {stats['reward']} "
                  f"(abs {stats['r_abs']}, sem {stats['r_sem']})  on-policy {stats['on_policy']}  "
                  f"grad {stats['grad_norm']}  {stats['seconds']}s  (total {(time.time() - t0) / 60:.1f} min)",
                  flush=True)
            if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
                save_checkpoint(step + 1)

    save_experts(model, out / "experts")
    print(f"\nSaved experts to {out / 'experts'}")
    print(f"Benchmark them with:  sbatch run_aime24.sbatch --experts {out / 'experts'}")


if __name__ == "__main__":
    main()
