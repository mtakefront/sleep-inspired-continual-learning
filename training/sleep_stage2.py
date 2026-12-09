#!/usr/bin/env python3
"""
Stage 2 of "Language Models Need Sleep" (Behrouz et al., arXiv 2606.03979, Section 3.4):
dreaming, adapted to math reasoning on Qwen3-4B. Starts from the Stage 1 experts.

The paper tests dreaming on SQuAD and ARC, not on math, so the math version here is our
adaptation of Section 3.4:

  Paper                                          Here
  ---------------------------------------------  ---------------------------------------------
  a task (C, tau)                                C   = one of the 3,200 Stage 1 problems
                                                 tau = correct answers out of --tau-samples
                                                       attempts at C (thinking on)
  m dreams ~ LM(.|C); every router also turns    --dreams new practice problems, each with a
  on one random expert                           worked solution, written from C (thinking off)
  keep top-k by gradient importance, plus b      keep --keep-top by the norm of the SFT-loss
  random dreams for diversity                    gradient w.r.t. the experts, plus --keep-random
  isolated instance, LoRA SFT on one dream,      hand-written LoRA on the MLPs, reset for every
  reward 1 if tau improves, else 0               dream; reward 1 if more attempts are correct
                                                 than before (same sampling seed both times)
  ReST-EM, following SEAL                        after each round, train the experts on every
                                                 rewarded dream, two ways:
                                                   (a) C -> the dream        (dream better)
                                                   (b) dream problem -> its solution (the math)

Tasks are problems with an integer answer that the model solves only sometimes
(--min-correct to --max-correct of the attempts), so "improved" can be measured.
Training uses only the synthetic dreams; no new DeepScaleR problems are used.

Resumable: every finished task is saved, and a finished round is never redone. Re-running
the same command continues.

  python sleep_stage2.py                                     # 2 rounds x 32 tasks
  python sleep_stage2.py --rounds 1 --tasks-per-round 2 --dreams 3 --tau-samples 4 --no-thinking \\
      --tau-len 768 --dream-len 384 --run-name sleep_stage2_smoke     # quick test
"""

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from aime24_eval import SAMPLING, build_prompt, extract_answer, final_response, is_correct, normalize_answer
from sleep_stage1 import (_ngrams, _words, generate_ids, load_training_problems, read_teacher_rows,
                          response_logits, select_clean)

DREAM_INSTRUCTION = (
    "Do not solve this problem. Instead, write ONE new practice problem that uses the same key "
    "ideas and techniques, but is a different problem with a different answer. Then write a "
    "complete, careful worked solution to your new problem, ending with its final answer in "
    "\\boxed{}.\n\nUse exactly this format:\nProblem: <your new problem>\nSolution: <your worked solution>"
)
DREAM_RE = re.compile(r"^\s*[*#]*\s*problem\s*[*:]*\s*(.+?)\n\s*[*#]*\s*solution\s*[*:]*\s*(.+)$", re.I | re.S)


# ----------------------------------------------------------------------------
# Text helpers (no GPU needed)
# ----------------------------------------------------------------------------
def dream_prompt(tok, problem):
    msg = "Here is a competition math problem:\n\n<problem>\n" + problem + "\n</problem>\n\n" + DREAM_INSTRUCTION
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def parse_dream(text):
    """(practice problem, worked solution), or None if the dream doesn't follow the format
    or its solution has no final \\boxed{} answer."""
    m = DREAM_RE.match(final_response(text).strip())
    if not m:
        return None
    problem, solution = m.group(1).strip(), m.group(2).strip()
    if len(problem) < 20 or extract_answer(solution) is None:
        return None
    return problem, solution


def is_copy(dream_problem, problem, threshold=0.5):
    """True if the dream mostly repeats the original problem (>= threshold of its word 8-grams)."""
    words = _words(problem)
    n = 8 if len(words) >= 16 else 4
    grams = _ngrams(words, n)
    if not grams:
        return False
    return len(grams & _ngrams(_words(dream_problem), n)) / len(grams) >= threshold


def has_int_answer(p):
    return isinstance(normalize_answer(p.get("answer")), int)


def select_dreams(scores, keep_top, keep_random, rng):
    """scores: {dream index: importance}. Top `keep_top` by score, then `keep_random` of the rest."""
    ranked = sorted(scores, key=lambda j: -scores[j])
    top, rest = ranked[:keep_top], sorted(ranked[keep_top:])
    return top + rng.sample(rest, min(keep_random, len(rest)))


def task_seed(args, r, idx):
    return args.seed * 1_000_003 + r * 10_007 + idx


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------
# Model steps
# ----------------------------------------------------------------------------
class Ctx:
    """tok, model, experts, probe, args, sampling, dream_sampling, pad_id, eos_ids, end_id,
    gen_batch, student_ids {idx: ids}, dream_ids {idx: ids}"""


def attempts(ctx, problems, n, seed):
    """n sampled answers (thinking on) to each problem, in one batched call."""
    torch.manual_seed(seed)
    prompts = [ctx.student_ids[p["idx"]] for p in problems for _ in range(n)]
    outs = generate_ids(ctx.model, prompts, ctx.args.tau_len, ctx.sampling, ctx.pad_id, ctx.eos_ids,
                        ctx.gen_batch)
    texts = [ctx.tok.decode(o, skip_special_tokens=True) for o in outs]
    return [texts[i * n:(i + 1) * n] for i in range(len(problems))]


def count_correct(texts, answer):
    return sum(is_correct(extract_answer(t), answer) for t in texts)


def tau(ctx, p, seed):
    """The paper's tau for task C: how many of --tau-samples attempts at C are correct."""
    return count_correct(attempts(ctx, [p], ctx.args.tau_samples, seed)[0], p["answer"])


def generate_dreams(ctx, p, seed):
    from sleep_experts import random_expert

    torch.manual_seed(seed)
    with random_expert(ctx.model):
        return generate_ids(ctx.model, [ctx.dream_ids[p["idx"]]] * ctx.args.dreams, ctx.args.dream_len,
                            ctx.dream_sampling, ctx.pad_id, ctx.eos_ids, ctx.gen_batch)


def sft_example(ctx, problem, solution):
    """(prompt ids, response ids) for 'solve this practice problem' -> its worked solution."""
    prompt = ctx.tok(build_prompt(ctx.tok, problem, thinking=False))["input_ids"]
    resp = ctx.tok(solution, add_special_tokens=False)["input_ids"][:ctx.args.dream_len] + [ctx.end_id]
    return prompt, resp


def sft_loss(model, prompt_ids, resp_ids):
    logits = response_logits(model, prompt_ids, resp_ids)
    return F.cross_entropy(logits.float(), torch.tensor(resp_ids, device=logits.device))


def grad_score(ctx, example):
    """Importance of a dream: norm of the gradient of its SFT loss w.r.t. the experts."""
    ctx.model.train()
    for p in ctx.experts:
        p.grad = None
    sft_loss(ctx.model, *example).backward()
    sq = sum(float(p.grad.float().pow(2).sum()) for p in ctx.experts if p.grad is not None)
    for p in ctx.experts:
        p.grad = None
    return math.sqrt(sq)


def fit_probe(ctx, example, seed):
    """Fine-tune the probe LoRA (only) on one dream, starting from the reset state."""
    from sleep_experts import reset_probe, set_trainable

    a = ctx.args
    reset_probe(ctx.model, seed)
    set_trainable(ctx.experts, False)
    set_trainable(ctx.probe, True)
    opt = torch.optim.AdamW(ctx.probe, lr=a.probe_lr, weight_decay=0.0)
    ctx.model.train()
    losses = []
    for _ in range(a.probe_steps):
        opt.zero_grad(set_to_none=True)
        loss = sft_loss(ctx.model, *example)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctx.probe, 1.0)
        opt.step()
        losses.append(round(loss.item(), 4))
    opt.zero_grad(set_to_none=True)
    set_trainable(ctx.probe, False)
    set_trainable(ctx.experts, True)
    return losses


def run_task(ctx, p, r):
    """One task: tau before, m dreams, select, test each selected dream, reward."""
    from sleep_experts import reset_probe

    a, t0 = ctx.args, time.time()
    seed = task_seed(a, r, p["idx"])
    before = tau(ctx, p, seed)

    dreams = []
    for ids in generate_dreams(ctx, p, seed + 1):
        text = ctx.tok.decode(ids, skip_special_tokens=True)
        parsed = parse_dream(text)
        d = {"ids": ids, "text": text, "valid": parsed is not None, "copy": False, "selected": False}
        if parsed:
            d["problem"], d["solution"] = parsed
            d["copy"] = is_copy(parsed[0], p["problem"])
        dreams.append(d)

    scores = {}
    for j, d in enumerate(dreams):
        if d["valid"] and not d["copy"]:
            d["score"] = scores[j] = round(grad_score(ctx, sft_example(ctx, d["problem"], d["solution"])), 4)
    chosen = select_dreams(scores, a.keep_top, a.keep_random, random.Random(seed))

    for j in chosen:
        d = dreams[j]
        d["probe_loss"] = fit_probe(ctx, sft_example(ctx, d["problem"], d["solution"]), seed + 2 + j)
        d["after"] = tau(ctx, p, seed)                       # same seed as `before`
        d["reward"] = int(d["after"] > before)
        d["selected"] = True
        reset_probe(ctx.model, 0)                            # back to the unmodified model
    return {"idx": p["idx"], "round": r, "before": before, "n": a.tau_samples, "dreams": dreams,
            "seconds": round(time.time() - t0)}


def pick_tasks(ctx, pool, r, path):
    """Screen candidates in a fixed order until --tasks-per-round of them qualify.
    Screening results are saved, so a resumed run picks the same tasks."""
    a = ctx.args
    order = list(pool)
    random.Random(a.seed * 31 + r).shuffle(order)
    screened = {row["idx"]: row["correct"] for row in read_jsonl(path)}
    ok = lambda p: a.min_correct <= screened[p["idx"]] <= a.max_correct
    k = next((i for i, p in enumerate(order) if p["idx"] not in screened), len(order))
    per_batch = max(1, ctx.gen_batch // a.tau_samples)
    t0 = time.time()
    with path.open("a") as f:
        while sum(ok(p) for p in order[:k]) < a.tasks_per_round and k < min(len(order), a.max_screen):
            chunk = order[k:k + per_batch]
            k += len(chunk)
            for p, texts in zip(chunk, attempts(ctx, chunk, a.tau_samples, a.seed * 7919 + r * 100_003 + chunk[0]["idx"])):
                screened[p["idx"]] = count_correct(texts, p["answer"])
                f.write(json.dumps({"idx": p["idx"], "correct": screened[p["idx"]]}) + "\n")
            f.flush()
            print(f"  screening: {k} checked, {sum(ok(p) for p in order[:k])}/{a.tasks_per_round} usable "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    tasks = [p for p in order[:k] if ok(p)][:a.tasks_per_round]
    counts = [screened[p["idx"]] for p in order[:k]]
    stats = {"screened": k, "usable": len(tasks),
             "never_correct": sum(c < a.min_correct for c in counts),
             "too_easy": sum(c > a.max_correct for c in counts)}
    return tasks, stats


def m_step(ctx, records, r):
    """ReST-EM update: train the experts on every rewarded dream, (a) C -> dream and
    (b) dream problem -> solution."""
    from sleep_experts import set_trainable

    a = ctx.args
    examples = []
    for rec in records:
        for d in rec["dreams"]:
            if d.get("reward"):
                examples.append((ctx.dream_ids[rec["idx"]], d["ids"]))                 # (a)
                examples.append(sft_example(ctx, d["problem"], d["solution"]))         # (b)
    if not examples:
        return {"rewarded_dreams": 0, "examples": 0, "updates": 0}
    set_trainable(ctx.probe, False)
    set_trainable(ctx.experts, True)
    opt = torch.optim.AdamW(ctx.experts, lr=a.lr, weight_decay=0.0)
    rng, losses = random.Random(a.seed + r), []
    ctx.model.train()
    for _ in range(a.m_epochs):
        order = examples[:]
        rng.shuffle(order)
        for b in range(0, len(order), a.m_batch):
            batch = order[b:b + a.m_batch]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for prompt, resp in batch:
                loss = sft_loss(ctx.model, prompt, resp)
                (loss / len(batch)).backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(ctx.experts, 1.0)
            opt.step()
            losses.append(round(total / len(batch), 4))
    opt.zero_grad(set_to_none=True)
    return {"rewarded_dreams": len(examples) // 2, "examples": len(examples), "updates": len(losses),
            "loss_first": losses[0], "loss_last": losses[-1]}


def round_summary(records):
    ds = [d for rec in records for d in rec["dreams"]]
    tested = [d for d in ds if d["selected"]]
    return {"tasks": len(records), "dreams": len(ds), "valid": sum(d["valid"] for d in ds),
            "copies": sum(d["copy"] for d in ds), "tested": len(tested),
            "rewarded": sum(d["reward"] for d in tested),
            "reward_rate": round(sum(d["reward"] for d in tested) / max(1, len(tested)), 3),
            "minutes": round(sum(rec["seconds"] for rec in records) / 60, 1)}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--stage1-dir", default="runs/sleep_stage1_v2",
                    help="Stage 1 run folder: its experts are the starting point, its problems the tasks")
    ap.add_argument("--rounds", type=int, default=2, help="ReST-EM rounds")
    ap.add_argument("--tasks-per-round", type=int, default=32)
    ap.add_argument("--dreams", type=int, default=6, help="dreams generated per task (paper's m)")
    ap.add_argument("--keep-top", type=int, default=2, help="dreams kept by gradient importance (paper's k)")
    ap.add_argument("--keep-random", type=int, default=1, help="extra random dreams kept (paper's b)")
    ap.add_argument("--tau-samples", type=int, default=8, help="attempts at C for tau")
    ap.add_argument("--tau-len", type=int, default=2048, help="max tokens per attempt")
    ap.add_argument("--min-correct", type=int, default=1, help="task must be solved at least this often")
    ap.add_argument("--max-correct", type=int, default=None, help="and at most this often (default: samples - 2)")
    ap.add_argument("--max-screen", type=int, default=None,
                    help="stop looking for tasks after this many problems (default: 8 x tasks per round)")
    ap.add_argument("--dream-len", type=int, default=1024, help="max tokens per dream")
    ap.add_argument("--probe-rank", type=int, default=16)
    ap.add_argument("--probe-alpha", type=float, default=32)
    ap.add_argument("--probe-lr", type=float, default=1e-3)
    ap.add_argument("--probe-steps", type=int, default=5, help="LoRA steps on one dream")
    ap.add_argument("--lr", type=float, default=2e-5, help="ReST-EM update of the experts")
    ap.add_argument("--m-epochs", type=int, default=2)
    ap.add_argument("--m-batch", type=int, default=8)
    ap.add_argument("--no-thinking", action="store_true", help="tau attempts without thinking")
    ap.add_argument("--gen-batch", type=int, default=0, help="0 = from free GPU memory, max 64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default="sleep_stage2")
    ap.add_argument("--output-dir", default="runs")
    args = ap.parse_args()
    if args.max_correct is None:
        args.max_correct = args.tau_samples - 2
    if args.max_screen is None:
        args.max_screen = 8 * args.tasks_per_round

    out = Path(args.output_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    # The exact 3,200 problems Stage 1 trained on (same seed, same leak filter)
    stage1 = Path(args.stage1_dir)
    s1 = argparse.Namespace(**json.loads((stage1 / "args.json").read_text()))
    problems, _ = load_training_problems(s1)
    need = s1.steps * s1.batch_size
    if getattr(s1, "lam", 0.5) >= 1.0 and getattr(s1, "kd_weight", 0.5) >= 1.0:
        problems = problems[:need]   # pure on-policy Stage 1: no teacher data, trained on the first `need` problems
    else:
        problems = select_clean(problems, read_teacher_rows(stage1 / "teacher_data.jsonl"), need)
    if len(problems) != need:
        raise SystemExit(f"Rebuilt {len(problems)} Stage 1 problems, expected {need}. Is {stage1} a finished "
                         "Stage 1 run (args.json and teacher_data.jsonl)?")
    usable = [p for p in problems if has_int_answer(p)]
    print(f"Stage 1 problems: {len(problems)}, with an integer answer: {len(usable)}", flush=True)

    from aime24_eval import auto_batch_size, check_gpu, load_model
    from sleep_experts import (add_probe_lora, count_expert_params, expert_parameters, load_experts,
                               save_experts, set_trainable)

    done_rounds = [r for r in range(1, args.rounds + 1) if (out / f"round_{r}" / "done").exists()]
    start_dir = out / f"round_{done_rounds[-1]}" / "experts" if done_rounds else stage1 / "experts"
    thinking = not args.no_thinking
    tok, model = load_model(args.model, check_gpu())
    load_experts(model, start_dir)
    experts = expert_parameters(model)
    probe = add_probe_lora(model, args.probe_rank, args.probe_alpha)
    set_trainable(probe, False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print(f"Loaded experts from {start_dir} ({count_expert_params(model) / 1e6:.1f}M) | probe LoRA "
          f"{sum(p.numel() for p in probe) / 1e6:.1f}M", flush=True)

    ctx = Ctx()
    ctx.tok, ctx.model, ctx.experts, ctx.probe, ctx.args = tok, model, experts, probe, args
    ctx.sampling = SAMPLING["thinking" if thinking else "non_thinking"]
    ctx.dream_sampling = SAMPLING["non_thinking"]
    ctx.pad_id = tok.pad_token_id
    eos = model.generation_config.eos_token_id
    ctx.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.pad_token_id}
    ctx.end_id = tok.convert_tokens_to_ids("<|im_end|>")
    ctx.student_ids = {p["idx"]: tok(build_prompt(tok, p["problem"], thinking))["input_ids"] for p in usable}
    ctx.dream_ids = {p["idx"]: tok(dream_prompt(tok, p["problem"]))["input_ids"] for p in usable}
    longest = max(len(x) for x in list(ctx.student_ids.values()) + list(ctx.dream_ids.values()))
    ctx.gen_batch = args.gen_batch or min(64, auto_batch_size(model, longest + max(args.tau_len, args.dream_len), 64))
    print(f"Longest prompt {longest} tokens | tau {args.tau_samples} x {args.tau_len} tokens | "
          f"dreams {args.dreams} x {args.dream_len} tokens | gen batch {ctx.gen_batch}", flush=True)

    used = set()
    for r in range(1, args.rounds + 1):
        rd = out / f"round_{r}"
        if r in done_rounds:
            used |= {rec["idx"] for rec in read_jsonl(rd / "tasks.jsonl")}
            print(f"Round {r}: already done", flush=True)
            continue
        rd.mkdir(exist_ok=True)
        print(f"\nRound {r}/{args.rounds}", flush=True)
        tasks, sstats = pick_tasks(ctx, [p for p in usable if p["idx"] not in used], r, rd / "screen.jsonl")
        print(f"  tasks: {sstats['usable']} | screened {sstats['screened']}: {sstats['never_correct']} never "
              f"solved, {sstats['too_easy']} too easy", flush=True)

        records = {rec["idx"]: rec for rec in read_jsonl(rd / "tasks.jsonl")}
        with (rd / "tasks.jsonl").open("a") as f:
            for t, p in enumerate(tasks, 1):
                if p["idx"] in records:
                    continue
                rec = run_task(ctx, p, r)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                records[p["idx"]] = rec
                tested = [d for d in rec["dreams"] if d["selected"]]
                print(f"  task {t}/{len(tasks)} (problem {p['idx']}): before {rec['before']}/{args.tau_samples} | "
                      f"dreams {sum(d['valid'] for d in rec['dreams'])}/{args.dreams} valid, "
                      f"{sum(d['copy'] for d in rec['dreams'])} copies | after {[d['after'] for d in tested]} | "
                      f"rewarded {sum(d['reward'] for d in tested)}/{len(tested)} | {rec['seconds'] / 60:.1f} min",
                      flush=True)

        recs = [records[p["idx"]] for p in tasks]
        summary = round_summary(recs)
        t0 = time.time()
        summary["update"] = m_step(ctx, recs, r)
        summary["update"]["minutes"] = round((time.time() - t0) / 60, 1)
        summary["screening"] = sstats
        save_experts(model, rd / "experts")
        (rd / "round_stats.json").write_text(json.dumps(summary, indent=2))
        (rd / "done").write_text("")
        used |= {p["idx"] for p in tasks}
        u = summary["update"]
        print(f"Round {r} done: {summary['rewarded']}/{summary['tested']} tested dreams rewarded "
              f"({100 * summary['reward_rate']:.0f}%) | {summary['valid']}/{summary['dreams']} dreams valid | "
              f"update on {u['examples']} examples" + (f", loss {u['loss_first']} -> {u['loss_last']}"
                                                       if u["updates"] else " (nothing rewarded: experts unchanged)"),
              flush=True)

    save_experts(model, out / "experts")
    stats = {f"round_{r}": json.loads((out / f"round_{r}" / "round_stats.json").read_text())
             for r in range(1, args.rounds + 1)}
    (out / "stage2_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"\nSaved experts to {out / 'experts'}")
    print(f"Benchmark them with:  sbatch run_aime24.sbatch --experts {out / 'experts'}")


if __name__ == "__main__":
    main()
