#!/usr/bin/env python3
"""
End-to-end pipeline: training, checkpoint export, W8A8 quantization and benchmarking in one command.

Steps, in order (each one is a separate script; this file only connects them):
  check        environment, GPU and cross-folder imports
  stage1       Sleep Stage 1, consolidation          training/sleep_stage1.py
  stage2       Sleep Stage 2, dreaming                training/sleep_stage2.py
  export       copy the Stage 2 experts to the inference location and record their sha256
  quantize     W8A8 GPTQ checkpoint                   quantization/compression/quantize_w8a8.py
  int8-smoke   INT8 runtime and expert check          quantization/runtime/w8a8_int_mm_smoke_local.py
  bench-local  fixed-budget AIME24 benchmark (A-D)    benchmarking/desktop_6144/aime24_thinking_local.py
  eval         AIME24 evaluation, BF16 base and trained checkpoints   benchmarking/evaluation/aime24_eval.py

The cross-folder module path (PYTHONPATH) is set for every step. Steps whose outputs already exist are skipped
(--force reruns them), and the scripts themselves resume interrupted work. Each step's output goes to
logs/pipeline/<time>/<step>.log; a failed step stops the pipeline and prints the command to resume from it.

  python pipeline.py --smoke                         # short end-to-end check on one GPU, outputs under runs/smoke/
  python pipeline.py                                 # full pipeline
  python pipeline.py --experts checkpoints/latest_experts --w8a8 checkpoints/qwen3_4b_w8a8
                                                     # start from supplied checkpoints (no training, no quantization)
  python pipeline.py --from bench-local              # resume from a step
  python pipeline.py --dry-run                       # print the commands only
  python pipeline.py run training/sleep_stage1.py --steps 2    # any script, with the module path set
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULE_DIRS = ("training", "benchmarking/evaluation", "benchmarking/common", "quantization/runtime")
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"   # Qwen/Qwen3-4B commit used by every benchmark
STEPS = ("check", "stage1", "stage2", "export", "quantize", "int8-smoke", "bench-local", "eval")
TRAINING_STEPS = ("stage1", "stage2", "export")

# Small settings for --smoke: every step runs its real code path on a few tokens.
SMOKE = {
    "stage1": ["--steps", "1", "--batch-size", "4", "--gen-len", "64", "--lam", "1", "--kd-weight", "1",
               "--gen-batch", "4", "--no-thinking"],
    "stage2": ["--rounds", "1", "--tasks-per-round", "1", "--max-screen", "1", "--min-correct", "0", "--max-correct", "2",
               "--tau-samples", "2", "--tau-len", "64", "--dreams", "2", "--dream-len", "96", "--keep-top", "1",
               "--keep-random", "1", "--probe-steps", "1", "--gen-batch", "2", "--no-thinking"],
    "quantize": ["--num-samples", "4", "--max-seq-len", "64"],
    "eval": ["--limit", "1", "--max-new-tokens", "32", "--batch-size", "1"],
}


class StepError(Exception):
    """A step failed; the message says why and what to check."""


def module_env():
    """Environment for every child process: cross-folder module path, unbuffered UTF-8 output."""
    env = os.environ.copy()
    paths = [str(ROOT / d) for d in MODULE_DIRS] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


class Pipeline:
    def __init__(self, args):
        self.args = args
        smoke = args.smoke
        self.py = args.python
        self.quant_py = args.quant_python or args.python
        self.stage1_dir = ROOT / "runs" / (args.stage1_run or ("smoke_stage1" if smoke else "sleep_stage1_v2"))
        self.stage2_dir = ROOT / "runs" / (args.stage2_run or ("smoke_stage2" if smoke else "sleep_stage2"))
        out = ROOT / "runs" / "smoke" if smoke else ROOT
        self.experts = Path(args.experts).resolve() if args.experts else (
            out / "experts" if smoke else ROOT / "checkpoints" / "latest_experts")
        self.w8a8 = Path(args.w8a8).resolve() if args.w8a8 else (
            out / "qwen3_4b_w8a8" if smoke else ROOT / "checkpoints" / "qwen3_4b_w8a8")
        self.bench_out = out / "bench_local" if smoke else ROOT / "results" / "aime24_thinking_local_6144"
        self.int8_out = out / "int8_smoke" if smoke else ROOT / "results" / "smoke" / "w8a8_int_mm_e2e"
        self.eval_out = out / "eval" if smoke else ROOT / "results"
        self.log_dir = ROOT / "logs" / "pipeline" / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.summary = {"started": datetime.now().isoformat(timespec="seconds"), "smoke": smoke,
                        "python": self.py, "quant_python": self.quant_py, "steps": {}}

    # -- running commands -------------------------------------------------------------------------------------
    def run(self, step, cmd):
        """Run one command for `step`, streaming its output to the console and the step log."""
        shown = [str(c) for c in cmd[:2]] + ["<inline check>"] if "-c" in cmd[1:2] else [str(c) for c in cmd]
        print("  $ " + " ".join(shlex.quote(c) for c in shown), flush=True)
        if self.args.dry_run:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = self.log_dir / f"{step}.log"
        with log.open("a", encoding="utf-8") as f:
            f.write("$ " + " ".join(map(str, cmd)) + "\n")
            try:
                proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=module_env(), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            except OSError as e:
                raise StepError(f"could not start {cmd[0]}: {e}") from e
            tail = []
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    f.write(line)
                    tail = (tail + [line.rstrip()])[-15:]
                rc = proc.wait()
            finally:
                if proc.poll() is None:          # pipeline interrupted or failed: never leave the GPU job running
                    proc.kill()
                    proc.wait()
        if rc != 0:
            raise StepError(f"command exited with code {rc}. Last output:\n    " + "\n    ".join(tail) +
                            f"\n  Full log: {rel(log)}")

    def extra(self, step, flag_value):
        return (SMOKE.get(step, []) if self.args.smoke else []) + shlex.split(flag_value or "")

    # -- steps ------------------------------------------------------------------------------------------------
    def step_check(self):
        code = (
            "import sys, torch, transformers, datasets\n"
            "assert sys.version_info >= (3, 10), f'Python 3.10+ required, found {sys.version.split()[0]}'\n"
            "assert torch.cuda.is_available(), 'no CUDA GPU visible to PyTorch'\n"
            "import sleep_experts, aime24_eval, w8a8_int_mm   # cross-folder imports through the pipeline path\n"
            "print(f'python {sys.version.split()[0]} | torch {torch.__version__} | transformers {transformers.__version__}'"
            " f' | datasets {datasets.__version__} | GPU {torch.cuda.get_device_name(0)}')\n")
        self.run("check", [self.py, "-c", code])
        if "quantize" in self.selected and not self.w8a8_ready():
            self.run("check", [self.quant_py, "-c", "import llmcompressor; print('llmcompressor', llmcompressor.__version__)"])
        for name, path in (("expert checkpoint", self.experts), ("W8A8 checkpoint", self.w8a8)):
            print(f"  {name}: {rel(path)}")

    def step_stage1(self):
        if self.done(self.stage1_dir / "experts" / "experts.pt"):
            return "skipped: Stage 1 experts already exist"
        self.run("stage1", [self.py, "training/sleep_stage1.py", "--output-dir", "runs", "--run-name",
                            self.stage1_dir.name] + self.extra("stage1", self.args.stage1_args))

    def step_stage2(self):
        if self.done(self.stage2_dir / "experts" / "experts.pt", self.stage2_dir / "stage2_stats.json"):
            return "skipped: Stage 2 experts already exist"
        if not self.args.dry_run and not (self.stage1_dir / "experts" / "experts.pt").exists():
            raise StepError(f"Stage 1 experts not found in {rel(self.stage1_dir / 'experts')}; run the stage1 step first")
        self.run("stage2", [self.py, "training/sleep_stage2.py", "--output-dir", "runs", "--run-name", self.stage2_dir.name,
                            "--stage1-dir", rel(self.stage1_dir)] + self.extra("stage2", self.args.stage2_args))

    def step_export(self):
        src = self.stage2_dir / "experts"
        print(f"  copy {rel(src)} -> {rel(self.experts)}")
        if self.args.dry_run:
            return
        files = [src / "experts.pt", src / "expert_config.json"]
        missing = [rel(p) for p in files if not p.exists()]
        if missing:
            raise StepError(f"missing Stage 2 output: {', '.join(missing)}; run the stage2 step first")
        try:
            cfg = json.loads(files[1].read_text())
            assert {"num_experts", "rank", "top_k", "alpha", "layers"} <= cfg.keys()
        except (ValueError, AssertionError) as e:
            raise StepError(f"{rel(files[1])} is not a valid expert config") from e
        digest = sha256_file(files[0])
        manifest = self.experts / "SOURCE.json"
        if manifest.exists() and json.loads(manifest.read_text()).get("experts.pt_sha256") == digest and not self.args.force:
            return f"skipped: experts already exported (sha256 {digest[:12]})"
        tmp = self.experts.with_name(self.experts.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for f in files:
            shutil.copy2(f, tmp / f.name)
        if sha256_file(tmp / "experts.pt") != digest:
            raise StepError("copied experts.pt does not match the source; check free disk space")
        (tmp / "SOURCE.json").write_text(json.dumps({"source": rel(src), "experts.pt_sha256": digest,
                                                     "expert_config": cfg}, indent=2))
        shutil.rmtree(self.experts, ignore_errors=True)
        tmp.rename(self.experts)
        return f"exported (experts.pt sha256 {digest[:12]})"

    def w8a8_ready(self):
        return (self.w8a8 / "model.safetensors").exists() and (self.w8a8 / "config.json").exists()

    def step_quantize(self):
        if self.w8a8_ready() and not self.args.force:
            return "skipped: W8A8 checkpoint already exists"
        if self.w8a8.exists() and any(self.w8a8.iterdir()) and not self.args.dry_run:
            raise StepError(f"{rel(self.w8a8)} exists but holds no complete checkpoint; delete it and rerun")
        self.run("quantize", [self.quant_py, "quantization/compression/quantize_w8a8.py", "--revision", REVISION,
                              "--out", str(self.w8a8)] + self.extra("quantize", ""))

    def step_int8_smoke(self):
        self.require_checkpoints()
        self.run("int8-smoke", [self.py, "quantization/runtime/w8a8_int_mm_smoke_local.py", "--w8a8", str(self.w8a8),
                                "--experts", str(self.experts), "--revision", REVISION, "--out", str(self.int8_out)])

    def step_bench_local(self):
        self.require_checkpoints()
        self.run("bench-local", [self.py, "benchmarking/desktop_6144/aime24_thinking_local.py", "--w8a8", str(self.w8a8),
                                 "--experts", str(self.experts), "--revision", REVISION, "--out", str(self.bench_out)]
                 + (["--smoke"] if self.args.smoke else []) + shlex.split(self.args.bench_args or ""))

    def step_eval(self):
        base = ["benchmarking/evaluation/aime24_eval.py", "--output-dir", str(self.eval_out)]
        extra = self.extra("eval", self.args.eval_args) or ["--num-samples", "4"]
        runs = [("base", [])]
        if (self.stage1_dir / "experts" / "experts.pt").exists() and not self.args.experts:
            runs.append(("stage1", ["--experts", str(self.stage1_dir / "experts")]))
        runs.append(("stage2", ["--experts", str(self.experts)]))
        for name, flags in runs:
            run_name = ["--run-name", f"{'smoke' if self.args.smoke else 'aime24'}_{name}"]
            self.run("eval", [self.py] + base + flags + run_name + extra)

    # -- helpers ----------------------------------------------------------------------------------------------
    def done(self, *paths):
        return not self.args.force and all(p.exists() for p in paths)

    def require_checkpoints(self):
        if self.args.dry_run:
            return
        if not (self.experts / "experts.pt").exists():
            raise StepError(f"no experts.pt in {rel(self.experts)}; run the training steps or pass --experts DIR")
        if not self.w8a8_ready():
            raise StepError(f"no W8A8 checkpoint in {rel(self.w8a8)}; run the quantize step or pass --w8a8 DIR")

    # -- driver -----------------------------------------------------------------------------------------------
    def plan(self):
        a = self.args
        steps = list(a.steps or STEPS)
        if a.start:
            steps = [s for s in steps if STEPS.index(s) >= STEPS.index(a.start)]
        if a.experts:                       # supplied expert checkpoint: nothing to train or export
            steps = [s for s in steps if s not in TRAINING_STEPS]
        return steps

    def execute(self):
        self.selected = self.plan()
        print(f"Pipeline ({'smoke' if self.args.smoke else 'full'}): {' -> '.join(self.selected)}"
              + ("  [dry run]" if self.args.dry_run else ""), flush=True)
        t_all = time.time()
        for step in self.selected:
            print(f"\n=== {step} ===", flush=True)
            t0 = time.time()
            try:
                note = getattr(self, "step_" + step.replace("-", "_"))()
            except StepError as e:
                self.record(step, "failed", t0, str(e))
                print(f"\nFAILED at step '{step}': {e}\nFix the cause, then resume with:\n  {self.resume_command(step)}",
                      file=sys.stderr)
                return 1
            except KeyboardInterrupt:
                self.record(step, "interrupted", t0, "")
                print(f"\nInterrupted at step '{step}'. Resume with:\n  {self.resume_command(step)}", file=sys.stderr)
                return 130
            except Exception as e:              # a bug in the pipeline itself: report it like a failed step
                self.record(step, "failed", t0, f"{type(e).__name__}: {e}")
                traceback.print_exc()
                print(f"\nFAILED at step '{step}' (pipeline error). Resume with:\n  {self.resume_command(step)}",
                      file=sys.stderr)
                return 1
            status = "planned" if self.args.dry_run else "skipped" if note and note.startswith("skipped") else "ok"
            self.record(step, status, t0, note or "")
            if note:
                print("  " + note)
        print(f"\nPipeline finished in {(time.time() - t_all) / 60:.1f} min")
        for step, r in self.summary["steps"].items():
            print(f"  {step:<12} {r['status']:<8} {r['seconds']:>7.0f} s  {r['note'][:70]}")
        return 0

    @staticmethod
    def resume_command(step):
        """The command line of this run with `--from step` in place of any earlier --from."""
        argv, keep = sys.argv[1:], []
        skip = False
        for a in argv:
            if skip:
                skip = False
            elif a == "--from":
                skip = True
            elif not a.startswith("--from="):
                keep.append(a)
        return " ".join(["python", "pipeline.py"] + [shlex.quote(a) for a in keep] + ["--from", step])

    def record(self, step, status, t0, note):
        self.summary["steps"][step] = {"status": status, "seconds": round(time.time() - t0, 1), "note": note}
        if not self.args.dry_run:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / "summary.json").write_text(json.dumps(self.summary, indent=2))


def run_script(argv):
    """`python pipeline.py run SCRIPT [ARGS...]`: run any repository script with the module path set."""
    if not argv:
        sys.exit("usage: python pipeline.py run SCRIPT [ARGS...]")
    return subprocess.call([sys.executable] + argv, cwd=ROOT, env=module_env())


def main():
    for stream in (sys.stdout, sys.stderr):     # child output may hold characters the console code page lacks
        stream.reconfigure(errors="replace")
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        return run_script(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny settings for every step; outputs under runs/smoke/")
    ap.add_argument("--steps", nargs="+", choices=STEPS, help="run only these steps (default: all)")
    ap.add_argument("--from", dest="start", choices=STEPS, help="start from this step")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--force", action="store_true", help="rerun steps whose outputs already exist")
    ap.add_argument("--python", default=sys.executable, help="interpreter for training and benchmarks (default: this one)")
    ap.add_argument("--quant-python", help="interpreter with llmcompressor for the quantize step (default: --python)")
    ap.add_argument("--experts", help="existing Stage 2 expert folder; skips stage1, stage2 and export")
    ap.add_argument("--w8a8", help="W8A8 checkpoint folder (quantize skips it when complete)")
    ap.add_argument("--stage1-run", help="Stage 1 run name under runs/")
    ap.add_argument("--stage2-run", help="Stage 2 run name under runs/")
    for step in ("stage1", "stage2", "eval", "bench"):
        ap.add_argument(f"--{step}-args", help=f"extra arguments for the {step} script, as one quoted string")
    args = ap.parse_args()
    return Pipeline(args).execute()


if __name__ == "__main__":
    sys.exit(main())
