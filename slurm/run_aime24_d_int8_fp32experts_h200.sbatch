#!/bin/bash
# =============================================================================
# D copy (W8A8 INT8 + latest Sleep experts in FP32) of slurm/run_aime24_b_int8_h200.sbatch (H200 B job 12500310): same
# resources, seed 0, batch 19. Only the D-specific lines differ: runner, --experts, --batch-size 19, MAX_LAUNCHES=1.
# B header (the D runner adds the FP32 Sleep experts and their checks): AIME24, all 30 questions, THINKING MODE, config B only: W8A8 INT8 Qwen3-4B base (existing checkpoint, sha256
# 36a6450b..., no Sleep experts), run through Yogesh's aime24_eval code path
# (benchmarking/explorer_h200_32k/aime24_b_int8_thinking.py): his load_problems / build_prompt (problem, blank line,
# "Please reason step by step, and put your final answer within \boxed{}.", enable_thinking=True) / generate_batch
# (batched eager model.generate, SDPA, dynamic KV cache, sampling 0.6 / 0.95 / 20 / 0, torch.manual_seed(seed * 100003 + b))
# / auto_batch_size / extract_answer + is_correct (with the </think> fallback).
# max_new_tokens = 32768 - longest prompt (total context 32768). Seed 0 only (30 records).
# Strict INT8 validation on the allocated H200 (252 torch._int_mm + INT8 GEMM kernels, no experts, full-size KV
# memory check) runs first; the benchmark starts only if it passes.
# This is the script of the reported H200 D run (job 12507228); only paths and comments differ (see README).
#
# Recovery: if Python exits non-zero, or exits 0 with records missing, the exit code and the tail of the .err go to
# $CTL/status.log (the runner also writes BLOCKER.json and diagnostics/), $CTL/STATUS becomes WAITING and the job
# holds the GPU for up to MAX_WAIT_S without relaunching anything:
#   touch $CTL/RELAUNCH   (only after a fix is validated) -> relaunch on the same GPU, resuming from saved records
#   touch $CTL/STOP       -> release the GPU now
# Released when 30 questions are saved, after MAX_WAIT_S without a relaunch, when fewer than MIN_LEFT_S remain,
# after MAX_LAUNCHES launches, or at the wall-time limit.
#
# Submit / resume (same command; completed (seed, question) records are skipped, never overwritten) from the
# repository root, after placing the W8A8 checkpoint and the Stage 2 experts (see README):
#   mkdir -p logs
#   sbatch slurm/run_aime24_d_int8_fp32experts_h200.sbatch
#   W8A8_DIR=/path/to/qwen3_4b_w8a8 EXPERTS_DIR=/path/to/latest_experts sbatch slurm/run_aime24_d_int8_fp32experts_h200.sbatch
#   sbatch --account=<your_account> slurm/run_aime24_d_int8_fp32experts_h200.sbatch      # non-default account
# =============================================================================
#SBATCH --job-name=aime24-d-int8-h200
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -o pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
[ -f training/sleep_experts.py ] || { echo "Submit from the repository root: sbatch slurm/<script>.sbatch"; exit 1; }
# The scripts import each other across folders (see README, "Python path")
export PYTHONPATH="$PWD/training:$PWD/benchmarking/evaluation:$PWD/benchmarking/common:$PWD/quantization/runtime${PYTHONPATH:+:$PYTHONPATH}"
W8A8="${W8A8_DIR:-checkpoints/qwen3_4b_w8a8}"     # existing checkpoint, read only; sha256 checked by the runner
RUNNER=benchmarking/explorer_h200_32k/aime24_d_int8_fp32experts_thinking.py
EXPERTS="${EXPERTS_DIR:-checkpoints/latest_experts}"   # Stage 2 experts (experts.pt + expert_config.json), read only; sha256 checked by the runner

module load anaconda3/2024.06 cuda/12.8.0
eval "$(conda shell.bash hook)"
conda activate "$HOME/envs/pydl"

export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
export HF_HUB_OFFLINE=1            # use the cached Qwen3-4B revision and AIME24 dataset only
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # no CUDA graphs here; growing dynamic KV cache

OUT=results/aime24_d_int8_fp32experts_think_ctx32768_h200
CTL="$OUT/control"
ERR="logs/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.err"
MAX_LAUNCHES=1
MAX_WAIT_S=3600
MIN_LEFT_S=900
POLL_S=30
CODE="$RUNNER benchmarking/evaluation/aime24_eval.py benchmarking/common/aime24_bench.py benchmarking/common/aime24_ab30_timed.py
      benchmarking/common/aime24_graph_ab30.py benchmarking/common/aime24_graph_bench.py benchmarking/common/aime24_graph_test.py
      quantization/runtime/w8a8_int_mm.py quantization/runtime/w8a8_int_mm_smoke_local.py benchmarking/common/bf16_smoke_test.py
      training/sleep_experts.py"
mkdir -p "$OUT" logs "$CTL"
rm -f "$CTL/RELAUNCH" "$CTL/STOP"            # signals left from an earlier job never act on this one

status() {                                   # STATUS: current state word; status.log: full history
    echo "$1" > "$CTL/STATUS"
    echo "$(date '+%F %T') job $SLURM_JOB_ID: $*" | tee -a "$CTL/status.log"
}
left_s() {                                   # wall time left in seconds (squeue %L: [D-]HH:MM:SS or MM:SS)
    local t d=0 a b c
    t=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null) || return
    [ -z "$t" ] && return
    [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
    IFS=: read -r a b c <<< "$t"
    [ -z "$c" ] && { c=$b; b=$a; a=0; }
    echo $(( d * 86400 + 10#$a * 3600 + 10#$b * 60 + 10#$c ))
}
done_counts() {                              # saved (seed, question) records for D
    python - "$OUT" <<'EOF'
import glob, json, sys
ids = set()
for c in "D":
    for f in glob.glob(f"{sys.argv[1]}/runs/{c}-*/generations.jsonl"):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
                ids.add((r["seed"], r["id"]))
            except Exception:
                pass
print(len(ids))
EOF
}
trap 'status TERMINATED "SIGTERM (wall-time limit or scancel); saved records: D $(done_counts)"; exit 143' TERM

echo "Job $SLURM_JOB_ID on $(hostname) - $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "W8A8 $W8A8 (read only; sha256 checked by the runner)" | tee -a "$CTL/status.log"

# preflight: an H200 (sm90) and the tested env; torch._int_mm exact on Qwen3-4B shapes (padded M=1, M=32)
python - <<'EOF' 2>&1 | tee -a "$CTL/status.log"
import sys, torch
from w8a8_int_mm import int_mm_padded
name, cap = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
ok = "H200" in name and cap == (9, 0) and torch.__version__ == "2.8.0+cu128"          # H200 (sm90) only
g = torch.Generator().manual_seed(0)
for m, k, n in [(1, 2560, 4096), (1, 2560, 1024), (1, 9728, 2560), (32, 2560, 9728)]:
    x = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=g)
    w = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=g)           # [N, K] as saved; .t() as in W8A8Linear
    acc, pad = int_mm_padded(x.cuda(), w.cuda().t())
    exact = acc.dtype == torch.int32 and torch.equal(acc.cpu().long(), x.long() @ w.long().t())
    print(f"preflight _int_mm M={m} K={k} N={n} pad={pad}: {acc.dtype}, exact {exact}")
    ok &= exact
print(f"preflight {name} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB) sm{cap[0]}{cap[1]} torch {torch.__version__}: {'PASSED' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
EOF
if [ $? -ne 0 ]; then status RELEASED "preflight failed; no benchmark"; exit 1; fi

launch=0
while true; do
    launch=$((launch + 1))
    status RUNNING "launch $launch; $(left_s)s left; saved D $(done_counts); code $(sha256sum $CODE | awk '{printf "%s:%s ", $2, substr($1, 1, 8)}')"
    python -u "$RUNNER" --w8a8 "$W8A8" --experts "$EXPERTS" --batch-size 19 --seeds 0 \
        --out "$OUT" --log "$OUT/progress.log" --expect-inputs benchmarking/explorer_h200_32k/aime24_expected_inputs.json &
    wait $!
    rc=$?
    nB=$(done_counts)
    if [ "$rc" -eq 0 ] && [ "$nB" -ge 30 ]; then
        status DONE "launch $launch finished; saved D $nB; releasing the GPU"
        exit 0
    fi
    status WAITING "launch $launch exited with code $rc; saved D $nB; waiting for $CTL/RELAUNCH or $CTL/STOP"
    { echo "---- tail of $ERR after launch $launch (rc $rc)"; tail -n 40 "$ERR"; } >> "$CTL/status.log"
    if [ "$launch" -ge "$MAX_LAUNCHES" ]; then
        status RELEASED "max launches ($MAX_LAUNCHES) reached"
        exit "$rc"
    fi
    waited=0
    while true; do
        if [ -e "$CTL/STOP" ]; then rm -f "$CTL/STOP"; status RELEASED "STOP requested"; exit "$rc"; fi
        if [ -e "$CTL/RELAUNCH" ]; then rm -f "$CTL/RELAUNCH"; break; fi
        L=$(left_s)
        if [ -n "$L" ] && [ "$L" -lt "$MIN_LEFT_S" ]; then status RELEASED "only ${L}s left"; exit "$rc"; fi
        if [ "$waited" -ge "$MAX_WAIT_S" ]; then status RELEASED "no relaunch within ${MAX_WAIT_S}s"; exit "$rc"; fi
        sleep "$POLL_S" &
        wait $!
        waited=$((waited + POLL_S))
    done
done
