#!/bin/bash
# =============================================================================
# Explorer pipeline: submits the training and BF16 evaluation jobs as one chain of dependent Slurm jobs.
# Run from the repository root on an Explorer login node (it only calls sbatch; all work runs in the jobs):
#
#   bash slurm/pipeline.sh               # full chain
#   DRY_RUN=1 bash slurm/pipeline.sh     # print the sbatch commands without submitting
#   S1_RUN=my_s1 S2_RUN=my_s2 bash slurm/pipeline.sh    # other run names under runs/
#
# Chain (afterok: a job starts only if the job it depends on finished successfully):
#   1. Stage 1   slurm/run_sleep_stage1.sbatch  -> runs/$S1_RUN/experts
#   2. Stage 2   slurm/run_sleep_stage2.sbatch  -> runs/$S2_RUN/experts            (after 1)
#   3. AIME24 BF16 base, four samples            slurm/run_aime24.sbatch           (no dependency)
#   4. AIME24 BF16 + Stage 1 experts             slurm/run_aime24.sbatch           (after 1)
#   5. AIME24 BF16 + Stage 2 experts             slurm/run_aime24.sbatch           (after 2)
# If a job fails, Slurm cancels the jobs that depend on it; every script resumes, so resubmitting continues.
# The W8A8 jobs (run_aime24_{b,d}_*.sbatch) verify the hashes of the recorded checkpoints and are submitted separately.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f training/sleep_experts.py ] || { echo "run from the repository: bash slurm/pipeline.sh" >&2; exit 1; }

S1_RUN="${S1_RUN:-sleep_stage1_v2}"
S2_RUN="${S2_RUN:-sleep_stage2}"
SAMPLES="${SAMPLES:-4}"
mkdir -p logs

fake_id=1000
submit() {                     # submit VAR SBATCH_ARGS...: submit the job and store its id in VAR
    local var=$1 out
    shift
    if [ -n "${DRY_RUN:-}" ]; then
        fake_id=$((fake_id + 1))
        echo "sbatch $*"
        printf -v "$var" '%s' "$fake_id"
        return
    fi
    out=$(sbatch --parsable "$@") || { echo "sbatch failed: $*" >&2; exit 1; }
    printf -v "$var" '%s' "${out%%;*}"     # --parsable prints "jobid" or "jobid;cluster"
}

submit j1 slurm/run_sleep_stage1.sbatch --run-name "$S1_RUN"
submit j2 --dependency="afterok:$j1" slurm/run_sleep_stage2.sbatch --stage1-dir "runs/$S1_RUN" --run-name "$S2_RUN"
submit j3 slurm/run_aime24.sbatch --num-samples "$SAMPLES" --run-name "aime24_base_n$SAMPLES"
submit j4 --dependency="afterok:$j1" slurm/run_aime24.sbatch --num-samples "$SAMPLES" --experts "runs/$S1_RUN/experts" \
    --run-name "aime24_stage1_n$SAMPLES"
submit j5 --dependency="afterok:$j2" slurm/run_aime24.sbatch --num-samples "$SAMPLES" --experts "runs/$S2_RUN/experts" \
    --run-name "aime24_stage2_n$SAMPLES"

cat <<EOF
Submitted${DRY_RUN:+ (dry run)}:
  $j1  Stage 1                      runs/$S1_RUN
  $j2  Stage 2 (after $j1)          runs/$S2_RUN
  $j3  AIME24 BF16 base
  $j4  AIME24 BF16 + Stage 1 (after $j1)
  $j5  AIME24 BF16 + Stage 2 (after $j2)
Monitor with: squeue -u \$USER     Logs: logs/
EOF
