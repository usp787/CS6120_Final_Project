#!/bin/bash
# Queue Qwen 3.8 27B on one GPU (slurm/serve_qwen.slurm):
#   bash slurm/submit_qwen.sh <h200|a100> [smoke|serve|run] [more sbatch options]
#   smoke: start, test, stop.     serve: keep serving.
#   run: start, run the command in RUN_CMD, stop:
#     RUN_CMD='python scripts/smoke_generate.py' bash slurm/submit_qwen.sh h200 run
# All run in gpu-short (2 GPUs and 2 running jobs per user) with a 1.5-h limit, the repo's rule for every GPU job.
# Options given after the mode win, e.g. the gpu partition:  bash slurm/submit_qwen.sh h200 serve --partition=gpu
# Env knobs pass through to the job, for example:  HOLD_MIN=5 bash slurm/submit_qwen.sh a100 smoke
set -euo pipefail
GPU=${1:-}; MODE=${2:-smoke}
case $GPU in
  a100) RES=(--gres=gpu:a100:1 --constraint=a100@80g) ;;   # without the constraint it can land on a smaller A100
  h200) RES=(--gres=gpu:h200:1) ;;
  *) echo "usage: bash slurm/submit_qwen.sh <h200|a100> [smoke|serve|run] [more sbatch options]" >&2; exit 2 ;;
esac
case $MODE in
  smoke|serve|run) PART=(--partition=gpu-short --time=01:30:00) ;;   # the repo's 1.5-h rule for GPU jobs
  *) echo "the mode is smoke, serve or run, not '$MODE'" >&2; exit 2 ;;
esac
if [ "$MODE" = run ] && [ -z "${RUN_CMD:-}" ]; then
  echo "run mode needs RUN_CMD, e.g.  RUN_CMD='python scripts/smoke_generate.py' bash slurm/submit_qwen.sh $GPU run" >&2
  exit 2
fi
shift $(( $# < 2 ? $# : 2 ))
cd "$(dirname "$0")/.."                                    # the repo root: the job's logs/ and scripts/ are relative
mkdir -p logs
sbatch "${PART[@]}" "${RES[@]}" --job-name="qwen_${MODE}_${GPU}" --export=ALL,MODE="$MODE" "$@" slurm/serve_qwen.slurm
