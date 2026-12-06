#!/bin/bash
# For the TA check: queue the demo four ways, keep the first job that starts, cancel the other three.
#   bash slurm/submit_demo.sh                    # from the repo root, on Explorer's login node
#   DEMO_TEST=1 bash slurm/submit_demo.sh        # a rehearsal: the job stops after the checks
# Submits slurm/demo_apptainer.slurm on an H200 and on an A100 80GB, each in gpu-short and in gpu: 1 h each, or 30 min
# with DEMO_TEST=1 (the repo's limits for the demo and for tests). It checks the queue every 30 s; when a job starts
# it cancels the others, waits for the demo's start-up checks, and prints the SSH tunnel command. More sbatch options
# pass through to all four jobs.
# Ctrl-C stops only the waiting: the jobs stay queued or running (see squeue -u $USER, and scancel).
set -euo pipefail
cd "$(dirname "$0")/.."                                    # the repo root: the job writes logs/demo_<job>.out
mkdir -p logs
A100=(--gres=gpu:a100:1 --constraint=a100@80g)             # without the constraint it can land on a 40 GB A100
TIME=01:00:00; [ "${DEMO_TEST:-0}" = 1 ] && TIME=00:30:00  # a running job's limit can't be raised later
ids=()
for part in gpu-short gpu; do
  ids+=("$(sbatch --parsable --partition="$part" --time=$TIME "$@" slurm/demo_apptainer.slurm)")                # H200
  ids+=("$(sbatch --parsable --partition="$part" --time=$TIME "${A100[@]}" "$@" slurm/demo_apptainer.slurm)")   # A100
done
echo "$(date +%T) queued ${ids[*]} (H200 and A100 in gpu-short, then the same in gpu; limit $TIME)"

ours() {   # "jobid state start" for our four jobs that are still in the queue
  squeue -h -u "$USER" -o '%i %T %S' 2>/dev/null | awk -v ids=" ${ids[*]} " 'index(ids, " " $1 " ")' || true
}
first=""
while [ -z "$first" ]; do
  now=$(ours)
  [ -n "$now" ] || { echo "FAIL: none of ${ids[*]} is in the queue any more; see sacct -j $(IFS=,; echo "${ids[*]}")"; exit 1; }
  first=$(echo "$now" | awk '$2 == "RUNNING"' | sort -k3 | awk 'NR == 1 {print $1}')
  [ -n "$first" ] || sleep 30
done
others=()
for j in "${ids[@]}"; do [ "$j" = "$first" ] || others+=("$j"); done
scancel "${others[@]}" || true
echo "$(date +%T) job $first started on $(squeue -h -j "$first" -o %N 2>/dev/null || echo '?'); cancelled ${others[*]}"

log=logs/demo_$first.out
echo "waiting for the demo, usually 4-13 min; the full log is $log"
until grep -qE 'From your laptop|FAIL|DEMO_TEST passed' "$log" 2>/dev/null || [ -z "$(squeue -h -j "$first" -o %i 2>/dev/null)" ]; do
  sleep 15
done
grep -E 'PHASE|ready after|_PASS|FAIL|WARN|DEMO_TEST|From your laptop' "$log" || echo "the job ended early: see $log"
