#!/bin/bash
# For the TA check: queue the demo on an H200 and on an A100 80GB, keep the first job that starts, cancel the other.
#   bash slurm/submit_demo.sh                    # from the repo root, on Explorer's login node
#   DEMO_TEST=1 bash slurm/submit_demo.sh        # a rehearsal: the job stops after the checks
# Each of the two jobs may start in gpu-short or in gpu (sbatch --partition=gpu-short,gpu takes whichever starts it
# first): 1 h each, or 30 min with DEMO_TEST=1 (the repo's limits for the demo and for tests). It checks the queue
# every 30 s; when a job starts it cancels the other, waits for the demo's start-up checks, and prints the SSH tunnel
# command. More sbatch options pass through to both jobs.
# Why one job per GPU type and not one per partition: the two partitions share the same nodes, so two H200 (or two
# A100) jobs often start together on one node. When one of your jobs ends, Explorer's epilog
# (/etc/slurm/epilog.d/00-slurm.epilog.clean.sh) kills all your processes on that node unless its squeue check sees
# another job of yours there, and on 2026-12-07 that check missed: cancelling 12478898 SIGKILLed 12478896 on d1028.
# H200 and A100 jobs never share a node. For the same reason, run no other GPU job while the demo is up.
# Ctrl-C stops only the waiting: the jobs stay queued or running (see squeue -u $USER, and scancel).
set -euo pipefail
cd "$(dirname "$0")/.."                                    # the repo root: the job writes logs/demo_<job>.out
mkdir -p logs
A100=(--gres=gpu:a100:1 --constraint=a100@80g)             # without the constraint it can land on a 40 GB A100
TIME=01:00:00; [ "${DEMO_TEST:-0}" = 1 ] && TIME=00:30:00  # a running job's limit can't be raised later
PARTS=--partition=gpu-short,gpu
ids=("$(sbatch --parsable $PARTS --time=$TIME "$@" slurm/demo_apptainer.slurm)")                  # H200
ids+=("$(sbatch --parsable $PARTS --time=$TIME "${A100[@]}" "$@" slurm/demo_apptainer.slurm)")    # A100
echo "$(date +%T) queued ${ids[*]} (H200, then A100; each in gpu-short or gpu; limit $TIME)"

ours() {   # "jobid state start" for our jobs that are still in the queue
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
[ -n "$(squeue -h -j "$first" -o %i 2>/dev/null)" ] || sacct -X -j "$first" -o JobID,Partition,State,ExitCode,Elapsed,NodeList
