#!/bin/bash -l
#SBATCH --job-name=fetch_data
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# CPU only. Downloads Bitext Retail Banking and BANKING77-OOS into data/ with scripts/fetch_data.py, checking every
# file against its source's hash. Its output is committed with the repo, so rerun it only to rebuild those files.
# From the repo root on Explorer:
#   mkdir -p logs && sbatch slurm/fetch_data.slurm

PY=/scratch/$USER/cs6120/venvs/rag/bin/python          # pandas and pyarrow, for the parquet files

module load explorer python/3.13.5                     # explorer: the proxy compute nodes use to reach the internet
set -euo pipefail
echo "job=${SLURM_JOB_ID:-local} node=$(hostname -s) start=$(date -Is)"
"$PY" scripts/fetch_data.py --out data
echo "done $(date -Is)"
