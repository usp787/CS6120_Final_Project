#!/bin/bash -l
#SBATCH --job-name=cold_setup
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Tests the published app image the way `docker run` or `docker compose up` uses it on a new machine. The assets folder
# starts empty, so docker/entrypoint.sh downloads the three models from Hugging Face, builds the FAQ snapshot and the
# Qwen3-Embedding index, fine-tunes DistilBERT ("setup"), and stops. The job then compares what was built with the
# files the evaluation used. From the repo root:
#   CT_DIR=/scratch/$USER/cs6120/sif_test/cold ONLY=app sbatch slurm/pull_images.slurm   # CPU: pull the image
#   sbatch --dependency=afterok:<pull job> slurm/test_cold_setup.slurm                     # GPU: set up from nothing
#   DEMO_TEST=1 FRESH_ASSETS=<assets folder printed below> APP_SIF=/scratch/$USER/cs6120/sif_test/cold/app.sif \
#     sbatch --dependency=afterok:<this job> slurm/demo_apptainer.slurm                    # the demo on those assets
# The container gets a clean environment (--cleanenv) and its own home folder, so nothing from ~/.local, ~/.cache or
# the host's HF_HOME is used. vLLM's weights are not downloaded here (56 GB); the demo uses the copy on scratch.
# Knobs: APP_SIF (default sif_test/cold/app.sif), OUT (a folder that must not exist yet), TAG (full).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ROOT=/scratch/$USER/cs6120
JOB=${SLURM_JOB_ID:-local}
TAG=${TAG:-full}
APP_SIF=${APP_SIF:-$ROOT/sif_test/cold/app.sif}
OUT=${OUT:-$ROOT/sif_test/cold/assets_$JOB}
[ -f "$APP_SIF" ] || { echo "FAIL: no $APP_SIF; pull it first (see the top of this file)"; exit 1; }
[ ! -e "$OUT" ] || { echo "FAIL: $OUT exists; this test needs a folder that doesn't"; exit 1; }
mkdir -p "$OUT/home"
echo "job=$JOB node=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) start=$(date -Is)"
echo "image: $APP_SIF"; apptainer inspect "$APP_SIF" | grep -E 'image\.(revision|created)' || true
echo "assets: $OUT"

ISO=(--cleanenv --home "$OUT/home" --env ASSETS="$OUT",HF_HOME="$OUT/hf_cache",PYTHONNOUSERSITE=1)
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || ISO+=(--env CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES")
# Compute nodes reach the internet through the proxy that `module load explorer` sets; --cleanenv drops it, so hand
# it over (APPTAINERENV_ variables pass even with --cleanenv). A machine running docker would have plain internet.
module load explorer >/dev/null 2>&1 || true
for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; do [ -z "${!v:-}" ] || export "APPTAINERENV_$v=${!v}"; done
export APPTAINERENV_no_proxy=127.0.0.1,localhost APPTAINERENV_NO_PROXY=127.0.0.1,localhost
echo "proxy: ${https_proxy:-none}"
T0=$(date +%s)
# Each output line gets the seconds since the start, so the log shows how long each step took.
apptainer exec --nv --bind /scratch "${ISO[@]}" "$APP_SIF" /entrypoint.sh setup 2>&1 \
  | while IFS= read -r line; do printf '[+%4ds] %s\n' "$(( $(date +%s) - T0 ))" "$line"; done
echo "COLD_SETUP done in $(( $(date +%s) - T0 )) s"

echo "== what was built"
du -sh "$OUT"/* 2>/dev/null || true
echo "files: $(find "$OUT" -type f | wc -l)"
python3 - "$OUT" "$ROOT/retrieval/data_$TAG" "$ROOT/retrieval/indexes_$TAG/qwen" \
    "$ROOT/retrieval/classifiers_$TAG/distilbert/metrics.json" <<'EOF'
import json
import sys
from pathlib import Path

out, ref_data, ref_index, ref_metrics = (Path(a) for a in sys.argv[1:5])


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return {"_error": str(e)}


new_data, old_data = load(out / "data/manifest.json"), load(ref_data / "manifest.json")
new_index, old_index = load(out / "index/qwen/manifest.json"), load(ref_index / "manifest.json")
new_m, old_m = load(out / "classifier/results/metrics.json"), load(ref_metrics)
same_kb = new_data.get("kb_version") is not None and new_data.get("kb_version") == old_data.get("kb_version")
print("FAQ snapshot  built:", new_data.get("kb_version"), new_data.get("n_entries"), "entries")
print("          evaluated:", old_data.get("kb_version"), old_data.get("n_entries"), "entries")
print("COLD_KB", "same" if same_kb else "DIFFERENT")
print("index         built:", new_index.get("n_entries"), "entries, kb", new_index.get("kb_version"))
print("          evaluated:", old_index.get("n_entries"), "entries, kb", old_index.get("kb_version"))
same_splits = new_m.get("split_sha256") is not None and new_m.get("split_sha256") == old_m.get("split_sha256")
print("COLD_SPLITS", "same" if same_splits else "DIFFERENT")
for key in ("dev_accuracy", "dev_macro_f1", "test_accuracy", "test_macro_f1", "train_seconds", "device"):
    print(f"classifier {key:14s} built {new_m.get(key)!s:22s} evaluated {old_m.get(key)}")
for name, d in (("data", new_data), ("index", new_index), ("classifier", new_m)):
    if "_error" in d:
        print(f"MISSING {name}: {d['_error']}")
sys.exit(0 if same_kb and same_splits else 1)
EOF
echo "Demo on these assets:"
echo "  DEMO_TEST=1 FRESH_ASSETS=$OUT APP_SIF=$APP_SIF sbatch slurm/demo_apptainer.slurm"
echo "done $(date -Is)"
