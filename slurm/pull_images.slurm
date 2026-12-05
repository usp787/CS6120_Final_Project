#!/bin/bash -l
#SBATCH --job-name=pull_images
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Turn the demo's two Docker images into Apptainer images on a CPU node, before slurm/demo_apptainer.slurm needs them:
#   sbatch slurm/pull_images.slurm            # writes $ROOT/containers/{app,vllm}.sif
# Unpacking a multi-GB image into /scratch took over an hour on 2026-12-04 (many small files on a busy filesystem), so
# the pulls unpack on the node's local /tmp and only the finished .sif files are written to /scratch. The demo job
# unpacks vllm.sif to its own local disk (about 30 s), so no sandbox is kept on /scratch.
# Knobs: APP_IMAGE, VLLM_IMAGE, ONLY (app or vllm), CT_DIR (another folder, e.g. for slurm/test_cold_setup.slurm).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ROOT=/scratch/$USER/cs6120
CT=${CT_DIR:-$ROOT/containers}
APP_IMAGE=${APP_IMAGE:-docker://ghcr.io/usp787/cs6120-assistant:latest}
VLLM_IMAGE=${VLLM_IMAGE:-docker://vllm/vllm-openai:v0.19.1}
export APPTAINER_CACHEDIR=$ROOT/apptainer_cache
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}/apptainer_${SLURM_JOB_ID:-local}
mkdir -p "$CT" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
echo "job=${SLURM_JOB_ID:-local} node=$(hostname -s) start=$(date -Is)"

for item in "app $APP_IMAGE" "vllm $VLLM_IMAGE"; do
  set -- $item
  [ -z "${ONLY:-}" ] || [ "$ONLY" = "$1" ] || continue
  echo "== $1 <- $2 $(date -Is)"
  for try in 1 2 3 4; do   # registry downloads sometimes break off (HTTP/2 PROTOCOL_ERROR); finished layers are cached
    apptainer pull --force "$APPTAINER_TMPDIR/$1.sif" "$2" && break
    [ "$try" -lt 4 ] || { echo "FAIL: could not pull $2"; exit 1; }
    echo "pull attempt $try failed; retrying in 60 s"; sleep 60
  done
  cp "$APPTAINER_TMPDIR/$1.sif" "$CT/$1.sif.tmp" && mv "$CT/$1.sif.tmp" "$CT/$1.sif"
  rm -f "$APPTAINER_TMPDIR/$1.sif"
done
ls -lh "$CT"
if [ -f "$CT/app.sif" ]; then
  apptainer inspect "$CT/app.sif" | grep -E 'image\.(revision|created)' || true   # the commit the image was built from
  apptainer exec "$CT/app.sif" python -c \
    "import torch, gradio, faiss, transformers; print('app:', torch.__version__, gradio.__version__, transformers.__version__)"
fi
if [ -f "$CT/vllm.sif" ]; then
  apptainer exec --env PYTHONNOUSERSITE=1,PYTHONPATH= "$CT/vllm.sif" python3 -c \
    "import vllm, torch; print('vLLM', vllm.__version__, vllm.__file__); print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, torch.__file__)"
fi
echo "done $(date -Is)"
