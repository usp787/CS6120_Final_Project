#!/bin/bash -l
#SBATCH --job-name=demo
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# The demo from the project's Docker images, run with Apptainer on one H200: the official vLLM image serves Qwen 3.8
# 27B, and the app image (ghcr.io/usp787/cs6120-assistant, built from the Dockerfile) serves the UI and API on port
# 7860, using the index and classifier already built on scratch and this checkout's configs/pipeline.json (so a newer
# config needs no image rebuild). From the repo root:
#   sbatch slurm/demo_apptainer.slurm                                   # 2 h in gpu-short
#   sbatch --partition=gpu --time=08:00:00 slurm/demo_apptainer.slurm   # a longer session
# The log prints the SSH tunnel command for a laptop browser. Knobs: APP_IMAGE, VLLM_IMAGE, PULL=1 (re-pull images),
# STARTUP_MIN (75), DEMO_TEST=1 (stop after the checks), STAGE=0 (run the images from /scratch). Pull the images first with slurm/pull_images.slurm (CPU), or this job spends GPU time on it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
ROOT=/scratch/$USER/cs6120
TAG=${TAG:-full}
CT=$ROOT/containers
APP_IMAGE=${APP_IMAGE:-docker://ghcr.io/usp787/cs6120-assistant:latest}
VLLM_IMAGE=${VLLM_IMAGE:-docker://vllm/vllm-openai:v0.19.1}
JOB=${SLURM_JOB_ID:-local}
RUN=$ROOT/run
EP=$RUN/qwen_endpoint_$JOB.env
export APPTAINER_CACHEDIR=$ROOT/apptainer_cache APPTAINER_TMPDIR=${TMPDIR:-/tmp}/apptainer_$JOB   # unpack on local disk
mkdir -p "$CT" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$RUN" "$ROOT/cache/vllm_container"
echo "job=$JOB node=$(hostname -s) start=$(date -Is)"

pull() {  # name image
  if [ "${PULL:-0}" = 1 ] || [ ! -f "$CT/$1.sif" ]; then
    echo "pulling $2 -> $CT/$1.sif"; rm -f "$CT/$1.sif.tmp"
    apptainer pull --force "$CT/$1.sif.tmp" "$2" && mv "$CT/$1.sif.tmp" "$CT/$1.sif"
  fi
}
pull app "$APP_IMAGE"
pull vllm "$VLLM_IMAGE"
cleanup() { rm -f "$EP"; kill ${VLLM_PID:-} ${APP_PID:-} 2>/dev/null || true; rm -rf "$APPTAINER_TMPDIR"; }
trap cleanup EXIT
trap 'exit 143' TERM INT

# Run the images from the node's local disk. Run from /scratch on 2026-12-04, the vLLM image needed 11 min before its
# first log line (Python imports are many small reads through squashfuse) while the GPU sat idle, and Research
# Computing's idle-GPU monitor warns at 15 min. Copying the 13 GB of images is one sequential read. STAGE=0 skips it.
SIF=$CT
if [ "${STAGE:-1}" = 1 ] && [ "$(df -P -BG "$APPTAINER_TMPDIR" | awk 'NR == 2 {print $4 + 0}')" -gt 40 ]; then
  T0=$(date +%s); mkdir -p "$APPTAINER_TMPDIR/sif"
  if cp "$CT/vllm.sif" "$CT/app.sif" "$APPTAINER_TMPDIR/sif/"; then
    SIF=$APPTAINER_TMPDIR/sif; echo "images copied to local disk in $(( $(date +%s) - T0 )) s"
  fi
fi

PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
KEY_FILE=$ROOT/.qwen_api_key   # the same per-user key as serve_qwen.slurm: vLLM's compile cache is keyed on VLLM_API_KEY too
[ -s "$KEY_FILE" ] || ( umask 077; python3 -c 'import secrets; print(secrets.token_urlsafe(24))' > "$KEY_FILE.$JOB"   && mv -n "$KEY_FILE.$JOB" "$KEY_FILE"; rm -f "$KEY_FILE.$JOB" )
KEY=$(cat "$KEY_FILE")
apptainer exec --nv --bind /scratch \
  --env VLLM_API_KEY="$KEY",VLLM_NO_USAGE_STATS=1,HF_HUB_OFFLINE=1,VLLM_CACHE_ROOT=$ROOT/cache/vllm_container \
  --env TRITON_CACHE_DIR=$ROOT/cache/vllm_container/triton,XDG_CACHE_HOME=$ROOT/cache/vllm_container/xdg \
  "$SIF/vllm.sif" vllm serve "$ROOT/models/Qwen3.8-27B" --served-model-name qwen3.8-27b --language-model-only \
  --host 0.0.0.0 --port "$PORT" --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.80 \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}' \
  --no-enable-prefix-caching > "$RUN/vllm_container_$JOB.log" 2>&1 &
VLLM_PID=$!
T0=$(date +%s)
until curl -sf --noproxy '*' "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  kill -0 "$VLLM_PID" 2>/dev/null || { echo "FAIL: vLLM exited; end of its log:"; tail -n 40 "$RUN/vllm_container_$JOB.log"; exit 1; }
  [ $(( $(date +%s) - T0 )) -lt $(( ${STARTUP_MIN:-75} * 60 )) ] || { echo "FAIL: vLLM not ready after ${STARTUP_MIN:-75} min"; exit 1; }
  sleep 5
done
echo "vLLM (container) ready after $(( $(date +%s) - T0 )) s on port $PORT"
( umask 077; printf 'QWEN_BASE_URL=http://127.0.0.1:%s/v1\nQWEN_API_KEY=%s\nQWEN_MODEL=qwen3.8-27b\nQWEN_JOB=%s\n' \
    "$PORT" "$KEY" "$JOB" > "$EP" )

APP_PORT=${APP_PORT:-7860}
apptainer exec --nv --bind /scratch \
  --env QWEN_ENDPOINT="$EP",PORT="$APP_PORT",HF_HOME=$ROOT/hf_cache,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 \
  --env ASSETS=$ROOT/assets,INDEX_DIR=$ROOT/retrieval/indexes_$TAG/qwen \
  --env CLASSIFIER_DIR=$ROOT/retrieval/classifiers_$TAG/distilbert_checkpoint \
  --env EMBED_MODEL=$ROOT/models/Qwen3-Embedding-0.6B,RERANK_MODEL=$ROOT/models/bge-reranker-v2-m3 \
  --env DISTILBERT=$ROOT/models/distilbert-base-uncased,GRADIO_ANALYTICS_ENABLED=False \
  --env PIPELINE_CONFIG="$PWD/configs/pipeline.json" \
  "$SIF/app.sif" /entrypoint.sh demo > "$RUN/demo_app_$JOB.log" 2>&1 &
APP_PID=$!
T0=$(date +%s)
until curl -sf --noproxy '*' "http://127.0.0.1:$APP_PORT/health" >/dev/null 2>&1; do
  kill -0 "$APP_PID" 2>/dev/null || { echo "FAIL: the app exited; end of its log:"; tail -n 40 "$RUN/demo_app_$JOB.log"; exit 1; }
  [ $(( $(date +%s) - T0 )) -lt 1200 ] || { echo "FAIL: app not ready after 20 min"; exit 1; }
  sleep 5
done
echo "demo ready after $(( $(date +%s) - T0 )) s: http://$(hostname -s):$APP_PORT"
curl -sf --noproxy '*' -X POST -H 'Content-Type: application/json' -d '{"query": "The ATM swallowed my card, what do I do?"}' \
  "http://127.0.0.1:$APP_PORT/api/answer" | head -c 600; echo
if [ "${DEMO_TEST:-0}" = 1 ]; then   # a start-up test: check the FAQ page and an out-of-scope question too, then stop
  curl -sf --noproxy '*' -o /dev/null -w 'faq page: HTTP %{http_code}\n' "http://127.0.0.1:$APP_PORT/faq/core-card_swallowed-1"
  curl -sf --noproxy '*' -X POST -H 'Content-Type: application/json' -d '{"query": "What is the weather in Boston tomorrow?"}' \
    "http://127.0.0.1:$APP_PORT/api/answer" | head -c 400; echo
  echo "DEMO_TEST passed $(date -Is)"; exit 0
fi
echo "From your laptop:  ssh -N -L $APP_PORT:$(hostname -s):$APP_PORT explorer   then open http://localhost:$APP_PORT"
wait "$APP_PID"
