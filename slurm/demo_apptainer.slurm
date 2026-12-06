#!/bin/bash -l
#SBATCH --job-name=demo
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# The demo from the project's Docker images, run with Apptainer on one H200: the official vLLM image serves Qwen 3.8
# 27B, and the app image (ghcr.io/usp787/cs6120-assistant, built from the Dockerfile) serves the UI and API on port
# 7860, using the index and classifier already built on scratch and this checkout's configs/pipeline.json (so a newer
# config needs no image rebuild). From the repo root:
#   sbatch slurm/demo_apptainer.slurm                   # H200 in gpu-short, 1 h
#   sbatch --partition=gpu slurm/demo_apptainer.slurm   # the same in the gpu partition (another queue)
#   DEMO_TEST=1 sbatch --time=00:30:00 slurm/demo_apptainer.slurm   # a start-up test: tests get 30 min
# The repo's GPU limits: 1 h for the demo, 30 min for tests, 1.5 h for other jobs (see the README).
# The log prints the SSH tunnel command for a laptop browser. Knobs: APP_IMAGE, VLLM_IMAGE, PULL=1 (re-pull images),
# STARTUP_MIN (75), DEMO_TEST=1 (stop after the checks), SANDBOX=0 (run vLLM from the .sif instead of unpacking it to
# local disk), APP_PORT (7860, or a free port when another job on the node holds it), FRESH_ASSETS=<dir> (use the
# assets the app image built itself in <dir>, see slurm/test_cold_setup.slurm, instead of the ones on scratch).
# Pull the images first with slurm/pull_images.slurm (CPU), or this job spends GPU time on it.
# Every check uses scripts/demo_check.py; DEMO_TEST=1 also runs its rehearsal questions and writes the transcript to
# /scratch/$USER/cs6120/run/demo_check_<job>/. "PHASE" lines give seconds since the job started.
set -euo pipefail
JOB_T0=$(date +%s)
phase() { echo "PHASE $1 t=+$(( $(date +%s) - JOB_T0 ))s $(date -Is)"; }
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
# vLLM's saved torch.compile result (torch_aot_compile/<hash>) is keyed on the vLLM config, not on the GPU model
# (aot_compile_hash_factors in vLLM 0.19.1), so a run on another GPU would replace the H200's and the next H200 start
# would compile again (81 s in job 12417361). Other GPUs get their own cache folder.
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)
case "$GPU_NAME" in
  *H200*|"") VCACHE=$ROOT/cache/vllm_container ;;
  *) VCACHE=$ROOT/cache/vllm_container_$(printf '%s' "$GPU_NAME" | tr -cs 'A-Za-z0-9' '_' | sed 's/_*$//') ;;
esac
mkdir -p "$CT" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$RUN" "$VCACHE"
echo "job=$JOB node=$(hostname -s) gpu=${GPU_NAME:-unknown} start=$(date -Is)"
echo "vLLM cache: $VCACHE"
if [ -n "${FRESH_ASSETS:-}" ] && { [ ! -f "$FRESH_ASSETS/index/qwen/manifest.json" ] \
     || [ ! -f "$FRESH_ASSETS/classifier/checkpoint/config.json" ]; }; then   # fail before the GPU work, not after
  echo "FAIL: FRESH_ASSETS=$FRESH_ASSETS has no index or no classifier (did slurm/test_cold_setup.slurm finish?)"; exit 1
fi

pull() {  # name image
  if [ "${PULL:-0}" = 1 ] || [ ! -f "$CT/$1.sif" ]; then
    echo "pulling $2 -> $CT/$1.sif"; rm -f "$CT/$1.sif.tmp"
    apptainer pull --force "$CT/$1.sif.tmp" "$2" && mv "$CT/$1.sif.tmp" "$CT/$1.sif"
  fi
}
pull app "$APP_IMAGE"
pull vllm "$VLLM_IMAGE"
cleanup() {
  rm -f "$EP"; kill ${VLLM_PID:-} ${APP_PID:-} 2>/dev/null || true
  chmod -R u+rwX "$APPTAINER_TMPDIR" 2>/dev/null || true; rm -rf "$APPTAINER_TMPDIR"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# Unpack vLLM locally so Python can read the image packages directly. Writing the unpacked tree to /scratch was
# slow because the image has tens of thousands of files. SANDBOX=0 runs directly from the .sif.
VLLM_IMG=$CT/vllm.sif
SB=$APPTAINER_TMPDIR/vllm_sandbox
OFF=$(apptainer sif list "$CT/vllm.sif" | awk -F'|' '/Squashfs/ {split($4, p, "-"); print p[1] + 0; exit}' || true)
if [ "${SANDBOX:-1}" = 1 ] && command -v unsquashfs >/dev/null && [ -n "$OFF" ] \
   && [ "$(dd if="$CT/vllm.sif" bs=1 skip="$OFF" count=4 status=none)" = hsqs ] \
   && FREE_GIB=$(df -P -BG "$APPTAINER_TMPDIR" | awk 'NR == 2 {print $4 + 0}') \
   && [ "${FREE_GIB:-0}" -gt 40 ]; then
  T0=$(date +%s)
  # unsquashfs 4.4 here has no -offset, so copy the partition out first (one sequential read). dev/ is left out as
  # apptainer build --sandbox does: device nodes can't be created without root, and apptainer mounts /dev anyway.
  if dd if="$CT/vllm.sif" of="$APPTAINER_TMPDIR/vllm.sqfs" bs=16M iflag=skip_bytes skip="$OFF" status=none \
     && unsquashfs -no-xattrs -p "${SLURM_CPUS_PER_TASK:-8}" -r -f -d "$SB" "$APPTAINER_TMPDIR/vllm.sqfs" \
          '^(.{1,2}|[^d].*|d[^e].*|de[^v].*|dev.+)$' > "$APPTAINER_TMPDIR/unsquashfs.log" 2>&1 \
     && mkdir -p "$SB/dev" && [ -d "$SB/.singularity.d" ] && [ -L "$SB/usr/bin/python3" ]; then
    # (usr/bin/python3 is an absolute link to /etc/alternatives/python3, which only resolves inside the container)
    VLLM_IMG=$SB; echo "vLLM sandbox unpacked to local disk in $(( $(date +%s) - T0 )) s"
  else
    echo "WARN: local unpack failed, using the .sif; end of the unsquashfs log:"; tail -n 5 "$APPTAINER_TMPDIR/unsquashfs.log" || true
  fi
  rm -f "$APPTAINER_TMPDIR/vllm.sqfs"
elif [ "${SANDBOX:-1}" = 1 ]; then
  echo "WARN: local unpack prerequisites were not met; using the .sif"
fi
echo "vLLM image: $VLLM_IMG"
phase image_ready

PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
KEY_FILE=$ROOT/.qwen_api_key   # the same per-user key as serve_qwen.slurm: vLLM's compile cache is keyed on VLLM_API_KEY too
[ -s "$KEY_FILE" ] || ( umask 077; python3 -c 'import secrets; print(secrets.token_urlsafe(24))' > "$KEY_FILE.$JOB" \
  && mv -n "$KEY_FILE.$JOB" "$KEY_FILE"; rm -f "$KEY_FILE.$JOB" )
KEY=$(cat "$KEY_FILE")
# Apptainer mounts the host home directory. Keep its Python packages out of the server and its worker processes.
phase vllm_launch
APPTAINERENV_VLLM_API_KEY="$KEY" apptainer exec --nv --bind /scratch \
  --env PYTHONNOUSERSITE=1,PYTHONPATH=,PYTHONUNBUFFERED=1 \
  --env VLLM_NO_USAGE_STATS=1,HF_HUB_OFFLINE=1,VLLM_CACHE_ROOT=$VCACHE \
  --env TRITON_CACHE_DIR=$VCACHE/triton,XDG_CACHE_HOME=$VCACHE/xdg \
  "$VLLM_IMG" vllm serve "$ROOT/models/Qwen3.8-27B" --served-model-name qwen3.8-27b --language-model-only \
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
phase vllm_ready
echo "torch.compile: AOT loads $(grep -c 'Directly load AOT compilation' "$RUN/vllm_container_$JOB.log" || true)," \
  "graph compiles $(grep -c 'Compiling a graph' "$RUN/vllm_container_$JOB.log" || true) (0 compiles = cache hit)"
( umask 077; printf 'QWEN_BASE_URL=http://127.0.0.1:%s/v1\nQWEN_API_KEY=%s\nQWEN_MODEL=qwen3.8-27b\nQWEN_JOB=%s\n' \
    "$PORT" "$KEY" "$JOB" > "$EP" )

APP_PORT=${APP_PORT:-7860}
port_free() { python3 -c 'import socket, sys; s = socket.socket(); s.bind(("", int(sys.argv[1]))); s.close()' "$1" 2>/dev/null; }
if ! port_free "$APP_PORT"; then   # 7860 is also Gradio's default: another user's app on this node may hold it
  NEW_PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
  echo "WARN: port $APP_PORT is in use on $(hostname -s); the app uses $NEW_PORT"; APP_PORT=$NEW_PORT
fi
APP_SIF=${APP_SIF:-$CT/app.sif}
if [ -n "${FRESH_ASSETS:-}" ]; then
  # As docker run does it: a clean environment, the image's own configs/pipeline.json, and everything the entrypoint
  # needs under $ASSETS (built there by slurm/test_cold_setup.slurm).
  mkdir -p "$FRESH_ASSETS/home"
  APP_ARGS=(--cleanenv --home "$FRESH_ASSETS/home" --env ASSETS="$FRESH_ASSETS",HF_HOME="$FRESH_ASSETS/hf_cache")
  [ -z "${CUDA_VISIBLE_DEVICES:-}" ] || APP_ARGS+=(--env CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES")
  module load explorer >/dev/null 2>&1 || true   # the internet proxy, as a docker host would have internet
  for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; do [ -z "${!v:-}" ] || export "APPTAINERENV_$v=${!v}"; done
  export APPTAINERENV_no_proxy=127.0.0.1,localhost APPTAINERENV_NO_PROXY=127.0.0.1,localhost
  echo "app: $APP_SIF with assets $FRESH_ASSETS (built by the image)"
else   # the index and classifier the evaluation used, and this checkout's pipeline config
  APP_ARGS=(--env HF_HOME=$ROOT/hf_cache,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1
    --env ASSETS=$ROOT/assets,INDEX_DIR=$ROOT/retrieval/indexes_$TAG/qwen
    --env CLASSIFIER_DIR=$ROOT/retrieval/classifiers_$TAG/distilbert_checkpoint
    --env EMBED_MODEL=$ROOT/models/Qwen3-Embedding-0.6B,RERANK_MODEL=$ROOT/models/bge-reranker-v2-m3
    --env DISTILBERT=$ROOT/models/distilbert-base-uncased,PIPELINE_CONFIG="$PWD/configs/pipeline.json")
fi
apptainer exec --nv --bind /scratch "${APP_ARGS[@]}" \
  --env QWEN_ENDPOINT="$EP",PORT="$APP_PORT",PYTHONNOUSERSITE=1,GRADIO_ANALYTICS_ENABLED=False \
  "$APP_SIF" /entrypoint.sh demo > "$RUN/demo_app_$JOB.log" 2>&1 &
APP_PID=$!
T0=$(date +%s)
until curl -sf --noproxy '*' "http://127.0.0.1:$APP_PORT/health" >/dev/null 2>&1; do
  kill -0 "$APP_PID" 2>/dev/null || { echo "FAIL: the app exited; end of its log:"; tail -n 40 "$RUN/demo_app_$JOB.log"; exit 1; }
  [ $(( $(date +%s) - T0 )) -lt 1200 ] || { echo "FAIL: app not ready after 20 min"; exit 1; }
  sleep 5
done
# (if the app died while something else answered on its port, that was not our demo)
kill -0 "$APP_PID" 2>/dev/null || { echo "FAIL: the app exited; end of its log:"; tail -n 40 "$RUN/demo_app_$JOB.log"; exit 1; }
echo "demo ready after $(( $(date +%s) - T0 )) s: http://$(hostname -s):$APP_PORT"
phase demo_ready
if [ "${DEMO_TEST:-0}" = 1 ]; then   # a start-up test: the strict checks and the rehearsal questions, then stop
  python3 scripts/demo_check.py --url "http://127.0.0.1:$APP_PORT" --questions --out "$RUN/demo_check_$JOB"
  phase checks_done
  echo "DEMO_TEST passed $(date -Is)"; exit 0
fi
python3 scripts/demo_check.py --url "http://127.0.0.1:$APP_PORT" || echo "WARN: a demo check failed (see above); the demo keeps running"
echo "From your laptop:  ssh -N -L $APP_PORT:$(hostname -s):$APP_PORT explorer   then open http://localhost:$APP_PORT"
wait "$APP_PID"
