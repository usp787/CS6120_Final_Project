#!/bin/bash
# The app container's start script: prepare everything the pipeline needs in $ASSETS (a volume), then start the demo.
#   demo (default)  prepare, then serve the UI and API on $PORT (7860)
#   setup           prepare only
#   anything else   run it as a command (e.g. bash, or python scripts/search_faq.py ...)
# Preparing (each step is skipped when its output exists, so only the first start is slow):
#   1. download the embedding model, reranker and DistilBERT from Hugging Face (scripts/fetch_models.py)
#   2. build the FAQ snapshot and query splits: Bitext + our core FAQ, from data/ in the image
#   3. build the Qwen3-Embedding FAISS index of the FAQ
#   4. fine-tune the DistilBERT intent classifier (a few minutes on a GPU; much longer on CPU)
# Every path can be overridden by its variable, e.g. to reuse files already on a cluster.
set -euo pipefail
ASSETS=${ASSETS:-/assets}
MODELS=${MODELS:-$ASSETS/models}
DATA_DIR=${DATA_DIR:-$ASSETS/data}
export INDEX_DIR=${INDEX_DIR:-$ASSETS/index/qwen}
export CLASSIFIER_DIR=${CLASSIFIER_DIR:-$ASSETS/classifier/checkpoint}
export EMBED_MODEL=${EMBED_MODEL:-$MODELS/Qwen3-Embedding-0.6B}
export RERANK_MODEL=${RERANK_MODEL:-$MODELS/bge-reranker-v2-m3}
DISTILBERT=${DISTILBERT:-$MODELS/distilbert-base-uncased}
DEVICE=${DEVICE:-auto}
cd /app

prepare() {
  mkdir -p "$ASSETS"
  for item in Qwen3-Embedding bge-reranker distilbert; do
    case $item in Qwen3-Embedding) d=$EMBED_MODEL ;; bge-reranker) d=$RERANK_MODEL ;; distilbert) d=$DISTILBERT ;; esac
    [ -f "$d/config.json" ] || python scripts/fetch_models.py --root "$ASSETS" --only "$item"
  done
  if [ ! -f "$INDEX_DIR/manifest.json" ]; then
    [ -f "$DATA_DIR/manifest.json" ] || { rm -rf "$DATA_DIR"; python scripts/prepare_retrieval_data.py --out "$DATA_DIR" \
      --core-faq data/core_faq/core_faq.jsonl --require-all-intents; }
    rm -rf "$INDEX_DIR"
    python scripts/build_retrieval_index.py --backend qwen --data "$DATA_DIR" --out "$INDEX_DIR" \
      --model-path "$EMBED_MODEL" --device "$DEVICE" --offline
  fi
  if [ ! -f "$CLASSIFIER_DIR/config.json" ]; then
    [ -f "$DATA_DIR/manifest.json" ] || { rm -rf "$DATA_DIR"; python scripts/prepare_retrieval_data.py --out "$DATA_DIR" \
      --core-faq data/core_faq/core_faq.jsonl --require-all-intents; }
    rm -rf "$CLASSIFIER_DIR" "$ASSETS/classifier/results"
    python scripts/train_intent_distilbert.py --data "$DATA_DIR" --model "$DISTILBERT" --device "$DEVICE" \
      --out "$ASSETS/classifier/results" --checkpoint-dir "$CLASSIFIER_DIR"
  fi
}

case "${1:-demo}" in
  demo) prepare
        if [ -z "${QWEN_BASE_URL:-}${QWEN_ENDPOINT:-}" ]; then
          echo "Set QWEN_BASE_URL, QWEN_API_KEY and QWEN_MODEL to an OpenAI-compatible server running Qwen 3.8 27B" >&2
          echo "(docker compose up starts one), or QWEN_ENDPOINT to an endpoint file." >&2; exit 2
        fi
        exec python -m app.demo ;;
  setup) prepare ;;
  *) exec "$@" ;;
esac
