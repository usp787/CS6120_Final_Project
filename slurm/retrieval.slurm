#!/bin/bash -l
#SBATCH --job-name=faq_retrieval
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Submit from the repository root after preparing data (README, Unfiltered retrieval).
# TASK=build BACKEND=qwen sbatch slurm/retrieval.slurm
# TASK=eval BACKEND=qwen sbatch slurm/retrieval.slurm
# DATA_DIR, INDEX_DIR, RESULT_DIR, RETRIEVAL_BATCH_SIZE and SPLIT (dev; test once the configuration is frozen)
# can override the defaults.
# For stage 2: TASK=eval RERANK=1 QUERY_SCOPE=covered BACKEND=qwen sbatch slurm/retrieval.slurm
# Predicted filtering: FILTER_MODE=predicted PREDICTIONS_FILE=/path/to/dev_predictions.json
# This job uses the existing rag env and local embedding weights; it never starts an LLM.
set -euo pipefail
module load python/3.13.5
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

ROOT=/scratch/$USER/cs6120
RAG_PY=$ROOT/venvs/rag/bin/python
TASK=${TASK:-build}
BACKEND=${BACKEND:-qwen}
DATA_DIR=${DATA_DIR:-$ROOT/retrieval/data}
INDEX_DIR=${INDEX_DIR:-$ROOT/retrieval/indexes/$BACKEND}
SPLIT=${SPLIT:-dev}
RESULT_DIR=${RESULT_DIR:-$ROOT/retrieval/results/${BACKEND}_${SPLIT}_${SLURM_JOB_ID}}
RETRIEVAL_BATCH_SIZE=${RETRIEVAL_BATCH_SIZE:-32}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

case "$BACKEND" in
  qwen) MODEL_DIR=$ROOT/models/Qwen3-Embedding-0.6B ;;
  minilm) MODEL_DIR=$ROOT/models/all-MiniLM-L6-v2 ;;
  bm25) MODEL_DIR= ;;
  *) echo "Unknown BACKEND: $BACKEND" >&2; exit 1 ;;
esac
[ -x "$RAG_PY" ] || { echo "Missing rag environment: $RAG_PY" >&2; exit 1; }
[ -f "$DATA_DIR/manifest.json" ] || { echo "Prepare retrieval data at $DATA_DIR first (see README)." >&2; exit 1; }
MODEL_ARGS=()
if [ -n "$MODEL_DIR" ]; then MODEL_ARGS=(--model-path "$MODEL_DIR"); fi

case "$TASK" in
  build)
    "$RAG_PY" scripts/build_retrieval_index.py --backend "$BACKEND" --data "$DATA_DIR" --out "$INDEX_DIR" \
      --device cuda --batch-size "$RETRIEVAL_BATCH_SIZE" --offline "${MODEL_ARGS[@]}"
    ;;
  eval)
    EVAL_ARGS=(--query-scope "${QUERY_SCOPE:-all}" --filter-mode "${FILTER_MODE:-none}"
      --intent-top-k "${INTENT_TOP_K:-3}" --min-intent-confidence "${MIN_INTENT_CONFIDENCE:-0}"
      --intent-fallback "${INTENT_FALLBACK:-unfiltered}")
    if [ "${RERANK:-0}" = 1 ]; then
      EVAL_ARGS+=(--rerank --reranker-model-path "$ROOT/models/bge-reranker-v2-m3"
        --reranker-batch-size "${RERANK_BATCH_SIZE:-32}")
    fi
    if [ "${FILTER_MODE:-none}" = predicted ]; then
      EVAL_ARGS+=(--predictions "${PREDICTIONS_FILE:?Set PREDICTIONS_FILE for predicted filtering}")
    fi
    "$RAG_PY" scripts/eval_retrieval.py --index "$INDEX_DIR" --data "$DATA_DIR" --out "$RESULT_DIR" --split "$SPLIT" \
      --device cuda --batch-size "$RETRIEVAL_BATCH_SIZE" --offline "${MODEL_ARGS[@]}" "${EVAL_ARGS[@]}"
    ;;
  *) echo "TASK must be build or eval" >&2; exit 1 ;;
esac
