#!/bin/bash -l
#SBATCH --job-name=retrieval_suite
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# The dev comparison on the full FAQ (Bitext + the core FAQ for all 77 intents), in one GPU job, from the repo root:
#   sbatch slurm/retrieval_suite.slurm
# 1. prepares the retrieval data with the core FAQ (fails if an intent has no entry);
# 2. trains TF-IDF + LR and DistilBERT on the shared train split and exports their dev/test top-5 predictions;
# 3. builds the BM25, MiniLM and Qwen3-Embedding indexes;
# 4. evaluates on dev: each backend with and without the DistilBERT intent filter, Qwen also with the BGE reranker,
#    the TF-IDF filter, and the oracle filter (a diagnostic upper bound), then compares them on the same queries.
# Steps whose output already exists are skipped, so a rerun picks up where a failed job stopped. Large artifacts stay
# in /scratch/$USER/cs6120; compact results go to $ROOT/run/retrieval_suite_<job>/ for copying into results/.
# Knobs: TAG (full), CORE_FAQ (data/core_faq/core_faq.jsonl), EPOCHS (5, DistilBERT), RERANK_BATCH_SIZE (64).
set -euo pipefail
module load python/3.13.5
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

ROOT=/scratch/$USER/cs6120
PY=$ROOT/venvs/rag/bin/python
TAG=${TAG:-full}
CORE_FAQ=${CORE_FAQ:-data/core_faq/core_faq.jsonl}
DATA=$ROOT/retrieval/data_$TAG
IDX=$ROOT/retrieval/indexes_$TAG
CLS=$ROOT/retrieval/classifiers_$TAG
EVAL=$ROOT/retrieval/eval_${TAG}_dev
OUT=$ROOT/run/retrieval_suite_${SLURM_JOB_ID:-local}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$OUT" "$IDX" "$CLS" "$EVAL"
echo "job=${SLURM_JOB_ID:-local} node=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date -Is)"
fresh() { [ -f "$1/manifest.json" ] || [ -f "$1/metrics.json" ] && return 1; rm -rf "$1"; return 0; }  # drop partial output

# 1. data
if fresh "$DATA"; then
  [ -f "$CORE_FAQ" ] || { echo "FAIL: no core FAQ at $CORE_FAQ"; exit 1; }
  "$PY" scripts/prepare_retrieval_data.py --out "$DATA" --core-faq "$CORE_FAQ" --require-all-intents
fi

# 2. classifiers on the shared split
if fresh "$CLS/tfidf"; then
  "$PY" scripts/train_intent_baseline.py --data "$DATA" --out "$CLS/tfidf"
fi
if fresh "$CLS/distilbert"; then
  rm -rf "$CLS/distilbert_checkpoint"
  "$PY" scripts/train_intent_distilbert.py --data "$DATA" --model "$ROOT/models/distilbert-base-uncased" \
    --out "$CLS/distilbert" --checkpoint-dir "$CLS/distilbert_checkpoint" --epochs "${EPOCHS:-5}" --device cuda
fi

# 3. indexes
for B in bm25 minilm qwen; do
  if fresh "$IDX/$B"; then
    case $B in qwen) M=(--model-path "$ROOT/models/Qwen3-Embedding-0.6B" --device cuda) ;;
               minilm) M=(--model-path "$ROOT/models/all-MiniLM-L6-v2" --device cuda) ;; *) M=() ;; esac
    "$PY" scripts/build_retrieval_index.py --backend "$B" --data "$DATA" --out "$IDX/$B" --offline "${M[@]}"
  fi
done

# 4. dev evaluations
run_eval() {  # name backend [eval_retrieval.py options]
  local name=$1 backend=$2; shift 2
  fresh "$EVAL/$name" || { echo "skip $name (done)"; return 0; }
  local M=()
  case $backend in qwen) M=(--model-path "$ROOT/models/Qwen3-Embedding-0.6B") ;;
                   minilm) M=(--model-path "$ROOT/models/all-MiniLM-L6-v2") ;; esac
  echo "== eval $name $(date -Is)"
  "$PY" scripts/eval_retrieval.py --index "$IDX/$backend" --data "$DATA" --out "$EVAL/$name" --split dev \
    --device cuda --offline "${M[@]}" "$@" | tail -n 3
}
BERT=(--filter-mode predicted --predictions "$CLS/distilbert/predictions_dev.json")
TFIDF=(--filter-mode predicted --predictions "$CLS/tfidf/predictions_dev.json")
RR=(--rerank --reranker-model-path "$ROOT/models/bge-reranker-v2-m3" --reranker-batch-size "${RERANK_BATCH_SIZE:-64}")
run_eval bm25 bm25
run_eval bm25_bert bm25 "${BERT[@]}"
run_eval minilm minilm
run_eval minilm_bert minilm "${BERT[@]}"
run_eval qwen qwen
run_eval qwen_bert qwen "${BERT[@]}"
run_eval qwen_tfidf qwen "${TFIDF[@]}"
run_eval qwen_rerank qwen "${RR[@]}"
run_eval qwen_bert_rerank qwen "${BERT[@]}" "${RR[@]}"
run_eval qwen_oracle_rerank qwen --filter-mode oracle "${RR[@]}"

# compact results for the repo
rm -rf "$OUT/comparison"
"$PY" scripts/compare_retrieval.py --runs $(for n in bm25 bm25_bert minilm minilm_bert qwen qwen_bert qwen_tfidf \
  qwen_rerank qwen_bert_rerank qwen_oracle_rerank; do printf '%s ' "$EVAL/$n"; done) --out "$OUT/comparison"
for n in "$EVAL"/*/; do n=$(basename "$n"); mkdir -p "$OUT/eval/$n"; cp "$EVAL/$n"/{metrics.json,per_intent.csv} "$OUT/eval/$n/"; done
for c in tfidf distilbert; do mkdir -p "$OUT/$c"; cp "$CLS/$c"/*.json "$CLS/$c"/*.csv "$OUT/$c/"; done
cp "$DATA"/{coverage.json,splits.json,manifest.json} "$OUT/"
echo "done $(date -Is); compact results in $OUT"
column -s, -t < "$OUT/comparison/comparison.csv"
