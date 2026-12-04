#!/bin/bash -l
#SBATCH --job-name=handoff_suite
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# After slurm/retrieval_suite.slurm, with configs/pipeline.json set from its dev results. From the repo root:
#   sbatch slurm/handoff_suite.slurm
# 1. Hand-off test (BANKING77-OOS): FAQ without the 27 held-out intents, a DistilBERT trained on the 50 in-scope
#    intents, a Qwen3-Embedding index; the pipeline's signals on valid and test; thresholds tuned on valid
#    (scripts/eval_handoff.py).
# 2. Frozen test run of the 77-intent system: the BANKING77 test queries through the pipeline (for generation), and the
#    official test split for the dev-compared retrieval configurations.
# Steps whose output exists are skipped. Compact results go to $ROOT/run/handoff_suite_<job>/.
set -euo pipefail
module load python/3.13.5
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

ROOT=/scratch/$USER/cs6120
PY=$ROOT/venvs/rag/bin/python
TAG=${TAG:-full}
DATA=$ROOT/retrieval/data_$TAG
IDX=$ROOT/retrieval/indexes_$TAG
CLS=$ROOT/retrieval/classifiers_$TAG
ODATA=$ROOT/retrieval/data_oos
OIDX=$ROOT/retrieval/indexes_oos
OCLS=$ROOT/retrieval/classifiers_oos
STAGE=$ROOT/retrieval/stage_$TAG                  # pipeline outputs that the generation job reads
TEVAL=$ROOT/retrieval/eval_${TAG}_test
OUT=$ROOT/run/handoff_suite_${SLURM_JOB_ID:-local}
EMB=$ROOT/models/Qwen3-Embedding-0.6B
RR=$ROOT/models/bge-reranker-v2-m3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$OUT" "$OIDX" "$OCLS" "$STAGE" "$TEVAL"
echo "job=${SLURM_JOB_ID:-local} node=$(hostname -s) start=$(date -Is)"
fresh() { [ -f "$1/manifest.json" ] || [ -f "$1/metrics.json" ] && return 1; rm -rf "$1"; return 0; }
for need in "$DATA/manifest.json" "$IDX/qwen/manifest.json" "$CLS/distilbert_checkpoint/config.json"; do
  [ -f "$need" ] || { echo "FAIL: missing $need; run slurm/retrieval_suite.slurm first"; exit 1; }
done

# 1. hand-off test
fresh "$ODATA" && "$PY" scripts/prepare_oos_data.py --full-data "$DATA" --out "$ODATA"
if fresh "$OCLS/distilbert"; then
  rm -rf "$OCLS/distilbert_checkpoint"
  "$PY" scripts/train_intent_distilbert.py --data "$ODATA" --model "$ROOT/models/distilbert-base-uncased" \
    --out "$OCLS/distilbert" --checkpoint-dir "$OCLS/distilbert_checkpoint" --epochs "${EPOCHS:-5}" --device cuda
fi
fresh "$OIDX/qwen" && "$PY" scripts/build_retrieval_index.py --backend qwen --data "$ODATA" --out "$OIDX/qwen" \
  --offline --model-path "$EMB" --device cuda
for S in valid test; do
  [ -f "$STAGE/oos_$S.jsonl" ] || "$PY" scripts/retrieve_batch.py --index "$OIDX/qwen" \
    --classifier "$OCLS/distilbert_checkpoint" --queries "$ODATA/handoff_$S.jsonl" --out "$STAGE/oos_$S.jsonl" \
    --embed-model-path "$EMB" --reranker-model-path "$RR" --device cuda | tail -n 4
done
"$PY" scripts/eval_handoff.py --valid "$STAGE/oos_valid.jsonl" --test "$STAGE/oos_test.jsonl" --out "$OUT/handoff"

# 2. frozen test run of the 77-intent system
[ -f "$STAGE/banking77_test.jsonl" ] || "$PY" scripts/retrieve_batch.py --index "$IDX/qwen" \
  --classifier "$CLS/distilbert_checkpoint" --queries "$DATA/test.jsonl" --out "$STAGE/banking77_test.jsonl" \
  --embed-model-path "$EMB" --reranker-model-path "$RR" --device cuda | tail -n 4
run_eval() {  # name backend [eval_retrieval.py options]
  local name=$1 backend=$2; shift 2
  fresh "$TEVAL/$name" || { echo "skip $name (done)"; return 0; }
  local M=()
  case $backend in qwen) M=(--model-path "$EMB") ;; minilm) M=(--model-path "$ROOT/models/all-MiniLM-L6-v2") ;; esac
  echo "== test eval $name $(date -Is)"
  "$PY" scripts/eval_retrieval.py --index "$IDX/$backend" --data "$DATA" --out "$TEVAL/$name" --split test \
    --device cuda --offline "${M[@]}" "$@" | tail -n 3
}
BERT=(--filter-mode predicted --predictions "$CLS/distilbert/predictions_test.json")
RRA=(--rerank --reranker-model-path "$RR" --reranker-batch-size 64)
run_eval bm25 bm25
run_eval minilm minilm
run_eval qwen qwen
run_eval qwen_bert qwen "${BERT[@]}"
run_eval qwen_rerank qwen "${RRA[@]}"
run_eval qwen_bert_rerank qwen "${BERT[@]}" "${RRA[@]}"
rm -rf "$OUT/test_comparison"
"$PY" scripts/compare_retrieval.py --runs "$TEVAL"/bm25 "$TEVAL"/minilm "$TEVAL"/qwen "$TEVAL"/qwen_bert \
  "$TEVAL"/qwen_rerank "$TEVAL"/qwen_bert_rerank --out "$OUT/test_comparison"
for n in "$TEVAL"/*/; do n=$(basename "$n"); mkdir -p "$OUT/test_eval/$n"; cp "$TEVAL/$n"/{metrics.json,per_intent.csv} "$OUT/test_eval/$n/"; done
mkdir -p "$OUT/oos_distilbert"; cp "$OCLS/distilbert"/metrics.json "$OUT/oos_distilbert/"
cp "$ODATA"/{splits.json,coverage.json} "$OUT/"; cp "$STAGE"/*.meta.json "$OUT/"
echo "done $(date -Is); compact results in $OUT"
column -s, -t < "$OUT/test_comparison/comparison.csv"
