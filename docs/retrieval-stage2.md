# Retrieval stage 2

Stage 2 adds BGE reranking and an optional interface for classifier predictions to the existing BM25,
MiniLM and Qwen indexes. It does not train an intent classifier, modify the generator or call an LLM.
The original unfiltered API and indexes remain usable without rebuilding.

## Pipeline

1. Optionally take the classifier's top intent predictions and select the union of their tagged FAQ rows.
2. Retrieve the best 50 entries from that eligible set, or from the entire corpus when filtering is disabled.
3. Optionally score all 50 `(query, FAQ)` pairs with `BAAI/bge-reranker-v2-m3`.
4. Sort by the BGE score and return the best 3 full FAQ records, retaining their IDs, answers and source metadata.

Filtering happens **before selecting top-k**. BM25 retains corpus-wide IDF statistics and restricts eligible rows
when ranking. FAISS uses an ID selector within the exact inner-product search. This avoids losing a matching FAQ
that lies below the unfiltered top-50. Untagged Bitext distractors remain searchable without filtering; an applied
intent filter excludes them. The underlying full index is never modified.

The [BGE model card](https://huggingface.co/BAAI/bge-reranker-v2-m3) describes scoring query/passage pairs.
Our input passage is `Q: <question>\nA: <answer>`, capped at 512 tokens for the complete pair. The returned FAQ still
contains its full answer. The model revision, file fingerprint, text format, precision and input length are
recorded in the evaluation. Scores are **raw logits, not calibrated probabilities**. They must not be interpreted
as a percentage confidence or used with an arbitrary hand-off threshold. Equal BGE scores keep the initial order.

`ranked_hits` records both `initial_rank` and `final_rank`, the initial retrieval score and `reranker_score`.
`entries` follows the final order. `get_entry(id)` still resolves citations against the same immutable FAQ snapshot.

## Files

| File | Purpose |
|---|---|
| `assistant/reranker.py` | Pinned BGE model, batched scoring, CPU staging before MPS and finite-score checks |
| `assistant/retrieval_filters.py` | Prediction validation, eligible FAQ selection and fallback policy |
| `configs/reranking.json` | BGE revision, question/answer text, 512-token limit, float32 and batch size 8 |
| `assistant/retrieval.py` | Optional reranker/filter orchestration, stable ranks and citation records |
| `assistant/retrieval_backends.py`, `assistant/faiss_worker.py` | Exact restricted BM25/FAISS search, preserving macOS process isolation |
| `scripts/search_faq.py` | `--rerank` and explicitly supplied `--intent NAME=PROBABILITY` options |
| `scripts/eval_retrieval.py` | Paired initial/final metrics, prediction-file checks, coverage scopes and oracle diagnostics |
| `scripts/compare_retrieval.py` | Comparable-run checks and a JSON/CSV table on identical query IDs |
| `scripts/smoke_retrieval.py` | Real-model checks of all three backends with BGE, supplied intent fixtures and fallback |
| `tests/test_retrieval_stage2.py` | Ranking, exact filtering, prediction alignment and evaluation invariants |
| `slurm/retrieval.slurm` | Optional reranking/filtering arguments for the existing Explorer job |

## Run

Use the first-stage environment and indexes described in the main README. These commands run from the repo root.
Choose fresh output directories on reruns; existing evaluation artifacts are never overwritten.

```bash
PY=.venv/bin/python

# A first online call downloads the pinned BGE model (~2.3 GB).
$PY scripts/search_faq.py --index artifacts/retrieval/indexes/qwen \
  --query "The ATM kept my card. How can I get it back?" --rerank --json

# Once model files are cached, --offline prevents downloads.
$PY scripts/eval_retrieval.py --index artifacts/retrieval/indexes/qwen \
  --out artifacts/retrieval/evaluations/qwen-bge-dev-covered \
  --split dev --query-scope covered --batch-size 4 --rerank --offline

$PY scripts/smoke_retrieval.py --out artifacts/retrieval/smoke-stage2 --offline
$PY -m unittest discover -s tests -v
```

Use `--model-path` to relocate the embedding model while verifying its fingerprint. `--reranker-model-path` accepts
existing BGE files; their fingerprint is recorded. `--reranker-config` selects another explicit reranker configuration,
and `--reranker-batch-size` overrides only inference batch size. The original `requirements-retrieval.txt` is sufficient.

## Connect a classifier

The runtime API receives ranked **predictions**, never the query's true label:

```python
from assistant.reranker import BGEReranker
from assistant.retrieval import FAQRetriever
from assistant.retrieval_filters import IntentFilter, IntentPrediction

# In the actual application these pairs come from the classifier's predict_proba output.
prediction = IntentPrediction((("card_swallowed", 0.82), ("lost_or_stolen_card", 0.10)))
reranker = BGEReranker(offline=True)
try:
    with FAQRetriever("artifacts/retrieval/indexes/qwen", offline=True,
                      intent_filter=IntentFilter(top_k=3), reranker=reranker) as retriever:
        result = retriever.search("The ATM kept my card.", prediction=prediction)
        # result.entries contains the final top-3, ready for the generation teammate.
        # Check result.handoff / empty entries BEFORE calling generate().
finally:
    reranker.close()  # The injected reranker is caller-owned and can be shared across indexes.
```

Probabilities must be finite, between 0 and 1, sorted descending, with distinct intent names. A truncated list may
sum to less than 1, but not more than 1. `search_many(queries, predictions=[...])` requires one prediction per query
in the same order. Supplying predictions while filtering is disabled is an error, as is enabling it without predictions.

The default minimum classifier confidence is `0.0`: no confidence gate is claimed to be calibrated. If explicitly
configured, a low top-1 probability triggers fallback. An empty eligible set does too. Default fallback is `unfiltered`;
`fallback="handoff"` instead returns no entries with a hand-off reason. `filter_info` records predictions, selected
intents, matching/eligible counts and the actual fallback. Technical errors still raise exceptions.

For evaluation, the classifier owner exports a single JSON file with this structure (illustrative record only):

```json
{
  "schema_version": 1,
  "kind": "intent_predictions",
  "model_id": "distilbert-checkpoint-or-run-id",
  "query_file_sha256": "SHA256 of the prepared dev.jsonl",
  "train_query_file_sha256": "SHA256 of the prepared train.jsonl used for training",
  "predictions": [
    {
      "id": "exact ID from dev.jsonl",
      "query": "exact query text from dev.jsonl",
      "intents": [
        {"intent": "card_swallowed", "probability": 0.82},
        {"intent": "lost_or_stolen_card", "probability": 0.10}
      ]
    }
  ]
}
```

The file must cover **every query in the split**, even when evaluating only covered queries or a debug limit.
IDs, query text, label names and both hashes are checked; duplicates, omissions and unknown intents are rejected.
Hash checks enforce consistency with the declared split, not independent proof of how the classifier was trained.
Obtain the hashes with `shasum -a 256 artifacts/retrieval/data/{train,dev}.jsonl`.

For an honest development comparison, classifiers must train on the prepared **7,999-query training split** and
predict the separate 1,997-query dev split. The existing intent baseline trained on all 10,003 original training
queries, which includes this dev split; exporting predictions from that fitted model would contaminate the comparison.
No classifier training code has been changed in this stage.

```bash
$PY scripts/eval_retrieval.py --index artifacts/retrieval/indexes/qwen \
  --out artifacts/retrieval/evaluations/qwen-filter-bge-dev \
  --filter-mode predicted --predictions path/to/dev_predictions.json \
  --intent-top-k 3 --rerank --offline
```

`--filter-mode oracle` is a separate diagnostic that supplies true labels. Every report marks it as oracle; it is
never substituted when classifier predictions are missing. With our intent-label relevance rule, an oracle filter
can make Hit@k trivially perfect for covered queries, so it cannot establish classifier accuracy or answer quality.

## Experiments and interpretation

Keep the same FAQ snapshot, query IDs and candidate depth for each comparison:

| Comparison | Question it answers |
|---|---|
| BM25 vs MiniLM vs Qwen, no filter/reranker | How well does the first retrieval stage find matching FAQs? |
| Qwen vs Qwen + BGE, no filter | Does reranking the same 50 candidates improve the final top-3? |
| Each method without vs with supplied predicted intents | Does classifier routing help, and what errors does it introduce? |
| Qwen + filter vs Qwen + filter + BGE | Does reranking still help after routing? |
| Optional oracle filter | Diagnostic of available FAQ tags and filtering mechanics only |

The evaluator stores both initial and final metrics from the same run, plus every candidate's ranks and scores.
Hit@50 cannot improve through reranking alone because its candidate set is unchanged. Hit@3 and MRR can change.
Recall@k is the fraction of *all* intent-matched FAQ entries retrieved, not an alias for Hit@k.

The current corpus has FAQs for only 7 of 77 intents. `--query-scope covered` explicitly selects all **166 of 1,997**
dev queries with label-matched FAQs. This is suitable for a paired ranking comparison, but does not measure complete
77-intent support or out-of-scope rejection. Use the default `--query-scope all` to search all queries and retain the
all-query/covered-query denominators. Core FAQ coverage and human answerability judgments are still needed.

The comparison command verifies manifests and requires matching data/FAQ hashes, candidate depth and query IDs.
`--covered-only` explicitly reduces each input run to the same covered population, allowing the first-stage full-dev
results to be compared with a covered-dev BGE run:

```bash
$PY scripts/compare_retrieval.py --covered-only \
  --runs artifacts/retrieval/evaluations/bm25-dev-final \
         artifacts/retrieval/evaluations/minilm-dev \
         artifacts/retrieval/evaluations/qwen-dev \
         artifacts/retrieval/evaluations/qwen-bge-dev-covered \
  --out artifacts/retrieval/comparisons/stage2-covered-dev
```

The official test set should stay untouched until configurations are frozen. Confidence-threshold calibration on
BANKING77-OOS remains a separate experiment: it needs the 50-intent classifier and an index excluding held-out FAQ
intents. BGE logits or the seven-intent coverage experiment do not replace that calibration.

## Explorer

```bash
TASK=eval BACKEND=qwen RERANK=1 QUERY_SCOPE=covered sbatch slurm/retrieval.slurm
# Once leakage-free classifier predictions are available:
TASK=eval BACKEND=qwen RERANK=1 FILTER_MODE=predicted \
  PREDICTIONS_FILE=/path/to/dev_predictions.json sbatch slurm/retrieval.slurm
```

These jobs use the existing embedding and BGE model folders and do not start the LLM server. `QUERY_SCOPE` defaults
to `all`; `RERANK=1` enables BGE. Local MPS results do not establish H200 timing; the SLURM script must be run on
Explorer for that measurement. macOS continues to isolate FAISS from the PyTorch process.
