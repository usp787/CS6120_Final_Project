# End-to-end evaluation (Explorer jobs 12409289 and 12414213, 2026-12-04)

The full pipeline on held-out questions. Qwen 3.8 27B writes the replies (prompt v1, temperature 0.7, top-p 0.8,
top-k 20), with the hand-off thresholds tuned in `results/handoff/2026-12-04_job12409066`.

```bash
R=/scratch/$USER/cs6120/retrieval
RUN_CMD="python scripts/eval_end_to_end.py --retrieved $R/stage_full/banking77_test.jsonl \
  --faq $R/indexes_full/qwen/faq.jsonl --oos-retrieved $R/stage_full/oos_test.jsonl \
  --oos-faq $R/indexes_oos/qwen/faq.jsonl \
  --thresholds /scratch/$USER/cs6120/run/handoff_suite_12409066/handoff/thresholds.json" \
  bash slurm/submit_qwen.sh h200 run
```

## BANKING77 test: 3,080 in-scope questions, 77-intent pipeline

| | |
|---|---|
| Answered | 83.3% |
| Handed off: classifier confidence < 0.736 | 10.4% (321) |
| Handed off: best reranker score < −3.54 | 2.6% (80) |
| Handed off: Qwen says the entries don't answer it | 3.7% (113) |
| Answers citing at least one relevant entry | 95.3% |
| Answers citing only relevant entries | 59.9% |
| Citation precision (cited entries of the question's intent) | 76.4% |
| Answers with a factual sentence that cites nothing | 1.5% |
| Mean length; mean latency with 64 requests at a time | 82.5 words; 10.7 s |

"Relevant" means the entry is labelled with the question's intent: a label proxy, not a human judgement.

**Faithfulness to the cited entries** (Qwen as judge, every answered reply): in 98.8% of 2,566 replies every cited
sentence is supported by the entries it cites; 99.75% of 12,535 cited sentences are supported.

**Agreement with the bank's reference answers** (Qwen as judge, 800 sampled answered replies per condition, against
the 4 core FAQ answers of the question's true intent):

| | Consistent | Unsupported | Contradicts |
|---|---|---|---|
| Grounded (the pipeline) | 72.0% | 14.3% | 13.8% |
| Closed-book (no entries) | 2.8% | 36.1% | 61.1% |

The bank is fictional, so a closed-book model cannot know its fees and time frames: the gap shows that grounding brings
the bank's policy into the reply, not that the closed-book model reasons worse.

## BANKING77-OOS test: 4,076 questions, 50-intent pipeline

| Hand-off | Precision | Recall | F1 | id_oos recall | ood_oos recall | In-scope handed off |
|---|---|---|---|---|---|---|
| Thresholds only | 0.853 | 0.873 | 0.863 | 0.757 | 0.997 | 15.7% |
| Thresholds, then Qwen may decline | 0.839 | 0.896 | 0.867 | 0.802 | 0.997 | 17.9% |

## Caveats

- The judge is the same model that wrote the replies and may favour them. The team's 30-reply hand-rating sheet
  (`results/gen_eval/2026-11-30_job12254638/handrate.csv`, replies from the 11/30 run) is the human check.
- The citation judge first asked for a list of exactly one verdict per sentence; 459 of 2,566 verdicts failed (the model
  wrote newlines until the token limit when its count differed). It now asks for one named verdict per sentence, and
  job 12414213 reran only that task, reusing the replies (`summary_v1.json` and `judge_cited_v1_list.jsonl.gz` are
  the first attempt).

## Files

| File | What |
|---|---|
| `summary.json` | Everything above |
| `grounded.jsonl.gz`, `closed_book.jsonl.gz` | Every reply to the BANKING77 test questions, with and without entries |
| `grounded_oos.jsonl.gz` | Every reply to the BANKING77-OOS test questions |
| `judge_cited.jsonl.gz`, `judge_kb.jsonl.gz` | The judges' verdicts (judge_kb with a short reason) |
