# Hand-off thresholds: BANKING77-OOS (Explorer job 12409066, 2026-12-04)

Should a question go to a human agent instead of the LLM? Tested on BANKING77-OOS: the 50-intent system (its own
DistilBERT and an 18,702-entry FAQ without the other 27 intents) gets in-scope questions plus two kinds of
out-of-scope ones: `id_oos` (banking questions about the 27 held-out intents) and `ood_oos` (not banking at all).
Thresholds are chosen on **valid** by hand-off F1, then applied unchanged to **test**.

| Rule (thresholds) | Valid F1 | Test P | Test R | Test F1 | id_oos recall | ood_oos recall | In-scope handed off |
|---|---|---|---|---|---|---|---|
| classifier confidence < 0.851 | 0.763 | 0.824 | 0.898 | 0.860 | 0.818 | 0.985 | 19.9% |
| reranker top score < −0.899 | 0.681 | 0.832 | 0.778 | 0.804 | 0.575 | 0.995 | 16.3% |
| **either: confidence < 0.736 or reranker < −3.54 (picked)** | **0.777** | **0.853** | **0.873** | **0.863** | 0.757 | 0.997 | 15.7% |

- AUROC (low signal means out of scope), valid / test: classifier confidence 0.895 / 0.917, reranker top score
  0.833 / 0.883.
- Test has 2,076 out-of-scope questions among 4,076 (51%); valid has 728 among 2,234 (33%). Precision is higher on
  test partly for that reason.
- Without hand-off, 76.7% of in-scope test questions have a relevant entry at rank 1. With the picked rule, 15.7% of
  in-scope questions are handed off, and 69.9% are answered with a relevant entry at rank 1.
- The 50-intent DistilBERT: accuracy 0.892 dev, 0.878 test. Its reported macro-F1 (0.58 / 0.57) averages over all 77
  labels, 27 of which never occur, so it is not comparable to the 77-intent model's macro-F1.

**Caveat.** The demo and the end-to-end evaluation run the 77-intent system, whose classifier confidences are
distributed differently. The thresholds carry over as tuned; the end-to-end run reports how many in-scope BANKING77
test questions they hand off.

| File | What |
|---|---|
| `summary.json` | AUROC, every rule's thresholds and valid/test metrics, the no-hand-off baseline, the pick |
| `thresholds.json` | The picked thresholds (copied into `configs/pipeline.json`) |
| `oos_distilbert_metrics.json` | The 50-intent DistilBERT's training run |
| `oos_valid.meta.json`, `oos_test.meta.json` | The retrieval runs the thresholds were tuned and tested on |
