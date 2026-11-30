# Prompt comparison, 11/30 (job 12255810)

Qwen 3.8 27B on one H200 (vLLM 0.19.1). The three grounded-prompt versions in `assistant/generate.py` (`PROMPTS`) were run on the dev set (`data/gen_eval/dev.jsonl`) and the test set (`data/gen_eval/items.jsonl`), followed by the generation smoke test for v2 and v3. The job ran this script from the repo root (`RUN_CMD="bash <this script>" bash slurm/submit_qwen.sh h200 run`):

```bash
for p in v1 v2 v3; do python scripts/eval_generation.py --items data/gen_eval/dev.jsonl --prompt $p; done
for p in v1 v2 v3; do python scripts/eval_generation.py --prompt $p; done
for p in v2 v3; do python scripts/smoke_generate.py --prompt $p; done
```

| Folder or file | Contents |
|---|---|
| `dev_v1/`, `dev_v2/`, `dev_v3/` | Dev set: `summary.json`, `replies.jsonl` (every item with its reply) |
| `items_v1/`, `items_v2/`, `items_v3/` | Test set, the same files |
| `smoke_v2.json`, `smoke_v3.json` | Smoke test results |

The hand-rating sheets the script also writes are left out: the replies to rate are those of prompt v1 in `../2026-11-30_job12254638/handrate.csv`. Results and conclusions are in the main README under "Prompt comparison".
