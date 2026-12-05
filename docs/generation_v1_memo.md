# Memo: grounded reply generation v1, progress as of 11/30

**For:** reviewers of the project (teammates, or a fresh Claude Code session doing review work) who haven't followed the work day to day.
**State described:** `main` at commit `a7f0920` (11/30). Everything below is committed unless marked otherwise.
**Short version:** the LLM step of the pipeline (Qwen 3.8 27B, self-hosted, replies that cite FAQ entries sentence by sentence) works end to end on a test set of 840 items. It cites the right entry 93% of the time when that entry is given. When the right entry is missing, it hands off to a human agent only 74% of the time. Two stricter prompts didn't fix that without losing good answers, so prompt **v1** stays. What blocks progress now is mostly measurement and data, not the model: the hand ratings are pending, the "should have handed off" score is too harsh, and only 7 of the 77 intents have FAQ entries.

---

## 1. The big picture

The project is a banking customer-support assistant (CS6120 final project). A query goes through four steps:

```
query -> DistilBERT intent classifier -> Qwen3-Embedding-0.6B + FAISS search of the FAQ index -> bge-reranker-v2-m3 (top 3)
      -> retrieval confidence low?  -> hand off to a human agent
      -> otherwise Qwen 3.8 27B writes a reply grounded in the top 3 entries, citing them -> demo UI links each citation to its entry
```

The professor's feedback on the proposal (11/29) made three things required: grounded generation with a self-hosted open LLM, clickable citations back to the FAQ entries in the UI, and a FAQ corpus big enough to give retrieval real distractors. The [README](../README.md) is the project's main document (data, licenses, evaluation plan, run instructions); this memo covers the generation step in depth and the rest only as context.

| Part of the pipeline | State on 11/30 | Where |
|---|---|---|
| Data: BANKING77, Bitext Retail Banking, BANKING77-OOS | Done, committed, hashes checked | [data/](../data/), [scripts/fetch_data.py](../scripts/fetch_data.py) |
| FAQ knowledge base | **Partly done.** The 21,816 Bitext entries load; our hand-written entries for all 77 intents aren't written yet | [assistant/faq.py](../assistant/faq.py) |
| Bitext → BANKING77 intent map | Draft: 7 of 26 Bitext intents mapped; needs team review | [data/bitext_banking/intent_map.csv](../data/bitext_banking/intent_map.csv) |
| Intent classifier (TF-IDF+LR baseline, DistilBERT) | Not started (only an untuned sanity fit: 0.857 test accuracy) | — |
| Retrieval (embeddings, FAISS, reranker, BM25/MiniLM baselines) | Not started; models downloaded to Explorer | — |
| Retrieval-confidence hand-off | Not started | — |
| **Grounded generation (v1)** | **Working and evaluated** (this memo) | [assistant/generate.py](../assistant/generate.py) |
| Demo UI with citation links | Not started; `with_links()` already renders citations as Markdown links | [assistant/generate.py](../assistant/generate.py) |
| Qwen serving on Explorer HPC | Working (H200 and A100 80GB) | [slurm/](../slurm/) |

## 2. What "v1" is

`generate(query, entries) -> Reply` in [assistant/generate.py](../assistant/generate.py) is the interface the rest of the pipeline will call.

- **Input:** the customer's query and the retrieved entries, best first, as dicts with `id`, `question` and `answer`. An empty list gives a closed-book reply, the no-retrieval baseline.
- **Prompt (`PROMPTS["v1"]`):** the entries are numbered [1]–[3]. The model may use only facts stated in them, must cite the entries behind every factual sentence, should answer the answerable part of a partly answerable question, and hands off when nothing answers it. Replies are at most 120 words. Thinking mode is off, and sampling follows the Qwen model card for non-thinking mode (temperature 0.7, top_p 0.8, top_k 20), without its presence penalty. The prompt text's SHA-1 starts `c83855b13b95`; every `summary.json` records this short hash for the prompt it ran with.
- **Output is constrained by vLLM structured output (JSON schema):** `{"answerable": bool, "sentences": [{"text": str, "citations": [int]}]}`. The schema limits citation numbers to an enum of the entries actually given, so a sentence can't cite an entry that wasn't in the prompt.
- **Parsing (`parse`):**
  - `[n]` markers the model writes in the text anyway are turned into citations when they're in range, and reported as `marker_out_of_range` when not.
  - Bad JSON or truncated output becomes a hand-off, with the problem recorded in `Reply.problems`.
  - `Reply.reply` is the text with markers placed before each sentence's final punctuation; `Reply.cited_ids` holds the cited entry ids.
- **Hand-off:** `Reply.handoff` is true when the model sets `answerable` to false, or when the output is unusable. A partial answer ("…a human agent can help with the rest") is *not* a hand-off.
- **Citations as links:** `with_links(reply, entries, url_for)` turns `[2]` into `[[2]](url)` for the UI.
- **Kept for comparison:** prompt versions v2 and v3 (section 4) and the `screen` option for v3's extra output fields. `PROMPT = "v1"` is the version in use.

FAQ entries come from [assistant/faq.py](../assistant/faq.py), `bitext_entries()`:

- **Ids:** `bitext-<row>`, the row in the pinned parquet file, so ids are stable.
- **Placeholders:** Bitext answers contain about 1,200 distinct `{{placeholders}}`. The bank's contact details are filled with fixed values for a fictional bank (Example Bank, 1-800-555-0100, bank.example.com); every other placeholder becomes its own words.
- **Excluded rows:** the 3,729 rows tagged `W` (offensive language) are left out, keeping 21,816.
- **Intents:** each entry carries `intents`, the BANKING77 intents it answers, taken from the intent map. Unmapped intents give empty lists, so those entries serve only as distractors.

## 3. Achievements

### 3.1 Generation test set and dev set

[scripts/build_gen_testset.py](../scripts/build_gen_testset.py) writes [data/gen_eval/items.jsonl](../data/gen_eval/items.jsonl), the test set. It takes all 280 BANKING77 test queries from the 7 mapped intents (40 each) and puts each into three conditions (840 items):

- **gold:** the most TF-IDF-similar entry of the query's own intent, plus the two most similar entries of other intents, with the gold entry at a random position (seed 6120). Positions came out as 95 / 84 / 101.
- **no_gold:** the three most similar entries of other intents. The expected behavior is a hand-off.
- **closed_book:** no entries.

The TF-IDF model is fit on entry questions. It stands in for the real retriever, which doesn't exist yet. In 119 of 280 gold items, a distractor is more similar to the query than the gold entry.

`--split train` builds [data/gen_eval/dev.jsonl](../data/gen_eval/dev.jsonl) the same way from 40 BANKING77 *training* queries per intent, with none also a test query. It exists so that prompts are compared on dev, not tuned on test.

### 3.2 First batch evaluation (job 12254638, test set, v1)

[scripts/eval_generation.py](../scripts/eval_generation.py) produced these; results are in [results/gen_eval/2026-11-30_job12254638/](../results/gen_eval/2026-11-30_job12254638/).

| What | Result |
|---|---|
| Mechanics | 840/840 requests succeeded; 0 unusable outputs; 0 entry numbers leaked into the text |
| gold: answers | 94.6% |
| gold: cites the gold entry | 92.9% of items (98.1% of answers); no position bias: 92.6 / 94.0 / 92.1% for positions 1 / 2 / 3 |
| gold: citation precision / cites only the gold entry | 0.847 / 83.4% of answers |
| gold: answers with a factual-looking sentence that cites nothing | 2.6% (keyword heuristic; see 4.6) |
| no_gold: hands off | 73.6% |
| closed_book: answers | 95.4%, with nothing to check them against |
| Speed | 840 items in 138 s with 48 requests at a time (1,082 tokens/s); mean latency under that load 7.7 s, p95 12.8 s; a single reply takes 2–3 s and 115–190 tokens |

The gold-entry citation rate by intent ranges from 85% (`activate_my_card`) to 100% (`terminate_account`). 15 of the 20 gold items with no gold citation are reasonable hand-offs on vague queries, such as "I want to go back on what I did this morning".

### 3.3 Smoke tests

[scripts/smoke_generate.py](../scripts/smoke_generate.py) runs 7 mock cases plus a burst of 32 parallel requests.

- **v1, job 12245388:** 0 hard failures and 3 soft warnings.
  - Two warnings flagged apology sentences ("I am sorry to hear that the ATM kept your card.") as uncited facts. The heuristic was widened afterwards, and with the current one these cases pass.
  - The third was the adversarial "cite entry [7]" case: the reply says "I cannot cite entry [7]…". It can't *cite* [7], because the schema blocks it, but it mentions it.
- **Later runs:** the v2 and v3 smoke tests (job 12255810) passed with 0 and 1 soft warnings.

### 3.4 Engineering that works

- **One-command GPU jobs:**
  - `RUN_CMD='<command>' bash slurm/submit_qwen.sh h200 run` starts Qwen, runs the command with the retrieval env's Python, and stops.
  - The command finds the server through `QWEN_ENDPOINT`, an endpoint file holding a per-job API key, and writes results to `QWEN_RUN_DIR`.
- **Reproducibility:**
  - Datasets are pinned by revision and hash.
  - The test sets are deterministic: rebuilding `items.jsonl` gave the same MD5, `76e05e4447e00a54162c649d7cde557d`.
  - Each run records its prompt hash, sampling settings and model.
  - Running v1 on the test set a second time came within a point of the first run (92.5% vs 92.9% gold citation; 73.6% hand-off both times).
- **Results are committed** (replies, summaries, rating sheets), because Explorer's scratch space is purged monthly.

## 4. Problems and bottlenecks

Ranked by how much they block the project.

### 4.1 Near-miss answers when the right entry is missing (quality)

In the no_gold condition, v1 answers 26% of the time from an entry about a neighbouring request. The most frequently cited entry intents (job 12254638) were:

| Entry intent cited | Count |
|---|---|
| `activate_card_international_usage` | 18 |
| `recover_swallowed_card` | 17 |
| `block_card` | 11 |
| `cancel_card` | 9 |
| `dispute_ATM_withdrawal` | 9 |
| `set_up_password` | 8 |

These answers range from poor to helpful:

- **Poor:** dispute steps given for "I paid from the wrong account"; the international-activation entry reworded as general activation.
- **Arguably fine:** cancel-card steps for a stolen card.

By intent, hand-off rates are lowest for `activate_my_card` (52.5%) and `cash_withdrawal_not_recognised` (55%).

### 4.2 Prompt tightening only moves the balance (job 12255810)

Two stricter prompts were compared, picked on the dev set by a rule fixed before the run: switch from v1 only if gold citation drops ≤ 3 points.

- **v2** adds "an entry answers only if it is about the same request".
- **v3** adds to v2 a step that writes the request and the on-topic entries first.

| Prompt | Gold: cites the gold entry (dev / test) | No gold: hands off (dev / test) |
|---|---|---|
| v1 | 93.6% / 92.5% | 74.6% / 73.6% |
| v2 | 77.9% / 79.3% | 90.0% / 90.4% |
| v3 | 78.6% / 75.7% | 86.4% / 86.8% |

Gold citation plus hand-off adds up to about 168 for both v1 and v2, so the model doesn't tell the cases apart any better; the stricter prompt just trades answers for hand-offs. v2 handed off 44 dev gold items that v1 answered well, such as "I can't find my card!" with the lock-card entry. **v1 stays.** Details and the full table are in the README, "Prompt comparison".

### 4.3 The hand-off score is too harsh (measurement)

The no_gold score counts every answer as a failure, but some other intents' entries legitimately help (cancelling a card when it was stolen). Until someone labels, per query intent, which other intents' entries are acceptable, or rates these answers by hand, hand-off tuning has no trustworthy target. This blocks further prompt work and will also matter for the retrieval-confidence threshold.

### 4.4 No faithfulness number yet (waiting on people)

The evaluation plan promises faithfulness and helpfulness rated by hand on 100 replies. The sheet is ready:

- [handrate.csv](../results/gen_eval/2026-11-30_job12254638/handrate.csv), with a copy laid out for Excel, `handrate_excel.csv`.
- The 100 replies are answered gold items from the v1 run, each shown with all three entries' text.

It is marked **Waiting (11/30)** in the README. Until it's done, every quality number in this memo is automatic: citations and hand-offs, not whether the reply is true to the entry.

Two related gaps:

- **Gold items may be overcounted.** Some gold items may be "cites gold, but doesn't answer the specific question". For example, "How long does it take to activate my card?" can be answered with generic activation steps. Hand ratings would catch this.
- **The closed-book baseline (95.4% answered) has no quality measure.** The comparison the evaluation plan wants also needs hand ratings.

### 4.5 Data coverage and quality

- **Only 7 of BANKING77's 77 intents have FAQ entries** (the mapped Bitext intents), so generation is evaluated on 280 of the 3,080 test queries. Our own entries for all 77 intents are the missing piece. The intent map itself is a draft; `get_password` → `passcode_forgotten` is debatable, since an app passcode isn't a website password.
- **Bitext is synthetic.** Each intent has about 1,000 rephrasings of one request, with long, generic step-by-step answers. As FAQ entries it amounts to roughly 26 answers' worth of content, repeated, and whether to deduplicate or sample it is undecided.
- **Some answers name another bank's card brand from the question.** For example, the answer to "my amex ws stolen" tells the customer to call American Express, and v1 repeated it. The FAQ builder should filter or reword these.
- **Distractors matter less than the corpus size suggests.** The architecture filters retrieval by predicted intent, so the 19 unmapped Bitext intents only act as distractors in the no-filter retrieval run.

### 4.6 Smaller quality issues

- **Courtesy citations:** 21–23% of v1 answers cite an entry on a courtesy sentence ("I can help you with that [1]!"). It's cosmetic, but a TA might read it as sloppy grounding. v2 and v3 reduce it (14–16%, 7%) but lose answers.
- **Partial answers aren't routed:** 72 of the 265 answered gold items include an uncited sentence pointing to a human agent. Some are partial answers, some are boilerplate. All count as answered, with no hand-off. Whether a partial answer should also notify an agent is undecided.
- **The heuristics are keyword lists:** the uncited-fact rate went from 11.3% to 2.6% just by widening the courtesy word list (`COURTESY` in `generate.py`). The first run's `summary.json` keeps both numbers. Treat these as signals, not measurements.
- **Free whitespace can stall output:** v3's JSON sometimes never finished; after `"answerable"` it wrote newlines until `max_tokens`, in 5–8% of gold items. v1 and v2 never did this in five runs (4,200 items), but the risk is real whenever the output schema changes.

### 4.7 Infrastructure bottlenecks

- **Startup cost per job:**
  - vLLM is ready after 4–6.5 min with warm caches (261 s and 381 s in the last two jobs).
  - The first start after a cache loss compiles kernels for another 5–8 min, and reading the 55.6 GB of weights can take up to 10 min when `/scratch` is busy. Observed cold starts took 13–28 min.
  - So many small experiments cost more in startup than in compute. Batch them into one job, as job 12255810 did with 6 evaluations plus 2 smoke tests.
- **Queue limits:** the `gpu-short` partition caps jobs at 2 h, with 2 GPUs and 2 running jobs per user. For a live demo, a 2-h `serve` job has to be started early.
- **Scratch purge:** `/scratch` is purged monthly, on the first Tuesday, so **the next one is 12/01**. After it, rerun README steps 1–2 and expect a cold compile. Old results under `/scratch/$USER/cs6120/run/` may disappear; the important ones are already copied into `results/`.
- **Single-account dependency:**
  - The vLLM 0.19.1 environment and the Qwen weights live under one team member's scratch (`/scratch/zha.j/gemma4/…`, reused from another project).
  - Teammates can't run Qwen jobs themselves unless access is shared (POSIX ACLs work but aren't set up; it's the owner's decision) or they make their own copies.
- **The Explorer clone is behind:**
  - `~/cs6120/CS6120_Final_Project` on Explorer is at `d403808`. Recent jobs ran from a staging copy synced from the laptop by `tar` over ssh (`/scratch/zha.j/cs6120/staging/repo`), because the code wasn't committed yet.
  - Run `git pull` there before running from the clone.
  - Logs of the 11/30 jobs are in the staging copy's `logs/`, not the clone's.

## 5. How to trace things

### 5.1 Repo map (generation-related)

| File | Role |
|---|---|
| [assistant/generate.py](../assistant/generate.py) | `generate()`, prompts (`PROMPTS`, `PROMPT`), JSON schema (`reply_schema`), `parse`, `Reply`, `QwenClient`, `generate_many`, `uncited_sentences`, `with_links` |
| [assistant/faq.py](../assistant/faq.py) | FAQ entries (`bitext_entries()`), placeholder filling, the fictional bank's details (`BANK`) |
| [scripts/build_gen_testset.py](../scripts/build_gen_testset.py) | Builds `items.jsonl` (test) or `dev.jsonl` (`--split train`) |
| [scripts/eval_generation.py](../scripts/eval_generation.py) | Batch evaluation: `replies.jsonl`, `summary.json`, `handrate.csv`; `--items`, `--prompt`, `--limit`, `--workers` |
| [scripts/smoke_generate.py](../scripts/smoke_generate.py) | 7 mock cases with pass/warn/fail checks, plus a burst; `--prompt` |
| [scripts/smoke_qwen.py](../scripts/smoke_qwen.py) | Lower-level server smoke test (model listed, speed, thinking toggle) |
| [slurm/serve_qwen.slurm](../slurm/serve_qwen.slurm) | Starts vLLM; modes `smoke`, `serve` and `run`; knobs `RUN_CMD`, `HOLD_MIN`, `MAX_MODEL_LEN` (16384), `MTP`, `VLLM_ENV` |
| [slurm/submit_qwen.sh](../slurm/submit_qwen.sh) | `bash slurm/submit_qwen.sh <h200\|a100> [smoke\|serve\|run]`, which picks the GPU and time limit |
| [data/gen_eval/](../data/gen_eval/) | `items.jsonl` (test), `dev.jsonl` (dev). Each item has `item`, `condition`, `query`, `intent`, `entry_ids`, `entry_intents`, `entry_similarity`, `gold_ids` |
| [data/bitext_banking/intent_map.csv](../data/bitext_banking/intent_map.csv) | Bitext intent → BANKING77 intent, with a note per decision |
| [results/gen_eval/](../results/gen_eval/) | One folder per job; see 5.3 |

### 5.2 Following one number back to its source

Take "v1 cites the gold entry in 92.9% of gold test items":

1. **The number:** `gold.cites_gold` in [results/gen_eval/2026-11-30_job12254638/summary.json](../results/gen_eval/2026-11-30_job12254638/summary.json).
2. **Computed by:** `summarize()` in [scripts/eval_generation.py](../scripts/eval_generation.py), from `replies.jsonl` in the same folder. Each line is the test item plus `Reply.to_dict()`: `sentences`, `cited_ids`, `handoff`, `problems`, `raw` (the model's exact output), latency and token counts.
3. **Items:** from [data/gen_eval/items.jsonl](../data/gen_eval/items.jsonl), built by [scripts/build_gen_testset.py](../scripts/build_gen_testset.py). Entry ids resolve to text through `bitext_entries()` in [assistant/faq.py](../assistant/faq.py).
4. **Replies:** written by `generate(..., prompt="v1")` in [assistant/generate.py](../assistant/generate.py) against Qwen served by job 12254638.
5. **On Explorer:** the job log is `/scratch/zha.j/cs6120/staging/repo/logs/qwen_run_h200_12254638.out`; vLLM's own log is `/scratch/zha.j/cs6120/run/vllm_12254638.log`.

To recheck the number without a GPU (standard library only, from the repo root):

```python
import json
recs = [json.loads(l) for l in open("results/gen_eval/2026-11-30_job12254638/replies.jsonl", encoding="utf-8")]
gold = [r for r in recs if r["condition"] == "gold"]
nog = [r for r in recs if r["condition"] == "no_gold"]
print(sum(not r["handoff"] and r["gold_ids"][0] in r["cited_ids"] for r in gold) / len(gold))  # 0.929
print(sum(r["handoff"] for r in nog) / len(nog))                                             # 0.736
```

### 5.3 Jobs and results

All four jobs ran on an H200 in `gpu-short` and completed.

| Job | Date | What | Elapsed | Results in the repo | Log on Explorer (`/scratch/zha.j/cs6120/…`) |
|---|---|---|---|---|---|
| 12244693 | 11/30 | Smoke test, first `generate.py` (one citation list per reply) | 5 min | — (finding: inline markers missing → per-sentence schema) | `staging/repo/logs/qwen_run_h200_12244693.out`, `run/gen_smoke_12244693.json` |
| 12245388 | 11/30 | Smoke test, per-sentence citations (v1) | 7 min | — | `staging/repo/logs/qwen_run_h200_12245388.out`, `run/gen_smoke_12245388.json` |
| 12254638 | 11/30 | First batch evaluation, test set, v1 | 7 min | [2026-11-30_job12254638/](../results/gen_eval/2026-11-30_job12254638/) | `staging/repo/logs/qwen_run_h200_12254638.out` |
| 12255810 | 11/30 | Prompt comparison, v1/v2/v3 on dev and test, plus v2/v3 smoke tests | 22 min | [2026-11-30_job12255810/](../results/gen_eval/2026-11-30_job12255810/) (has its own README) | `staging/repo/logs/qwen_run_h200_12255810.out` |

Earlier setup jobs (11/23: Qwen smoke tests, environment build, model download) have logs in the Explorer clone's `logs/`.

### 5.4 Explorer layout

`$ROOT` is `/scratch/$USER/cs6120`; for the existing runs, `$USER` is `zha.j`.

| Path | What |
|---|---|
| `$ROOT/models/` | Qwen3.8-27B (a link to `/scratch/zha.j/gemma4/models/Qwen3.8-27B`, BF16, rev `1d4bf0f2ff60`), Qwen3-Embedding-0.6B, bge-reranker-v2-m3, distilbert-base-uncased, all-MiniLM-L6-v2 |
| `$ROOT/venvs/rag/` | Python 3.13 env for retrieval, classification and the evaluation scripts. Needs `module load python/3.13.5` first; torch is pinned at 2.10.0 because the GPU driver can't run CUDA 13 builds |
| `/scratch/zha.j/gemma4/venvs/vllm_host/` | vLLM 0.19.1, the env that serves Qwen (`VLLM_ENV`) |
| `$ROOT/run/` | Per-job outputs: `vllm_<job>.log`, `gen_eval_<job>_<items>_<prompt>/`, `gen_smoke_<job>[_<prompt>].json`. Endpoint files `qwen_endpoint_<job>.env` exist only while a job runs |
| `$ROOT/cache/`, `$ROOT/hf_cache/` | Compile and model caches; losing them means a cold start |
| `$ROOT/staging/repo/` | Laptop working tree synced for running uncommitted code; its `logs/` has the 11/30 job logs |
| `~/cs6120/CS6120_Final_Project/` | The git clone on Explorer (behind; `git pull` first) |

GPU nodes reach the vLLM server directly. From a laptop, use the SSH tunnel command that a `serve` job prints in its log.

## 6. How to reproduce

Run these from the repo root on Explorer, after `git pull`. `RUN_CMD` commands run with the rag env's `python` (the job loads the module).

```bash
# Generation smoke test (about 5 min once compiled)
RUN_CMD='python scripts/smoke_generate.py' bash slurm/submit_qwen.sh h200 run
# Batch evaluation of v1 on the test set (about 7 min); results in /scratch/$USER/cs6120/run/gen_eval_<job>_items_v1/
RUN_CMD='python scripts/eval_generation.py' bash slurm/submit_qwen.sh h200 run
# Several evaluations in one job (startup is the expensive part)
RUN_CMD='for p in v1 v2; do python scripts/eval_generation.py --items data/gen_eval/dev.jsonl --prompt $p; done' \
  bash slurm/submit_qwen.sh h200 run
# Rebuild the test and dev sets (CPU; needs pandas and scikit-learn from the rag env)
module load python/3.13.5
srun -p short -c 4 --mem=8G -t 00:20:00 /scratch/$USER/cs6120/venvs/rag/bin/python scripts/build_gen_testset.py
srun -p short -c 4 --mem=8G -t 00:20:00 /scratch/$USER/cs6120/venvs/rag/bin/python scripts/build_gen_testset.py --split train
```

The generation code is standard library only. It can run from a laptop against a `serve` job through the SSH tunnel, by setting `QWEN_BASE_URL`, `QWEN_API_KEY` and `QWEN_MODEL`. `eval_generation.py` also needs pandas, to load the entries.

## 7. Open decisions and next steps

1. **Hand ratings of the 100 v1 replies** (waiting, 11/30). This produces the faithfulness number.
2. **Decide how to judge near-miss answers:** either an "acceptable other intents" table per query intent (7 rows to draft and review), or hand ratings of the about 74 no_gold answers. Prompt or threshold tuning shouldn't resume before this exists.
3. **Review the intent map**, especially `get_password` → `passcode_forgotten` and `dispute_ATM_withdrawal` → `cash_withdrawal_not_recognised`.
4. **Write our own FAQ entries for all 77 intents.** This unlocks evaluation on all 3,080 test queries. In the same pass, decide on Bitext deduplication or sampling, and on filtering brand-named answers.
5. **Build retrieval and the confidence threshold.** In the real pipeline, hand-off is supposed to come mainly from retrieval confidence, with the LLM's `answerable` flag as a second guard.
6. **Decide whether partial answers should also notify an agent.**
7. **Decide whether to share the Qwen environment and weights with teammates** (ACLs), or keep the single-account setup.
8. **Optional:** faster replies with Qwen's multi-token prediction (`MTP=2`); compact JSON (no free whitespace) if a richer schema is ever needed.

## 8. Notes for a reviewer

Good places to push back:

- **Metric definitions in `summarize()`.**
  - "Answered" means `not handoff`.
  - "Cites gold" requires an answer.
  - Precision counts each cited entry of each answer.
  - Are these the right definitions for the report?
- **Test-set construction.** Picking distractors by TF-IDF over entry questions is a proxy for real retrieval. Does it bias toward easy or hard distractors compared with what the real retriever will return?
- **`parse()` edge cases:** markers inside text, out-of-range numbers, truncated JSON, empty sentences.
- **Whether the gold-condition numbers overstate quality.** Read 20 gold replies next to their entries in `replies.jsonl` or `handrate.csv`.
- **Whether the decision to keep v1 holds up.** The raw replies for all three prompts are in the repo.

Ground rules that apply in this repo:

- **The professor's requirements are fixed.** Generation is part of the pipeline, and citations must stay real entry ids that render as links.
- **Change prompts by adding versions.** Changing `PROMPTS["v1"]` in place breaks the link to the committed results; add a new version instead and compare it on `dev.jsonl` first.
- **GPU jobs run under one person's quota (2 jobs at a time).** Batch experiments, and ask before submitting.
- **Commits and pushes are made by the repo owner,** not by review sessions, unless asked.
- **Access to Explorer** from the owner's laptop is `ssh explorer`. CPU work (data builds, analysis) goes to the `short` partition through `srun`, not the login node.
