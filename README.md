# Intelligent Customer Support Assistant

CS6120 Natural Language Processing · Final Project
Team: Jiarui Zha, Sijing Zhang, Xueyan Zhang, Wenjie Liu

> **Draft · updated 12/03.** Written from our project proposal, with these changes:
>
> - **Grounded reply generation is now a required part of the pipeline**, not an optional extension (professor's feedback, 11/29). Every reply cites the FAQ entries it used, and the demo links each citation to that entry so readers can check the grounding.
> - **The FAQ knowledge base is scaled up** with a public banking support dataset, so dense retrieval and reranking have real distractors to filter out. A second public dataset tests the hand-off to a human agent (professor's feedback, 11/29).
> - The reply generator is **Qwen 3.8 27B**, not 24B (11/23).

## What it does

A customer support assistant for banking. A customer types a question in plain language, such as why a card payment was declined. The system:

1. identifies what the customer needs (one of 77 banking intents),
2. finds the closest entries in an FAQ knowledge base of about 22,000 entries,
3. drafts a reply grounded in the top entries and cites each one, or passes the query to a human agent when retrieval confidence is low, and
4. shows the reply in a demo UI where every citation links to the FAQ entry it came from.

All four steps run as one end-to-end pipeline. The reply generator is an open-weight LLM that we host ourselves on Northeastern's Explorer HPC cluster; no outside API is used.

Support teams answer the same kinds of questions over and over, so fast, accurate routing saves time for both agents and customers. The task is also hard in an interesting way: many of the 77 intents are very similar, so telling them apart is a real challenge.

## Data

| Dataset | Contents | Use |
|---|---|---|
| [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) (PolyAI) | 13,083 customer queries labeled with 77 banking intents: 10,003 train, 3,080 test | Train and test the intent classifiers; test queries for retrieval and replies |
| [Core FAQ](data/core_faq/) (ours) | 308 questions and answers, 4 for each of the 77 intents, for a fictional bank; drafted by Qwen 3.8 27B from one fixed policy sheet, team spot check pending | Covers every intent; the reference answers for the judge |
| [Bitext Retail Banking](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset) | 25,545 synthetic question–answer pairs over 26 intents in 9 categories (accounts, ATM, cards, loans, transfers and more), English | Scales up the FAQ knowledge base with close distractors; a second query set for the classifiers |
| [BANKING77-OOS](https://github.com/jianguoz/Few-Shot-Intent-Detection) (Zhang et al., 2022) | BANKING77 split into 50 in-scope intents and 27 held-out intents, plus general out-of-scope queries taken from CLINC150 | Tests the hand-off to a human agent |

The intents cover common banking issues such as declined card payments, cash withdrawals, account transfers and card activation.

### The FAQ knowledge base

About 22,000 entries, searched as one index. Each entry has a stable id, a question, an answer, its source (ours, or a Bitext row) and the BANKING77 intent(s) it answers. The id is what replies cite and what the demo links to.

- **Our planned entries** should cover all 77 intents. They are not yet in the repo; the current Bitext-only snapshot covers 7.
- **Bitext entries** are tagged with a BANKING77 intent where one clearly matches. 7 of Bitext's 26 intents do, for example `activate_card` → `activate_my_card`, `recover_swallowed_card` → `card_swallowed` and `close_account` → `terminate_account`; [intent_map.csv](data/bitext_banking/intent_map.csv) gives every decision with its reason (a draft for the team to review). The other 19, such as loans, mortgages and the branch finder, stay untagged and serve only as distractors.
- **Relevance, for evaluation:** an entry is relevant to a query when it is tagged with the query's BANKING77 intent.
- **Bitext is generated text.** Each intent has about 1,000 rephrasings of one request, including versions with typos (tag `Z`) and offensive language (tag `W`), and the answers are long step-by-step guides with placeholders such as `{{Customer Support Phone Number}}`. We fill the placeholders with fixed values for a fictional bank (Example Bank, 1-800-555-0100, bank.example.com), so replies never show them, and leave out the 3,729 rows written with offensive language, which keeps 21,816.
- **Code:** [assistant/faq.py](assistant/faq.py) loads the entries in the shape the generator and the demo use (`id`, `question`, `answer`, `source`, `intents`). Bitext ids are `bitext-<row>`, the row in the pinned parquet file.

### Licenses

- BANKING77 is © PolyAI under CC-BY-4.0; cite Casanueva et al. (2020).
- Bitext is under CDLA-Sharing-1.0: we credit it, and any file we publish that contains its rows is shared under the same license.
- The BANKING77-OOS repo states no license; it is built from BANKING77 (CC-BY-4.0) and CLINC150 (CC-BY-3.0). Cite Zhang et al. (2022) and Larson et al. (2019).

### Data in the repo

All three public datasets are committed with the repo, so every script and teammate uses the same copy.

| Folder | Files |
|---|---|
| [data/banking77/](data/banking77/) | `train.parquet`, `test.parquet` (columns `text` and `label`, an intent id 0–76); `labels.csv` (intent id → name, for example `0,activate_my_card`); `README.md` (the dataset card) |
| [data/bitext_banking/](data/bitext_banking/) | `bitext_retail_banking.parquet` (columns `instruction`, `response`, `intent`, `category`, `tags`); `README.md` (the dataset card); `intent_map.csv` (ours: Bitext intent → BANKING77 intent) |
| [data/banking77_oos/](data/banking77_oos/) | `train.parquet`, `valid.parquet`, `test.parquet` (columns `text`, `label`, `kind`, `intent`); `README.md` (ours: sources, splits, how to use it) |
| [data/gen_eval/](data/gen_eval/) | `items.jsonl` (ours): the generation test set; `dev.jsonl` (ours): the same design on BANKING77 training queries, for comparing prompts. Both are built by `scripts/build_gen_testset.py` (see Evaluation plan) |

- **BANKING77** is the Hugging Face version at revision `1846984`, and both parquet files match Hugging Face's SHA-256 hashes. Two intent names are spelled as in the original: `Refund_not_showing_up` and `reverted_card_payment?`.
- **Bitext** is the Hugging Face version at revision `3e36210`, byte for byte (SHA-256 checked).
- **BANKING77-OOS** is converted to parquet from the source repo's text files at commit `fa95533`. Its queries are BANKING77's, lowercased; `test` is BANKING77's test split. Train the 50-intent classifier on `kind == "in_scope"` only.

`scripts/fetch_data.py` (run by `slurm/fetch_data.slurm`) downloads Bitext and BANKING77-OOS and checks every file against its source's hash. Rerun it only to rebuild these files.

## NLP tasks

**1. Intent classification.** Classify each query into one of the 77 BANKING77 intents.

- Baseline: TF-IDF + Logistic Regression
- Run the CPU baseline from the repo root with `python scripts/train_intent_baseline.py`. It trains on the official BANKING77 training split and writes accuracy, macro-F1 and a labeled confusion matrix to `results/intent_baseline/`. The baseline only needs pandas, pyarrow and scikit-learn.
- Main model: fine-tuned DistilBERT
- Evaluation: accuracy, macro-F1, and a confusion matrix to analyze errors between similar intents
- Cross-dataset check: Bitext questions whose intent maps to a BANKING77 intent, to see whether the models handle phrasing they were not trained on

**2. Semantic FAQ retrieval.** Match each query to the most relevant entries in the FAQ knowledge base, out of about 22,000.

- Main retriever: Qwen3-Embedding-0.6B with a FAISS index, followed by the bge-reranker-v2-m3 cross-encoder
- Baselines: BM25 and MiniLM
- Evaluation: Recall@k and MRR, with and without the classifier's intent filter

**3. Grounded reply generation (required).** Qwen 3.8 27B, self-hosted on Explorer, drafts a reply from the top three FAQ entries.

- The prompt gives the query and the three entries, numbered. The model answers only from those entries and writes the reply sentence by sentence, each sentence with the entries it uses. The reply shows these as markers such as [1].
- If the entries don't answer the question, the model says so and the query goes to a human agent.
- Evaluation: citation accuracy, faithfulness to the cited entries, and a comparison with the same model answering without retrieval
- Code: [assistant/generate.py](assistant/generate.py). `generate(query, entries)` takes the retrieved entries (dicts with `id`, `question`, `answer`, best first) and returns a `Reply`: each sentence with its citations, the text with markers, whether to hand off, and the cited entry ids. The server constrains the model's output to a JSON schema, so a sentence can only cite entries the model was given. `with_links` turns the citations into Markdown links for the UI. An empty `entries` list gives the no-retrieval baseline.

## Architecture

A retrieval-augmented generation (RAG) pipeline:

```mermaid
flowchart LR
    Q["Customer query"] --> C["DistilBERT classifier<br/>most likely intents"]
    Q --> E["Qwen3-Embedding-0.6B<br/>query embedding"]
    C --> F["FAISS search of the FAQ index<br/>~22,000 entries"]
    E --> F
    F --> R["bge-reranker-v2-m3<br/>top 3 entries"]
    R --> D{"Retrieval confidence"}
    D -- low --> H["Human agent"]
    D -- high --> G["Qwen 3.8 27B, self-hosted on Explorer<br/>grounded reply with citations"]
    G --> U["Demo UI<br/>each citation links to its FAQ entry"]
```

1. The fine-tuned DistilBERT classifier predicts the most likely intents for the query.
2. The query is embedded with Qwen3-Embedding-0.6B and searched against a FAISS index of the FAQ knowledge base, keeping only entries from those intents.
3. The bge-reranker-v2-m3 cross-encoder selects the top three entries.
4. If retrieval confidence is low, the query is passed to a human agent. Otherwise, Qwen 3.8 27B drafts a reply grounded in the three entries and cites the ones it used.
5. The demo UI shows the reply with its citations as links.

## Demo UI

For each query, the demo shows:

- the drafted reply, with numbered citations such as [1];
- each citation as a link to that FAQ entry's page: its id, question, full answer, source (ours, or the Bitext row), intent tag, and retrieval and reranker scores;
- the classifier's top intents, and whether the query was handed off and why.

TAs can open any citation and check the reply against the entry it came from.

## Models

| Role | Model |
|---|---|
| Intent classifier | DistilBERT, fine-tuned on BANKING77 |
| Classifier baseline | TF-IDF + Logistic Regression |
| Query and FAQ embeddings | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| Vector index | FAISS |
| Reranker | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (cross-encoder) |
| Retrieval baselines | BM25, MiniLM |
| Reply generator | [Qwen 3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`Qwen/Qwen3.8-27B`), open weights, served with vLLM on Northeastern's Explorer HPC cluster. *Updated 11/23: the proposal said 24B.* |

## Evaluation plan

| Component | Comparison | Data | Metrics |
|---|---|---|---|
| Intent classification | TF-IDF + Logistic Regression vs. fine-tuned DistilBERT | BANKING77 test; Bitext questions with a mapped intent | Accuracy, macro-F1, confusion matrix |
| FAQ retrieval | Qwen3-Embedding-0.6B + FAISS + reranker vs. BM25 and MiniLM, each with and without the intent filter | BANKING77 test queries against the full FAQ index | Recall@k, MRR |
| Grounded replies | Replies from the top three entries vs. the same model with no retrieval | BANKING77 test queries | Citation accuracy (cited entries are relevant) on all 3,080; faithfulness (every claim is supported by a cited entry) and helpfulness, rated by hand on a sample of 30: 20 answered gold items and 10 near-miss answers (given without the right entry) |
| Hand-off to a human | Retrieval-confidence threshold, tuned on the validation split | BANKING77-OOS | Hand-off precision, recall and F1; accuracy on in-scope queries |

For the hand-off test, the classifier is trained on the 50 in-scope intents only, and the FAQ entries for the 27 held-out intents are removed from the index, ours and the Bitext entries tagged with them (4 of the 7 mapped intents are held out). Queries from the held-out intents (1,080 in the test split) and general out-of-scope queries (1,000) should then go to a human agent, while the 2,000 in-scope test queries should not.

### Generation test set (before retrieval exists)

To test generation on its own, [data/gen_eval/items.jsonl](data/gen_eval/items.jsonl) pairs the 280 BANKING77 test queries from the 7 intents Bitext covers with Bitext entries, in three conditions (840 items):

- **gold:** three entries, one from the query's intent (at a random position) and two from other intents. The reply should answer from that entry and cite it.
- **no_gold:** three entries from other intents only. The reply should hand off.
- **closed_book:** no entries: the no-retrieval baseline.

Entries are chosen the way a simple retriever would choose them, by TF-IDF similarity between the query and the entries' questions, so the distractors are the most similar other intents. In 119 of the 280 gold items, a distractor is more similar to the query than the gold entry is.

A development set, [data/gen_eval/dev.jsonl](data/gen_eval/dev.jsonl), is built the same way from 40 BANKING77 training queries per intent, none of them also a test query. Prompt versions are compared on it, so they aren't tuned on the test set.

**First results (11/30, Qwen 3.8 27B on one H200; [results/gen_eval/2026-11-30_job12254638/](results/gen_eval/2026-11-30_job12254638/)):**

| Condition | Result |
|---|---|
| gold (280) | Answers 94.6% and cites the gold entry in 92.9% (98.1% of its answers). 83.4% of answers cite only the gold entry. No position bias: 92–94% whether the gold entry is first, second or third |
| no_gold (280) | Hands off 73.6%. The other 26% answer from a near-miss entry, most often international card activation for "how do I activate my card" |
| closed_book (280) | Answers 95.4%, with no source anyone can check |
| All 840 | 138 s in total, 48 requests at a time; no failed requests or unusable outputs |

What the first run showed:

- **Near-miss entries.** In no_gold items, the model often answers from an entry about a neighbouring request. Some of these answers are poor: the steps for disputing a charge given for "I paid from the wrong account", or an entry on activating a card for use abroad given for "how do I activate my new card". Others are reasonable help, such as the steps for cancelling a card given for "my card was stolen".
- **Gold misses are mostly reasonable.** 15 of the 20 are hand-offs on vague queries such as "I want to go back on what I did this morning".
- **Minor:** 40 of 265 answers also cite an entry on a courtesy sentence ("I can help you with that [1]!"), and a few replies mention "the provided information" despite the prompt.

**Prompt comparison (11/30, job 12255810; [results/gen_eval/2026-11-30_job12255810/](results/gen_eval/2026-11-30_job12255810/)).** We tried two stricter versions of the prompt; all three are in `assistant/generate.py`:

- **v2** adds a rule: an entry answers the question only if it is about the same request. Two examples that aren't from the data illustrate it (raising vs. lowering a credit limit; a savings vs. a business account). It also asks for no general advice when no entry fits.
- **v3** is v2 plus a screening step: before the reply, the model writes down the customer's request and the numbers of the entries about it, and may cite only those.

The choice was made on the dev set, by a rule fixed before the run: switch from v1 only if citing the gold entry falls by no more than 3 points. The test set was run for all three, for reporting.

| Prompt | Gold: cites the gold entry (dev / test) | No gold: hands off (dev / test) | Answers citing only the gold entry | Answers citing a courtesy sentence | Words |
|---|---|---|---|---|---|
| v1 | 93.6% / 92.5% | 74.6% / 73.6% | 80% / 84% | 21% / 23% | 82 / 81 |
| v2 | 77.9% / 79.3% | 90.0% / 90.4% | 88% / 90% | 14% / 16% | 70 / 70 |
| v3 | 78.6% / 75.7% | 86.4% / 86.8% | 91% / 89% | 7% / 7% | 67 / 67 |

- **Both stricter prompts trade answers for hand-offs; neither tells the two cases apart better.** Hand-offs when the gold entry is missing rise by about 15 points, and gold citations when it's there fall by about 15. On the dev set, the two rates add up to 168 for both v1 and v2. **v1 stays in use.**
- **Many of v2's extra hand-offs are wrong.** On the dev set, v2 hands off 44 gold items that v1 answered. Among them are "I want to start using my card" with the card-activation entry, and "I can't find my card!" with the entry on locking a card. Of the near-miss answers it removes, some were poor and some were reasonable help.
- **The no_gold score counts reasonable answers as failures.** It assumes every answer without the gold entry is wrong, but some other intents' entries do help, such as cancelling a card when it was stolen. To tune the hand-off, we need to know which answers are acceptable. That means labelling, for each query intent, which other intents' entries are acceptable, or rating those answers by hand.
- **v3's output sometimes never finishes.** In 5–8% of gold items, it wrote newlines after `"answerable"` until it ran out of tokens, and those replies count as hand-offs. v1 and v2 never did this.
- **Run to run, v1 repeats within a point.** It cites the gold entry in 92.5% of test items (92.9% in the first run) and hands off 73.6% in both runs.
- **Some Bitext answers name a card brand from the question.** For example, the answer to "my amex ws stolen" says to call American Express customer service, and v1 repeated that. The FAQ builder should drop or reword such entries.

## Status (12/04)

The pipeline is complete and evaluated on the test splits (see Results below). Open: the team's spot checks and the
presentation endpoint.

- [x] Project proposal
- [x] Models and BANKING77 downloaded to Explorer
- [x] Qwen 3.8 27B serving on Explorer: smoke tests pass on H200 and A100 80GB
- [x] Python environment for retrieval and classification, checked on CPU and on an H200
- [x] FAQ knowledge base: our entries for all 77 intents (308 entries drafted by Qwen from a policy sheet, [data/core_faq/](data/core_faq/); the team's spot check is pending)
- [x] Add Bitext and BANKING77-OOS to `data/`, and map Bitext intents to BANKING77 (the map is a draft to review)
- [x] TF-IDF + Logistic Regression on BANKING77 (test accuracy 0.8899, macro-F1 0.8903; [metrics](results/intent_baseline/metrics.json) and [confusion matrix](results/intent_baseline/confusion_matrix.csv))
- [x] DistilBERT fine-tuned on the shared retrieval splits (test accuracy 0.9231, macro-F1 0.9230; [metrics](results/intent_distilbert/metrics.json)); dev and test top-5 predictions exported for the intent filter (12/03)
- [x] Unfiltered BM25, MiniLM and Qwen retrieval: data preparation, persistent indexes, query CLI and dev evaluation (12/02; see below)
- [x] BGE reranking and optional predicted-intent filtering interface; paired covered-dev reranking experiment (12/03; see below)
- [x] Filtered experiments with real, leakage-free classifier predictions; complete FAQ coverage and calibrated hand-off (12/04; see Results)
- [x] Grounded reply generation, first version: JSON output with checked citations, hand-off, and a smoke test that passes on an H200
- [x] Sentence-by-sentence citations: in the smoke test, every sentence that states a fact cites its entry
- [x] Generation test set (840 items) and first batch evaluation (11/30)
- [ ] **Waiting (12/04):** hand ratings of the 30 replies in [results/gen_eval/2026-11-30_job12254638/handrate.csv](results/gen_eval/2026-11-30_job12254638/handrate.csv), by the team (prompt v1, still the one in use): faithfulness and helpfulness for 20 answered gold items, and for 10 near-miss answers whether the reply is still acceptable or should have handed off. Cut from 100 on 12/04; hand annotation is not required by the course
- [x] Tried two stricter prompts against near-miss answers (11/30): both trade answers for hand-offs, so v1 stays (see Prompt comparison)
- [ ] Decide how to judge near-miss answers: the 10 near-miss rows in the hand-rating sheet give a first read
- [x] Reply and hand-off evaluation (12/04; see Results)
- [x] End-to-end demo UI with citation links, from the Docker images, tested on an Explorer H200 (12/04)
- [ ] Later, optional: faster Qwen replies with its multi-token prediction layer (`MTP=2`)

## Results (12/04)

Test-split results of the full pipeline. Each choice was made on dev or validation data first, by a rule fixed before
the run: the retrieval configuration with the highest dev MRR@10, and the hand-off rule and thresholds with the highest
hand-off F1 on BANKING77-OOS valid. The generation prompt is v1 (see Prompt comparison).

**Intent classification** (3,080 BANKING77 test queries, shared split): DistilBERT accuracy 0.920, macro-F1 0.920;
TF-IDF + logistic regression 0.880 / 0.881 ([results/retrieval/2026-12-04_dev_job12403842/](results/retrieval/2026-12-04_dev_job12403842/)).

**FAQ retrieval** (the same queries against all 22,124 entries; an entry is relevant when it is tagged with the query's
intent; [results/retrieval/2026-12-04_test_job12409066/](results/retrieval/2026-12-04_test_job12409066/)):

| Configuration | MRR@10 | Hit@1 | Hit@3 |
|---|---|---|---|
| BM25 | 0.462 | 0.351 | 0.547 |
| MiniLM | 0.627 | 0.530 | 0.711 |
| Qwen3-Embedding | 0.688 | 0.589 | 0.774 |
| Qwen3-Embedding + reranker | 0.714 | 0.623 | 0.790 |
| Qwen3-Embedding + intent filter (DistilBERT top 3) | 0.825 | 0.735 | 0.903 |
| **Qwen3-Embedding + intent filter + reranker (selected on dev)** | **0.848** | **0.771** | **0.925** |

The intent filter is the largest single gain; the reranker adds a little on top.

**Hand-off** (BANKING77-OOS test: 2,000 in-scope, 1,076 held-out-intent and 1,000 general out-of-scope queries;
[results/handoff/2026-12-04_job12409066/](results/handoff/2026-12-04_job12409066/)). The rule picked on valid hands
off when the classifier's confidence is below 0.736 or the best reranker score is below −3.54:

| Hand-off | Precision | Recall | F1 | In-scope handed off |
|---|---|---|---|---|
| Thresholds | 0.853 | 0.873 | 0.863 | 15.7% |
| Thresholds, then the LLM may also decline | 0.839 | 0.896 | 0.867 | 17.9% |

Nearly all general out-of-scope queries are caught (99.7%); banking questions from held-out intents are harder (75.7%,
80.2% with the LLM).

**Grounded replies** (BANKING77 test; [results/e2e/2026-12-04_job12409289/](results/e2e/2026-12-04_job12409289/)):

- 83.3% of in-scope questions are answered; the rest go to a human agent (10.4% on classifier confidence, 2.6% on the
  reranker score, 3.7% declined by the LLM).
- 95.3% of answers cite at least one relevant entry; 76.4% of all citations are relevant.
- Faithfulness, judged by Qwen: 99.75% of cited sentences are supported by the entries they cite.
- Against the bank's reference answers (Qwen judge, 800 replies each): 72.0% of grounded replies are consistent and
  13.8% contradict them, vs 2.8% and 61.1% for the same model with no retrieval. The bank is fictional, so this
  measures how well grounding carries its policy into replies.
- The judge is the model that wrote the replies; the team's hand ratings are the human check.

## Unfiltered retrieval (12/02)

This implementation searches the **entire FAQ corpus**, including untagged distractors. It does not call an intent
classifier, a reranker or the reply generator. It adds:

| File | Responsibility |
|---|---|
| `assistant/retrieval_data.py` | FAQ validation, duplicate-aware query splits, coverage reports and artifact checksums |
| `assistant/retrieval_backends.py` | BM25; Qwen/MiniLM encoding and FAISS; pinned model files; index construction |
| `assistant/faiss_worker.py` | macOS FAISS-only worker, avoiding conflicting FAISS/PyTorch OpenMP runtimes |
| `assistant/retrieval.py` | `FAQRetriever`, ranked results and lookup of cited FAQ records |
| `assistant/retrieval_metrics.py` | Hit@k, Recall@k and MRR with explicit coverage denominators |
| `scripts/prepare_retrieval_data.py` | Freeze the FAQ corpus and prepare BANKING77 train/dev/test query files |
| `scripts/build_retrieval_index.py` | Build one BM25, MiniLM or Qwen index |
| `scripts/search_faq.py` | Query a saved index; `--json` includes full answers and candidate rankings |
| `scripts/eval_retrieval.py` | Evaluate one index, writing summary metrics, per-intent metrics and per-query rankings |
| `configs/retrieval.json` | Text format, model IDs, dimensions, query prompts, batch size and ranking depths |
| `tests/test_retrieval.py` | Data isolation, ranking/metric correctness, snapshot integrity and MPS loading checks |
| `slurm/retrieval.slurm` | Build/evaluate with Explorer's existing rag environment and local embedding weights |

### Data and evaluation scope

The Bitext snapshot has **21,816 FAQs**: 6,125 entries mapped to 7 BANKING77 intents and 15,691 untagged
distractors. The **core FAQ** (`data/core_faq/core_faq.jsonl`, 308 entries) covers all 77 intents and is passed with
`--core-faq`; entries have `id`, `question`, `answer`, `source` and `intents`. `--require-all-intents` makes preparation
fail if coverage is incomplete. The full knowledge base is 22,124 entries.

Preparation keeps normalized duplicate training questions in the same split and excludes 7 training rows whose
normalized text also occurs in the official test set. Normalization is case folding plus whitespace collapsing.
With seed 6120 and a 20% development fraction, the new splits have **7,999 train, 1,997 dev and 3,080 test** queries.
The original dataset files and all official test rows remain unchanged. Any conflicting-label training duplicates
would also be excluded and listed in `splits.json` (none in this snapshot). These retrieval splits are proposed
shared splits; existing classifier training has not been changed.

Only **166 of the 1,997 dev queries** currently have a label-matched FAQ. Evaluation searches the full corpus for
every query and reports both all-query Hit/MRR (uncovered queries count as misses) and covered-query metrics.
Recall is undefined for zero-positive queries, so it is averaged only over covered queries. Relevant documents
are all entries tagged with the query's true intent, irrespective of where they rank. This is an intent-label
proxy for relevance, not a human assessment that an answer fully addresses the question.

The first-stage text is the FAQ question. Both dense encoders produce normalized float32 vectors; FAISS uses
`IndexFlatIP`. Qwen queries use the model's `query` prompt, documents use no prompt. Input length is capped at 256
tokens; full FAQ answers remain intact for later generation/citation display. The default candidate depth is 50,
and the returned `entries` contain the top 3. There is no rejection threshold in this phase.

### Initial validation results (12/02)

All three indexes contain all 21,816 FAQs. Each method searched all 1,997 dev queries without intent filtering.
The following metrics apply to the **166 dev queries with label-matched FAQs**, spanning 7 intents:

| Backend | Hit@1 | Hit@3 | MRR@10 |
|---|---|---|---|
| BM25 | 50.60% | 56.02% | 0.5467 |
| MiniLM | 83.13% | 88.55% | 0.8594 |
| Qwen3-Embedding-0.6B | 87.35% | 92.17% | 0.8990 |

The [validation report](results/retrieval/2026-12-02/validation.json) records both covered-query and all-query
metrics, environment/model versions and checks. That folder also contains per-intent CSVs, example query results,
the data coverage/split reports, 13 passing unit tests and the exact Mac environment packages. Four manual query
examples per backend all found a label-matched FAQ in their top 3; full per-query dev traces remain in the ignored
artifact directory. Data preparation was reproduced byte for byte, and all candidate IDs were checked against
the frozen FAQ snapshot. **The official test set has not been evaluated.**

This run used CPU BM25, MPS embeddings, and an isolated CPU FAISS worker on macOS. The Explorer job script was
syntax-checked but no cluster job was submitted. Core FAQ coverage, reranking and intent filtering remain pending.

### Run locally

From the repo root, for a fresh environment and fresh artifact directories:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-retrieval.txt
PY=.venv/bin/python

$PY scripts/prepare_retrieval_data.py
$PY scripts/build_retrieval_index.py --backend bm25
$PY scripts/build_retrieval_index.py --backend minilm --device auto --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
$PY scripts/build_retrieval_index.py --backend qwen --device auto --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3

$PY scripts/search_faq.py --index artifacts/retrieval/indexes/qwen --query "The ATM kept my bank card. How can I get it back?" --offline

for backend in bm25 minilm qwen; do
  $PY scripts/eval_retrieval.py --index artifacts/retrieval/indexes/$backend \
    --out artifacts/retrieval/evaluations/$backend-dev --split dev --offline
done

$PY -m unittest discover -s tests -v
```

`--device auto` chooses CUDA, then Apple MPS, then CPU. Explicit `--device cpu`, `mps` or `cuda` is also supported.
On macOS, FAISS runs in a separate lightweight process because PyPI FAISS/PyTorch wheels can load conflicting
OpenMP runtimes. Query vectors are sent to that process; model weights stay in the main process. Runtime safety
checks are not disabled. MPS weights are staged on CPU before moving to the GPU. Linux uses FAISS in-process.

The first dense build downloads weights unless `--model-path` points to an existing local model. Hub revisions and
weight/tokenizer/config fingerprints are stored in the index. Queries reuse those exact files. `--offline` avoids
network downloads; an initial offline build also needs a cached revision supplied with `--revision` or a local path.

Artifacts go under ignored `artifacts/retrieval/`: `data/` holds the fixed FAQ/query files, and each `indexes/<backend>/`
contains its FAQ snapshot, row IDs, model/index metadata and search data. Dense indexes also retain `embeddings.npy`.
An existing nonempty output directory is **never overwritten**. To rebuild, choose a new `--out`; pass the corresponding
`--data` or `--index` to subsequent commands. Failed builds have no final manifest and cannot be loaded as valid indexes.

Evaluation writes `metrics.json`, `per_intent.csv`, `per_query.jsonl` and a checksum manifest. The official test split
is available with `--split test`, but development validation uses `dev`; freeze the configuration before test reporting.
Reported speed is warm **batched throughput**, excluding model/index loading, warm-up and output I/O. It is not p95
interactive latency. Full candidate traces stay in the artifact directory; compact validation results can be kept in Git.

### Python interface

```python
from assistant.retrieval import FAQRetriever

retriever = FAQRetriever("artifacts/retrieval/indexes/qwen", offline=True)
result = retriever.search("The ATM kept my card.")
result.entries        # Full top-3 FAQ dicts, best first; id/question/answer/source/intents plus retrieval scores
result.ranked_hits    # Compact top-50 IDs, scores and ranks; reranker_score is None in this phase
result.filter_info    # {"mode": "none", "eligible_count": 21816}
result.kb_version     # Identifies the exact FAQ snapshot
retriever.get_entry(result.entries[0]["id"])  # Resolve against the same snapshot
retriever.close()     # Release the encoder and, on macOS, the persistent FAISS worker
```

`search_many([...])` encodes queries in batches. Empty/whitespace-only queries are rejected. Technical failures
(missing models, changed weights, inconsistent IDs or corrupted files) raise errors rather than being counted as
out-of-scope user questions. This phase does not pass anything to `generate()`; future integration must still guard
against empty retrieval results because an empty FAQ list means the generator's closed-book baseline.

### Use the existing Explorer setup

From the repo root on Explorer, after the existing model/environment setup:

```bash
module load python/3.13.5
RAG_PY=/scratch/$USER/cs6120/venvs/rag/bin/python
$RAG_PY scripts/prepare_retrieval_data.py --out /scratch/$USER/cs6120/retrieval/data
mkdir -p logs
TASK=build BACKEND=minilm sbatch slurm/retrieval.slurm
TASK=build BACKEND=qwen sbatch slurm/retrieval.slurm
# After each build succeeds:
TASK=eval BACKEND=qwen sbatch slurm/retrieval.slurm
```

BM25 can be built/evaluated with the same Python commands on CPU; no GPU is needed. The SLURM script has build/eval
modes and uses local model folders from `fetch_models.py`. These jobs do not start or modify the LLM server.

## Retrieval stage 2 (12/03)

The existing indexes now support **BGE reranking** and **optional classifier-prediction filtering**. No classifier
or LLM code changed. Filtering restricts eligible rows before top-k retrieval; reranking scores the resulting 50
query/FAQ pairs and selects the top 3. Original scores, initial/final ranks and frozen FAQ IDs are preserved.

The [stage 2 guide](docs/retrieval-stage2.md) covers new files, commands, fallback behavior, the classifier prediction
file format, evaluation controls and Explorer jobs. Existing unfiltered calls still work; add `--rerank` to
`scripts/search_faq.py` or `scripts/eval_retrieval.py` to enable BGE. Reranking is optional at runtime, so its added
latency and the observed quality tradeoff can be compared explicitly.

We reranked all **166 covered dev queries**, each searched against all **21,816 FAQs**, with no intent filter.
The following comparison uses the same query IDs and candidate depth. The Qwen before/after figures also match
the paired initial/final measurements from the same BGE run:

| Method | Hit@1 | Hit@3 | MRR@10 |
|---|---|---|---|
| BM25 | 50.60% | 56.02% | 0.5467 |
| MiniLM | 83.13% | 88.55% | 0.8594 |
| Qwen | 87.35% | 92.17% | 0.8990 |
| Qwen + BGE | 89.76% | 92.77% | 0.9155 |

This is a small improvement on seven intents, not evidence of full 77-intent support. At rank 1, 10 queries improve
and 6 worsen; at rank 3, 5 improve and 4 worsen. Recall@3 decreases slightly (0.003233 → 0.003218), while Hit@50
stays 95.78%, as expected when the candidate set is unchanged. The BGE run took 474.4 seconds of warm batched
search/reranking on this Mac (float32, question + answer, 512-token pair limit); this is not interactive p95 latency.

The [validation report](results/retrieval/2026-12-03/validation.json), [comparison](results/retrieval/2026-12-03/comparison.csv)
and [paired changes](results/retrieval/2026-12-03/paired_changes.json) preserve the measurements. **27 unit tests pass.**
Real-model smoke checks exercised all three backends with BGE: 12 structural/routing cases passed. Of the six
unfiltered example queries, five have a label-matched top-3; BM25 + BGE misses the password example. That miss is
retained in [the smoke report](results/retrieval/2026-12-03/smoke.json), not counted as a successful semantic match.

Real predicted-filter ablations are **pending classifier outputs**. The loader checks query IDs/text, label names
and training/evaluation split hashes. The current baseline was trained on the full original training set, including
these dev queries, so it must not be used for this dev comparison without retraining on the prepared training split.
Manual prediction fixtures and oracle filters validate routing only. BGE scores are not calibrated hand-off
probabilities. The official test set and Explorer runtime have not been evaluated in this stage.

## Running on Explorer

Everything runs as SLURM jobs from the repo root on Explorer. Large files live in `/scratch/$USER/cs6120`. **GPU time
limits, whatever the partition: 1 hour for the demo, 30 minutes for tests (smoke tests, `DEMO_TEST` runs, the
first-start test), 1.5 hours for every other GPU job.** The scripts set them, so don't pass a longer `--time`. On
12/06, 30-minute demo jobs got an H200 in under a minute with 63 H200 jobs pending; the A100 jobs waited 10–19
minutes. The longest GPU job so far, the hand-off suite, took 68 minutes.

| Step | Command | Runs on | What it does |
|---|---|---|---|
| 1. Models | `mkdir -p logs && sbatch slurm/fetch_models.slurm` | CPU (`short`), ~11 min | Downloads Qwen3-Embedding-0.6B, bge-reranker-v2-m3, DistilBERT and MiniLM, checks every file, and links the Qwen 3.8 27B weights (BANKING77 comes with the repo) |
| 2. Python env | `sbatch slurm/build_rag_env.slurm` | CPU (`short`), ~12 min | Builds the env from `requirements.txt`, runs `scripts/check_rag_env.py`, writes `requirements-lock.txt` |
| 3. Qwen smoke test | `sbatch slurm/serve_qwen.slurm` | H200 (`gpu-short`), 30 min | Starts Qwen, runs `scripts/smoke_qwen.py`, stops |
| 4. Qwen server | `bash slurm/submit_qwen.sh h200 serve` | H200 (`gpu-short`), 1.5 h | Serves an OpenAI-compatible API; the job log prints the SSH tunnel command |
| 5. Generation smoke test | `RUN_CMD='python scripts/smoke_generate.py' bash slurm/submit_qwen.sh h200 run --time=00:30:00` | H200 (`gpu-short`), 30 min; ~5 min once compiled | Starts Qwen, checks grounded replies (JSON, citations, hand-off) and a burst of 32, stops |
| 6. Generation evaluation | `RUN_CMD='python scripts/eval_generation.py' bash slurm/submit_qwen.sh h200 run` | H200 (`gpu-short`), ~7 min | Starts Qwen, generates replies for the 840 test items, writes `replies.jsonl`, `summary.json` and `handrate.csv` to `/scratch/$USER/cs6120/run/gen_eval_<job>_items_v1/`, stops. Add `--items data/gen_eval/dev.jsonl` for the dev set, or `--prompt v2` for another prompt version |

The full pipeline (12/04) adds these steps, in order:

| Step | Command | Runs on | What it does |
|---|---|---|---|
| 7. Core FAQ | `RUN_CMD='python scripts/build_core_faq.py --train <prepared data>/train.jsonl' bash slurm/submit_qwen.sh h200 run` | H200, ~20 min | Qwen drafts 4 entries for each of the 77 intents from a fixed policy sheet; the result is committed as `data/core_faq/` |
| 8. Retrieval suite | `sbatch slurm/retrieval_suite.slurm` | H200, ~1 h | Data with the core FAQ; TF-IDF and DistilBERT on the shared split; BM25, MiniLM and Qwen indexes; 10 dev configurations compared |
| 9. Hand-off and test | `sbatch slurm/handoff_suite.slurm` | H200, ~1 h | BANKING77-OOS thresholds (50-intent classifier, FAQ without the 27 held-out intents); frozen test-split retrieval |
| 10. End-to-end evaluation | `RUN_CMD='python scripts/eval_end_to_end.py --retrieved ... --faq ...' bash slurm/submit_qwen.sh h200 run` | H200, ~35 min | Grounded and closed-book replies for all 3,080 test queries, the LLM as a second hand-off guard, the LLM faithfulness judge |
| 11. Demo | `sbatch slurm/demo_apptainer.slurm` | H200, 1 h (`--partition=gpu` for the other queue) | Runs the Docker images with Apptainer: vLLM serves Qwen, the app serves the UI on port 7860; the log prints the SSH tunnel command. `DEMO_TEST=1 sbatch --time=00:30:00 ...` stops after `scripts/demo_check.py` and its rehearsal questions. For the TA check, `bash slurm/submit_demo.sh` queues it on an H200 and an A100, each in either partition, and keeps the first job to start; see [docs/demo_runbook.md](docs/demo_runbook.md) |
| 12. First-start test | `CT_DIR=/scratch/$USER/cs6120/sif_test/cold ONLY=app sbatch slurm/pull_images.slurm`, then `sbatch --dependency=afterok:<job> slurm/test_cold_setup.slurm` | CPU, then A100 (30 min) | The published app image sets itself up from an empty folder, as `docker compose up` does on a new machine, and the job compares the result with the evaluation's files |

For an A100 80GB instead, use `a100` in place of `h200`.

## Docker

The app (classifier, retrieval, reranker, UI and API) is one image, `ghcr.io/usp787/cs6120-assistant`, built from the [Dockerfile](Dockerfile) by a [GitHub Actions workflow](.github/workflows/docker.yml); the LLM runs in the official `vllm/vllm-openai:v0.19.1` image. On a machine with an NVIDIA GPU of 80 GB or more:

```bash
QWEN_API_KEY=any-secret docker compose up      # then open http://localhost:7860
```

On first start, [docker/entrypoint.sh](docker/entrypoint.sh) downloads the models from Hugging Face, builds the FAQ snapshot and the Qwen3-Embedding index, and fine-tunes the intent classifier, all into the `assets` volume; vLLM downloads Qwen 3.8 27B (56 GB) into `hf-cache`. Later starts reuse both. The app container alone can point at any OpenAI-compatible server running the model:

```bash
docker run --gpus all -p 7860:7860 -v assets:/assets -e QWEN_BASE_URL=http://<host>:8000/v1 \
  -e QWEN_API_KEY=... -e QWEN_MODEL=qwen3.8-27b ghcr.io/usp787/cs6120-assistant:latest
```

Explorer runs the Docker images through Apptainer. Before starting the demo, run `sbatch slurm/pull_images.slurm` on
the CPU partition to prepare both images. The pull job checks the vLLM image's own vLLM, PyTorch and CUDA versions.
The demo unpacks vLLM onto the GPU node's local disk, with the `.sif` as a fallback. It sets `PYTHONNOUSERSITE=1`
and clears `PYTHONPATH` so Python uses the image packages. With the default Apptainer mount, packages under
`~/.local` had taken precedence over the image packages. `PYTHONUNBUFFERED=1` makes startup messages visible as they
are written.

In Explorer H200 job `12417361`, the isolated vLLM 0.19.1 image ran with PyTorch `2.10.0+cu129` on NVIDIA driver
`570.86.15`. vLLM reached `/health` **3 min 12 s after job start**, including the local unpack and a CUDA probe,
compared with 16 min 16 s in the earlier job `12416305`. The app returned a cited answer, served the FAQ page, and
handed off an out-of-scope question by 3 min 54 s. The CUDA probe warmed PyTorch before the launch, and the jobs
ran on different nodes.

The demo's routes: `/` is the UI, where every citation [n] links to `/faq/<id>`, the entry's page (question, full answer, source, intents, and the scores it got for that query); `POST /api/answer` with `{"query": "..."}` returns the whole pipeline result as JSON; `/health`.

**`run` mode works for any batch job that needs Qwen**, such as generating replies for evaluation: it starts the server, runs the shell command in `RUN_CMD` from the repo root, and stops. The command runs with the rag env's `python` and finds the server through `QWEN_ENDPOINT`; results go in `QWEN_RUN_DIR` (`/scratch/$USER/cs6120/run`).

Things to know:

- **Load the module before using the env:** `module load python/3.13.5`, then run `/scratch/$USER/cs6120/venvs/rag/bin/python`. The env's Python needs the module's `libpython`.
- **torch stays at 2.10.0**, the last PyPI release built for CUDA 12.8. Explorer's GPU driver (570) can't run the CUDA 13 builds of 2.11 and later.
- **The Qwen server reuses Jiarui's account:** its vLLM 0.19.1 environment and the Qwen weights already exist there. Another account would need its own copies (the weights are 55.6 GB).
- **Thinking is off by default, and requests need an API key.** Each server job writes its address and a new key to `/scratch/$USER/cs6120/run/qwen_endpoint_<job>.env`, readable only by its owner.
- **Host-venv startup can take 5–15 minutes** while the server loads weights and compiles kernels.
- **Scratch is purged monthly** (the first Tuesday). Afterwards, rerun steps 1 and 2 (`REBUILD=1` if the env broke); the next Qwen start recompiles kernels for 5–8 minutes.

Qwen 3.8 27B measured on 11/23 (BF16, vLLM 0.19.1, thinking off):

| GPU | Time to first token | One reply | 8 requests at once |
|---|---|---|---|
| H200 | 0.51 s | 63 tokens/s | 285 tokens/s combined |
| A100 80GB | 0.56 s | 28 tokens/s | 49 tokens/s combined (likely a busy node) |

Grounded replies with sentence-by-sentence citations, on an H200 on 11/30: 2–3 s and 115–190 tokens per reply, and 32 requests at once in 7.2 s (597 tokens/s combined). At that rate, replies for all 3,080 BANKING77 test queries take about 15 minutes.

## References

- Casanueva et al., 2020. [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). Introduces the BANKING77 dataset.
- Larson et al., 2019. [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://arxiv.org/abs/1909.02027). Introduces CLINC150, the source of BANKING77-OOS's general out-of-scope queries.
- Zhang et al., 2022. [Are Pretrained Transformers Robust in Intent Classification? A Missing Ingredient in Evaluation of Out-of-Scope Intent Detection](https://aclanthology.org/2022.nlp4convai-1.2). Introduces BANKING77-OOS.
- Bitext. [Retail Banking LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset). CDLA-Sharing-1.0.
