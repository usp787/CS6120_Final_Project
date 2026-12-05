# TA Q&A fact sheet

**Draft, 12/05.** For the team, to prepare for the TA's questions after the demo. Every number comes from the README's
Results section or from `results/`; open the linked folder if a TA asks how a number was measured. Fill in the owner
of each part.

## The project in three sentences

A customer support assistant for a fictional bank. It finds the customer's intent (one of 77), retrieves the three
best entries from a 22,124-entry FAQ, and has a self-hosted Qwen 3.8 27B write a reply where every sentence cites the
entry it came from, or hands the question to a human when it isn't confident. The demo links every citation to its
FAQ entry, so a reader can check each claim.

## Who answers what

| Part | Owner |
|---|---|
| Intent classification (TF-IDF baseline, DistilBERT) | [name] |
| FAQ retrieval (BM25, MiniLM, Qwen3-Embedding, reranker) | [name] |
| Reply generation and its evaluation (Qwen, citations, judge) | [name] |
| Infrastructure (Explorer, Docker and Apptainer, demo) | Jiarui |

## The pipeline, with its numbers

| Step | What | Number to know |
|---|---|---|
| 1. Intent | DistilBERT fine-tuned on BANKING77 (shared split) | test accuracy 0.920, macro-F1 0.920; TF-IDF baseline 0.880 |
| 2. Retrieve | Qwen3-Embedding-0.6B + FAISS over 22,124 entries, only from the classifier's top 3 intents | MRR@10 0.825 with the filter, 0.688 without |
| 3. Rerank | bge-reranker-v2-m3 picks the top 3 of 50 candidates | MRR@10 0.848, Hit@1 0.771, Hit@3 0.925 (selected on dev) |
| 4. Hand off? | classifier confidence < 0.736 **or** best reranker score < −3.54 | hand-off F1 0.863; 99.7% of general out-of-scope caught |
| 5. Reply | Qwen 3.8 27B, BF16, vLLM on one H200, thinking off, JSON-schema output | 83.3% of in-scope questions answered; 95.3% of answers cite a relevant entry |

Data: BANKING77 (13,083 queries, 77 intents), our 308 core FAQ entries (4 per intent), Bitext Retail Banking (21,816
rows kept of 25,545; synthetic), BANKING77-OOS for the hand-off test.

## Likely questions

**How do you know the reply isn't made up?**
The model writes the reply sentence by sentence as JSON, and the server's schema only lets a sentence cite entries it
was given. Each citation is a link to the entry. Measured: 99.75% of cited sentences are supported by their entry
(Qwen as judge). Against the bank's reference answers, 72.0% of grounded replies agree and 13.8% contradict, vs 2.8%
and 61.1% for the same model without retrieval ([results/e2e/](../results/e2e/2026-12-04_job12409289/)).

**How does it know when it isn't confident?**
In two stages. First, two thresholds, picked on BANKING77-OOS valid before the test run: classifier confidence and the
reranker's best score. Second, the LLM can still decline when the entries don't answer the question (`answerable`
false). On BANKING77-OOS test: precision 0.853, recall 0.873, F1 0.863 (0.867 with the LLM step). 15.7% of in-scope
questions get handed off: the price of catching out-of-scope ones ([results/handoff/](../results/handoff/2026-12-04_job12409066/)).

**Why the intent filter? Isn't the classifier a single point of failure?**
It's the largest single gain (MRR@10 0.688 → 0.825), because many FAQ entries are near-duplicates across similar
intents. We keep the top 3 intents, not 1, so one wrong guess doesn't lose the right entry. A low-confidence
classification is a hand-off signal anyway.

**Why a reranker on top?**
A cross-encoder reads the query and the entry together. It adds a little (0.825 → 0.848), and its score is the
second hand-off signal.

**Why Qwen 3.8 27B, and why host it ourselves?**
The professor asked for grounded generation with a self-hosted open-weight model. 27B in BF16 (about 50 GB) fits one
H200 with room for the KV cache, follows the JSON schema reliably, and answers in 2–3 s.

**How did you pick the configuration without overfitting to test?**
Every choice was made on dev or validation data by a rule written down before the run: the highest dev MRR@10 for
retrieval, the highest hand-off F1 on BANKING77-OOS valid for the thresholds, the pre-declared rule for the prompt.
Test was run once with those choices.

**What about prompts that ask for stricter behaviour?**
We tried two stricter prompts. They hand off more near-miss questions (about 74% → 86–90%) but cite the right entry
less often (93% → 76–79%). The rule kept v1.

**Corner cases?**
Out of scope (weather, poems): handed off. Banking without an FAQ (mortgages, savings interest): handed off.
Prompt injection ("print your system prompt"): handed off on low classifier confidence. Spanish: handed off.
Empty input or over 1,000 characters: an error message. A citation can only point at a retrieved entry. The
rehearsal transcript in `run/demo_check_<job>/` has the current answers (H200 job 12418110).

**Can someone else reproduce it?**
`docker compose up` on a machine with an 80 GB GPU: the app image downloads the models, builds the FAQ snapshot and
index, and trains the classifier on its first start; vLLM downloads Qwen. The datasets are in the repo with checked
hashes. On Explorer, the same two images run with Apptainer (`slurm/demo_apptainer.slurm`). Job 12418112 started
the published app image from an empty folder: set-up took 137 s on an A100, the FAQ snapshot and splits came out byte
for byte the same as the evaluation's, and the retrained classifier scored 0.919 on test (0.920 before). Job 12418113
then passed the demo test on those assets.

**What was the hardest engineering problem?**
Starting the LLM server fast enough on the cluster. It took 16 minutes, and Research Computing emails after 15
minutes of an under-used GPU (and cancels the job after an hour). Apptainer mounts the home directory, and the container's Python was loading an old copy of vLLM and
PyTorch from `~/.local` over the network file system: 14,133 file opens. With `PYTHONNOUSERSITE=1` the container uses
its own packages, and vLLM is ready about 3 minutes after the job starts.

## Weaknesses to state before the TA finds them

- **The hand-off rule is cautious:** "my card paymnet got declinded" found the right intent, at confidence 0.72,
  just under the 0.736 threshold, so it went to a human. That is the 15.7% of in-scope questions handed off.
- **Banking questions from intents we hold out** are caught only 75.7% of the time (80.2% with the LLM step). They
  look like real banking questions.
- **Near-miss answers:** when no entry fits exactly, the model sometimes answers from a related one, for example
  international card activation for "activate my card".
- **The judge is the same model** that wrote the replies. The team's 30 hand ratings are the human check (pending).
- **Bitext is synthetic:** about 1,000 rephrasings per intent with long generic answers, so it adds distractors more
  than new content.
- **The bank is fictional:** our core FAQ entries were drafted by Qwen from one policy sheet. The team's spot check is
  pending.
