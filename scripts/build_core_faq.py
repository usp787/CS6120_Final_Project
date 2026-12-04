#!/usr/bin/env python3
"""Draft the core FAQ entries, a few per BANKING77 intent, with Qwen 3.8 27B.

Bitext covers only 7 of the 77 intents, so most customer questions had no FAQ entry to answer from. This script asks
the self-hosted Qwen server for ENTRIES_PER_INTENT entries per intent, for the fictional Example Bank:

- The model sees the intent's name, a few customer messages from the shared *training* split (never dev or test, so
  retrieval isn't tuned on the queries it is scored on), and one fact sheet (POLICY) that every answer must follow, so
  fees, time frames and limits agree across intents. The fact sheet is fictional, like the bank.
- Output is constrained to a JSON schema; an intent whose output fails the checks is retried with a new seed.
- Entries get ids `core-<intent>-<n>` (the intent in lower case, letters, digits and _ only), source `core`, and the one intent they were written for. The team spot-checks
  them with review.csv.

    # on Explorer, as a batch job (starts Qwen, runs this, stops):
    RUN_CMD='python scripts/build_core_faq.py --train /scratch/$USER/cs6120/retrieval/data_bitext7/train.jsonl' \
      bash slurm/submit_qwen.sh h200 run
    # results in $QWEN_RUN_DIR/core_faq_<job>/: core_faq.jsonl, review.csv, build_info.json

Standard library only (plus a running server).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from assistant import generate as gen  # noqa: E402
from assistant.faq import BANK  # noqa: E402

ENTRIES_PER_INTENT = 4
EXAMPLES_PER_INTENT = 8
MIN_WORDS, MAX_WORDS = 40, 170

# One fictional policy for every answer, so that entries written for different intents don't contradict each other.
POLICY = f"""- Bank: {BANK['name']}, a retail bank that customers use mainly through the {BANK['app']} (iOS and Android) \
and online banking at {BANK['website']}. Support: in-app chat (24/7), phone {BANK['phone']} ({BANK['hours']}), email \
{BANK['email']}.
- Accounts: customers must be 18 or older. Opening an account needs identity verification: a photo of a passport, \
national ID card or driving licence plus a selfie, checked within 24 hours (most in minutes). Large or unusual deposits \
may need proof of the source of funds (payslip, sale contract, bank statement); verification protects customers and is \
required by anti-money-laundering law. Personal details (address, phone, email) are edited in the app under Profile; a \
name change needs a new ID document. Closing an account: Profile > Close account, after the balance is moved out.
- Cards: Visa debit cards (physical cards are Visa; virtual cards are Mastercard). The first physical card is free; a \
replacement or spare card costs 5 USD. Delivery takes 3–5 working days in the US and up to 10 working days abroad, with \
tracking in the app. A new card must be activated in the app (Cards > Activate) before use. Cards expire after 4 \
years; a new card is sent automatically one month before. Virtual cards are free, created instantly in the app, up to \
5 at a time; disposable virtual cards get new details after every payment and have a 3,000 USD limit per payment. Cards \
work with Apple Pay and Google Pay, added from the Cards screen. Contactless limit is 100 USD per payment; after 5 \
contactless payments in a row, the card asks for the PIN once.
- PIN: set in the app; changed at any ATM or in the app. Three wrong PIN entries block the PIN; it can be unblocked in \
the app (Cards > Unblock PIN) after 24 hours. The app passcode can be reset from the login screen with the phone number \
and a selfie.
- Lost, stolen or compromised card: freeze it instantly in the app, then cancel it and order a replacement; report \
unrecognised payments in the app within 120 days. A lost or stolen phone: log out remotely at {BANK['website']} and \
call support to block app access. A card kept by an ATM is cancelled for safety; order a new one in the app.
- Card payments: pending payments usually settle in 1–3 working days; a merchant may cancel (revert) a payment, and the \
money returns within 5 working days. Declined payments: common reasons are insufficient balance, a frozen card, \
an expired card, a blocked PIN, a payment over a limit, or a merchant that doesn't accept Visa. Duplicate charges are \
often a pending hold that disappears within 3 days. Refunds from merchants take 5–10 working days to appear.
- Fees: card payments in USD are free. Payments and ATM withdrawals in other currencies use the Visa exchange rate plus \
a 1% fee on weekends (markets closed). ATM withdrawals: the first 200 USD per month is free, then 2% per withdrawal; \
some ATM operators add their own fee. Cash that the ATM didn't dispense or dispensed wrongly is returned after an \
investigation of up to 10 working days.
- Top-ups: by debit card (free) or credit card (2.5% fee), by bank transfer (free, 1–2 working days), or automatic \
top-up when the balance drops below an amount the customer chooses. Cash and cheques can't be deposited. Top-up limit: \
10,000 USD per day. A pending top-up usually completes within 2 hours; a top-up can fail or be reverted if the card \
issuer declines it or the card isn't verified; first card top-ups may need a verification code sent to the card \
statement.
- Transfers: to other {BANK['name']} customers instantly and free; domestic bank transfers arrive within 1 working day \
(free); international transfers take 1–5 working days and cost 0.5% (minimum 3 USD). Transfers can be cancelled only \
while still pending. A beneficiary can be refused for security or sanctions reasons. Receiving money: share the account \
and routing number from the app. Exchange between currencies is done in the app (Accounts > Exchange); 30 currencies \
are supported (no cryptocurrency); the service is available to residents of the US, the UK and the EU."""

SYSTEM = f"""You write the customer-support FAQ knowledge base of a fictional bank. Every answer must follow this \
fact sheet and must not contradict it:

{POLICY}

Write exactly {ENTRIES_PER_INTENT} FAQ entries about the topic you are given.
- Each entry has a question, phrased the way a customer would ask it in general terms, and an answer of \
{MIN_WORDS + 20}–{MAX_WORDS - 20} words in the bank's voice, with concrete steps and the facts from the fact sheet that \
apply.
- The {ENTRIES_PER_INTENT} entries cover different aspects of the topic (for example how to do it, why it happened, how \
long it takes, what it costs, what to do if it fails).
- Stay on the given topic. Do not write entries about neighbouring topics.
- Do not copy the example customer messages; they only show what customers ask about this topic.
- Do not invent fees, limits, time frames or contact details beyond the fact sheet. If the fact sheet doesn't cover a \
detail, tell the customer to contact support through in-app chat."""


def schema() -> dict:
    entry = {"type": "object", "additionalProperties": False, "required": ["question", "answer"],
             "properties": {"question": {"type": "string"}, "answer": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["entries"],
            "properties": {"entries": {"type": "array", "minItems": ENTRIES_PER_INTENT,
                                       "maxItems": ENTRIES_PER_INTENT, "items": entry}}}


def topic(intent: str) -> str:
    return intent.replace("_", " ").replace("?", "").strip().lower()


def check(out: dict) -> list[str]:
    problems = []
    entries = out.get("entries") or []
    if len(entries) != ENTRIES_PER_INTENT:
        problems.append(f"{len(entries)} entries")
    questions = set()
    for k, e in enumerate(entries, 1):
        q, a = e.get("question", "").strip(), e.get("answer", "").strip()
        words = len(a.split())
        if not q.endswith("?") or len(q.split()) < 3:
            problems.append(f"entry {k}: question {q!r}")
        if not MIN_WORDS <= words <= MAX_WORDS:
            problems.append(f"entry {k}: answer has {words} words")
        if "{{" in a or "[" in a:
            problems.append(f"entry {k}: placeholder or marker in the answer")
        if q.lower() in questions:
            problems.append(f"entry {k}: duplicate question")
        questions.add(q.lower())
    return problems


def draft(client: gen.QwenClient, intent: str, examples: list[str], tries: int = 4) -> tuple[list[dict], dict]:
    user = (f"Topic: {topic(intent)} (intent id: {intent})\n\nExample customer messages about this topic:\n"
            + "\n".join(f"- {x}" for x in examples))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    log = {"intent": intent, "examples": examples, "attempts": []}
    for attempt in range(tries):
        seed = attempt
        resp = client.chat(messages, **gen.SAMPLING, max_tokens=2048, seed=seed,
                           response_format={"type": "json_schema",
                                            "json_schema": {"name": "faq", "schema": schema(), "strict": True}})
        choice = resp["choices"][0]
        raw = choice["message"].get("content") or ""
        try:
            out = json.loads(raw)
            problems = check(out) + ([] if choice.get("finish_reason") == "stop"
                                     else [f"finish_reason:{choice.get('finish_reason')}"])
        except ValueError:
            out, problems = {}, ["bad_json"]
        log["attempts"].append({"seed": seed, "problems": problems})
        if not problems:
            slug = re.sub(r"[^A-Za-z0-9_]", "", intent).lower()          # ids go into URLs: no "?" (reverted_card_payment?)
            entries = [{"id": f"core-{slug}-{k}", "question": e["question"].strip(), "answer": e["answer"].strip(),
                        "source": "core", "intents": [intent]} for k, e in enumerate(out["entries"], 1)]
            return entries, log
    raise RuntimeError(f"{intent}: no usable draft in {tries} tries: {log['attempts']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", type=Path, required=True,
                    help="train.jsonl of the prepared retrieval data (scripts/prepare_retrieval_data.py)")
    ap.add_argument("--out-dir", type=Path, help="default: core_faq_<job> in $QWEN_RUN_DIR")
    ap.add_argument("--endpoint", help="endpoint file from a server job (default: $QWEN_ENDPOINT)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=6120, help="picks the example messages")
    ap.add_argument("--only", nargs="*", help="draft only these intents (for a quick try)")
    args = ap.parse_args()
    out_dir = args.out_dir or (os.environ.get("QWEN_RUN_DIR")
                               and Path(os.environ["QWEN_RUN_DIR"]) / f"core_faq_{os.environ.get('QWEN_JOB', 'local')}")
    if not out_dir:
        ap.error("give --out-dir, or run inside a server job (QWEN_RUN_DIR)")
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "core_faq.jsonl").exists():
        ap.error(f"{out_dir}/core_faq.jsonl exists; choose another --out-dir")

    with open(REPO / "data" / "banking77" / "labels.csv", encoding="utf-8") as f:
        intents = [row["intent"] for row in csv.DictReader(f)]
    by_intent = defaultdict(list)
    with open(args.train, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            by_intent[q["intent"]].append(q["query"])
    rng = random.Random(args.seed)
    examples = {i: rng.sample(sorted(by_intent[i]), min(EXAMPLES_PER_INTENT, len(by_intent[i]))) for i in intents}
    todo = [i for i in intents if not args.only or i in args.only]

    client = gen.QwenClient.from_env(args.endpoint)
    print(f"drafting {ENTRIES_PER_INTENT} entries for each of {len(todo)} intents, {args.workers} at a time, "
          f"server {client.base_url}", flush=True)
    results, logs, failed = {}, {}, []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(draft, client, i, examples[i]): i for i in todo}
        for f in cf.as_completed(futures):
            i = futures[f]
            try:
                results[i], logs[i] = f.result()
            except Exception as e:  # report every failed intent, then fail the run
                failed.append(i)
                print(f"FAIL {e}", flush=True)
    entries = [e for i in todo if i in results for e in results[i]]
    with open(out_dir / "core_faq.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(out_dir / "review.csv", "w", encoding="utf-8-sig", newline="") as f:   # -sig: Excel reads UTF-8
        w = csv.writer(f)
        w.writerow(["id", "intent", "question", "answer", "ok (y/n)", "notes"])
        for e in entries:
            w.writerow([e["id"], e["intents"][0], e["question"], e["answer"], "", ""])
    info = {"model": client.model, "entries_per_intent": ENTRIES_PER_INTENT, "examples_per_intent": EXAMPLES_PER_INTENT,
            "example_seed": args.seed, "sampling": gen.SAMPLING, "train_file": str(args.train),
            "system_prompt_sha1": hashlib.sha1(SYSTEM.encode()).hexdigest()[:12], "system_prompt": SYSTEM,
            "intents": len(todo), "entries": len(entries), "failed_intents": failed,
            "retried_intents": sorted(i for i, log in logs.items() if len(log["attempts"]) > 1),
            "per_intent": [logs[i] for i in todo if i in logs]}
    (out_dir / "build_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(entries)} entries for {len(results)} intents to {out_dir} "
          f"({len(info['retried_intents'])} retried, {len(failed)} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
