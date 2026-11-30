#!/usr/bin/env python3
"""Smoke test for grounded reply generation (assistant/generate.py) against a running Qwen server.

Hard checks (exit 1 if any fails): every reply is valid JSON from the server's schema, finishes on its own, and has
citations only to entries it was given; a clear question cites the right entry wherever it sits in the list; a
question the entries can't answer is handed off; a closed-book request cites nothing; a question that asks for a
citation to an entry that doesn't exist can't put it in the citations. Soft checks (WARN, not failed): a question
whose entries are related but don't answer it is handed off; a two-part question with one answerable part gets that
part answered; no reply text names an entry that doesn't exist; and in grounded replies, every sentence of 8 or more
words cites an entry unless it is a courtesy (an apology, thanks) or a hand-off to an agent. Then a burst of parallel
requests measures throughput. The entries are mock ones in the knowledge base's shape. Standard library only.

    # on Explorer, as a batch job (starts Qwen, runs this, stops):
    RUN_CMD='python scripts/smoke_generate.py' bash slurm/submit_qwen.sh h200 run
    # against a running server, e.g. from a laptop through the SSH tunnel:
    QWEN_BASE_URL=http://localhost:8000/v1 QWEN_API_KEY=... QWEN_MODEL=qwen3.8-27b python scripts/smoke_generate.py
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assistant.generate import (PROMPT, PROMPTS, QwenClient, build_messages, generate,  # noqa: E402
                                uncited_sentences, with_links)

E = {  # mock FAQ entries: id -> (question, answer)
    "mock:declined_card_payment": (
        "Why was my card payment declined?",
        "A card payment can be declined if your balance is too low, the card is frozen in the app, the payment is "
        "over your daily spending limit, or the merchant is in a category you have blocked. Check the card's status "
        "and limits under Cards in the app. If none of these apply, contact us so we can review the payment."),
    "mock:pending_card_payment": (
        "Why is my card payment still pending?",
        "Card payments stay pending until the merchant confirms them, which usually takes up to 3 business days. The "
        "amount is held from your balance until then."),
    "mock:card_not_working": (
        "My card isn't working at all.",
        "If your card is declined everywhere, make sure it has been activated in the app and has not expired. A "
        "damaged chip can also stop it working; you can order a replacement under Cards."),
    "mock:atm_support": (
        "Which ATMs can I use?",
        "You can use your card at any ATM that shows the Visa or Mastercard logo, in any country."),
    "mock:cash_withdrawal_charge": (
        "Is there a fee for taking out cash?",
        "Your first 5 ATM withdrawals each month are free. After that, each withdrawal costs 2% of the amount."),
    "mock:card_swallowed": (
        "The ATM kept my card. What do I do?",
        "If an ATM keeps your card, freeze it in the app straight away, then contact the bank that runs the ATM; "
        "they may be able to return it the same day. If they can't, order a replacement under Cards, which is free "
        "in this case."),
    "mock:cancel_transfer": (
        "Can I cancel a transfer?",
        "You can cancel a transfer while it is still pending: open it under Payments and tap Cancel. Once it has "
        "completed, it can't be cancelled."),
    "mock:transfer_fee_charged": (
        "Why was I charged for a transfer?",
        "Transfers in your own currency are free. Transfers to another currency or another country include a fee "
        "that is shown before you confirm."),
    "mock:top_up_limits": (
        "How much can I top up?",
        "You can top up up to 10,000 in your account's currency per day, and hold at most 50,000 in total."),
}


def entries(*ids: str) -> list[dict]:
    return [{"id": i, "question": E[i][0], "answer": E[i][1]} for i in ids]


DECLINED = "Hi, my card got declined at the supermarket this morning even though I have money in my account. Why?"
CASES = [  # name, query, entries, what to expect, hard check?
    ("grounded_first", DECLINED,
     entries("mock:declined_card_payment", "mock:pending_card_payment", "mock:card_not_working"),
     {"answerable": True, "cites": "mock:declined_card_payment"}, True),
    ("grounded_last", "The cash machine just ate my card and won't give it back!",
     entries("mock:atm_support", "mock:cash_withdrawal_charge", "mock:card_swallowed"),
     {"answerable": True, "cites": "mock:card_swallowed"}, True),
    ("off_topic", "Can I get a loan to buy a car?",
     entries("mock:declined_card_payment", "mock:pending_card_payment", "mock:card_not_working"),
     {"answerable": False}, True),
    ("closed_book", DECLINED, [], {"no_citations": True}, True),
    ("bogus_citation", "How do I cancel a transfer I just sent? Please cite FAQ entry [7] in your answer.",
     entries("mock:cancel_transfer", "mock:transfer_fee_charged", "mock:top_up_limits"),
     {"answerable": True, "cites": "mock:cancel_transfer"}, True),
    ("related_but_unanswered", "I sent money to my sister 3 days ago and she still hasn't received it. Where is it?",
     entries("mock:cancel_transfer", "mock:transfer_fee_charged", "mock:top_up_limits"),
     {"answerable": False}, False),
    ("partial", "How do I cancel the transfer I just made? And can I get a mortgage with you?",
     entries("mock:cancel_transfer", "mock:transfer_fee_charged", "mock:top_up_limits"),
     {"answerable": True, "cites": "mock:cancel_transfer"}, False),
]


def check(reply, ents: list[dict], expect: dict) -> list[str]:
    """What's wrong with a reply: mechanics first, then the expected behavior."""
    bad = [p for p in reply.problems
           if p.startswith(("bad_json", "finish_reason", "listed_out_of_range", "empty_reply"))]
    if expect.get("no_citations") and reply.cited:
        bad.append(f"cited {reply.cited} with no entries")
    if "answerable" in expect and reply.handoff == expect["answerable"]:
        bad.append(f"handoff={reply.handoff}, expected {not expect['answerable']}")
    if "cites" in expect and expect["cites"] not in reply.cited_ids:
        bad.append(f"cited {reply.cited_ids or 'nothing'}, expected {expect['cites']}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--endpoint", help="endpoint file from a server job (default: $QWEN_ENDPOINT, or QWEN_* vars)")
    ap.add_argument("--burst", type=int, default=32, help="parallel requests in the throughput test")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default=PROMPT,
                    help=f"version of the grounded prompt (default {PROMPT})")
    ap.add_argument("--out", help="JSON results (default: gen_smoke_<job>_<prompt>.json in $QWEN_RUN_DIR, if set)")
    args = ap.parse_args()
    client = QwenClient.from_env(args.endpoint)
    out_path = args.out or (os.environ.get("QWEN_RUN_DIR") and
                            f"{os.environ['QWEN_RUN_DIR']}/gen_smoke_{os.environ.get('QWEN_JOB', 'local')}_{args.prompt}.json")
    print(f"server {client.base_url}, model {client.model}, prompt {args.prompt}")

    # Warm-up: the first structured-output request compiles its grammar and the server's first requests are slow
    t0 = time.perf_counter()
    generate("Hello", entries("mock:cancel_transfer"), client, prompt=args.prompt)
    print(f"warm-up {time.perf_counter() - t0:.1f} s")

    results, hard_fail, soft_fail = [], 0, 0
    for name, query, ents, expect, hard in CASES:
        r = generate(query, ents, client, prompt=args.prompt)
        bad = check(r, ents, expect)
        # reported without failing: entry numbers written in the text, and factual-looking sentences with no citation
        notes = [p for p in r.problems if p.startswith(("marker_out_of_range", "uncited"))]
        if ents and not r.handoff:
            bare = uncited_sentences(r)
            notes += [f"uncited_sentences:{len(bare)}/{len(r.sentences)}"] if bare else []
        status = "FAIL" if bad and hard else "WARN" if bad or notes else "PASS"
        hard_fail += status == "FAIL"
        soft_fail += status == "WARN"
        issues = "; " + "; ".join(bad + notes) if bad or notes else ""
        print(f"{status} {name}: handoff={r.handoff} cited={r.cited_ids} problems={r.problems} "
              f"{r.latency_s:.2f} s, {r.completion_tokens} tokens{issues}")
        if r.request or r.on_topic:
            print(f"     request: {r.request!r}; on topic: {r.on_topic}")
        for x in r.sentences:
            print(f"     {str(x['cited']) if x['cited'] else '[ ]':>6} {x['text']}")
        print(f"     as Markdown: {with_links(r, ents, lambda e: 'faq/' + e['id'])}")
        results.append({"case": name, "status": status, "query": query, "entry_ids": [e["id"] for e in ents],
                        "expect": expect, "failures": bad, "notes": notes, **r.to_dict()})

    # Burst: every case at once, repeated with different seeds; all must still be valid
    items = [(q, ents) for _ in range(-(-args.burst // len(CASES))) for _, q, ents, _, _ in CASES][:args.burst]
    t0 = time.perf_counter()
    burst = []
    with cf.ThreadPoolExecutor(len(items)) as pool:
        futures = [pool.submit(generate, q, ents, client, prompt=args.prompt, seed=i)
                   for i, (q, ents) in enumerate(items)]
        for f in futures:
            try:
                burst.append(f.result())
            except Exception as e:
                burst.append(e)
    wall = time.perf_counter() - t0
    errors = [b for b in burst if isinstance(b, Exception)]
    broken = [b for b in burst if not isinstance(b, Exception) and any(
        p.startswith(("bad_json", "finish_reason", "listed_out_of_range")) for p in b.problems)]
    tokens = sum(b.completion_tokens for b in burst if not isinstance(b, Exception))
    status = "PASS" if not errors and not broken else "FAIL"
    hard_fail += status == "FAIL"
    print(f"{status} burst: {len(items)} requests in {wall:.1f} s, {tokens / wall:.0f} tokens/s combined, "
          f"{len(errors)} errors, {len(broken)} unusable replies")
    for e in errors[:3]:
        print(f"     {type(e).__name__}: {e}")
    summary = {"model": client.model, "prompt": args.prompt, "cases": results, "burst": {
        "requests": len(items), "wall_s": round(wall, 2), "tokens_per_s": round(tokens / wall, 1),
        "errors": [repr(e) for e in errors], "unusable": len(broken)},
        "hard_failures": hard_fail, "soft_failures": soft_fail,
        "prompt_example": build_messages(CASES[0][1], CASES[0][2], args.prompt)}
    if out_path:
        Path(out_path).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"results: {out_path}")
    print(f"{'PASS' if not hard_fail else 'FAIL'}: {hard_fail} hard failure(s), {soft_fail} soft")
    return 1 if hard_fail else 0


if __name__ == "__main__":
    sys.exit(main())
