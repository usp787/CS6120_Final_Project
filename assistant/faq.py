"""FAQ knowledge-base entries, in the shape assistant/generate.py and the demo use.

An entry is a dict: `id` (stable; what replies cite and the demo links to), `question`, `answer`, `source`, and
`intents` (the BANKING77 intents it answers; empty for pure distractors). Source-specific fields are kept too.

So far this holds the Bitext entries; our hand-written entries will be added here.

- Bitext ids are `bitext-<row>`, the row in data/bitext_banking/bitext_retail_banking.parquet (a pinned file).
- Bitext answers have about 1,200 distinct placeholders such as {{Customer Support Phone Number}}. The bank's
  contact details become fixed values for a fictional bank (BANK); every other placeholder becomes its own words,
  e.g. {{Account Settings}} -> account settings, {{Email Address}} (the customer's) -> email address.
- By default, Bitext rows written with offensive language (tag W) are left out.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"

BANK = {  # the fictional bank that fills Bitext's placeholders; 555-01xx numbers and example.com are reserved
    "name": "Example Bank",
    "app": "Example Bank app",
    "phone": "1-800-555-0100",
    "website": "bank.example.com",
    "email": "support@bank.example.com",
    "hours": "8 a.m. to 8 p.m., Monday to Saturday",
}
PLACEHOLDER = re.compile(r"\{\{([^{}]*)\}\}")
BANK_SIDE = ("support", "service", "customer", "department", "team", "bank", "mortgage", "loan", "company")


def fill_placeholder(name: str) -> str:
    """The text for one placeholder's inner name, such as 'Customer Support Phone Number'. Contact details of the
    bank get BANK's values; the customer's own details ({{Email Address}}, {{Name}}, {{Phone Number}}) and everything
    else become their own words in lower case."""
    k = name.strip().lower()
    if not k:
        return ""
    if any(w in k for w in ("url", "website", "web site")):
        return BANK["website"]
    if "email" in k and any(w in k for w in BANK_SIDE):
        return BANK["email"]
    if "phone" in k and any(w in k for w in BANK_SIDE):
        return BANK["phone"]
    if "hours" in k:
        return BANK["hours"]
    if k in ("bank name", "company name", "bank", "company", "financial institution"):
        return BANK["name"]
    if k in ("banking app", "bank app", "mobile app", "bank mobile app", "mobile banking app", "app"):
        return BANK["app"]
    if any(w in k for w in ("store", "google", "apple")):
        return name.strip()                                  # App Store, Google Play Store
    return k


def fill_placeholders(text: str) -> str:
    text = PLACEHOLDER.sub(lambda m: fill_placeholder(m.group(1)), text)
    # A few hundred answers have a broken placeholder such as "Bank Mobile App}}"; drop the stray braces
    return re.sub(r"\{\{|\}\}", "", text)


@lru_cache(maxsize=2)
def bitext_entries(exclude_offensive: bool = True) -> tuple[dict, ...]:
    """Bitext's question-answer pairs as FAQ entries, tagged with BANKING77 intents from intent_map.csv."""
    df = pd.read_parquet(DATA / "bitext_banking" / "bitext_retail_banking.parquet")
    imap = pd.read_csv(DATA / "bitext_banking" / "intent_map.csv").fillna("")
    to77 = dict(zip(imap.bitext_intent, imap.banking77_intent))
    unknown = set(df.intent) - set(to77)
    if unknown:
        raise ValueError(f"intent_map.csv lacks Bitext intents: {sorted(unknown)}")
    out = []
    for row, r in enumerate(df.itertuples(index=False)):
        if exclude_offensive and "W" in r.tags:
            continue
        out.append({"id": f"bitext-{row:05d}", "question": r.instruction.strip(),
                    "answer": fill_placeholders(r.response).strip(), "source": "bitext",
                    "intents": [to77[r.intent]] if to77[r.intent] else [], "bitext_intent": r.intent,
                    "bitext_category": r.category})
    return tuple(out)
