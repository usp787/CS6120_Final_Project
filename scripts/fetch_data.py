#!/usr/bin/env python3
"""Download the public datasets that join BANKING77, check them against their sources' hashes, and write them to data/.

- Bitext Retail Banking (Hugging Face), kept byte for byte, with its dataset card: data/bitext_banking/
- BANKING77-OOS (GitHub, jianguoz/Few-Shot-Intent-Detection), converted from its text files to one parquet file per
  split: data/banking77_oos/

Both sources are pinned to one revision, and every downloaded file is checked against the hash its host publishes
(sha256 for Hugging Face's LFS files, the git blob id for everything else), so a rerun yields the same bytes. Then
the contents are checked against the published sizes and against BANKING77's intent names. The results are committed
with the repo; rerun this only to rebuild them. Needs pandas and pyarrow (the rag env). From the repo root:

    python scripts/fetch_data.py                   # Explorer: slurm/fetch_data.slurm
    python scripts/fetch_data.py --out /tmp/data   # somewhere else
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

BITEXT_REPO = "bitext/Bitext-retail-banking-llm-chatbot-training-dataset"
BITEXT_REV = "3e3621092fc6baaf7f53ceb6f091c60ae99acb67"          # 2024-07-15, the latest on 2026-11-29
BITEXT_FILES = {  # file in the HF repo -> (name in data/bitext_banking, hash kind, expected hash, size)
    "bitext-retail-banking-llm-chatbot-training-dataset.parquet":
        ("bitext_retail_banking.parquet", "sha256",
         "93916f0b711925c7fe9615a4ea45b4f894e70f52856545483a27f9716f3df6d3", 7871042),
    "README.md": ("README.md", "git", "e4674220cb97caf9dd4bfdaa8d927281fc970724", 11686),
}

OOS_REPO = "jianguoz/Few-Shot-Intent-Detection"
OOS_REV = "fa9553312b1dba54b1be0aae2d30b13171f898e5"            # 2023-07-19, the latest on 2026-11-29
OOS_FILES = {  # path under Datasets/BANKING77-OOS -> git blob id
    "train/seq.in": "cdcdfb7d325a5d421fe4912a53cbb8c0dcb78e8d",
    "train/label": "1a7509f8cc55f7cbfb47f036b5c9122b4c984ceb",
    "valid/seq.in": "cea122714e1ab25b854202b3cb4c5f6688eb43ea",
    "valid/label": "b7fd75c9def5eac85e08291cd10433c0e25364c1",
    "test/seq.in": "1ad01a6663bd268094f81d0a6bb77b93b4ba3b6e",
    "test/label": "e8b0e1309454285fb05f0dfeb619feff7bbca189",
    "id-oos/train/seq.in": "56fd27cca9aa3a9a02021529c65279efbe4b91ac",
    "id-oos/train/label": "3c2fcd40fca8b763da2949e4d0ee0ac637596202",
    "id-oos/train/label_original": "97217a37f2d99cb922dcd71d87d88947567e9994",
    "id-oos/valid/seq.in": "f6476eb119c48c488eb1688272d317ce806ee408",
    "id-oos/valid/label": "9b68b82f8955a0057f492b06eb3d7fbcf15af2cd",
    "id-oos/valid/label_original": "29f71f983be43d6376f5a5af6f3a8e9f20e8a95d",
    "id-oos/test/seq.in": "7c019e4471d02ae668b82008fcdd89dc3459e897",
    "id-oos/test/label": "13d7256a683626b0697d507c80219de3f56b5865",
    "id-oos/test/label_original": "12b46636590d8c7479bfb9fe811775932e6f0a70",
    "ood-oos/valid/seq.in": "6ad8f1c84b121f019ab0badf25243d61570da889",
    "ood-oos/valid/label": "0640b6ff5e20857dd5c8be6869ebdc0fd7cff183",
    "ood-oos/test/seq.in": "ef7ef5abdc348537e4ba0f0a2950081e78b115a8",
    "ood-oos/test/label": "c289f4bae31afbcb47af74cf8e6c909b1cb30263",
}
# Table 3 of Zhang et al. (2022); the repo also has 2,062 ID-OOS training queries that the paper doesn't list
OOS_SIZES = {("train", "in_scope"): 5905, ("train", "id_oos"): 2062,
             ("valid", "in_scope"): 1506, ("valid", "id_oos"): 530, ("valid", "ood_oos"): 200,
             ("test", "in_scope"): 2000, ("test", "id_oos"): 1080, ("test", "ood_oos"): 1000}


def download(url: str, tries: int = 3) -> bytes:
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:   # honors the cluster's proxy variables
                return r.read()
        except OSError as e:
            if attempt == tries:
                raise RuntimeError(f"{url}: {e}") from None
            time.sleep(5 * attempt)
    raise AssertionError


def digest(data: bytes, kind: str) -> str:
    if kind == "sha256":
        return hashlib.sha256(data).hexdigest()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()   # git's blob id


def checked(url: str, kind: str, expected: str) -> bytes:
    data = download(url)
    got = digest(data, kind)
    if got != expected:
        raise RuntimeError(f"{url}: {kind} {got} != expected {expected}")
    return data


def fetch_bitext(out: Path, intents77: set[str]) -> None:
    dest = out / "bitext_banking"
    dest.mkdir(parents=True, exist_ok=True)
    for name, (local, kind, expected, size) in BITEXT_FILES.items():
        data = checked(f"https://huggingface.co/datasets/{BITEXT_REPO}/resolve/{BITEXT_REV}/{name}", kind, expected)
        assert len(data) == size, (name, len(data), size)
        (dest / local).write_bytes(data)
    df = pd.read_parquet(dest / "bitext_retail_banking.parquet")
    assert set(df.columns) == {"tags", "instruction", "category", "intent", "response"}, list(df.columns)
    assert (len(df), df.intent.nunique(), df.category.nunique()) == (25545, 26, 9), (len(df), df.intent.nunique())
    shared = sorted(set(df.intent) & intents77)
    print(f"OK   {BITEXT_REPO}@{BITEXT_REV[:12]}: {len(df)} pairs, {df.intent.nunique()} intents, "
          f"{df.category.nunique()} categories; intent names also in BANKING77: {', '.join(shared) or 'none'}")
    print(f"     pairs per intent: {df.intent.value_counts().min()}-{df.intent.value_counts().max()}; "
          f"distinct responses: {df.response.nunique()}; distinct questions: {df.instruction.nunique()}")


def lines(data: bytes) -> list[str]:
    return data.decode("utf-8").rstrip("\n").split("\n")


def fetch_oos(out: Path, intents77: set[str], banking77: dict[str, set[str]]) -> None:
    raw = {p: lines(checked(f"https://raw.githubusercontent.com/{OOS_REPO}/{OOS_REV}/Datasets/BANKING77-OOS/{p}",
                            "git", blob)) for p, blob in OOS_FILES.items()}
    dest = out / "banking77_oos"
    dest.mkdir(parents=True, exist_ok=True)
    in_scope, held_out = set(), set()
    for split in ("train", "valid", "test"):
        parts = []
        for kind, prefix in (("in_scope", ""), ("id_oos", "id-oos/"), ("ood_oos", "ood-oos/")):
            if f"{prefix}{split}/seq.in" not in raw:
                continue                                   # ood-oos has no train split
            text, label = raw[f"{prefix}{split}/seq.in"], raw[f"{prefix}{split}/label"]
            intent = raw.get(f"{prefix}{split}/label_original", label if kind == "in_scope" else [None] * len(text))
            assert len(text) == len(label) == len(intent), (split, kind)
            assert len(text) == OOS_SIZES[(split, kind)], (split, kind, len(text))
            assert kind == "in_scope" or set(label) == {"oos"}, (split, kind, set(label) - {"oos"})
            parts.append(pd.DataFrame({"text": text, "label": label, "kind": kind, "intent": intent}))
            if kind == "in_scope":
                in_scope |= set(label)
            elif kind == "id_oos":
                held_out |= set(intent)
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(dest / f"{split}.parquet", index=False)
        print(f"OK   BANKING77-OOS {split}: " + ", ".join(f"{k} {n}" for k, n in df.kind.value_counts().items()))
    unknown = (in_scope | held_out) - intents77
    assert not unknown, f"intent names not in BANKING77: {sorted(unknown)}"
    assert (len(in_scope), len(held_out), len(in_scope & held_out)) == (50, 27, 0), (len(in_scope), len(held_out))
    print(f"OK   {OOS_REPO}@{OOS_REV[:12]}: 50 in-scope and 27 held-out intents, all named as in BANKING77")
    test = pd.read_parquet(dest / "test.parquet")
    for name, texts in banking77.items():
        shared = test[test.kind != "ood_oos"].text.isin(texts).sum()
        print(f"     BANKING77-OOS test queries also in BANKING77 {name}: {shared} of {(test.kind != 'ood_oos').sum()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "data", help="data folder (default: the repo's)")
    args = ap.parse_args()
    labels = pd.read_csv(REPO / "data" / "banking77" / "labels.csv")
    intents77 = set(labels.intent)
    banking77 = {s: set(pd.read_parquet(REPO / "data" / "banking77" / f"{s}.parquet").text) for s in ("train", "test")}
    failed = 0
    for step in (lambda: fetch_bitext(args.out, intents77), lambda: fetch_oos(args.out, intents77, banking77)):
        try:
            step()
        except Exception as e:  # keep going so one source doesn't block the other; the exit code reports it
            print(f"FAIL {type(e).__name__}: {e}", flush=True)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
