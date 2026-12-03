"""Shared data/manifest utilities for retrieval. No classifier or generation imports."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO / "artifacts" / "retrieval" / "data"
DEFAULT_CONFIG = REPO / "configs" / "retrieval.json"
SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            records.append(value)
    return records


def new_output_dir(path: Path) -> None:
    """Artifacts are immutable. A failed build can be retried in a fresh directory."""
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Output is not empty: {path}. Choose a new --out directory; existing artifacts are preserved.")
    path.mkdir(parents=True, exist_ok=True)


def write_manifest(directory: Path, metadata: dict, filenames: list[str]) -> dict:
    manifest = {"schema_version": SCHEMA_VERSION, **metadata,
                "files": {name: sha256_file(directory / name) for name in filenames}}
    # Written last: directories without this file are incomplete builds.
    write_json(directory / "manifest.json", manifest)
    return manifest


def verify_artifact(directory: Path, kind: str) -> dict:
    path = directory / "manifest.json"
    if not path.is_file():
        raise ValueError(f"Missing manifest (incomplete artifact?): {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("kind") != kind:
        raise ValueError(f"Unsupported artifact schema or kind: {path}")
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError(f"Missing artifact checksums: {path}")
    for name, expected in manifest["files"].items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Invalid artifact member: {name}")
        target = directory / rel
        if not target.is_file() or sha256_file(target) != expected:
            raise ValueError(f"Artifact checksum mismatch: {target}")
    return manifest


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported retrieval config schema")
    if cfg.get("document_text") not in {"question", "question_answer"}:
        raise ValueError("document_text must be question or question_answer")
    for name in ("candidate_k", "top_k", "batch_size", "max_seq_length"):
        if type(cfg.get(name)) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if cfg["top_k"] > cfg["candidate_k"]:
        raise ValueError("top_k cannot exceed candidate_k")
    if cfg["bm25"]["k1"] <= 0 or not 0 <= cfg["bm25"]["b"] <= 1:
        raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")
    return cfg


def validate_entries(entries: list[dict], allowed_intents: set[str] | None = None) -> list[dict]:
    if not entries:
        raise ValueError("FAQ corpus is empty")
    seen = set()
    cleaned = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each FAQ must be an object")
        for key in ("id", "question", "answer", "source"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise ValueError(f"FAQ {entry.get('id')!r} needs a nonempty {key}")
        if entry["id"] != entry["id"].strip() or entry["id"] in seen:
            raise ValueError(f"Duplicate or whitespace-padded FAQ id: {entry['id']!r}")
        intents = entry.get("intents")
        if (not isinstance(intents, list) or any(not isinstance(i, str) for i in intents)
                or len(set(intents)) != len(intents)):
            raise ValueError(f"FAQ {entry['id']} needs a list of distinct intent names")
        if allowed_intents is not None and set(intents) - allowed_intents:
            raise ValueError(f"FAQ {entry['id']} has unknown intents: {set(intents) - allowed_intents}")
        seen.add(entry["id"])
        cleaned.append({**entry, "question": entry["question"].strip(), "answer": entry["answer"].strip()})
    return sorted(cleaned, key=lambda e: e["id"])


def document_text(entry: dict, mode: str) -> str:
    if mode == "question":
        return entry["question"]
    if mode == "question_answer":
        return f"Q: {entry['question']}\nA: {entry['answer']}"
    raise ValueError(f"Unknown document text mode: {mode}")


def normalized_text(text: str) -> str:
    return " ".join(text.casefold().split())


def split_queries(train: list[dict], test: list[dict], dev_fraction: float, seed: int) -> tuple[dict, dict]:
    """Group exact normalized duplicates; keep official test unchanged.

    Remove train/test overlaps and conflicting-label train groups from the new
    train/dev splits, recording their IDs. Neither exclusion changes source files.
    """
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1")
    groups = defaultdict(list)
    for q in train:
        groups[normalized_text(q["query"])].append(q)
    test_texts = {normalized_text(q["query"]) for q in test}
    overlap, ambiguous = [], []
    by_intent = defaultdict(list)
    for text, group in sorted(groups.items()):
        if text in test_texts:
            overlap.extend(q["id"] for q in group)
        elif len({q["intent"] for q in group}) != 1:
            ambiguous.extend(q["id"] for q in group)
        else:
            by_intent[group[0]["intent"]].append(group)
    rng = random.Random(seed)
    partitions = {"train": [], "dev": [], "test": list(test)}
    for intent in sorted(by_intent):
        groups_for_intent = by_intent[intent]
        rng.shuffle(groups_for_intent)
        n = len(groups_for_intent)
        n_dev = min(n - 1, max(1, round(n * dev_fraction))) if n > 1 else 0
        for i, group in enumerate(groups_for_intent):
            partitions["dev" if i < n_dev else "train"].extend(group)
    for name in partitions:
        partitions[name].sort(key=lambda q: q["id"])
    report = {"seed": seed, "dev_fraction": dev_fraction,
              "duplicate_train_groups": sum(len(g) > 1 for g in groups.values()),
              "train_test_overlap_ids_excluded": sorted(overlap),
              "ambiguous_train_ids_excluded": sorted(ambiguous),
              "sizes": {k: len(v) for k, v in partitions.items()}}
    return partitions, report


def coverage_report(entries: list[dict], intent_names: list[str], partitions: dict) -> tuple[dict, dict]:
    relevance = {intent: [] for intent in intent_names}
    for entry in entries:
        for intent in entry["intents"]:
            relevance[intent].append(entry["id"])
    covered = {intent for intent, ids in relevance.items() if ids}
    query_coverage = {}
    for name, queries in partitions.items():
        n_covered = sum(q["intent"] in covered for q in queries)
        query_coverage[name] = {"queries": len(queries), "with_relevant_faq": n_covered,
                                "without_relevant_faq": len(queries) - n_covered,
                                "fraction": n_covered / len(queries) if queries else None}
    report = {"entries": len(entries), "sources": dict(Counter(e["source"] for e in entries)),
              "tagged_entries": sum(bool(e["intents"]) for e in entries),
              "untagged_distractors": sum(not e["intents"] for e in entries),
              "covered_intents": sorted(covered), "missing_intents": sorted(set(intent_names) - covered),
              "entries_per_intent": {i: len(ids) for i, ids in relevance.items()},
              "unique_normalized_questions": len({normalized_text(e["question"]) for e in entries}),
              "unique_normalized_answers": len({normalized_text(e["answer"]) for e in entries}),
              "query_coverage": query_coverage,
              "relevance_rule": "query.intent in entry.intents; an intent-label proxy, not human answerability"}
    return report, relevance
