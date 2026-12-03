#!/usr/bin/env python3
"""Build one unfiltered BM25, MiniLM or Qwen FAQ index from a prepared snapshot."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from assistant.retrieval_backends import build_index
from assistant.retrieval_data import DEFAULT_CONFIG, DEFAULT_DATA, load_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["bm25", "minilm", "qwen"], required=True)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, help="Default: artifacts/retrieval/indexes/<backend>; must be empty/new")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    p.add_argument("--model-path", type=Path, help="Use an existing local model, e.g. Explorer's models directory")
    p.add_argument("--revision", help="Hub model revision; resolved commit is stored in the index")
    p.add_argument("--offline", action="store_true", help="Use only cached/local model files")
    p.add_argument("--batch-size", type=int)
    args = p.parse_args()
    try:
        cfg = load_config(args.config)
        if args.batch_size is not None:
            if args.batch_size < 1:
                raise ValueError("batch_size must be positive")
            cfg["batch_size"] = args.batch_size
        out = args.out or REPO / "artifacts/retrieval/indexes" / args.backend
        manifest = build_index(args.data, out, args.backend, cfg, device=args.device,
                               model_path=args.model_path, revision=args.revision, offline=args.offline)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    print(json.dumps({"output": str(out.resolve()), "backend": args.backend, "entries": manifest["n_entries"],
                      "kb_version": manifest["kb_version"], "device": manifest["device"],
                      "build_seconds": manifest["build_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
