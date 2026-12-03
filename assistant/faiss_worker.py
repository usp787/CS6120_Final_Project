"""FAISS-only subprocess for macOS: never import torch/sentence-transformers here.

PyPI wheels can bundle conflicting OpenMP runtimes. Keeping FAISS in this small
process avoids loading it with PyTorch, without disabling runtime safety checks.
Messages use JSON with base64 float32 query arrays (no pickle or model execution).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys

import faiss
import numpy as np


def search_index(index, vectors, k: int, allowed_rows: list[int] | None = None):
    """Apply an ID selector before top-k, so a deep eligible hit cannot be lost."""
    if allowed_rows is None:
        return index.search(vectors, min(k, index.ntotal))
    if (not isinstance(allowed_rows, list) or any(type(i) is not int or not 0 <= i < index.ntotal for i in allowed_rows)
            or len(set(allowed_rows)) != len(allowed_rows)):
        raise ValueError("Invalid eligible FAISS row IDs")
    if not allowed_rows:
        return np.empty((len(vectors), 0), dtype=np.float32), np.empty((len(vectors), 0), dtype=np.int64)
    selector = faiss.IDSelectorBatch(np.asarray(allowed_rows, dtype=np.int64))
    params = faiss.SearchParameters(sel=selector)
    return index.search(vectors, min(k, len(allowed_rows)), params=params)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True)
    p.add_argument("--vectors", help="Build from this .npy file before serving")
    p.add_argument("--build-only", action="store_true")
    args = p.parse_args()
    if args.vectors:
        vectors = np.load(args.vectors, allow_pickle=False)
        if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
            raise ValueError("Expected a nonempty finite embedding matrix")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        faiss.write_index(index, args.index)
    else:
        index = faiss.read_index(args.index)
    if index.ntotal < 1 or index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Expected a nonempty inner-product FAISS index")
    print(json.dumps({"size": index.ntotal, "dimension": index.d}), flush=True)
    if args.build_only:
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            shape = request["shape"]
            if len(shape) != 2 or shape[0] < 1 or shape[1] != index.d:
                raise ValueError("Invalid query matrix shape")
            raw = base64.b64decode(request["vectors"], validate=True)
            if len(raw) != shape[0] * shape[1] * 4:
                raise ValueError("Query buffer size does not match its shape")
            vectors = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            k = request["k"]
            if type(k) is not int or k < 1 or not np.isfinite(vectors).all():
                raise ValueError("Invalid query values or ranking depth")
            scores, indices = search_index(index, vectors, k, request.get("allowed_rows"))
            response = {"scores": scores.tolist(), "indices": indices.tolist()}
        except Exception as exc:
            response = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
