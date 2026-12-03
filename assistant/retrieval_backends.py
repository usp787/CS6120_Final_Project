"""BM25 and normalized dense search; model downloads are pinned in each index."""
from __future__ import annotations

import importlib.metadata as md
import base64
import json
import re
import select
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import numpy as np

from .retrieval_data import (REPO, document_text, json_hash, new_output_dir, read_jsonl,
                             sha256_file, validate_entries, verify_artifact, write_json, write_manifest)

MODEL_PATTERNS = ["*.json", "*.safetensors", "*.txt", "tokenizer.model", "sentencepiece.bpe.model"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def validate_allowed_rows(rows: list[int] | None, size: int) -> None:
    if rows is not None and (not isinstance(rows, list)
            or any(type(i) is not int or not 0 <= i < size for i in rows)
            or len(set(rows)) != len(rows)):
        raise ValueError("Eligible rows must be distinct valid corpus row IDs")


def model_fingerprint(path: Path) -> str:
    """Verify local weights/tokenizer/config as well as the index's own files."""
    files = {}
    for p in sorted(path.rglob("*")):
        rel = p.relative_to(path)
        if (p.is_file() and not any(part.startswith(".") for part in rel.parts)
                and rel.parts[0] not in {"onnx", "openvino"}
                and p.suffix in {".json", ".safetensors", ".txt", ".model"}):
            files[str(rel)] = sha256_file(p)
    if "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise ValueError(f"Expected a local safetensors model with config.json: {path}")
    return json_hash(files)


def resolve_model(spec: dict, model_path: Path | None = None, revision: str | None = None,
                  offline: bool = False) -> tuple[Path, dict]:
    if model_path is not None:
        path = model_path.expanduser().resolve()
        record = {"kind": "local", "path": str(path), "repo_id": spec["repo_id"]}
    else:
        from huggingface_hub import HfApi, snapshot_download
        requested = revision or spec.get("revision") or "main"
        resolved = requested if offline else HfApi().model_info(spec["repo_id"], revision=requested).sha
        path = Path(snapshot_download(spec["repo_id"], revision=resolved, local_files_only=offline,
                                      allow_patterns=MODEL_PATTERNS, ignore_patterns=["onnx/*", "openvino/*"]))
        # snapshot_download returns .../snapshots/<commit>, including in offline mode.
        record = {"kind": "hub", "repo_id": spec["repo_id"], "revision": path.name}
    record["fingerprint"] = model_fingerprint(path)
    return path, record


def restore_model(record: dict, model_path: Path | None = None, offline: bool = False) -> Path:
    if model_path is not None:
        path = model_path.expanduser().resolve()
    elif record["kind"] == "local":
        path = Path(record["path"])
    else:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(record["repo_id"], revision=record["revision"], local_files_only=offline,
                                      allow_patterns=MODEL_PATTERNS, ignore_patterns=["onnx/*", "openvino/*"]))
    if model_fingerprint(path) != record["fingerprint"]:
        raise ValueError("Embedding model files changed since this index was built; rebuild the index.")
    return path


class TextEncoder:
    def __init__(self, model_path: Path, device: str, max_seq_length: int, query_prompt_name: str | None):
        import torch
        from sentence_transformers import SentenceTransformer
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        # Stage weights on CPU before moving to MPS; CUDA keeps its normal load path.
        load_device = "cpu" if torch.device(device).type == "mps" else device
        self.model = SentenceTransformer(str(model_path), device=load_device, local_files_only=True,
                                         trust_remote_code=False, model_kwargs={"dtype": torch.float32})
        if load_device != device:
            self.model.to(device)
        self.model.max_seq_length = max_seq_length
        self.model.eval()
        self.device = str(self.model.device)
        get_dimension = getattr(self.model, "get_embedding_dimension", None)
        self.dimension = get_dimension() if get_dimension else self.model.get_sentence_embedding_dimension()
        self.query_prompt = ""
        if query_prompt_name is not None:
            if query_prompt_name not in self.model.prompts:
                raise ValueError(f"Embedding model has no {query_prompt_name!r} prompt")
            self.query_prompt = self.model.prompts[query_prompt_name]

    def encode(self, texts: list[str], batch_size: int, *, queries: bool = False,
               progress: bool = False) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=progress,
                                    prompt=self.query_prompt if queries else "")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.shape != (len(texts), self.dimension) or not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned invalid dimensions or non-finite values")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
            raise ValueError("Embedding model returned non-unit vectors")
        return vectors


class BM25Backend:
    score_type = "bm25"

    def __init__(self, tokens: list[list[str]], params: dict):
        from rank_bm25 import BM25Okapi
        if not tokens or not any(tokens):
            raise ValueError("BM25 needs a nonempty corpus with at least one token")
        self.model = BM25Okapi(tokens, k1=params["k1"], b=params["b"])
        self.size = len(tokens)

    def search(self, queries: list[str], k: int, allowed_rows: list[int] | None = None) -> list[list[tuple[int, float]]]:
        if k < 1:
            raise ValueError("k must be positive")
        validate_allowed_rows(allowed_rows, self.size)
        eligible = np.arange(self.size) if allowed_rows is None else np.asarray(sorted(allowed_rows), dtype=np.int64)
        results = []
        for query in queries:
            scores = self.model.get_scores(tokenize(query))
            if not np.isfinite(scores).all():
                raise ValueError("BM25 returned non-finite scores")
            # Corpus rows are sorted by stable FAQ id; ties keep that order.
            # Keep corpus-wide BM25 statistics; restrict rows before selecting top-k.
            order = eligible[np.argsort(-scores[eligible], kind="stable")[:k]]
            results.append([(int(i), float(scores[i])) for i in order])
        return results


def _worker_command(index_path: Path) -> list[str]:
    return [sys.executable, "-u", str(REPO / "assistant/faiss_worker.py"), "--index", str(index_path.resolve())]


def build_faiss_index(vectors_path: Path, index_path: Path) -> None:
    if sys.platform == "darwin":
        command = _worker_command(index_path) + ["--vectors", str(vectors_path.resolve()), "--build-only"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(f"FAISS worker build failed: {result.stderr[-2000:]}")
    else:
        import faiss
        vectors = np.load(vectors_path, allow_pickle=False)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        faiss.write_index(index, str(index_path))


def _close_worker(process) -> None:
    try:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()  # EOF ends the worker's request loop.
        process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        process.kill()
        process.wait(timeout=5)
    finally:
        for stream in (process.stdout, process.stderr):
            if stream:
                stream.close()


class DenseBackend:
    score_type = "cosine"

    def __init__(self, index_path: Path):
        self._process = None
        self._lock = threading.Lock()
        self._finalizer = None
        if sys.platform == "darwin":
            self._process = subprocess.Popen(_worker_command(index_path), stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                             text=True, bufsize=1)
            self._finalizer = weakref.finalize(self, _close_worker, self._process)
            try:
                info = self._receive()
                self.size, self.dimension = info["size"], info["dimension"]
            except Exception:
                self.close()
                raise
        else:
            import faiss
            self.index = faiss.read_index(str(index_path))
            if self.index.ntotal < 1 or self.index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise ValueError("Expected a nonempty inner-product FAISS index")
            self.size, self.dimension = self.index.ntotal, self.index.d

    def _receive(self) -> dict:
        if not select.select([self._process.stdout], [], [], 120)[0]:
            self.close()
            raise RuntimeError("FAISS worker timed out")
        line = self._process.stdout.readline()
        if not line:
            self._process.wait(timeout=5)
            detail = self._process.stderr.read()[-2000:]
            raise RuntimeError(f"FAISS worker exited unexpectedly: {detail}")
        response = json.loads(line)
        if "error" in response:
            raise ValueError(response["error"])
        return response

    def close(self) -> None:
        if self._finalizer is not None:
            self._finalizer()

    def search(self, vectors: np.ndarray, k: int, allowed_rows: list[int] | None = None) -> list[list[tuple[int, float]]]:
        if k < 1:
            raise ValueError("k must be positive")
        validate_allowed_rows(allowed_rows, self.size)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension or not np.isfinite(vectors).all():
            raise ValueError("Query embeddings do not match the index")
        result_size = min(k, self.size if allowed_rows is None else len(allowed_rows))
        if result_size == 0 or len(vectors) == 0:
            return [[] for _ in vectors]
        if self._process is not None:
            request = {"shape": list(vectors.shape), "k": k, "allowed_rows": allowed_rows,
                       "vectors": base64.b64encode(vectors.tobytes()).decode("ascii")}
            with self._lock:
                self._process.stdin.write(json.dumps(request) + "\n")
                self._process.stdin.flush()
                response = self._receive()
            scores = np.asarray(response["scores"], dtype=np.float32)
            indices = np.asarray(response["indices"], dtype=np.int64)
        else:
            from .faiss_worker import search_index
            scores, indices = search_index(self.index, vectors, k, allowed_rows)
        if scores.shape != (len(vectors), result_size) or indices.shape != scores.shape:
            raise ValueError("FAISS returned an invalid result shape")
        results = []
        allowed_set = None if allowed_rows is None else set(allowed_rows)
        for row_ids, row_scores in zip(indices, scores):
            if any(i < 0 or i >= self.size for i in row_ids) or not np.isfinite(row_scores).all():
                raise ValueError("FAISS returned an invalid row or score")
            if allowed_set is not None and any(i not in allowed_set for i in row_ids):
                raise ValueError("FAISS returned a row outside the intent filter")
            results.append(sorted([(int(i), float(s)) for i, s in zip(row_ids, row_scores)],
                                  key=lambda item: (-item[1], item[0])))
        return results


def build_index(data_dir: Path, out: Path, backend: str, config: dict, *, device: str = "auto",
                model_path: Path | None = None, revision: str | None = None, offline: bool = False) -> dict:
    if backend not in {"bm25", "minilm", "qwen"}:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "bm25" and (model_path is not None or revision is not None):
        raise ValueError("BM25 does not use model weights or a revision")
    data_manifest = verify_artifact(data_dir, "retrieval_data")
    entries = validate_entries(read_jsonl(data_dir / "faq.jsonl"), set(data_manifest["intent_names"]))
    if sha256_file(data_dir / "faq.jsonl") != data_manifest["kb_version"]:
        raise ValueError("Knowledge-base version does not match FAQ snapshot")
    new_output_dir(out)
    texts = [document_text(e, config["document_text"]) for e in entries]
    metadata = {"kind": "retrieval_index", "backend": backend, "filter_mode": "none",
                "kb_version": data_manifest["kb_version"], "n_entries": len(entries),
                "document_text": config["document_text"], "config": config,
                "source_data_manifest_sha256": sha256_file(data_dir / "manifest.json")}
    t0 = time.perf_counter()
    print(f"Building {backend}: {len(entries)} FAQ entries, text={config['document_text']}", flush=True)
    files = ["faq.jsonl", "row_ids.json"]
    if backend == "bm25":
        tokens = [tokenize(text) for text in texts]
        BM25Backend(tokens, config["bm25"])
        write_json(out / "tokens.json", tokens)
        metadata.update(score_type="bm25", tokenizer="unicode_word_casefold_v1", device="cpu")
        files.append("tokens.json")
    else:
        spec = config["models"][backend]
        path, model_record = resolve_model(spec, model_path, revision, offline)
        encoder = TextEncoder(path, device, config["max_seq_length"], spec["query_prompt_name"])
        if encoder.dimension != spec["dimension"]:
            raise ValueError(f"Expected {spec['dimension']} dimensions, got {encoder.dimension}")
        vectors = encoder.encode(texts, config["batch_size"], progress=True)
        np.save(out / "embeddings.npy", vectors, allow_pickle=False)
        build_faiss_index(out / "embeddings.npy", out / "index.faiss")
        metadata.update(score_type="cosine", model=model_record, dimension=encoder.dimension,
                        query_prompt=encoder.query_prompt, normalized=True, dtype="float32", device=encoder.device)
        files += ["index.faiss", "embeddings.npy"]
    # Preserve exact snapshot bytes; kb_version also verifies the citation source.
    (out / "faq.jsonl").write_bytes((data_dir / "faq.jsonl").read_bytes())
    write_json(out / "row_ids.json", [e["id"] for e in entries])
    packages = ["numpy", "rank-bm25"] if backend == "bm25" else ["numpy", "faiss-cpu", "torch", "transformers",
                                                                 "sentence-transformers", "huggingface-hub"]
    metadata["packages"] = {name: md.version(name) for name in packages}
    metadata["build_seconds"] = round(time.perf_counter() - t0, 3)
    metadata["implementation_sha256"] = {str(p.relative_to(REPO)): sha256_file(p)
                                          for p in [Path(__file__), REPO / "assistant/retrieval_data.py",
                                                    REPO / "assistant/faiss_worker.py"]}
    return write_manifest(out, metadata, files)
