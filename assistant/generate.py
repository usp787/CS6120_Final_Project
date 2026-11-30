"""Grounded reply generation with Qwen 3.8 27B, the pipeline's last step.

The interface the rest of the pipeline codes against:

    generate(query, entries) -> Reply

- `entries` are the FAQ entries retrieval picked, best first, as dicts with at least `id`, `question` and `answer`
  (other keys, such as `source` or `intents`, are ignored here). An empty list asks for a closed-book reply, the
  evaluation's no-retrieval baseline.
- The model sees the entries numbered [1], [2], ... and must answer only from them, citing each entry it uses with
  its number. It returns JSON that the server constrains to a schema, so `citations` can only hold numbers that were
  in the prompt. `Reply.cited_ids` maps those numbers back to entry ids, which the demo UI turns into links
  (`with_links`).
- If the entries don't answer the question, the model sets `answerable` to false and `Reply.handoff` is true, so
  the query goes to a human agent. Retrieval's own confidence threshold is checked before this step, by the pipeline.

Standard library only, so it runs in any env: the rag env, the vLLM env, or a laptop through the SSH tunnel. The
server is found through `QwenClient.from_env()`: QWEN_ENDPOINT (the endpoint file a server job writes), or
QWEN_BASE_URL, QWEN_API_KEY and QWEN_MODEL.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable

MAX_WORDS = 120
# Qwen's sampling for non-thinking mode (model card), without its presence_penalty, which pushes the model away from
# the FAQ's wording
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}

GROUNDED_SYSTEM = f"""You are a customer support assistant for a bank. Answer the customer's question using only the \
numbered FAQ entries you are given.

Rules:
- Use only facts stated in the entries. Do not add fees, time frames, limits, contact details or steps that the \
entries do not state.
- Cite every entry you use by its number in square brackets, such as [1], right after the sentence that uses it.
- If the entries answer only part of the question, answer that part and say a human agent can help with the rest.
- If none of the entries answers the question, set "answerable" to false, cite nothing, and say briefly that a human \
agent will follow up.
- Write at most {MAX_WORDS} words, in a friendly and professional tone. Speak to the customer directly; don't mention \
"FAQ entries".

Return JSON with "answerable" (true or false), "reply" (your reply to the customer), and "citations" (the numbers of \
the entries you cited)."""

CLOSED_BOOK_SYSTEM = f"""You are a customer support assistant for a bank. Answer the customer's question from your \
general knowledge of banking.

Rules:
- If you can't answer the question, set "answerable" to false and say briefly that a human agent will follow up.
- Write at most {MAX_WORDS} words, in a friendly and professional tone.

Return JSON with "answerable" (true or false), "reply" (your reply to the customer), and "citations" (an empty \
list)."""

MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")             # [2] or [1, 3]


@dataclass
class Reply:
    reply: str                 # the reply text, with citation markers such as [1]
    answerable: bool           # the model's own judgment that the entries answer the question
    handoff: bool              # send to a human agent: the model declined, or its output was unusable
    cited: list[int]           # numbers of the cited entries (1 = the first entry given), in order of first citation
    cited_ids: list[str]       # the same entries' ids
    problems: list[str] = field(default_factory=list)  # e.g. "uncited", "marker_out_of_range:7", "truncated"
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: str = ""              # the model's output as returned

    def to_dict(self) -> dict:
        return asdict(self)


class QwenClient:
    """A minimal client for the OpenAI-compatible chat API that slurm/serve_qwen.slurm starts."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 300):
        self.base_url, self.api_key, self.model, self.timeout = base_url.rstrip("/"), api_key, model, timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local or tunneled: no proxy

    @classmethod
    def from_env(cls, endpoint_file: str | None = None) -> "QwenClient":
        path = endpoint_file or os.environ.get("QWEN_ENDPOINT")
        env = dict(os.environ)
        if path:
            with open(path) as f:
                env.update(line.strip().split("=", 1) for line in f if "=" in line)
        missing = [k for k in ("QWEN_BASE_URL", "QWEN_API_KEY", "QWEN_MODEL") if not env.get(k)]
        if missing:
            raise RuntimeError(f"no Qwen endpoint: set QWEN_ENDPOINT to a server job's endpoint file, or {missing}")
        return cls(env["QWEN_BASE_URL"], env["QWEN_API_KEY"], env["QWEN_MODEL"])

    def chat(self, messages: list[dict], **params) -> dict:
        body = json.dumps({"model": self.model, "messages": messages, **params}).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        try:
            with self._opener.open(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:500].decode('utf-8', 'replace')}") from None


def reply_schema(n_entries: int) -> dict:
    """The JSON the model must return. `citations` may only hold the numbers of the entries it was given."""
    citations = ({"type": "array", "items": {"type": "integer", "enum": list(range(1, n_entries + 1))}}
                 if n_entries else {"type": "array", "maxItems": 0})
    return {"type": "object", "additionalProperties": False, "required": ["answerable", "reply", "citations"],
            "properties": {"answerable": {"type": "boolean"}, "reply": {"type": "string"}, "citations": citations}}


def build_messages(query: str, entries: list[dict]) -> list[dict]:
    if not entries:
        return [{"role": "system", "content": CLOSED_BOOK_SYSTEM},
                {"role": "user", "content": f"Customer question: {query}"}]
    faq = "\n\n".join(f"[{i}] Q: {e['question'].strip()}\nA: {e['answer'].strip()}" for i, e in enumerate(entries, 1))
    return [{"role": "system", "content": GROUNDED_SYSTEM},
            {"role": "user", "content": f"FAQ entries:\n\n{faq}\n\nCustomer question: {query}"}]


def parse(raw: str, entries: list[dict], finish_reason: str | None) -> Reply:
    """Turn the model's JSON into a Reply, and record anything that makes it unreliable."""
    problems = [] if finish_reason == "stop" else [f"finish_reason:{finish_reason}"]
    try:
        out = json.loads(raw)
        text, answerable, listed = str(out["reply"]).strip(), bool(out["answerable"]), list(out["citations"])
    except (ValueError, KeyError, TypeError) as e:
        return Reply(reply="", answerable=False, handoff=True, cited=[], cited_ids=[],
                     problems=problems + [f"bad_json:{type(e).__name__}"], raw=raw)
    n = len(entries)
    marked = [int(x) for m in MARKER.findall(text) for x in m.split(",")]
    problems += [f"marker_out_of_range:{x}" for x in dict.fromkeys(marked) if not 1 <= x <= n]
    problems += [f"listed_out_of_range:{x}" for x in dict.fromkeys(listed) if not (isinstance(x, int) and 1 <= x <= n)]
    cited = [x for x in dict.fromkeys(marked + listed) if isinstance(x, int) and 1 <= x <= n]
    if set(listed) != set(x for x in marked if 1 <= x <= n):
        problems.append("markers_differ_from_citations")
    if answerable and n and not cited:
        problems.append("uncited")
    if not text:
        problems.append("empty_reply")
    return Reply(reply=text, answerable=answerable, handoff=not answerable or not text, cited=cited,
                 cited_ids=[str(entries[i - 1]["id"]) for i in cited], problems=problems, raw=raw)


def generate(query: str, entries: list[dict], client: QwenClient | None = None, *, seed: int | None = 0,
             max_tokens: int = 512, **sampling) -> Reply:
    """Draft a reply to `query` grounded in `entries` (best first); with no entries, a closed-book reply."""
    client = client or QwenClient.from_env()
    params = {**SAMPLING, **sampling, "max_tokens": max_tokens,
              "response_format": {"type": "json_schema",
                                  "json_schema": {"name": "reply", "schema": reply_schema(len(entries)),
                                                  "strict": True}}}
    if seed is not None:
        params["seed"] = seed
    t0 = time.perf_counter()
    resp = client.chat(build_messages(query, entries), **params)
    choice = resp["choices"][0]
    reply = parse(choice["message"].get("content") or "", entries, choice.get("finish_reason"))
    reply.latency_s = round(time.perf_counter() - t0, 3)
    usage = resp.get("usage") or {}
    reply.prompt_tokens, reply.completion_tokens = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    return reply


def generate_many(items: Iterable[tuple[str, list[dict]]], client: QwenClient | None = None, workers: int = 16,
                  **kwargs) -> list[Reply | Exception]:
    """generate() over (query, entries) pairs, `workers` requests at a time; results keep the input order. A failed
    request yields its exception instead of a Reply."""
    client = client or QwenClient.from_env()
    items = list(items)
    with cf.ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(generate, q, e, client, **kwargs) for q, e in items]
        out: list[Reply | Exception] = []
        for f in futures:
            try:
                out.append(f.result())
            except Exception as e:  # one bad request shouldn't sink a batch
                out.append(e)
        return out


def with_links(reply: Reply, entries: list[dict], url_for: Callable[[dict], str]) -> str:
    """The reply as Markdown, with each in-range citation marker linked to its FAQ entry: [2] -> [[2]](url)."""
    def link(m: re.Match) -> str:
        nums = [int(x) for x in m.group(1).split(",")]
        return "".join(f"[[{x}]]({url_for(entries[x - 1])})" if 1 <= x <= len(entries) else f"[{x}]" for x in nums)
    return MARKER.sub(link, reply.reply)
