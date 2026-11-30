"""Grounded reply generation with Qwen 3.8 27B, the pipeline's last step.

The interface the rest of the pipeline codes against:

    generate(query, entries) -> Reply

- `entries` are the FAQ entries retrieval picked, best first, as dicts with at least `id`, `question` and `answer`
  (other keys, such as `source` or `intents`, are ignored here). An empty list asks for a closed-book reply, the
  evaluation's no-retrieval baseline.
- The model sees the entries numbered [1], [2], ... and must answer only from them. It writes the reply one sentence
  at a time, each with the numbers of the entries that sentence uses. The server constrains its output to a JSON
  schema, so a sentence can only cite entries that were in the prompt.
- `Reply.sentences` keeps each sentence with its citations (for checking claim by claim); `Reply.reply` is the text
  with markers such as [1] placed after each cited sentence; `Reply.cited_ids` are the cited entries' ids, which the
  demo UI turns into links (`with_links`).
- If the entries don't answer the question, the model sets `answerable` to false and `Reply.handoff` is true, so
  the query goes to a human agent. Retrieval's own confidence threshold is checked before this step, by the pipeline.
- The grounded prompt has versions (`PROMPTS`; `generate(..., prompt="v2")`), so that earlier results can be rerun.
  `PROMPT` is the one in use.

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

_INTRO = """You are a customer support assistant for a bank. Answer the customer's question using only the numbered \
FAQ entries you are given.

Write the reply as a list of sentences. Give each sentence the numbers of the entries it uses in "citations"."""
_STYLE = f"""- Write at most {MAX_WORDS} words in total, in a friendly and professional tone. Speak to the customer \
directly. Don't write entry numbers in the sentences, and don't mention the entries, FAQs or "the information \
provided"."""

# The grounded prompt's versions, kept so that earlier results can be reproduced (summary.json records which one ran).
# Compared on 11/30 (README, "Prompt comparison"): v2 and v3 hand off more when the right entry is missing, but also
# when it is there, so v1 stays in use.
# v1: the first batch evaluation. It sometimes answers from an entry about a neighbouring request.
# v2: an entry must be about the customer's own request; no general advice when none is.
# v3: v2, plus a screening step: before the reply, the model writes the customer's request and the entries that are
#     about it ("request", "on_topic"), and may cite only those. In 5–8% of gold items its JSON never finished: after
#     "answerable" it wrote newlines until max_tokens (the grammar allows any whitespace).
PROMPTS = {
    "v1": f"""{_INTRO}

Rules:
- Use only facts stated in the entries. Do not add fees, time frames, limits, contact details or steps that the \
entries do not state.
- Every sentence that states a fact or gives an instruction cites the entries it comes from. Leave "citations" empty \
only for sentences that state nothing from the entries, such as a greeting or a hand-off to a human agent.
- If the entries answer only part of the question, answer that part and say a human agent can help with the rest.
- If none of the entries answers the question, set "answerable" to false, cite nothing, and say briefly that a human \
agent will follow up.
{_STYLE}""",
}
_SAME_REQUEST = """- An entry can answer the question only if it is about the same request as the question. An entry \
about a related but different request does not answer it, even if some of its steps might also work. For example, \
an entry on raising a credit limit does not answer how to lower one, and an entry on opening a savings account does \
not answer how to open a business account. Never reword an entry to make it fit the question."""
_V2_RULES = f"""{_SAME_REQUEST}
- Use only facts stated in the entries. Do not add fees, time frames, limits, contact details or steps that the \
entries do not state.
- Every sentence that states a fact or gives an instruction cites the entries it comes from. Greetings, apologies, \
sympathy and hand-offs to a human agent cite nothing.
- If an entry about the customer's request answers only part of the question, answer that part and say a human \
agent can help with the rest.
- If no entry is about the customer's request, set "answerable" to false, cite nothing, and say briefly that a \
human agent will follow up. Don't give general advice.
{_STYLE}"""
PROMPTS["v2"] = f"""{_INTRO}

Rules:
{_V2_RULES}"""
PROMPTS["v3"] = f"""{_INTRO}

Before the reply, fill in:
- "request": what the customer wants, in a few words.
- "on_topic": the numbers of the entries that are about that same request, or an empty list if none is.
Cite only entries listed in "on_topic". If "on_topic" is empty, set "answerable" to false.

Rules:
{_V2_RULES}"""
SCREENED = {"v3"}                                  # versions whose output starts with "request" and "on_topic"
PROMPT = "v1"                                      # the version generate() uses unless told otherwise

CLOSED_BOOK_SYSTEM = f"""You are a customer support assistant for a bank. Answer the customer's question from your \
general knowledge of banking.

Write the reply as a list of sentences, each with an empty "citations" list.

Rules:
- If you can't answer the question, set "answerable" to false and say briefly that a human agent will follow up.
- Write at most {MAX_WORDS} words in total, in a friendly and professional tone."""

MARKER = re.compile(r"(\s*)\[(\d+(?:\s*,\s*\d+)*)\]")         # [2] or [1, 3], and the space before it


@dataclass
class Reply:
    reply: str                 # the reply text, with citation markers such as [1] after each cited sentence
    answerable: bool           # the model's own judgment that the entries answer the question
    handoff: bool              # send to a human agent: the model declined, or its output was unusable
    cited: list[int]           # numbers of the cited entries (1 = the first entry given), in order of first citation
    cited_ids: list[str]       # the same entries' ids
    sentences: list[dict] = field(default_factory=list)  # [{"text": ..., "cited": [numbers]}], in order
    request: str = ""          # screened prompts (v3): the customer's request, as the model put it
    on_topic: list[int] = field(default_factory=list)  # screened prompts: numbers of the entries about that request
    problems: list[str] = field(default_factory=list)  # e.g. "uncited", "marker_out_of_range:7", "finish_reason:length"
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


def reply_schema(n_entries: int, screen: bool = False) -> dict:
    """The JSON the model must return: a list of sentences, each citing only numbers of entries it was given. With
    `screen`, it first writes the customer's request and the entries about it. The server keeps the properties'
    order, so the model writes them in this order."""
    numbers = ({"type": "array", "items": {"type": "integer", "enum": list(range(1, n_entries + 1))}}
               if n_entries else {"type": "array", "maxItems": 0})
    sentence = {"type": "object", "additionalProperties": False, "required": ["text", "citations"],
                "properties": {"text": {"type": "string"}, "citations": numbers}}
    props = {"request": {"type": "string"}, "on_topic": numbers} if screen and n_entries else {}
    props |= {"answerable": {"type": "boolean"}, "sentences": {"type": "array", "minItems": 1, "items": sentence}}
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def build_messages(query: str, entries: list[dict], prompt: str = PROMPT) -> list[dict]:
    if not entries:
        return [{"role": "system", "content": CLOSED_BOOK_SYSTEM},
                {"role": "user", "content": f"Customer question: {query}"}]
    faq = "\n\n".join(f"[{i}] Q: {e['question'].strip()}\nA: {e['answer'].strip()}" for i, e in enumerate(entries, 1))
    return [{"role": "system", "content": PROMPTS[prompt]},
            {"role": "user", "content": f"FAQ entries:\n\n{faq}\n\nCustomer question: {query}"}]


def _with_markers(text: str, nums: list[int]) -> str:
    """'Check the app.' + [1, 2] -> 'Check the app [1][2].' (markers go before the sentence's final punctuation)."""
    if not nums:
        return text
    marks = "".join(f"[{x}]" for x in nums)
    m = re.search(r"[.!?]+[\"')\]]*$", text)
    return f"{text[:m.start()]} {marks}{text[m.start():]}" if m else f"{text} {marks}"


def parse(raw: str, entries: list[dict], finish_reason: str | None, screen: bool = False) -> Reply:
    """Turn the model's JSON into a Reply, and record anything that makes it unreliable. With `screen` (the output
    names the on-topic entries first), citing another entry is reported, and an answer with no on-topic entry is
    handed off."""
    problems = [] if finish_reason == "stop" else [f"finish_reason:{finish_reason}"]
    n = len(entries)
    screen = screen and bool(n)
    try:
        out = json.loads(raw)
        answerable = bool(out["answerable"])
        request = str(out["request"]).strip() if screen else ""
        on_topic = [x for x in dict.fromkeys(int(x) for x in out["on_topic"]) if 1 <= x <= n] if screen else []
        sentences = []
        for s in out["sentences"]:
            text, listed = str(s["text"]).strip(), [int(x) for x in s["citations"]]
            # markers the model wrote in the text anyway: in-range ones become citations, out-of-range ones stay
            # visible and are reported
            written = [int(x) for _, m in MARKER.findall(text) for x in m.split(",")]
            problems += [f"marker_out_of_range:{x}" for x in written if not 1 <= x <= n]
            text = MARKER.sub(lambda m: "" if all(1 <= int(x) <= n for x in m.group(2).split(",")) else m.group(0),
                              text).strip()
            problems += [f"listed_out_of_range:{x}" for x in listed if not 1 <= x <= n]
            cited = [x for x in dict.fromkeys(listed + written) if 1 <= x <= n]
            if text:
                sentences.append({"text": text, "cited": cited})
    except (ValueError, KeyError, TypeError) as e:
        return Reply(reply="", answerable=False, handoff=True, cited=[], cited_ids=[],
                     problems=problems + [f"bad_json:{type(e).__name__}"], raw=raw)
    cited = list(dict.fromkeys(x for s in sentences for x in s["cited"]))
    if answerable and n and not cited:
        problems.append("uncited")
    if not sentences:
        problems.append("empty_reply")
    if screen:
        problems += [f"cited_off_topic:{x}" for x in cited if x not in on_topic]
        if answerable and not on_topic:
            problems.append("answered_without_on_topic_entry")   # handed off below: nothing it could cite is on topic
    return Reply(reply=" ".join(_with_markers(s["text"], s["cited"]) for s in sentences), answerable=answerable,
                 handoff=not answerable or not sentences or (screen and not on_topic), cited=cited,
                 cited_ids=[str(entries[i - 1]["id"]) for i in cited], sentences=sentences,
                 request=request, on_topic=on_topic, problems=list(dict.fromkeys(problems)), raw=raw)


def generate(query: str, entries: list[dict], client: QwenClient | None = None, *, prompt: str = PROMPT,
             seed: int | None = 0, max_tokens: int = 768, **sampling) -> Reply:
    """Draft a reply to `query` grounded in `entries` (best first) with grounded prompt version `prompt` (a key of
    PROMPTS); with no entries, a closed-book reply."""
    client = client or QwenClient.from_env()
    screen = prompt in SCREENED
    params = {**SAMPLING, **sampling, "max_tokens": max_tokens,
              "response_format": {"type": "json_schema",
                                  "json_schema": {"name": "reply", "schema": reply_schema(len(entries), screen),
                                                  "strict": True}}}
    if seed is not None:
        params["seed"] = seed
    t0 = time.perf_counter()
    resp = client.chat(build_messages(query, entries, prompt), **params)
    choice = resp["choices"][0]
    reply = parse(choice["message"].get("content") or "", entries, choice.get("finish_reason"), screen)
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


COURTESY = ("sorry", "apologi", "thank", "hello", "glad", "happy to", "agent", "understand", "i can help",
            "let me know", "here to help")                       # sentences that may go uncited


def uncited_sentences(reply: Reply, min_words: int = 8) -> list[str]:
    """Sentences that look factual but cite nothing: at least `min_words` words, and not a courtesy (an apology,
    thanks) or a hand-off to an agent. A cheap signal for evaluation; only meaningful for grounded replies."""
    return [s["text"] for s in reply.sentences if not s["cited"] and len(s["text"].split()) >= min_words
            and not any(w in s["text"].lower() for w in COURTESY)]


def with_links(reply: Reply, entries: list[dict], url_for: Callable[[dict], str]) -> str:
    """The reply as Markdown, with each citation marker linked to its FAQ entry: [2] -> [[2]](url)."""
    def link(m: re.Match) -> str:
        nums = [int(x) for x in m.group(2).split(",")]
        return m.group(1) + "".join(f"[[{x}]]({url_for(entries[x - 1])})" if 1 <= x <= len(entries) else f"[{x}]"
                                    for x in nums)
    return MARKER.sub(link, reply.reply)
