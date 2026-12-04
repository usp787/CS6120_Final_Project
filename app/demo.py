"""Demo UI and JSON API for the support assistant.

    python -m app.demo            # http://0.0.0.0:7860

Routes:
- /             the Gradio UI: ask a question, read the reply; each citation [n] links to its FAQ entry
- /faq/<id>     one FAQ entry: question, full answer, source, intents, and the scores it got for the query that cited it
- /api/answer   POST {"query": "..."} -> the full pipeline result as JSON (intents, entries, scores, hand-off, reply)
- /health       200 once the models are loaded

Paths come from environment variables (docker/entrypoint.sh sets them): INDEX_DIR, CLASSIFIER_DIR, EMBED_MODEL,
RERANK_MODEL, PIPELINE_CONFIG; the Qwen server from QWEN_BASE_URL, QWEN_API_KEY and QWEN_MODEL (or QWEN_ENDPOINT).
"""
from __future__ import annotations

import html
import os
import threading
import urllib.parse
from pathlib import Path

import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from assistant import generate as gen
from assistant.pipeline import DEFAULT_CONFIG, Pipeline

EXAMPLES = [
    "I still haven't received my new card, when will it arrive?",
    "The ATM swallowed my card, what should I do?",
    "Why was I charged a fee for a card payment?",
    "Can I top up my account with cash at a branch?",
    "I was charged twice for the same coffee",
    "What's the weather like in Boston tomorrow?",          # out of scope: should be handed off
    "Can you help me apply for a mortgage?",                  # banking, but no FAQ covers it
]

_pipe: Pipeline | None = None
_lock = threading.Lock()   # the models run on one GPU; one retrieval at a time


def pipeline() -> Pipeline:
    global _pipe
    if _pipe is None:
        _pipe = Pipeline.from_paths(
            os.environ["INDEX_DIR"], os.environ["CLASSIFIER_DIR"], embed_model_path=os.environ.get("EMBED_MODEL"),
            reranker_model_path=os.environ.get("RERANK_MODEL"), device=os.environ.get("DEVICE", "auto"),
            config_path=Path(os.environ.get("PIPELINE_CONFIG", DEFAULT_CONFIG)),
            client=gen.QwenClient.from_env())
    return _pipe


def run(query: str) -> dict:
    query = (query or "").strip()
    if not query:
        raise ValueError("Type a question first.")
    if len(query) > 1000:
        raise ValueError("Please keep the question under 1,000 characters.")
    pipe = pipeline()
    with _lock:
        decision = pipe.retrieve([query])[0]
    if not decision["handoff"]:
        reply = gen.generate(query, decision["entries"], pipe.client)
        decision["reply"] = reply.to_dict()
        if reply.handoff:
            decision["handoff"], decision["handoff_reason"] = True, "llm_not_answerable"
    else:
        decision["reply"] = None
    return decision


def entry_url(entry: dict, query: str, rank: int) -> str:
    params = {"q": query, "rank": rank, "retrieval": f"{entry.get('retrieval_score', 0):.4f}"}
    if entry.get("reranker_score") is not None:
        params["reranker"] = f"{entry['reranker_score']:.3f}"
    return f"/faq/{urllib.parse.quote(entry['id'])}?{urllib.parse.urlencode(params)}"


REASONS = {"low_classifier_confidence": "the intent classifier isn't confident about what you need",
           "low_reranker_score": "no FAQ entry matches your question closely enough",
           "no_candidates": "no FAQ entry was found",
           "llm_not_answerable": "the retrieved FAQ entries don't answer your question"}


def render(query: str):
    try:
        d = run(query)
    except ValueError as e:
        return f"**{e}**", "", "", {}
    except Exception as e:  # server down, model error: say so instead of a stack trace
        return f"**Something went wrong:** {type(e).__name__}: {html.escape(str(e))[:300]}", "", "", {}
    entries = d["entries"]
    if d["reply"] and not d["handoff"]:
        reply = gen.Reply(**d["reply"])
        text = gen.with_links(reply, entries, lambda e: entry_url(e, query, entries.index(e) + 1))
        answer = f"{text}\n\n*Every [n] links to the FAQ entry the sentence is based on. Check it there.*"
    else:
        why = REASONS.get(d["handoff_reason"], d["handoff_reason"])
        partial = f"\n\n> {d['reply']['reply']}" if d.get("reply") and d["reply"].get("reply") else ""
        answer = (f"**Handed off to a human agent:** {why}. An agent will follow up; nothing is answered "
                  f"automatically.{partial}")
    rows = ["| # | Entry | Question | Source | Intents | Retrieval | Reranker |", "|---|---|---|---|---|---|---|"]
    for k, e in enumerate(entries, 1):
        rr = "–" if e.get("reranker_score") is None else f"{e['reranker_score']:.2f}"
        rows.append(f"| {k} | [{e['id']}]({entry_url(e, query, k)}) | {html.escape(e['question'])[:90]} | "
                    f"{e['source']} | {', '.join(e['intents']) or 'untagged'} | {e['retrieval_score']:.3f} | {rr} |")
    intents = "\n".join(f"- `{i['intent']}`: {i['probability']:.1%}" for i in d["intents"][:3])
    status = (f"**Top intents**\n{intents}\n\n**Hand-off:** {'yes, ' + d['handoff_reason'] if d['handoff'] else 'no'}"
              f"\n\n**Timing:** {d['timings_ms'].get('batch_total', 0):.0f} ms retrieval"
              + (f", {d['reply']['latency_s']:.1f} s reply" if d.get("reply") else ""))
    return answer, "\n".join(rows), status, {k: v for k, v in d.items() if k != "entries"}


def faq_page(entry_id: str, q: str = "", rank: str = "", retrieval: str = "", reranker: str = "") -> str:
    try:
        e = pipeline().get_entry(entry_id)
    except KeyError:
        raise HTTPException(404, f"No FAQ entry {entry_id}") from None
    esc = html.escape
    scores = "".join(f"<tr><th>{k}</th><td>{esc(v)}</td></tr>" for k, v in
                     (("Query", q), ("Rank", rank), ("Retrieval score (cosine)", retrieval),
                      ("Reranker score (BGE logit)", reranker)) if v)
    source = ("Our FAQ (drafted with Qwen 3.8 27B from a fixed policy sheet, reviewed by the team)" if e["source"] == "core"
              else f"Bitext Retail Banking dataset, row {esc(e['id'].split('-')[-1])} "
                   f"(intent {esc(e.get('bitext_intent', ''))}), CDLA-Sharing-1.0")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{esc(e['id'])}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;line-height:1.5}}
th{{text-align:left;padding-right:1rem;vertical-align:top}} .a{{white-space:pre-wrap;background:#f6f6f6;padding:1rem;
border-radius:6px}}</style></head><body>
<p><a href="/">&larr; back to the assistant</a></p><h1>FAQ entry <code>{esc(e['id'])}</code></h1>
<h2>{esc(e['question'])}</h2><div class="a">{esc(e['answer'])}</div>
<table><tr><th>Source</th><td>{source}</td></tr>
<tr><th>Intents</th><td>{esc(', '.join(e['intents']) or 'untagged (distractor)')}</td></tr>{scores}</table>
</body></html>"""


class Ask(BaseModel):
    query: str


def build_app() -> FastAPI:
    api = FastAPI(title="Banking support assistant")

    @api.get("/health")
    def health():
        pipeline()
        return {"ok": True}

    @api.get("/faq/{entry_id}", response_class=HTMLResponse)
    def faq(entry_id: str, q: str = "", rank: str = "", retrieval: str = "", reranker: str = ""):
        return faq_page(entry_id, q, rank, retrieval, reranker)

    @api.post("/api/answer")
    def answer(body: Ask):
        try:
            return run(body.query)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    with gr.Blocks(title="Banking support assistant") as ui:
        gr.Markdown("# Banking support assistant\nAsk Example Bank (a fictional bank) a question. The reply is written "
                    "by Qwen 3.8 27B **only from the FAQ entries shown below**, and each sentence links to the entry "
                    "it uses. When no entry fits, the question goes to a human agent instead.")
        query = gr.Textbox(label="Your question", placeholder="e.g. My card payment was declined, why?")
        ask = gr.Button("Ask", variant="primary")
        gr.Examples(EXAMPLES, inputs=query)
        answer_md = gr.Markdown()
        with gr.Row():
            status_md = gr.Markdown()
        gr.Markdown("### FAQ entries retrieved (best first)")
        entries_md = gr.Markdown()
        with gr.Accordion("Full pipeline output (JSON)", open=False):
            raw = gr.JSON()
        ask.click(render, query, [answer_md, entries_md, status_md, raw])
        query.submit(render, query, [answer_md, entries_md, status_md, raw])
    return gr.mount_gradio_app(api, ui, path="/")


app = build_app()

if __name__ == "__main__":
    import uvicorn

    pipeline()                                  # load the models before taking requests
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
