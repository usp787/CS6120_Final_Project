"""Build-time check that the web stack answers requests (run by the Dockerfile; the build fails if it doesn't).

The image's dependencies are not locked, so a new release can break it. On 2026-12-04 opentelemetry-api 1.46.0 made
FastAPI 0.165.1's built-in telemetry fail on every request: the demo started, but /health and the UI returned 500.
This mounts a small Gradio UI on FastAPI the way app/demo.py does, and needs 200 from both.
"""
import importlib.metadata as md

import gradio as gr
from fastapi import FastAPI
from fastapi.testclient import TestClient

api = FastAPI()
api.get("/health")(lambda: {"ok": True})
with gr.Blocks() as ui:
    gr.Markdown("check")
client = TestClient(gr.mount_gradio_app(api, ui, path="/"))
codes = {path: client.get(path).status_code for path in ("/health", "/")}
print({p: md.version(p) for p in ("fastapi", "starlette", "gradio", "opentelemetry-api")}, codes)
assert all(code == 200 for code in codes.values()), codes
