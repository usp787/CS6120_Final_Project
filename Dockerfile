# The support assistant's app container: intent classifier, FAQ retrieval and reranking, and the demo UI/API.
# The LLM (Qwen 3.8 27B) runs in the official vLLM container; docker-compose.yml starts both.
#   docker run --gpus all -p 7860:7860 -v assets:/assets \
#     -e QWEN_BASE_URL=http://<llm-host>:8000/v1 -e QWEN_API_KEY=... -e QWEN_MODEL=qwen3.8-27b \
#     ghcr.io/usp787/cs6120-assistant:latest
# On first start, docker/entrypoint.sh downloads the models, builds the FAQ snapshot and index and trains the intent
# classifier into the /assets volume; later starts reuse them. Without a GPU this also works, only slower.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/assets/hf_cache TOKENIZERS_PARALLELISM=false ASSETS=/assets PORT=7860
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 && rm -rf /var/lib/apt/lists/*
# torch 2.10.0 is PyPI's CUDA 12.8 build: the newest that runs on drivers that stop at CUDA 12.8
RUN pip install torch==2.10.0
WORKDIR /app
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt
# Fail the build, not the demo, if a dependency release breaks the web stack
COPY docker/check_web.py /tmp/check_web.py
RUN GRADIO_ANALYTICS_ENABLED=False python /tmp/check_web.py && rm /tmp/check_web.py
COPY assistant/ assistant/
COPY app/ app/
COPY configs/ configs/
COPY scripts/ scripts/
COPY data/ data/
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=30m CMD curl -sf http://localhost:${PORT}/health || exit 1
ENTRYPOINT ["/entrypoint.sh"]
CMD ["demo"]
