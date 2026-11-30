# AI-for-Science platform — Phase-0 app image (the FastAPI copilot).
#
# Keyless by default: stub providers, the in-memory hybrid store and the bundled corpus. It needs no
# GPU and no API key and runs without network access. Switch to the self-hosted stack (Qdrant,
# Ollama or vLLM) with AISCI_* environment variables; no rebuild is needed. See DEPLOY.md.
#
#   Build (context = repo root, so the corpus is reachable):
#     docker build -t aiscience:phase0 .
#   Run (keyless):
#     docker run --rm -p 8080:8080 aiscience:phase0
#     curl localhost:8080/health      # 503 "indexing" while the index builds (seconds with titles only, about 20 s with abstracts), then 200
FROM python:3.11-slim AS base

# Least-privilege: a non-root runtime user.
RUN useradd --create-home --uid 10001 aiscience
WORKDIR /app

# Install the package + the real-stack CLIENT extras only: numpy (core) + httpx (serve) +
# qdrant-client (store) + fastapi/uvicorn/pydantic (api). The embed/chem extras (torch, rdkit) are
# intentionally excluded — heavy + host/GPU-specific; add them per deployment if needed.
COPY phase0/pyproject.toml /app/phase0/pyproject.toml
COPY phase0/aiscience /app/phase0/aiscience
RUN pip install --no-cache-dir "/app/phase0[serve,store,api]"

# Bundle the corpus so the image runs standalone. Override with a volume mount + AISCI_CORPUS to
# serve a customer's own corpus without rebuilding. In the public copy the shards hold bibliographic
# metadata only (no abstracts), so the image indexes titles alone until abstracts are rebuilt.
# The corpus is stored as shards (papers-0001.json, ...); AISCI_CORPUS names the logical file and the
# loader resolves it to the shards beside it. categories.json goes beside them: the API reads the
# category titles from it (without it every Library label falls back to a humanised id).
COPY papers/papers-*.json papers/categories.json /app/papers/

ENV AISCI_CORPUS=/app/papers/papers.json \
    AISCI_DATA_DIR=/app/.aiscience \
    PYTHONUNBUFFERED=1
RUN mkdir -p /app/.aiscience && chown -R aiscience:aiscience /app/.aiscience
USER aiscience
EXPOSE 8080

# Liveness, not readiness: /livez answers as soon as the server runs and never builds the Copilot.
# /health is readiness: the server starts the index build in the background at start-up, and
# /health answers 503 "indexing" until the build ends (500 with the error if it failed). Measured
# on 2026-11-26 outside a container, 4 cores, stub models: a cold build of the 67,708-paper corpus
# with abstracts (191,492 chunks) took 29 s and 1.2 GB resident. A real embedder takes longer, so
# a probe on /health would fail through the cold start; the build is one per process either way.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
  CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8080/livez', timeout=8).status==200 else 1)"

CMD ["uvicorn", "aiscience.api:app", "--host", "0.0.0.0", "--port", "8080"]
