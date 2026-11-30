# Deploying

The platform ships as one container image (the FastAPI app and web interface, built from
[`Dockerfile`](Dockerfile)) and a compose file with optional infrastructure
([`phase0/docker-compose.yml`](phase0/docker-compose.yml)). The default configuration uses stub
models and an in-memory index, needs no GPU and no API key, and talks to no model server or
external service. Real models and a Qdrant vector store are switched in with `AISCI_*`
environment variables; no rebuild is needed.

## Single container

Build from the repository root (the build context must include `papers/`):

```bash
docker build -t aiscience:phase0 .
docker run --rm -p 127.0.0.1:8080:8080 aiscience:phase0
```

The image is `python:3.11-slim` with the package and its `serve`, `store` and `api` extras
(httpx, qdrant-client, FastAPI, uvicorn). The `embed` and `chem` extras (sentence-transformers
with torch, RDKit) are not installed; add them in a derived image if you need
`AISCI_EMBED=sentence`, `AISCI_VERIFY=nli`, a cross-encoder reranker or `AISCI_SIM=rdkit`. The
server runs as the non-root user `aiscience` (uid 10001) with one uvicorn worker on port 8080.

### Start-up and health checks

At start-up the server checks the settings and the corpus files. If it finds a configuration
error, it logs one `configuration error: ...` line and stops. Otherwise it builds the index on a
background thread, so the first request does not have to trigger the build.

- `GET /livez` is the liveness probe. It answers 200 as soon as the process is running and
  never waits for the index: `{"ok": true, "ready": false, "stage": "embedding", "done": 69632,
  "total": 191492, "elapsed_s": 10.3}` during the build, `{"ok": true, "ready": true}` after it.
  The image's `HEALTHCHECK` calls `/livez` every 30 s after a 90 s start period.
- `GET /health` is the readiness probe. During the build it answers 503 with
  `{"ok": false, "status": "indexing", "stage": ..., "done": ..., "total": ..., "elapsed_s": ...}`;
  if the build failed it answers 500 with the error; when the index is ready it answers 200.

A ready `/health` from a server started with the defaults on the corpus with abstracts:

```json
{
  "ok": true,
  "chunks": 191492,
  "config": "llm=stub (offline) | embed=stub | store=memory | verify=stub | rerank=none | sim=stub | corpus=papers.json",
  "corpus": {"papers": 67708, "chunks": 191492, "source": "papers.json"},
  "data_dir": ".aiscience",
  "privacy": {
    "external": false, "llm_external": false, "embed_external": false, "store_external": false,
    "llm": "stub", "embed": "stub", "verify": "stub", "verify_requested": "stub",
    "rerank": "none", "rerank_requested": "none", "rerank_error": "", "sim": "stub"
  },
  "endpoints": {}
}
```

`endpoints` lists each configured local model endpoint and whether it answered. Measured on
4 CPU cores with the stub models, outside a container, the first build of this corpus took
32 s. Later starts with the same data directory reuse the cached embeddings and keyword index;
they took 6 s. The public copy of the corpus has no abstracts, so its index has 67,708 chunks
(one title per paper). A real embedder embeds every chunk on the first start and takes much
longer.

### Data, corpus and workers

The data directory is `/app/.aiscience` (`AISCI_DATA_DIR`). It holds the index cache, the run
log, the hypothesis ledger, the knowledge graph, job records and human reviews. Mount a volume
there, writable by uid 10001, to keep them across container restarts.

The image bundles `papers/papers-*.json` and `papers/categories.json` and sets
`AISCI_CORPUS=/app/papers/papers.json`, which stands for those shards. An image you publish
therefore carries the corpus and its terms (see [`papers/DATA-NOTICE.md`](papers/DATA-NOTICE.md));
an image built from the public copy has titles and metadata but no abstracts. To serve your own
corpus without rebuilding, mount it and point `AISCI_CORPUS` at it (format in the
[README](README.md#use-your-own-papers)):

```bash
docker run --rm -p 127.0.0.1:8080:8080 \
  -v /path/to/my-papers.json:/data/corpus.json:ro -e AISCI_CORPUS=/data/corpus.json \
  -v aiscience-data:/app/.aiscience aiscience:phase0
```

Keep one uvicorn worker per data directory. The index, the research job queue and the job
records are held by one process. A second worker would build its own index and keep its own
queue, and it would be refused the data-directory lock while the first runs a research job. Scale by running
separate containers with separate data directories.

### Access control

With `AISCI_API_TOKEN` set, every route except `/`, `/static/*` and `/livez` answers 401 unless
the request sends `Authorization: Bearer <token>`; the web interface asks for the token once
per browser tab. Without it the API is open and the server logs a warning at start. Publish the
port on `127.0.0.1` (as above) unless a token is set and the network in front of it is trusted.
There is no TLS, user account or role model; put a reverse proxy in front for those.
`/docs` and `/redoc` are disabled; `/openapi.json` serves the schema. Every response carries a
Content-Security-Policy and related headers.

## Compose stack

[`phase0/docker-compose.yml`](phase0/docker-compose.yml) defines six services: `app` (this
image, built from the repository root, published on host port 8080), `qdrant` (6333),
`ollama` (11434), `postgres` (5432), `minio` (9000, 9001) and `langfuse` (3000). The app uses
only Qdrant and Ollama. PostgreSQL, MinIO and Langfuse are placeholders for durable state,
artifact storage and tracing; no code in the package connects to them yet.

```bash
cd phase0
docker compose up -d app qdrant ollama     # the app and the two services it can use
docker compose up -d qdrant ollama         # infrastructure only, for an app run on the host
docker compose up -d                       # every service, the app included
```

Plain `docker compose up -d` also starts `app` on host port 8080, so it collides with a
`uvicorn` started on the host on the same port.

### Switching the app to Qdrant and Ollama

The app container reads its settings only from the `environment:` block of the `app` service
(or an `env_file:` entry you add to it). A `.env` file next to the compose file only feeds
`${VAR}` interpolation in the compose file, which the app block does not use, and compose does
not copy a `.env` into the container.

Pull the models once:

```bash
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull qwen2.5:3b-instruct
```

qwen2.5:3b-instruct is distributed under the Qwen Research License (non-commercial); choose a
differently licensed model for commercial use.

Then uncomment the block in the `app` service, including `AISCI_LOCAL_HOSTS`, and recreate the
container (`docker compose up -d app`):

| Variable | Default | Self-hosted value in the compose file |
|---|---|---|
| `AISCI_LOCAL_HOSTS` | (empty) | `ollama,qdrant` |
| `AISCI_STORE` | `memory` | `qdrant`, with `AISCI_QDRANT_URL=http://qdrant:6333` |
| `AISCI_EMBED` | `stub` | `api`, with `AISCI_EMBED_BASE_URL=http://ollama:11434/v1`, `AISCI_EMBED_MODEL=nomic-embed-text` |
| `AISCI_LLM` | `stub` | `custom`, with `AISCI_LLM_BASE_URL=http://ollama:11434/v1`, `AISCI_LLM_MODEL=qwen2.5:3b-instruct` |
| `AISCI_VERIFY` | `stub` | `llm` |

Do not omit `AISCI_LOCAL_HOSTS`. A host other than `localhost`, `host.docker.internal` or a
private IP address counts as external. Without the variable, the service names `ollama` and
`qdrant` are treated as third-party endpoints and the language model requires
`AISCI_LLM_API_KEY`. The server then starts, but its index build fails with a configuration
error; `/health` (status 500) and every request that needs the index report that error.
Other options (`AISCI_RERANK`, `AISCI_REFINE_ROUNDS`, `AISCI_FINAL_SORT`) are documented in
[`phase0/.env.example`](phase0/.env.example). A GPU host can run vLLM instead of Ollama; the
compose file has a commented `vllm` service.

### Before exposing the stack

- The compose file contains demonstration credentials: the PostgreSQL password, the MinIO root
  user and password, and Langfuse's `NEXTAUTH_SECRET` and `SALT`. Change them, or remove the
  services you do not use.
- Every service publishes its port on all host interfaces. Restrict the ports to one interface
  (for example `127.0.0.1:6333:6333`), or remove the `ports:` entries of services that only the
  app needs to reach.
- `minio/minio:latest` is MinIO, licensed under AGPL-3.0. On 2026-11-26 the Docker Hub API answered
  "object not found" for the `minio/minio` repository, so the tag is not expected to pull. The
  app does not use this service; drop it or substitute another S3-compatible store.

## Not provided

There is no Kubernetes chart, TLS termination, single sign-on, secret store or per-tenant
isolation, and long research runs execute in the server process rather than in a durable
workflow engine. The target design for these is in
[`architecture/06`](architecture/06-infrastructure-selfhost-security.md) and
[`architecture/08`](architecture/08-tech-stack-and-roadmap.md).
