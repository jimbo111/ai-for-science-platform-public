"""FastAPI surface (optional — needs `fastapi` + an ASGI server).

  uvicorn aiscience.api:app --port 8080     then open http://localhost:8080

Served by this module:
  GET  /                 the web UI (aiscience/web/index.html); /static/* serves its assets
  GET  /livez            liveness: the process answers; never builds the Copilot. {ok, ready},
                         plus the build's {stage, done, total, elapsed_s} while one is running
  GET  /health           readiness: 503 {"status": "indexing", stage, done, total, elapsed_s}
                         while the Copilot is being built (starts the build if none is running),
                         500 if the build failed, else 200 with the configuration, the corpus
                         (counts, file name and `titles_only`: no paper has an abstract, as in
                         the public copy), the data directory's name, the privacy flags and
                         `endpoints` (reachability of the local model endpoints)
  GET  /openapi.json     the schema (no /docs or /redoc: they load their assets from a CDN)
Served by the route modules under aiscience/routes/ (one APIRouter each, found by
routes.all_routers() and included below in sorted module order):
  routes/ask.py          POST /ask            {"question": "...", "k": 6}
  routes/hypothesize.py  POST /hypothesize    {"goal": "...", "n": 5}
  routes/library.py      GET  /corpus/stats   GET /corpus/search?q=...&k=10[&category=&year_from=
                         &year_to=] (fused retrieval order, no LLM calls)
  routes/research.py     GET  /domains        POST /research {"goal": "...", "rounds": 3, ...}
                         -> 202 {"job_id"}; runs on the research worker thread, one job at a
                         time in submission order;  GET /jobs   GET /jobs/{id}
                         POST /jobs/{id}/cancel  stops a queued or running job (202; 404 for
                         an unknown id, 409 once it has finished)
  routes/knowledge.py    GET  /ledger         GET /kg
  routes/reviews.py      POST /ledger/{entry_id}/review {"decision": "approved"|"rejected", ...}
                         records a human review in <data_dir>/reviews.jsonl;  GET /reviews
                         the latest review per entry and how many promoted entries await one
  routes/meta.py         GET  /log?n=20       recent run-log events as [{ts, event, summary}]
                         (no payloads)
The response bodies those routes build are plain functions (importable by the CLI) in
routes/_payload_claims.py and routes/_payload_runs.py. A route module reads the process state
below through this module at request time (`api._cop()`, `api.jobs_registry()`), so a new
route file needs no edit here.

With AISCI_API_TOKEN set, every route except /, /static/* and /livez answers 401 JSON unless the
request sends 'Authorization: Bearer <token>'; unset, the API is open and a warning is logged at
import (keep it on localhost then). The token check and the security headers are app
middleware, so they cover every included router.

Server start (the app's lifespan): the settings and the corpus files are checked first; a
configuration error is logged as one 'configuration error: ...' line and stops the server before
it accepts requests. Then the config line is logged and the Copilot build starts on a background
thread, so the corpus is indexed at start rather than on the first request; its stages
('loading corpus', 'chunking', 'loading models', 'full text', 'embedding', 'keyword index') are
kept in `_build` for /livez and /health, and 'ready in X s' (or the failure) is logged. The
start-up lines go to the 'uvicorn.error.aiscience' logger, so uvicorn prints them at INFO. The
lifespan does nothing when `_copilot` is already set, and a TestClient used without `with` never
runs it.

One Copilot per process: `_cop()` builds it under `_cop_lock` (about 30 s on the bundled corpus
with abstracts and stub models, 4 cores), and every request that arrives meanwhile waits for that build instead of
starting its own. A failed build is not cached: the requests
that waited on it get its error, its message is kept for /health, and the next request that
arrives afterwards tries again. Errors reach the client as JSON: a
configuration error names the setting, an unreachable model endpoint is a 503, anything else a
500 naming only the exception type (details go to the server log). Every response carries the
Content-Security-Policy and related headers and `X-Server-Started` (the epoch seconds at which
this module was imported; a client that sees it change knows the server restarted). FastAPI is
imported lazily-by-module so the CLI/core never require it. Jobs run in this process; their
records (not their results) are appended to <data_dir>/jobs.jsonl, so a restarted server lists
them (see jobs.py).

Importing the module reads .env (config.load_env_file: AISCI_ENV_FILE, else ./.env in the
working directory when it exists; variables already set win).
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import hmac
import logging
import os
import threading
import time
import urllib.parse
from pathlib import Path

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.concurrency import run_in_threadpool
    from starlette.datastructures import MutableHeaders
except ImportError as e:  # pragma: no cover
    raise SystemExit('FastAPI not installed: pip install -e ".[api]" to use the API.') from e

try:
    import httpx as _httpx
except ImportError:  # pragma: no cover - httpx comes with the [serve] extra
    _httpx = None

from . import config as _config
from .app import Copilot
from .app import Copilot as _CopilotClass   # the real class, whatever a test patches `Copilot` to
from .jobs import STORE_NAME as _JOBS_FILE
from .jobs import JobRegistry
from .knowledge.ingest import corpus_files

log = logging.getLogger(__name__)
# Start-up lines (configuration, index-build stages, ready): a child of uvicorn's own logger, so
# `uvicorn aiscience.api:app` prints them at INFO without any logging setup; it propagates to the
# root logger as well when uvicorn has not configured logging.
_startup_log = logging.getLogger("uvicorn.error.aiscience")
SERVER_STARTED = f"{time.time():.3f}"   # X-Server-Started on every response

# .env (AISCI_ENV_FILE, else ./.env when present) goes into os.environ now, before any Settings is
# built; the real environment wins, a named file that is missing or malformed stops the import,
# and the config line names the file.
_config.load_env_file()


@contextlib.asynccontextmanager
async def _lifespan(_app):
    _startup()
    yield


# The app serves the copilot (ask / hypothesize / library), the research program jobs, the
# hypothesis ledger and the knowledge graph (Phase 2 onward); the title is published in
# /openapi.json. /docs and /redoc are off: FastAPI's pages fetch their JS and CSS from a CDN.
app = FastAPI(title="AI-for-Science Platform API", version="0.0.1", docs_url=None, redoc_url=None,
              lifespan=_lifespan)
_copilot: Copilot | None = None
_cop_lock = threading.Lock()          # held for the whole build: one Copilot per process
_jobs: JobRegistry | None = None      # read through jobs_registry(), which creates it
_jobs_lock = threading.Lock()
# Research jobs queued, running or cancelling before POST /research answers 429.
MAX_PENDING_RESEARCH = 10

_WEB_DIR = Path(__file__).parent / "web"
if _WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="static")


class _BuildState:
    """The Copilot build as /health and `_cop()` see it: the background thread the lifespan or
    /health started (if any), why the last build failed (None while none has failed since the
    last attempt began), and how that failure reaches a request that waited on it (`failure`:
    status and JSON detail). `finished` counts the builds that have ended without a Copilot; it
    changes only under `_cop_lock`, so a request that saw it change while it waited knows a
    build it queued behind has failed.

    Progress of the current or last build: `stage` (None before any build; 'starting', then the
    stages Copilot.index reports: 'loading corpus', 'chunking', 'loading models', 'full text',
    'embedding', 'keyword index'; 'ready' or 'failed' at the end), `done` of `total` within that
    stage (0 of 0 when the stage has no count), and `started` (epoch seconds)."""

    def __init__(self):
        self.lock = threading.Lock()                 # guards `thread` and the progress fields
        self.thread: threading.Thread | None = None
        self.error: str | None = None
        self.failure: tuple[int, str] | None = None
        self.finished = 0
        self.stage: str | None = None
        self.done = 0
        self.total = 0
        self.started: float | None = None

    def begin(self) -> None:
        with self.lock:
            self.stage, self.done, self.total, self.started = "starting", 0, 0, time.time()

    def report(self, stage: str, done: int = 0, total: int = 0) -> None:
        with self.lock:
            self.stage, self.done, self.total = stage, int(done), int(total)

    def progress(self) -> dict:
        """{stage, done, total, elapsed_s}, the shape /livez and the 503 body carry."""
        with self.lock:
            started = self.started
            return {"stage": self.stage, "done": self.done, "total": self.total,
                    "elapsed_s": round(time.time() - started, 1) if started is not None else 0.0}


_build = _BuildState()


def _cop() -> Copilot:
    """The process's one Copilot, built on first use: by the build thread the lifespan starts at
    server start (or /health starts), else by the first request that needs it. Importing this
    module stays cheap; requests that need the Copilot while it is being built wait on
    `_cop_lock`. One instance matters, not only for cost: a research job keeps the Copilot it
    captured, so a second instance would serve a knowledge graph the job never writes, and each
    instance's save would overwrite the other's kg.json. A build that raises is not cached: a
    configuration error (ValueError) becomes a JSON 500 naming the setting; anything else
    propagates to the exception handlers below. Either way the message is kept for /health.

    Requests that waited on `_cop_lock` while that build failed do not each start a build of
    their own: they get the same answer as the request that ran it (the configuration-error
    500, a 503 for an unreachable model endpoint, else a 500 naming the exception type). A
    request that arrives after the failed build has finished builds again."""
    global _copilot
    cop = _copilot
    if cop is not None:
        return cop
    seen = _build.finished
    with _cop_lock:
        if _copilot is not None:
            return _copilot
        if _build.finished != seen and _build.failure is not None:
            status, detail = _build.failure
            raise HTTPException(status, detail)      # the build this request waited on failed
        _build.error = _build.failure = None
        _build.begin()
        try:
            _copilot = _new_copilot()
        except ValueError as e:
            _build.error = f"configuration error: {e}"
            _build.failure = (500, _build.error)
            raise HTTPException(500, _build.error) from e
        except Exception as e:
            _build.error = (f"the copilot could not be built ({type(e).__name__}); "
                            "see the server log")
            _build.failure = ((503, _unavailable_detail(e)) if _endpoint_failure(e)
                              else (500, _internal_detail(e)))
            raise
        finally:
            if _copilot is None:
                _build.finished += 1
                _build.report("failed")
        _build.report("ready")
        _startup_log.info("ready in %.1f s", time.time() - (_build.started or time.time()))
        return _copilot


def _new_copilot() -> Copilot:
    """Construct the Copilot and index the corpus, reporting each stage to `_build`. The real
    class (or a subclass) is built with auto_index=False and indexed with a progress callback;
    anything else patched in as `Copilot` (a test double, a factory) is called with no arguments
    and reports no stages."""
    cls = Copilot
    if not (isinstance(cls, type) and issubclass(cls, _CopilotClass)):
        return cls()
    cop = cls(auto_index=False)
    cop.index(progress=_progress_reporter(cop.settings))
    return cop


def _progress_reporter(settings):
    """The callback Copilot.index reports to: it records (stage, done, total) in `_build` and
    logs each new stage once."""
    def report(stage: str, done: int = 0, total: int = 0) -> None:
        new = stage != _build.stage
        _build.report(stage, done, total)
        if not new:
            return
        if stage == "chunking":
            cache = (f"; first start builds embeddings, later starts reuse the cache in "
                     f"{settings.data_dir}" if getattr(settings, "store", "memory") == "memory" else "")
            _startup_log.info("indexing %d papers%s", total, cache)
        elif stage == "embedding" and total:
            _startup_log.info("index build: embedding %d chunks", total)
        elif stage == "full text" and total:
            _startup_log.info("index build: full text for up to %d papers", total)
        else:
            _startup_log.info("index build: %s", stage)
    return report


def jobs_registry() -> JobRegistry:
    """The process's job registry (`_jobs`), created on first use if it is unset, with its store
    at <data_dir>/jobs.jsonl (the built Copilot's data_dir, else the settings'), so the job
    records of an earlier server process are listed again. Route modules call this at request
    time, so a test that replaces `api._jobs` is the registry they use. Settings that do not
    validate answer as the configuration-error 500 `_cop()` gives."""
    global _jobs
    reg = _jobs
    if reg is None:
        with _jobs_lock:
            if _jobs is None:
                cop = _copilot
                try:
                    data_dir = cop.settings.data_dir if cop is not None else _config.load().data_dir
                except ValueError as e:
                    raise HTTPException(500, f"configuration error: {e}") from e
                _jobs = JobRegistry(Path(data_dir) / _JOBS_FILE)
            reg = _jobs
    return reg


def _building() -> bool:
    t = _build.thread
    return _cop_lock.locked() or (t is not None and t.is_alive())


def _background_build() -> None:
    try:
        _cop()
    except Exception as e:  # noqa: BLE001 - recorded in _build.error; /health reports it
        detail = getattr(e, "detail", None) or f"{type(e).__name__}: {e}"
        # One ERROR line on the start-up logger (uvicorn prints it with its ERROR prefix, next to
        # the other start-up lines), then the traceback on the module logger.
        _startup_log.error("index build failed: %s", detail)
        log.error("copilot build failed: %s", detail, exc_info=not isinstance(e, HTTPException))


def _start_build() -> None:
    """Start the Copilot build on a daemon thread unless one is already running."""
    with _build.lock:
        t = _build.thread
        if t is not None and t.is_alive():
            return
        if not _cop_lock.locked():      # no build running: the 503 reports 'starting', not a stale stage
            _build.stage, _build.done, _build.total, _build.started = "starting", 0, 0, time.time()
        _build.thread = threading.Thread(target=_background_build, daemon=True, name="copilot-build")
        _build.thread.start()


def _startup() -> None:
    """The lifespan's start-up (see the module docstring). Raises the ValueError or OSError of
    a bad configuration or a missing corpus after logging it, which stops uvicorn before it
    accepts requests."""
    if _copilot is not None:
        return
    try:
        settings = _config.load()
        files = corpus_files(settings.corpus_path)
        if not files:
            raise FileNotFoundError(f"no corpus at {settings.corpus_path} (set AISCI_CORPUS to a "
                                    f"JSON file of papers, or a directory holding papers.json)")
    except (ValueError, OSError) as e:
        _startup_log.error("configuration error: %s", e)
        raise
    _startup_log.info("config: %s", settings.summary())
    _start_build()


# ---- errors and headers ----

def _endpoint_failure(exc: BaseException) -> bool:
    """True when `exc` (or what caused it) is a failed call to a model endpoint: an httpx
    error, a ConnectionError, or the embedder's RuntimeError ("AISCI_EMBED=api: ...")."""
    seen: set[int] = set()
    e: BaseException | None = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, ConnectionError) or (_httpx is not None and isinstance(e, _httpx.HTTPError)):
            return True
        e = e.__cause__ or e.__context__
    return str(exc).startswith("AISCI_EMBED=")


def _unavailable_detail(exc: BaseException) -> str:
    return f"a model endpoint is unavailable ({type(exc).__name__})"


def _internal_detail(exc: BaseException) -> str:
    return f"{type(exc).__name__}: internal error; see the server log"


def _unavailable(request: Request, exc: Exception) -> JSONResponse:
    log.error("%s %s: model endpoint unavailable: %s: %s", request.method, request.url.path,
              type(exc).__name__, exc)
    return JSONResponse({"detail": _unavailable_detail(exc)}, status_code=503)


def _internal(exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": _internal_detail(exc)}, status_code=500)


async def _on_runtime_error(request: Request, exc: Exception) -> JSONResponse:
    if _endpoint_failure(exc):
        return _unavailable(request, exc)
    log.error("%s %s failed", request.method, request.url.path, exc_info=exc)
    return _internal(exc)


async def _on_endpoint_error(request: Request, exc: Exception) -> JSONResponse:
    return _unavailable(request, exc)


async def _on_unhandled(request: Request, exc: Exception) -> JSONResponse:
    # Starlette re-raises after sending this response, so the server logs the traceback.
    return _internal(exc)


app.add_exception_handler(RuntimeError, _on_runtime_error)
app.add_exception_handler(ConnectionError, _on_endpoint_error)
if _httpx is not None:
    app.add_exception_handler(_httpx.HTTPError, _on_endpoint_error)
app.add_exception_handler(Exception, _on_unhandled)

# The page also carries the first four directives as a <meta> CSP (the fallback when the page is
# opened some other way); only a header can say frame-ancestors, and only a header covers /static.
SECURITY_HEADERS = {
    "content-security-policy": ("default-src 'self'; img-src 'self' data:; base-uri 'none'; "
                                "form-action 'self'; frame-ancestors 'none'"),
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}


class _SecurityHeaders:
    """ASGI middleware: set SECURITY_HEADERS and X-Server-Started on every HTTP response it
    passes through (the bare 500 of an unhandled exception is produced outside it and goes
    without)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for k, v in SECURITY_HEADERS.items():
                    headers[k] = v
                headers["x-server-started"] = SERVER_STARTED
            await send(message)

        await self.app(scope, receive, send_with_headers)


# ---- optional shared-token authentication ----

TOKEN_ENV = "AISCI_API_TOKEN"
_OPEN_PATHS = ("/", "/livez")          # plus /static/*: the page and its assets load without a token


def _api_token() -> str:
    """The shared API token, read at request time ('' = authentication off)."""
    return os.environ.get(TOKEN_ENV, "").strip()


def _bearer(scope) -> bytes:
    """The raw credential bytes of an 'Authorization: Bearer <token>' header (b'' if none).
    Kept as bytes: decoding would tie the comparison to one encoding of a non-ASCII token."""
    for name, value in scope.get("headers") or ():
        if name == b"authorization":
            scheme, _, cred = value.strip().partition(b" ")
            return cred.strip() if scheme.lower() == b"bearer" else b""
    return b""


def _token_matches(sent: bytes, token: str) -> bool:
    """Constant-time match of the sent bytes against the token as UTF-8 (curl, httpx) or, when
    the token has one, as Latin-1 (what a browser's fetch sends for a header value)."""
    candidates = [token.encode("utf-8")]
    try:
        latin = token.encode("latin-1")
    except UnicodeEncodeError:
        latin = None
    if latin is not None and latin != candidates[0]:
        candidates.append(latin)
    ok = False
    for want in candidates:                      # compare against every form; no early exit
        ok = hmac.compare_digest(sent, want) or ok
    return ok


def _is_open(scope) -> bool:
    path = scope.get("path", "")
    root = scope.get("root_path", "")
    if root and path.startswith(root):
        path = path[len(root):] or "/"
    return path in _OPEN_PATHS or path == "/static" or path.startswith("/static/")


class _TokenAuth:
    """ASGI middleware: when AISCI_API_TOKEN is set, every request except the page (/), its
    assets (/static/*) and /livez needs 'Authorization: Bearer <token>' (compared in constant
    time); anything else gets 401 JSON. When it is unset, every request passes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        token = _api_token() if scope["type"] == "http" else ""
        if not token or _is_open(scope) or _token_matches(_bearer(scope), token):
            await self.app(scope, receive, send)
            return
        response = JSONResponse({"detail": f"authentication required: send the {TOKEN_ENV} value "
                                           "as 'Authorization: Bearer <token>'"},
                                status_code=401, headers={"www-authenticate": "Bearer"})
        await response(scope, receive, send)


def _warn_if_unauthenticated() -> bool:
    """Log the one start-up warning when no token is set; True when it was logged."""
    if _api_token():
        return False
    log.warning("%s is not set: the API is unauthenticated; do not expose it beyond localhost",
                TOKEN_ENV)
    return True


_warn_if_unauthenticated()

# Added first, so _SecurityHeaders wraps it and a 401 carries the security headers too.
app.add_middleware(_TokenAuth)
app.add_middleware(_SecurityHeaders)


# ---- routes served here (the rest are in aiscience/routes/) ----

@app.get("/", include_in_schema=False)
def index():
    page = _WEB_DIR / "index.html"
    if not page.is_file():
        return JSONResponse({"error": "web UI not built"}, status_code=503)
    return FileResponse(str(page))


@app.get("/livez")
async def livez() -> dict:
    """Liveness for the container probe: answers at once and never touches the Copilot. It runs
    on the event loop, so it needs no threadpool thread (requests waiting on `_cop_lock` may
    hold all of them)."""
    ready = _copilot is not None
    body = {"ok": True, "ready": ready}
    if not ready and _building():
        body.update(_build.progress())
    return body


@app.get("/health")
async def health():
    """Readiness. While no Copilot exists, start its build in the background (once) and answer
    503 {"status": "indexing"} without waiting; if the last build failed and none is running,
    answer 500 with its message (a later request that needs the Copilot retries the build).
    That branch runs on the event loop and never calls `_cop()` (`_start_build` only takes
    `_build.lock` briefly); the ready body goes to a threadpool thread, because
    `_corpus_papers` can fall back to reading the corpus."""
    c = _copilot
    if c is None:
        if _build.error is not None and not _building():
            return JSONResponse({"ok": False, "status": "error", "detail": _build.error},
                                status_code=500)
        _start_build()
        return JSONResponse({"ok": False, "status": "indexing", **_build.progress()},
                            status_code=503)
    return await run_in_threadpool(_ready_body, c)


def _privacy(c: Copilot) -> dict:
    """What leaves the machine and which components run, read from the wired Copilot
    (not only the requested settings). `external` is true when any side sends data off-host:
    the LLM, the embedding endpoint (corpus text and every query) or a remote vector store
    (every chunk's text and vector). `verify` and `rerank` are the components that were built;
    `verify_requested` / `rerank_requested` are what the settings asked for (the reranker aliases
    'ce'/'bge' reported as 'cross-encoder'), so a fallback shows as a difference: e.g.
    AISCI_RERANK=cross-encoder without sentence-transformers runs the no-op reranker, and
    `rerank_error` names why (the exception type only)."""
    s = c.settings
    llm_ext = bool(s.external)
    embed_ext = bool(getattr(s, "embed_external", False))
    store_ext = bool(getattr(s, "store_external", False))
    reranker = getattr(c, "reranker", None)
    load_error = str(getattr(reranker, "load_error", "") or "")
    return {"external": llm_ext or embed_ext or store_ext,
            "llm_external": llm_ext, "embed_external": embed_ext, "store_external": store_ext,
            "llm": s.llm, "embed": getattr(c.embedder, "name", s.embed),
            "verify": getattr(c.verifier, "name", ""), "verify_requested": s.verify,
            "rerank": getattr(reranker, "name", "none"),
            "rerank_requested": _config._canonical_rerank(s.rerank),
            "rerank_error": load_error.split(":", 1)[0] if load_error else "",
            "sim": s.sim}


def _ready_body(c: Copilot) -> dict:
    # effective_summary(show_urls=False): the components that were built, no endpoint URLs, and
    # the corpus (and any env file) by file name only; the data directory and corpus also by
    # name only. `endpoints` names only local endpoints (see _endpoints).
    s = c.settings
    return {"ok": True, "chunks": c.store.size, "config": c.effective_summary(show_urls=False),
            "corpus": {"papers": len(_corpus_papers(c)), "chunks": c.store.size,
                       "source": Path(s.corpus_path).name, "titles_only": titles_only(c)},
            "data_dir": Path(s.data_dir).name,
            "privacy": _privacy(c), "endpoints": _endpoints(s)}


# ---- model-endpoint reachability (/health `endpoints`) ----

ENDPOINT_TIMEOUT = 2.0      # seconds per probe
ENDPOINT_TTL = 30.0         # seconds a probe result is reused
_endpoint_cache: dict[str, tuple[float, dict]] = {}
_endpoint_lock = threading.Lock()


def _public_url(url: str) -> str:
    """`url` as scheme://host[:port]/path: any user:password@ part, query and fragment removed,
    so /health never shows a credential and the probe never sends one (httpx would turn userinfo
    into a Basic auth header). A URL with none of those parts comes back unchanged; one that
    does not parse gives '' (not probed)."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return ""
    host = parts.netloc.rpartition("@")[2]
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


def _local_endpoints(s) -> dict[str, str]:
    """{'llm'|'embed': base URL, credentials removed (_public_url)} for the model endpoints worth
    probing: a non-stub LLM and the api embedder, each only when it is NOT external (probing an
    external provider would send traffic, and possibly a key, off the machine)."""
    out = {}
    llm = getattr(s, "llm", "stub")
    if llm != "stub" and not getattr(s, "external", True) and getattr(s, "llm_base_url", ""):
        out["llm"] = _public_url(s.llm_base_url)
    if (getattr(s, "embed", "stub") == "api" and not getattr(s, "embed_external", True)
            and getattr(s, "embed_base_url", "")):
        out["embed"] = _public_url(s.embed_base_url)
    return {name: url for name, url in out.items() if url}


def _probe_endpoint(url: str) -> dict:
    """GET <url>/models once (ENDPOINT_TIMEOUT, no credentials): reachable when any HTTP answer
    comes back (a 4xx/5xx sets `error` to 'HTTP <code>'); a connection failure or timeout is
    unreachable with the exception type as `error`. Never raises."""
    if _httpx is None:
        return {"url": url, "reachable": False, "error": "httpx is not installed"}
    try:
        r = _httpx.get(url.rstrip("/") + "/models", timeout=ENDPOINT_TIMEOUT)
    except Exception as e:  # noqa: BLE001 - any failure is "unreachable", never an error response
        return {"url": url, "reachable": False, "error": type(e).__name__}
    return {"url": url, "reachable": True,
            "error": "" if r.status_code < 400 else f"HTTP {r.status_code}"}


def _endpoints(s) -> dict:
    """{'llm'|'embed': {url, reachable, error}} for the local model endpoints (_local_endpoints),
    each probed at most once per ENDPOINT_TTL; distinct URLs are probed in parallel. {} for the
    stub models and for external providers."""
    targets = _local_endpoints(s)
    if not targets:
        return {}
    now = time.monotonic()
    results: dict[str, dict] = {}
    with _endpoint_lock:
        for url in set(targets.values()):
            hit = _endpoint_cache.get(url)
            if hit is not None and now - hit[0] < ENDPOINT_TTL:
                results[url] = hit[1]
    stale = sorted(set(targets.values()) - set(results))
    if stale:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(stale)) as ex:
            fresh = dict(zip(stale, ex.map(_probe_endpoint, stale)))
        with _endpoint_lock:
            for url, r in fresh.items():
                _endpoint_cache[url] = (time.monotonic(), r)
        results.update(fresh)
    return {name: dict(results[url]) for name, url in targets.items()}


# ---- the route modules ----
# Every router routes.all_routers() discovers is included here, in sorted module order. The
# token check, the security headers and the exception handlers above belong to the app, so
# they cover these routes exactly as they cover the ones defined in this file.
from . import routes as _routes  # noqa: E402


def _include_routers() -> None:
    for router in _routes.all_routers():
        app.include_router(router)


_include_routers()

# The names the route modules define, kept importable from here (tests, older callers).
from .routes._payload_claims import (LESSON_ITEMS, _entry_claim, _entry_dict,  # noqa: E402,F401
                                     _entry_domain, _ledger_counts, _lessons_items, _names)
from .routes._payload_runs import _domain_registry, _program_result_dict  # noqa: E402,F401
from .routes.ask import AskReq, Text, _not_blank, ask  # noqa: E402,F401
from .routes.hypothesize import HypReq, hypothesize  # noqa: E402,F401
from .routes.knowledge import kg, ledger  # noqa: E402,F401
from .routes.library import (_category_labels, _corpus_papers, _corpus_stats, titles_only,  # noqa: E402,F401
                             _humanise, corpus_search, corpus_stats)
from .routes.research import ResearchReq, domains, job, jobs, research  # noqa: E402,F401
