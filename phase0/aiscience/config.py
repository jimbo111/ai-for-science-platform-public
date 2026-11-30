"""Runtime configuration via environment variables.

Defaults make the system run **keyless and offline** (stub providers, in-memory
store). Two ways to upgrade quality, both opt-in:

  1. SELF-HOSTED (keeps data in your environment — recommended):
        AISCI_LLM=ollama | vllm | custom   (any OpenAI-compatible /v1 you host: Ollama/vLLM/SGLang)
        AISCI_EMBED=ollama | api   (OpenAI-compatible /v1/embeddings, e.g. Ollama nomic-embed-text)
        or AISCI_EMBED=sentence   (SPECTER2/BGE via sentence-transformers)
     ollama, vllm, custom and embed=api use httpx: pip install -e ".[serve]"
  2. EXTERNAL LLM (optional convenience — ⚠️ SENDS YOUR DATA TO A THIRD PARTY):
        AISCI_LLM=openai|anthropic|openrouter|groq|together|deepseek   + AISCI_LLM_API_KEY=...

Provider presets fill in base_url + a default model; override with AISCI_LLM_BASE_URL /
AISCI_LLM_MODEL (a value passed to Settings() wins over both). `custom` lets you point anywhere.

Every closed-set selector validates and every numeric/boolean value must parse: a typo raises
ValueError at start-up instead of silently changing what runs. Blank means "use the default".
AISCI_LLM_BASE_URL and AISCI_EMBED_BASE_URL (when used) must carry a scheme ('http://...').

Settings reads os.environ only. `load_env_file()` copies a .env file into os.environ (the file
named by AISCI_ENV_FILE, else ./.env in the working directory when it exists); a variable already
set in the real environment wins. Importing this module or building Settings never reads a file.

Where data goes. An endpoint is LOCAL when its host is empty, 'localhost' / '*.localhost',
'host.docker.internal', a loopback / RFC1918-private / link-local IP (a 6to4 address is judged by
its embedded IPv4; Teredo is always external), or matches AISCI_LOCAL_HOSTS. Every other host,
including a compose service name like 'ollama', is EXTERNAL. Settings never checks the API key;
build_llm requires AISCI_LLM_API_KEY whenever the LLM endpoint is external, which includes a
self-hosted preset (ollama/vllm/custom) pointed at a hostname not in AISCI_LOCAL_HOSTS.

  AISCI_DEBUG          1/true/yes/on: the CLI re-raises errors it would print as one line (read in cli.py)
  AISCI_API_TOKEN      shared Bearer token for the HTTP API (blank = unauthenticated; read in api.py)
  AISCI_ENV_FILE       .env file for load_env_file() (default ./.env when present; a missing file raises)
  AISCI_LLM            stub | ollama | vllm | custom | openai | anthropic | openrouter | groq | together |
                       deepseek   (ollama = local Ollama at :11434 with qwen2.5:3b-instruct;
                       qwen2.5:3b-instruct is distributed under the Qwen Research License
                       (non-commercial); choose a differently licensed model for commercial use)
  AISCI_LLM_MODEL      override the preset's default model
  AISCI_LLM_BASE_URL   override the preset's base url
  AISCI_LLM_API_KEY    needed whenever the LLM endpoint is external (see above); unused otherwise
  AISCI_LLM_SEED       LLM sampler seed for reproducible answers (default 0; -1 = provider default)
  AISCI_LOCAL_HOSTS    comma-separated hosts to treat as local, e.g. "ollama,qdrant": an exact name,
                       a '.suffix' (".svc.cluster.local"), or an IP network ("100.64.0.0/10")
  AISCI_EMBED          stub | sentence | api | ollama   (ollama = an alias of api, stored as 'api')
  AISCI_EMBED_MODEL    embedding model; read twice with different defaults:
                       allenai/specter2_base for sentence, nomic-embed-text for api
  AISCI_EMBED_BASE_URL embed=api endpoint (default http://localhost:11434/v1, local Ollama; blank =
                       the default)
  AISCI_EMBED_API_KEY  embed=api key (only for an external embedding provider)
  AISCI_EMBED_DIM      stub embedder dimension (default 256, >= 1)
  AISCI_STORE          memory | qdrant
  AISCI_QDRANT_URL     default http://localhost:6333. ':memory:' = in-process; a value with '://'
                       or host:port = server; anything else = a local path (see qdrant_target)
  AISCI_RERANK         none | cross-encoder | ce | bge   (ce/bge = aliases of cross-encoder)
  AISCI_RERANK_MODEL   default BAAI/bge-reranker-v2-m3 (needs sentence-transformers, torch>=2.4).
                       Measured in architecture/26 (2026-11-22): it lowered probe top-1 and cost
                       about 16 s per query on CPU
  AISCI_REFINE_ROUNDS  iterative self-feedback claim-repair rounds (0=off; real generator only)
  AISCI_FINAL_SORT     relevance | blend   (order of the final retrieved hits; an experiment switch).
                       relevance (default) = selection RCS relevance, then rerank, IDF coverage, fused
                       score; blend = AISCI_SORT_ALPHA * min-max fused (or reranker) score +
                       (1 - alpha) * relevance / 10. Blank = relevance
  AISCI_SORT_ALPHA     weight of the fused/reranker term for AISCI_FINAL_SORT=blend (default 0.5, in [0, 1])
  AISCI_VERIFY         stub | llm | nli   (claim fact-checker; llm needs a non-stub AISCI_LLM)
  AISCI_VERIFY_MODEL   NLI cross-encoder for verify=nli (default cross-encoder/nli-deberta-v3-small)
  AISCI_FULLTEXT       index paper BODIES (arXiv PDF): 1/true/yes/on or blank/0/false/no/off
  AISCI_FULLTEXT_LIMIT arXiv papers to attempt per index run (default 50; 0 = all, a batch job)
  AISCI_FULLTEXT_SLEEP seconds between PDF downloads (default 8, >= 0)
  AISCI_CORPUS         default <repository>/papers/papers.json, an absolute path found from this
                       package's location; a relative value is read against the working directory.
                       The logical name resolves to the papers-NNNN.json shards beside it
  AISCI_DATA_DIR       default ./.aiscience
  AISCI_MAX_CONCURRENT default 8
  AISCI_SIM            stub | rdkit | shape | vina | lwe   (Phase-1 in-silico oracle; shape/vina/lwe = expensive)
  AISCI_SIM_LANDSCAPE  random | structured | multimodal   (stub oracle; structured = feature-smooth)
  AISCI_VINA_RECEPTOR  path to a prepared receptor .pdbqt (required for AISCI_SIM=vina)
  AISCI_VINA_CENTER    docking-box center "x,y,z" on the binding pocket (REQUIRED for vina; no default)
  AISCI_VINA_BOX_SIZE  docking-box size "x,y,z", every side > 0 (default 20,20,20)
  AISCI_VINA_EXHAUSTIVENESS  Vina search effort (default 8)
  AISCI_SIM_LOGP_TARGET  target logP for the rdkit `logp` objective (default 2.5)
  AISCI_DISCOVER_OBJECTIVE  default objective for `discover` ("" = the simulator's default)
  AISCI_SURROGATE      independent | gp | ensemble   (Phase-1 belief: per-candidate | generalizing GP |
                       query-by-committee GP ensemble; gp and ensemble both generalize)
  AISCI_GENERATE       none | mutate | llm  (Phase-1 candidate proposal: rank-only | mutation | LLM-proposed)
  AISCI_SCREEN_FACTOR  int >=1  (over-generate this x, surrogate-screen to the acquisition-top; >1 needs SURROGATE=gp)
  AISCI_BATCH_DIVERSITY  float >=0  (q-batch local penalization: spread each batch across distinct regions; needs gp)
  AISCI_SEED_SIZE      int >=0  (pool-based AL: seed N then acquire top-UCB untested; 0=test the whole pool)
  AISCI_FIDELITY       "" | low | high   (screen fidelity for multi-fidelity oracles; "" = oracle default)
  AISCI_CONFIRM_FIDELITY  "" | low | high   (re-test the leaders at this fidelity)
  AISCI_CONFIRM_TOP    int >=0  (how many leaders to confirm; 0 = none)
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "papers" / "papers.json"
_OLLAMA_URL = "http://localhost:11434/v1"      # local Ollama: the ollama preset and the embed=api default

# provider -> (base_url, default_model, external?)  external == data leaves your environment
PROVIDERS: dict[str, tuple[str, str, bool]] = {
    "ollama":     (_OLLAMA_URL,                       "qwen2.5:3b-instruct",      False),
    "vllm":       ("http://localhost:8000/v1",        "Qwen/Qwen3-32B",            False),
    "custom":     ("http://localhost:8000/v1",        "local-model",              False),
    "openai":     ("https://api.openai.com/v1",        "gpt-4o-mini",              True),
    "anthropic":  ("https://api.anthropic.com/v1",     "claude-sonnet-4-6",        True),
    "openrouter": ("https://openrouter.ai/api/v1",     "qwen/qwen3-32b",           True),
    "groq":       ("https://api.groq.com/openai/v1",   "llama-3.3-70b-versatile",  True),
    "together":   ("https://api.together.xyz/v1",      "Qwen/Qwen3-32B",           True),
    "deepseek":   ("https://api.deepseek.com/v1",      "deepseek-chat",            True),
}


# closed-set selectors validated in __post_init__; every default is a member,
# so a typo raises instead of silently falling back to the keyless stub / default engine.
_SELECTORS: dict[str, set[str]] = {
    "verify": {"stub", "llm", "nli"},
    "sim": {"stub", "rdkit", "shape", "vina", "lwe"},
    # 'ollama' is an alias of 'api' (normalised in __post_init__; the api defaults are local Ollama)
    "embed": {"stub", "sentence", "api", "ollama"},
    "store": {"memory", "qdrant"},
    "surrogate": {"independent", "gp", "ensemble"},
    "generate": {"none", "mutate", "llm"},
    "sim_landscape": {"random", "structured", "multimodal"},
    "fidelity": {"", "low", "high"},
    "confirm_fidelity": {"", "low", "high"},
    # reranker selector: a typo (e.g. 'crossencoder') would otherwise fall through to NoOp and run
    # without the reranker the operator asked for. Raise instead. 'ce'/'bge' are
    # aliases of 'cross-encoder'.
    "rerank": {"none", "cross-encoder", "ce", "bge"},
    # order of the final retrieved hits (Retriever._retrieve): 'relevance' is the shipped sort,
    # 'blend' an opt-in convex blend of the fused (or reranker) score and the RCS relevance
    "final_sort": {"relevance", "blend"},
}


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _env_floats(key: str, default, *, n: int | None = None):
    """Parse a comma-separated float tuple ("x,y,z") from env. Unset or blank -> `default`.
    Used for the Vina docking-box center/size. A set, non-blank value that has a non-numeric field,
    a NON-FINITE value (nan/inf), or the wrong arity when `n` is given raises ValueError naming the
    variable: falling back would silently dock in the wrong box (the box-size default is a valid
    20 A cube, so no downstream guard would notice)."""
    raw = os.environ.get(key, "")
    if not raw.strip():
        return default
    what = f"{n} comma-separated numbers" if n is not None else "comma-separated list of numbers"
    try:
        vals = tuple(float(x) for x in raw.split(","))
    except ValueError:
        raise ValueError(f"{key}={raw!r} is not a valid {what}.") from None
    if not all(math.isfinite(v) for v in vals) or (n is not None and len(vals) != n):
        raise ValueError(f"{key}={raw!r} is not a valid {what}.")
    return vals


def _env_int(key: str, default: int) -> int:
    """Parse an int from env. Unset or blank -> `default`; any other unparseable value raises
    ValueError naming the variable (a typo must not silently change what runs)."""
    raw = os.environ.get(key, "")
    if not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{key}={raw!r} is not a valid integer.") from None


def _env_float(key: str, default: float) -> float:
    """Parse a finite float from env. Unset or blank -> `default`; an unparseable or non-finite
    (nan/inf) value raises ValueError naming the variable. Scalar sibling of _env_floats — used
    for single-value knobs (sim_logp_target, batch_diversity, fulltext_sleep)."""
    raw = os.environ.get(key, "")
    if not raw.strip():
        return default
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"{key}={raw!r} is not a valid number.") from None
    if not math.isfinite(v):
        raise ValueError(f"{key}={raw!r} is not a valid number (must be finite).")
    return v


def env_final_sort() -> str:
    """AISCI_FINAL_SORT as set; unset or blank -> 'relevance'. Validated by `check_final_sort`."""
    raw = _env("AISCI_FINAL_SORT")
    return raw if raw.strip() else "relevance"


def env_sort_alpha() -> float:
    """AISCI_SORT_ALPHA as a finite float; unset or blank -> 0.5. Range-checked by `check_final_sort`."""
    return _env_float("AISCI_SORT_ALPHA", 0.5)


def check_final_sort(mode: str, alpha: float) -> tuple[str, float]:
    """Validate a final-sort mode and blend weight; return them (alpha as float). An unknown mode
    or an alpha outside [0, 1] (or NaN) raises ValueError naming the variable. Shared by Settings
    and Retriever so both accept exactly the same values."""
    allowed = _SELECTORS["final_sort"]
    if mode not in allowed:
        raise ValueError(f"unknown AISCI_FINAL_SORT={mode!r}; choose one of {sorted(allowed)} "
                         f"(a typo must not silently swap the engine).")
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        raise ValueError(f"AISCI_SORT_ALPHA={alpha!r} is not a valid number.") from None
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"AISCI_SORT_ALPHA={alpha} is out of range (must be in [0, 1]).")
    return mode, a


_BOOL_ON = ("1", "true", "yes", "on")
_BOOL_OFF = ("", "0", "false", "no", "off")


def _env_bool(key: str, default: bool = False) -> bool:
    """Parse a boolean from env. Unset -> `default`; on = 1/true/yes/on, off = blank/0/false/no/off
    (case-insensitive, stripped). Any other value raises ValueError naming the accepted tokens, so
    'ture' or 'disable' does not silently pick a side."""
    if key not in os.environ:
        return default
    raw = os.environ[key]
    tok = raw.strip().lower()
    if tok in _BOOL_ON:
        return True
    if tok in _BOOL_OFF:
        return False
    raise ValueError(f"{key}={raw!r} is not a valid boolean; use one of "
                     f"{', '.join(_BOOL_ON)} (on) or {', '.join(t for t in _BOOL_OFF if t)} or blank (off).")


# Hostnames that are local by definition (RFC 6761 'localhost' and its subdomains; Docker Desktop's
# alias for the host machine). Every other hostname is external unless AISCI_LOCAL_HOSTS names it.
_ALWAYS_LOCAL_HOSTS = ("localhost", "host.docker.internal")


def _local_ip(ip) -> bool:
    return ip.is_loopback or ip.is_private or ip.is_link_local


def _in_local_allowlist(host: str, ip) -> bool:
    """True when `host` matches an AISCI_LOCAL_HOSTS entry (read at call time). Entries are
    comma-separated and case-insensitive: '.suffix' matches any host ending in it, an entry that
    parses as an IP network (e.g. 100.64.0.0/10) matches IP literals inside it, anything else
    must equal the host exactly."""
    import ipaddress
    for entry in os.environ.get("AISCI_LOCAL_HOSTS", "").split(","):
        e = entry.strip().lower().rstrip(".")
        if not e:
            continue
        if e.startswith("."):
            if host.endswith(e):
                return True
            continue
        try:
            net = ipaddress.ip_network(e, strict=False)
        except ValueError:
            if host == e:
                return True
            continue
        if ip is not None and ip.version == net.version and ip in net:
            return True
    return False


def _host_is_external(url: str) -> bool:
    """True when `url`'s host is NOT local — i.e. data would leave the environment. Parses the host
    EXACTLY: empty url -> local (nothing egresses); 'localhost' (also with a trailing dot or as a
    '*.localhost' subdomain), 'host.docker.internal', loopback / RFC1918-private / link-local IPs
    and anything listed in AISCI_LOCAL_HOSTS -> local. A 6to4 IPv6 address (2002::/16) is judged by
    its embedded IPv4; a Teredo address is always external (it tunnels to a public relay). A
    scheme-less URL (no parseable host), a public IP, or any other hostname -> external
    (conservative: over-warn rather than leak silently). Single-label names such as a compose
    service ('ollama') are external unless listed in AISCI_LOCAL_HOSTS."""
    import ipaddress
    from urllib.parse import urlsplit
    raw = (url or "").strip()
    if not raw:
        return False
    try:
        host = (urlsplit(raw).hostname or "").lower()
    except ValueError:                                   # e.g. an unbalanced '[' in the netloc
        return True
    if host.endswith("."):
        host = host[:-1]
    if not host:
        return True
    if host in _ALWAYS_LOCAL_HOSTS or host.endswith(".localhost"):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if _in_local_allowlist(host, ip):
        return False
    if ip is None:
        return True
    if ip.version == 6:
        if ip.teredo is not None:
            return True
        embedded = ip.sixtofour or ip.ipv4_mapped
        if embedded is not None:
            return not _local_ip(embedded)
    return not _local_ip(ip)


def _require_scheme(var: str, url: str) -> None:
    """Raise when a base URL has no '://' (e.g. 'localhost:11434/v1'): httpx cannot use it, and
    the host check would otherwise report it as an EXTERNAL endpoint needing an API key."""
    if "://" not in url:
        raise ValueError(f"{var} needs a scheme, e.g. http://localhost:11434/v1 (got {url!r})")


# The .env file load_env_file() applied (resolved path), or None. Settings.summary() names it.
ENV_FILE: Path | None = None

_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _parse_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE pairs of a .env file. Blank lines and lines starting with '#' are skipped; a
    leading 'export ' is allowed; the line splits on its first '='. A value in matching single or
    double quotes is taken verbatim (only a comment may follow the closing quote); an unquoted value
    ends at the first whitespace followed by '#'. The file is read as UTF-8 (a leading BOM is
    dropped). Any other line, or a file that is not UTF-8, raises ValueError naming the file (and
    the line number); the content itself is not echoed: it may hold a key."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not UTF-8 text") from None
    out: dict[str, str] = {}
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export ") or s.startswith("export\t"):
            s = s[len("export"):].lstrip()
        key, sep, val = s.partition("=")
        key = key.strip()
        if not sep or not _ENV_KEY.fullmatch(key):
            raise ValueError(f"{path} line {n}: expected KEY=VALUE (a variable name, '=', a value)")
        val = val.strip()
        if val[:1] in ("'", '"'):
            end = val.find(val[0], 1)
            rest = val[end + 1:].strip() if end > 0 else ""
            if end < 0 or (rest and not rest.startswith("#")):
                raise ValueError(f"{path} line {n}: the quoted value of {key} is not closed, or text "
                                 f"other than a comment follows its closing quote")
            val = val[1:end]
        else:
            m = re.search(r"\s#", val)
            if m:
                val = val[:m.start()].rstrip()
        out[key] = val
    return out


def load_env_file(path: str | Path | None = None) -> Path | None:
    """Copy a .env file into os.environ and return its resolved path (None when there is none).

    The file is `path` when given, else the one AISCI_ENV_FILE names, else ./.env in the current
    working directory if it exists. A named file (argument or AISCI_ENV_FILE) that does not exist
    raises ValueError. The whole file is parsed (see _parse_env_file) before anything is applied,
    and values go in with os.environ.setdefault: a variable already set in the real environment
    wins. The path is kept in ENV_FILE so Settings.summary() can name it; when there is no file,
    ENV_FILE is reset to None, so summary() never names a file an earlier call loaded. Nothing
    calls this on import or from Settings; an entry point calls it once, before building Settings."""
    global ENV_FILE
    if path is None:
        raw = os.environ.get("AISCI_ENV_FILE", "").strip()
        if raw:
            path = Path(raw).expanduser()
            if not path.is_file():
                raise ValueError(f"AISCI_ENV_FILE={raw!r}: no such file")
        else:
            path = Path(".env")
            if not path.is_file():
                ENV_FILE = None
                return None
    else:
        path = Path(path).expanduser()
        if not path.is_file():
            raise ValueError(f"env file {str(path)!r}: no such file")
    values = _parse_env_file(path)
    for key, val in values.items():
        os.environ.setdefault(key, val)
    ENV_FILE = path.resolve()
    return ENV_FILE


def qdrant_target(url: str) -> tuple[str, str]:
    """Classify AISCI_QDRANT_URL: ('memory', '') for ':memory:' / 'memory'; ('server', url) for a
    value containing '://' or of the form host:port; otherwise ('path', <absolute path>) after
    expanding '~'. So 'qdrant_data', '../q' and 'data/q' are paths; a server needs a scheme or a
    port ('qdrant' alone is a path)."""
    u = (url or "").strip()
    if u in (":memory:", "memory"):
        return ("memory", "")
    if "://" in u or re.fullmatch(r"[\w.-]+:\d+", u):
        return ("server", u)
    return ("path", os.path.abspath(os.path.expanduser(u)))


@dataclass
class Settings:
    llm: str = field(default_factory=lambda: _env("AISCI_LLM", "stub"))
    embed: str = field(default_factory=lambda: _env("AISCI_EMBED", "stub"))
    store: str = field(default_factory=lambda: _env("AISCI_STORE", "memory"))

    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = field(default_factory=lambda: _env("AISCI_LLM_API_KEY"))
    external: bool = False
    # reproducibility: pin the LLM sampler seed so the same question yields the same answer
    # (auditable, non-flaky). Default 0 = reproducible; set AISCI_LLM_SEED=-1 to disable.
    llm_seed: int = field(default_factory=lambda: _env_int("AISCI_LLM_SEED", 0))

    embed_model: str = field(default_factory=lambda: _env("AISCI_EMBED_MODEL", "allenai/specter2_base"))
    # embed=api (OpenAI-compatible /v1/embeddings): local Ollama by default (no key), or external
    embed_base_url: str = field(default_factory=lambda: _env("AISCI_EMBED_BASE_URL"))   # blank -> local Ollama
    embed_api_key: str = field(default_factory=lambda: _env("AISCI_EMBED_API_KEY", ""))
    embed_model_api: str = field(default_factory=lambda: _env("AISCI_EMBED_MODEL", "nomic-embed-text"))
    qdrant_url: str = field(default_factory=lambda: _env("AISCI_QDRANT_URL", "http://localhost:6333"))

    # full text: index paper bodies from arXiv PDFs, not only abstracts.
    # Strict boolean tokens (_env_bool): 1/true/yes/on enable, blank/0/false/no/off disable, any
    # other value raises (a falsy-token blocklist would read 'off' as on and 'ture' as off).
    fulltext: bool = field(default_factory=lambda: _env_bool("AISCI_FULLTEXT", False))
    # papers to ATTEMPT per index run (default 50; 0 = every arXiv paper, a multi-day batch job at
    # the default pacing) and seconds to wait between PDF downloads (arXiv locks out fast clients)
    fulltext_limit: int = field(default_factory=lambda: _env_int("AISCI_FULLTEXT_LIMIT", 50))
    fulltext_sleep: float = field(default_factory=lambda: _env_float("AISCI_FULLTEXT_SLEEP", 8.0))

    corpus_path: Path = field(default_factory=lambda: Path(_env("AISCI_CORPUS", str(_DEFAULT_CORPUS))))
    data_dir: Path = field(default_factory=lambda: Path(_env("AISCI_DATA_DIR", ".aiscience")))

    embed_dim: int = field(default_factory=lambda: _env_int("AISCI_EMBED_DIM", 256))
    max_concurrent: int = field(default_factory=lambda: _env_int("AISCI_MAX_CONCURRENT", 8))

    # cross-encoder reranker (architecture 03 §1). Measured in architecture/26 (2026-11-22, on the
    # corpus as it then stood, 67,713 papers): all three cross-encoders tried lowered probe top-1, and
    # the default model cost about 16 s per query on 4 CPU cores; do not enable it on CPU. Default
    # 'none' = no rerank.
    rerank: str = field(default_factory=lambda: _env("AISCI_RERANK", "none"))   # none | cross-encoder | ce | bge
    rerank_model: str = field(default_factory=lambda: _env("AISCI_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"))
    # iterative self-feedback / claim-repair rounds (OpenScholar, architecture 03 §1/§3); 0 = off.
    # No-op for the extractive stub (never fabricates) — only engages a real generator.
    refine_rounds: int = field(default_factory=lambda: _env_int("AISCI_REFINE_ROUNDS", 0))
    # final order of the retrieved hits (see check_final_sort / Retriever). 'relevance' is the
    # shipped sort; 'blend' is an opt-in experiment weighting the fused score by sort_alpha.
    final_sort: str = field(default_factory=env_final_sort)               # relevance | blend
    sort_alpha: float = field(default_factory=env_sort_alpha)             # [0, 1], blend only

    # claim-level fact-checker (the meaning-based trust layer)
    verify: str = field(default_factory=lambda: _env("AISCI_VERIFY", "stub"))   # stub | llm | nli
    verify_model: str = field(default_factory=lambda: _env("AISCI_VERIFY_MODEL",
                                                           "cross-encoder/nli-deberta-v3-small"))

    # Phase 1 — discovery loop (in-silico oracle)
    sim: str = field(default_factory=lambda: _env("AISCI_SIM", "stub"))                # stub | rdkit | shape | vina | lwe
    sim_logp_target: float = field(default_factory=lambda: _env_float("AISCI_SIM_LOGP_TARGET", 2.5))
    sim_landscape: str = field(default_factory=lambda: _env("AISCI_SIM_LANDSCAPE", "random"))  # random | structured | multimodal
    vina_receptor: str = field(default_factory=lambda: _env("AISCI_VINA_RECEPTOR", ""))        # path to receptor .pdbqt
    vina_center: tuple | None = field(default_factory=lambda: _env_floats("AISCI_VINA_CENTER", None, n=3))   # docking-box center "x,y,z" on the pocket (required for vina)
    vina_box_size: tuple = field(default_factory=lambda: _env_floats("AISCI_VINA_BOX_SIZE", (20.0, 20.0, 20.0), n=3))  # docking-box size
    vina_exhaustiveness: int = field(default_factory=lambda: _env_int("AISCI_VINA_EXHAUSTIVENESS", 8))          # Vina search effort
    discover_objective: str = field(default_factory=lambda: _env("AISCI_DISCOVER_OBJECTIVE", ""))
    surrogate: str = field(default_factory=lambda: _env("AISCI_SURROGATE", "independent"))  # independent | gp | ensemble
    generate: str = field(default_factory=lambda: _env("AISCI_GENERATE", "none"))           # none | mutate | llm
    screen_factor: int = field(default_factory=lambda: _env_int("AISCI_SCREEN_FACTOR", 1))  # surrogate-screen generation
    batch_diversity: float = field(default_factory=lambda: _env_float("AISCI_BATCH_DIVERSITY", 0.0))  # q-batch local penalization
    fidelity: str = field(default_factory=lambda: _env("AISCI_FIDELITY", ""))                # ""|low|high screen fidelity
    confirm_fidelity: str = field(default_factory=lambda: _env("AISCI_CONFIRM_FIDELITY", ""))  # confirm leaders at this
    confirm_top: int = field(default_factory=lambda: _env_int("AISCI_CONFIRM_TOP", 0))    # # leaders to confirm
    seed_size: int = field(default_factory=lambda: _env_int("AISCI_SEED_SIZE", 0))        # pool-AL: seed N, then acquire (0=test-all)

    def __post_init__(self) -> None:
        if self.llm == "stub":
            # the stub never leaves the process: a caller-supplied URL/model/external flag is moot
            self.llm_base_url, self.llm_model, self.external = "", "", False
        else:
            if self.llm not in PROVIDERS:                 # don't silently fall back to localhost/keyless
                raise ValueError(
                    f"unknown AISCI_LLM={self.llm!r}; choose one of {sorted(PROVIDERS)} or 'stub'. "
                    f"(Use 'custom' + AISCI_LLM_BASE_URL to point anywhere — a typo must not disable "
                    f"the external/key privacy gate.)")
            base, model, preset_external = PROVIDERS[self.llm]
            # precedence: constructor argument > env > preset; a blank (or whitespace-only) value
            # takes the next one, and the URL is stored stripped
            self.llm_base_url = ((self.llm_base_url or "").strip()
                                 or _env("AISCI_LLM_BASE_URL").strip() or base)
            self.llm_model = self.llm_model or _env("AISCI_LLM_MODEL") or model
            # a URL without a scheme has no parseable host: say so, instead of letting the host
            # check call it EXTERNAL and build_llm ask for an API key the operator does not need
            _require_scheme("AISCI_LLM_BASE_URL", self.llm_base_url)
            # Always recomputed: a preset marked external stays external; a self-hosted preset
            # (ollama/vllm/custom) pointed at a non-local host ALSO egresses — flip it so
            # `summary()` warns and build_llm's key gate holds, instead of mislabeling `custom` ->
            # api.example.com as "self-hosted". A caller-supplied external=False cannot hide an
            # external host.
            self.external = preset_external or _host_is_external(self.llm_base_url)
        # AISCI_EMBED=ollama is the api embedder with its defaults (local Ollama, nomic-embed-text)
        if self.embed == "ollama":
            self.embed = "api"
        self.embed_base_url = (self.embed_base_url or "").strip() or _OLLAMA_URL
        if self.embed == "api":
            _require_scheme("AISCI_EMBED_BASE_URL", self.embed_base_url)
        # validate every closed-set selector: a typo in AISCI_VERIFY/SIM/EMBED/…
        # would otherwise silently fall back to the keyless stub — disabling the trust/oracle gate
        # the operator intended. Raise instead, as the AISCI_LLM gate above does.
        for attr, allowed in _SELECTORS.items():
            val = getattr(self, attr)
            if val not in allowed:
                raise ValueError(
                    f"unknown AISCI_{attr.upper()}={val!r}; choose one of {sorted(allowed)} "
                    f"(a typo must not silently disable a gate / swap the engine).")
        # a meaning-based verifier needs a real model behind it; with the stub LLM the run would be
        # token-overlap checking while the config line and audit log said 'llm'
        if self.verify == "llm" and self.llm == "stub":
            raise ValueError("AISCI_VERIFY=llm needs a real LLM: set AISCI_LLM to a self-hosted "
                             "provider (ollama/vllm/custom), or use AISCI_VERIFY=stub or nli")
        # validate numeric ranges: a nonsensical value like AISCI_EMBED_DIM=0 otherwise
        # crashed deep inside the embedder (ZeroDivisionError / negative-dims) with a raw traceback
        # instead of the same clean, actionable message the selectors produce. `_min` is the smallest
        # sensible value; the sentinel-bearing knobs (0 = off / -1 = disabled) permit their sentinel.
        for attr, _min in (("embed_dim", 1), ("max_concurrent", 1), ("screen_factor", 1),
                           ("vina_exhaustiveness", 1), ("fulltext_limit", 0), ("refine_rounds", 0),
                           ("confirm_top", 0), ("seed_size", 0), ("llm_seed", -1),
                           ("batch_diversity", 0), ("fulltext_sleep", 0)):
            v = getattr(self, attr)
            if v < _min:
                raise ValueError(f"AISCI_{attr.upper()}={v} is out of range (must be >= {_min}).")
        self.final_sort, self.sort_alpha = check_final_sort(self.final_sort, self.sort_alpha)
        if not all(x > 0 for x in self.vina_box_size):
            raise ValueError(f"AISCI_VINA_BOX_SIZE={','.join(f'{x:g}' for x in self.vina_box_size)} is "
                             f"out of range (every side must be > 0).")

    @property
    def embed_external(self) -> bool:
        """True when `AISCI_EMBED=api` points at a NON-local endpoint — i.e. the corpus +
        queries leave the environment (same privacy concern as an external LLM). Uses
        `_host_is_external` (exact host parsing, AISCI_LOCAL_HOSTS honoured)."""
        if self.embed != "api":
            return False
        return _host_is_external(self.embed_base_url)

    @property
    def store_external(self) -> bool:
        """True when `AISCI_STORE=qdrant` talks to a Qdrant SERVER on a non-local host — every
        chunk's text and vector is then stored off-host. In-memory and local-path stores are local."""
        if self.store != "qdrant":
            return False
        kind, target = qdrant_target(self.qdrant_url)
        if kind != "server":
            return False
        return _host_is_external(target if "://" in target else f"http://{target}")

    def summary(self, *, show_urls: bool = True, verify_effective: str | None = None,
                rerank_effective: str | None = None, generate_effective: str | None = None) -> str:
        """One-line description of the configuration, for the CLI, the run log and eval headers.

        A function of these Settings, the optional names of the components that were
        built (a builder that fell back passes what it built), and ENV_FILE: when load_env_file()
        loaded a file, ' | env-file=<path>' ends the line. A field whose effective value differs
        from the requested one prints as '<requested>-><effective>'. `show_urls=False` omits
        endpoint URLs and local paths, printing only file names (for responses shown to other
        users)."""
        if self.llm == "stub":
            mode = "stub (offline)"
        else:
            url = f" ({self.llm_base_url})" if show_urls else ""
            if self.external:
                mode = f"EXTERNAL:{self.llm}:{self.llm_model}{url} ⚠️ data leaves your environment"
            else:
                mode = f"self-hosted:{self.llm}:{self.llm_model}{url}"
        parts = [f"llm={mode}"]

        if self.embed == "stub":
            emb = "stub"
        elif self.embed == "api":
            emb = f"api:{self.embed_model_api}" + (f" ({self.embed_base_url})" if show_urls else "")
        else:
            emb = f"{self.embed}:{self.embed_model}"
        parts.append(f"embed={emb}" + (" EXTERNAL" if self.embed_external else ""))

        if self.store == "qdrant":
            kind, target = qdrant_target(self.qdrant_url)
            st = f"qdrant({kind}:{target})" if (kind != "memory" and show_urls) else f"qdrant({kind})"
        else:
            st = self.store
        parts.append(f"store={st}" + (" EXTERNAL" if self.store_external else ""))

        if self.fulltext:
            parts.append(f"fulltext=on(limit={self.fulltext_limit or 'all'})")
        parts.append("verify=" + _requested_vs_effective(self.verify, verify_effective,
                                                         lambda r, e: r == e))
        rr = self.rerank if self.rerank == "none" else f"{self.rerank}:{self.rerank_model}"
        parts.append("rerank=" + _requested_vs_effective(
            rr, rerank_effective, lambda r, e: _canonical_rerank(self.rerank) == e))
        if self.refine_rounds > 0:
            parts.append(f"refine={self.refine_rounds}")
        if self.final_sort != "relevance":
            parts.append(f"final_sort={self.final_sort}(alpha={self.sort_alpha:g})")
        parts.append(f"sim={self.sim}")
        if self.surrogate != "independent":
            parts.append(f"surrogate={self.surrogate}")
        if self.generate != "none" or (generate_effective is not None and generate_effective != "none"):
            parts.append("generate=" + _requested_vs_effective(
                self.generate, generate_effective, _generate_matches))
        if self.screen_factor != 1:
            parts.append(f"screen_factor={self.screen_factor}")
        if self.batch_diversity != 0.0:
            parts.append(f"batch_diversity={self.batch_diversity:g}")
        if self.seed_size != 0:
            parts.append(f"seed_size={self.seed_size}")
        if self.fidelity:
            parts.append(f"fidelity={self.fidelity}")
        if self.confirm_fidelity:
            parts.append(f"confirm_fidelity={self.confirm_fidelity}")
        if self.confirm_top:
            parts.append(f"confirm_top={self.confirm_top}")
        parts.append(f"corpus={self.corpus_path}" if show_urls else f"corpus={Path(self.corpus_path).name}")
        if ENV_FILE is not None:
            parts.append(f"env-file={ENV_FILE}" if show_urls else f"env-file={ENV_FILE.name}")
        return " | ".join(parts)


def _canonical_rerank(mode: str) -> str:
    """'ce' and 'bge' are aliases of 'cross-encoder' (the reranker builder treats them the same)."""
    return "cross-encoder" if mode in ("cross-encoder", "ce", "bge") else mode


def _generate_matches(requested: str, effective: str) -> bool:
    """Requested AISCI_GENERATE vs the built generator's name: 'mutate' is honoured by either
    mutation generator ('string-mutate' / 'selfies-mutate'); 'llm' only by the 'llm' generator."""
    if requested == "mutate":
        return effective.endswith("mutate")
    return requested == effective


def _requested_vs_effective(requested: str, effective: str | None, matches) -> str:
    """`requested` (optionally 'mode:model') unchanged when no effective name is given or it
    matches; otherwise '<mode>-><effective>'."""
    if effective is None or matches(requested.split(":", 1)[0], effective):
        return requested
    return f"{requested.split(':', 1)[0]}->{effective}"


def load() -> Settings:
    return Settings()
