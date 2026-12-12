"""Copilot — the facade that wires the planes together.

  ingest corpus -> index (Knowledge) -> Retriever(+LLM) -> ask / hypothesize, plus the
  closed loops: discover (Phase 1), campaign (Phase 2), federated (Phase 3) and research
  (the research program). Actions are recorded to the provenance log (Governance), but not
  everything about them: only index() records the configuration (`effective_summary()`, the
  components that ran); 'ask' records k and 'hypothesize' records n; the research
  program's 'program' event records q, holdout_alpha, the domains and the budget; a campaign's
  'campaign' events record the objective each domain ran, not the one requested.

The retrieval stack (embedder, store, reranker, verifier, retriever, hypotheses) is built on
first use, so the discovery loops never depend on it; the LLM, run log and simulator are built
at construction. Every DiscoveryLoop comes from one builder (`_build_loop`).

Arguments are checked before any work: an unknown or empty domain selection, an objective no
selected domain offers, a count below 1 or a research q outside (0, 1) raise ValueError instead
of being substituted. research() and campaign() hold an exclusive lock on data_dir/.run.lock
(POSIX flock; no lock where fcntl is unavailable), so two processes cannot interleave their
ledger and knowledge-graph writes, and they reload kg.json when another process changed it.
federated() with a frontier_path holds the same kind of lock on '<frontier_path>.lock' from
loading the ledger until it is saved.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import numbers
import os
import threading
import time

from .config import Settings, load
from .discovery.generators import build_generator
from .discovery.loop import Discovery, DiscoveryLoop
from .discovery.simulator import build_simulator
from .discovery.surrogate import build_belief_factory
from .governance.provenance import RunLog
from .knowledge.ingest import build_chunks, load_corpus
from .knowledge.reranker import build_reranker
from .knowledge.retrieval import Retriever
from .knowledge.store import build_store
from .models.embeddings import build_embedder
from .models.gateway import build_llm
from .models.verifier import build_verifier
from .reasoning.belief import SimpleBelief
from .reasoning.hypotheses import HypothesisGenerator
from .reasoning.scheduler import ExperimentScheduler
from .types import Answer, Hypothesis

log = logging.getLogger(__name__)


def _check_count(name: str, value) -> int:
    """An integer >= 1 (booleans rejected), returned as int."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1 (got {value!r})")
    return int(value)


@contextlib.contextmanager
def _exclusive_lock(lock_path, busy_message: str):
    """Exclusive advisory flock on `lock_path` (created if missing and left in place) for the
    duration of the block. Held by another holder (another process, or another open of the file
    in this one) -> ValueError(busy_message) at once. No lock where fcntl is unavailable, or
    when the filesystem refuses flock (a warning is logged). Single host only."""
    try:
        import fcntl
    except ImportError:                         # not POSIX: no protection
        yield
        return
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        locked = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            raise ValueError(busy_message) from None
        except OSError as e:
            log.warning("could not lock %s (%s); running without the lock", lock_path, e)
        try:
            yield
        finally:
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _stack_part(name: str, doc: str) -> property:
    """A Copilot attribute that lives in the lazily built retrieval stack (Copilot._retrieval()).
    Reading it builds the stack on first use; assigning it builds the stack, then replaces that
    one component (callers that swap a component in, e.g. an eval harness, keep working)."""
    def get(self):
        return self._retrieval()[name]

    def set_(self, value):
        self._retrieval()[name] = value
    return property(get, set_, doc=doc)


class Copilot:
    """The facade. The LLM, run log, simulator and default DiscoveryLoop are built in __init__;
    the retrieval stack (embedder, store, reranker, verifier, retriever, hypotheses) is built
    together on first use of any of those attributes, once, under a lock (the API shares one
    Copilot across threads). So discover, campaign and federated never build the embedder or the
    store, and a retrieval-stack configuration error (a missing optional package, an unknown
    embedder) surfaces at the first ask/hypothesize/index, not at construction."""

    # UCB weight (mean + exploration * std) given to every discovery loop this facade builds
    # and to that loop's beliefs, so the two never disagree.
    exploration: float = 1.0

    embedder = _stack_part("embedder", "The embedding model (built with the retrieval stack).")
    verifier = _stack_part("verifier", "The claim-level fact-checker (built with the retrieval stack).")
    reranker = _stack_part("reranker", "The reranker, or None (built with the retrieval stack).")
    store = _stack_part("store", "The vector store over the corpus (built with the retrieval stack).")
    retriever = _stack_part("retriever", "The Retriever behind ask() (built with the retrieval stack).")
    hypotheses = _stack_part("hypotheses", "The HypothesisGenerator behind hypothesize() and the "
                                           "research program's literature proposer.")

    def __init__(self, settings: Settings | None = None, *, auto_index: bool = True):
        self.settings = settings or load()
        self.llm = build_llm(self.settings)
        self._stack: dict | None = None          # the retrieval stack, see _retrieval()
        self._stack_lock = threading.Lock()
        # The two foundational "shapes", ready for the Phase-1 loop:
        self.belief = SimpleBelief()
        self.scheduler = ExperimentScheduler(max_concurrent=self.settings.max_concurrent)
        self.log = RunLog(self.settings.data_dir)
        # Phase 1 — the closed discovery loop (swappable oracle / surrogate / generator):
        self.simulator = build_simulator(self.settings)
        self.discovery = self._build_loop(self.simulator)
        self._indexed = False
        self.papers: list = []                 # kept after index() so the API never re-parses the corpus
        self._kg_lock = threading.Lock()
        self._kg_stamp = None                 # (mtime_ns, size) of kg.json when it was last loaded/saved
        if auto_index:
            self.index()

    def _retrieval(self) -> dict:
        """The retrieval stack, built on the first call and cached: embedder, verifier, reranker,
        store, retriever and hypotheses, constructed together so they always refer to each other.
        Thread-safe: concurrent first calls build it once. A builder that raises leaves nothing
        cached, so the next call tries again."""
        stack = self._stack
        if stack is not None:
            return stack
        with self._stack_lock:
            if self._stack is None:
                s = self.settings
                embedder = build_embedder(s)
                verifier = build_verifier(s, self.llm)
                reranker = build_reranker(s)
                store = build_store(s, embedder)
                retriever = Retriever(store, self.llm, verifier, reranker=reranker,
                                      refine_rounds=s.refine_rounds,
                                      final_sort=getattr(s, "final_sort", None),
                                      sort_alpha=getattr(s, "sort_alpha", None))
                self._stack = {"embedder": embedder, "verifier": verifier, "reranker": reranker,
                               "store": store, "retriever": retriever,
                               "hypotheses": HypothesisGenerator(retriever, self.llm)}
            return self._stack

    def _build_loop(self, sim) -> DiscoveryLoop:
        """The one DiscoveryLoop construction: discover() uses it for the default simulator, and
        campaign() and federated() for each domain's own oracle, so every loop honours the same
        settings (concurrency, screening, diversity, fidelities, confirmation, seed size), the
        same exploration weight and a belief factory and generator built for `sim`."""
        s = self.settings
        return DiscoveryLoop(
            sim, max_concurrent=s.max_concurrent, log=self.log, exploration=self.exploration,
            belief_factory=build_belief_factory(s, sim, exploration=self.exploration),
            generator=build_generator(s, sim, self.llm),
            screen_factor=s.screen_factor, batch_diversity=s.batch_diversity,
            fidelity=s.fidelity or None, confirm_fidelity=s.confirm_fidelity or None,
            confirm_top=s.confirm_top, seed_size=s.seed_size)

    def effective_summary(self, *, show_urls: bool = True, build: bool = False) -> str:
        """`Settings.summary()` with the components that were built: a component whose
        builder fell back prints as '<requested>-><effective>' (e.g. 'rerank=cross-encoder->none'
        without sentence-transformers). The generator is always built; the verifier and reranker
        belong to the lazily built retrieval stack, so until it is built they show the requested
        values. `build=True` builds the stack first (not the index), so the line names what will
        run. `show_urls=False` omits endpoint URLs and local paths."""
        stack = self._retrieval() if build else self._stack
        return self.settings.summary(
            show_urls=show_urls,
            verify_effective=stack["verifier"].name if stack else None,
            rerank_effective=getattr(stack["reranker"], "name", "none") if stack else None,
            generate_effective=self.discovery.generator.name)

    def index(self, progress=None) -> int:
        """Load the corpus, chunk it and index it in the store; returns the paper count and
        records an 'index' event. `progress(stage, done, total)`, when given, is called as the
        build moves on: ('loading corpus', 0, 0), ('chunking', 0, papers), ('loading models', 0,
        0) when the retrieval stack is not built yet, ('full text', 0, papers attempted) with
        AISCI_FULLTEXT, then ('embedding', done, chunks) per embedding batch (once with
        (chunks, chunks) on a cache hit) and ('keyword index', 0, 0) from a store whose index()
        takes `progress`; a store without it gets one ('embedding', 0, chunks) before its index
        call."""
        report = progress if progress is not None else (lambda stage, done=0, total=0: None)
        report("loading corpus", 0, 0)
        papers = load_corpus(self.settings.corpus_path)
        report("chunking", 0, len(papers))
        chunks = build_chunks(papers)
        if self._stack is None:
            report("loading models", 0, 0)
        store = self.store                     # builds the retrieval stack on first use
        ft_chunks = 0
        ft_stats: dict | None = None
        if self.settings.fulltext:
            # Depth lever: also index paper BODIES (arXiv PDF). Network + parse heavy,
            # so it's opt-in and `limit`-bounded (papers attempted; 0 = all); fetches are paced
            # by AISCI_FULLTEXT_SLEEP and cached under data_dir/pdfcache.
            from .knowledge.fulltext import build_fulltext_chunks
            limit = self.settings.fulltext_limit or None
            report("full text", 0, min(limit, len(papers)) if limit else len(papers))
            ft_stats = {}
            body = build_fulltext_chunks(papers, limit=limit,
                                         cache_dir=self.settings.data_dir / "pdfcache",
                                         sleep=self.settings.fulltext_sleep, stats=ft_stats)
            chunks += body
            ft_chunks = len(body)
        if progress is None:
            store.index(papers, chunks)
        elif "progress" in inspect.signature(store.index).parameters:
            store.index(papers, chunks, progress=progress)
        else:                                  # a store that reports no progress (Qdrant)
            report("embedding", 0, len(chunks))
            store.index(papers, chunks)
        self.papers = papers
        self._indexed = True
        entry = {"papers": len(papers), "chunks": len(chunks), "fulltext_chunks": ft_chunks,
                 "config": self.effective_summary()}
        if ft_stats is not None:
            entry["fulltext"] = ft_stats
        self.log.record("index", entry)
        return len(papers)

    def ask(self, question: str, *, k: int = 6) -> Answer:
        k = _check_count("k", k)
        if not self._indexed:
            self.index()
        t0 = time.time()
        ans = self.retriever.answer(question, k_final=k)
        self.log.record("ask", {
            "question": question, "k": k, "confidence": ans.confidence,
            "citations": [h.paper.cite_key for h in ans.hits],
            "unverified": ans.unverified,
            # attribution telemetry (architecture/16): how many claims the writer cited
            # precisely vs. how many had to be re-attributed to their supporting passage.
            "claims": len(ans.claims),
            "precise": sum(1 for c in ans.claims if c.cited_precise),
            "attributed": sum(1 for c in ans.claims if c.grounded and not c.cited_precise),
            "degraded": ans.degraded, "relevance_unverified": ans.relevance_unverified,
            "degraded_reason": ans.degraded_reason,
            "rcs_failures": ans.rcs_failures,        # per-answer, not the shared retriever attr
            # claims the fact-checker could not check because it raised (not "unsupported")
            "verifier_failures": ans.verifier_failures,
            "ms": round((time.time() - t0) * 1000),
        })
        return ans

    def discover(self, objective: str | None = None, *, candidates: list[str] | None = None,
                 rounds: int = 5, batch: int = 8) -> Discovery:
        """Phase 1: run the closed in-silico discovery loop over a candidate pool
        (defaults to the built-in molecule library), returning the best candidate
        with its belief, the next experiment to run, and the human-gate caveats.
        Needs no corpus index — `Copilot(auto_index=False)` is fine for discovery.

        `objective` may name several objectives separated by commas (a Pareto run); repeats are
        dropped, and a list that names nothing raises ValueError. rounds and batch must be >= 1.
        Without `candidates`, the built-in pool for the simulator's problem class is used
        (`platform.domains.default_pool`): the molecule library for a chemistry or the generic stub
        oracle, the LWE attack configurations for AISCI_SIM=lwe. An oracle whose problem class ships
        no pool raises ValueError."""
        from .platform.domains import require_pool
        rounds = _check_count("rounds", rounds)
        batch = _check_count("batch", batch)
        if candidates is None:
            sim_domain = getattr(self.simulator, "domain", "chemistry")
            candidates = require_pool(self.settings, sim_domain)
        cands = candidates
        obj = objective or (self.settings.discover_objective or None)
        if obj is None:
            return self.discovery.run(cands, objective=None, rounds=rounds, batch=batch)
        objs = list(dict.fromkeys(o.strip() for o in obj.split(",") if o.strip()))
        if not objs:
            raise ValueError(f"no objective named in {obj!r}; available: {list(self.simulator.objectives())}")
        if len(objs) > 1:                                   # several distinct objectives -> Pareto
            return self.discovery.run(cands, objectives=objs, rounds=rounds, batch=batch)
        return self.discovery.run(cands, objective=objs[0], rounds=rounds, batch=batch)

    def boundary(self, pool: list[str] | None = None, *, budget: int = 240, batch: int = 1,
                 threshold: float = 0.5, surrogate: str = "beta", attack: str = "proxy",
                 fdr_q: float = 0.1, dependence: str = "independent", seed0: int = 0):
        """Map the crack/safe boundary of an attack over LWE configurations (`BoundaryMapper`).

        Where `discover` hunts the single most crackable configuration, this spends its budget on
        the configurations whose crack probability is least certain near `threshold`, and reports a
        frontier per configuration group plus a false-discovery-controlled crackable verdict.

        `attack` picks which tier actually runs:
          proxy    — the placeholder crack proxy of `discovery/lwe.py`, a formula in the LWE
                     parameters. No attack runs; a frontier from it measures the formula.
          baseline — `lwe_instance.baseline_attack_backend`: generate a real instance and search
                     sparse secrets under a candidate budget of 5000*beta. Succeeds only on toy
                     parameters, and a crack counts only when the recovered secret matches.

        `pool=None` uses the cryptography domain's built-in configurations. Needs no corpus index.
        Returns the `BoundaryMap`; `discovery/margin.py` turns it into a gap report. Holds the
        data-dir lock while it runs."""
        from .discovery.boundary import BoundaryMapper
        from .discovery.lwe import LWEAttackSimulator
        from .platform.domains import _LWE_LIBRARY
        if attack not in ("proxy", "baseline"):
            raise ValueError(f"attack must be 'proxy' or 'baseline', got {attack!r}")
        budget = _check_count("budget", budget)
        batch = _check_count("batch", batch)
        backend = None
        if attack == "baseline":
            from .discovery.lwe_instance import baseline_attack_backend
            backend = baseline_attack_backend
        # The boundary mapper is defined on LWE configs, so a non-cryptanalysis oracle (a chemistry
        # one, say) cannot score them and is replaced. A cryptanalysis oracle is kept; when a
        # backend is requested it is rebuilt with that backend AND the configured oracle's own cheap
        # tier -- an injected estimator-backed difficulty_fn drives the surrogate and the conformal
        # calibration, so dropping it here would silently calibrate the placeholder instead.
        sim = self.simulator
        if getattr(sim, "domain", "") != "cryptanalysis":
            sim = LWEAttackSimulator(attack_backend=backend)
        elif backend is not None:
            sim = LWEAttackSimulator(noise=getattr(sim, "_sigma", 0.06), attack_backend=backend,
                                     difficulty_fn=getattr(sim, "_difficulty_fn", None))
        # `pool is None` means "use the built-in library"; an explicitly empty pool is a caller
        # error and is refused rather than silently mapping all 16 built-in configs.
        if pool is not None and not list(pool):
            raise ValueError("pool is empty: pass None for the built-in LWE library, or at least "
                             "one configuration")
        cands = list(pool) if pool is not None else list(_LWE_LIBRARY)
        with self._data_dir_lock():
            result = BoundaryMapper(sim, threshold=threshold, surrogate=surrogate).map(
                cands, budget=budget, batch=batch, seed0=seed0, fdr_q=fdr_q, dependence=dependence)
        self.log.record("boundary", {"attack": attack, "configs": len(cands),
                                    "evaluations": result.evaluations, "threshold": threshold,
                                    "crackable": len(result.crackable()), "surrogate": surrogate})
        return result

    @property
    def kg_path(self):
        return self.settings.data_dir / "kg.json"

    @property
    def kg(self):
        """The compounding knowledge graph. Loaded from `data_dir/kg.json` on first
        use (so findings survive the process) and saved after every campaign and research run;
        those runs reload it first when another process changed the file. A kg.json that cannot
        be read as a graph is moved to kg.json.corrupt-<unix time> and ValueError says where."""
        if not hasattr(self, "_kg"):
            with self._kg_lock:                 # a research job thread and an API request may race here
                if not hasattr(self, "_kg"):
                    self._kg = self._load_kg()
        return self._kg

    def _kg_file_stamp(self):
        try:
            st = os.stat(self.kg_path)
        except FileNotFoundError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def _load_kg(self):
        from .platform.knowledge_graph import InMemoryKG
        path = self.kg_path
        stamp = self._kg_file_stamp()
        if stamp is None:
            self._kg_stamp = None
            return InMemoryKG()
        try:
            g = InMemoryKG.load(path)
        except ValueError as e:                 # JSONDecodeError and malformed records are ValueErrors
            base = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
            dest, n = base, 1
            while dest.exists():
                dest, n = base.with_name(f"{base.name}.{n}"), n + 1
            os.replace(path, dest)
            raise ValueError(f"the knowledge graph {path} was corrupt and has been moved to {dest}; "
                             f"the next run starts an empty graph ({e})") from e
        self._kg_stamp = stamp
        return g

    def _refresh_kg(self) -> None:
        """Reload the cached graph when kg.json changed on disk since it was loaded or saved
        (another process wrote it). Called with the data-dir lock held."""
        with self._kg_lock:
            if not hasattr(self, "_kg"):
                return                          # first access loads the current file anyway
            stamp = self._kg_file_stamp()
            if stamp is not None and stamp != self._kg_stamp:
                self._kg = self._load_kg()

    def _save_kg(self) -> None:
        self.kg_path.parent.mkdir(parents=True, exist_ok=True)
        self.kg.save(self.kg_path)
        self._kg_stamp = self._kg_file_stamp()

    @contextlib.contextmanager
    def _data_dir_lock(self):
        """Exclusive advisory lock on data_dir/.run.lock for a research or campaign run. Held by
        another run (another process, or another thread of this one) -> ValueError at once; no
        lock where fcntl is unavailable or the filesystem refuses flock (a warning is logged)."""
        d = self.settings.data_dir
        d.mkdir(parents=True, exist_ok=True)
        with _exclusive_lock(d / ".run.lock",
                             f"another research or campaign run is using {d}; wait for it "
                             "or use a different AISCI_DATA_DIR"):
            yield

    def campaign(self, domain_names: list[str] | None = None, *, objective: str | None = None,
                 rounds: int = 5, goal: str = ""):
        """Phase 2: run a discovery campaign — discover ->
        Elo-rank -> independent-replication gate -> feed findings back into a
        knowledge graph -> RO-Crate -> human gate, across one or many domains.

        `domain_names=None` or an empty list runs every domain. `objective` must be offered by
        at least one selected domain (ValueError otherwise, naming what each domain offers);
        a selected domain that does not offer it runs its own default objective (the result's
        `objective` says which). rounds must be >= 1. Holds the data-dir lock while it runs."""
        from .platform.campaign import DiscoveryCampaign
        from .platform.domains import build_domains
        rounds = _check_count("rounds", rounds)
        domains = build_domains(self.settings)
        requested = domain_names or list(domains)
        # Fail loud on a TYPO instead of silently dropping it (`campaign chemistry chemsitry` ran one
        # domain with no warning), and DEDUP so `campaign chemistry chemistry` doesn't run twice and
        # double-count its p-value in the portfolio-FDR family.
        unknown = [n for n in requested if n not in domains]
        if unknown:
            raise ValueError(f"unknown domain(s) {unknown}; available: {list(domains)}")
        sel = [domains[n] for n in dict.fromkeys(requested)]
        if not sel:
            raise ValueError(f"no domains available: {list(domains)}")
        # apply a global objective only to domains that SUPPORT it (a heterogeneous sweep otherwise
        # recorded noise under a non-existent objective); the others run their own default. An
        # objective no selected domain offers is a typo, not a request for every default.
        objs = None
        if objective:
            if not any(objective in d.objectives for d in sel):
                offered = {d.name: list(d.objectives) for d in sel}
                raise ValueError(f"objective {objective!r} is not offered by the selected domain(s); "
                                 f"objectives per domain: {offered}")
            objs = {d.name: (objective if objective in d.objectives else d.objectives[0]) for d in sel}

        # A fresh loop per simulator (_build_loop): each domain carries its OWN oracle, so
        # self.discovery (bound to the default sim) can't be reused across a heterogeneous sweep.
        with self._data_dir_lock():
            self._refresh_kg()
            camp = DiscoveryCampaign(kg=self.kg, log=self.log, build_loop=self._build_loop,
                                     rounds=rounds)
            try:
                return camp.run_cross_domain(sel, objectives=objs, goal_text=goal)   # goal reaches the safety screen
            finally:                                         # whatever completed is kept (kg.json)
                self._save_kg()

    def federated(self, domain_name: str | None = None, *, n_sites: int = 3, rounds: int = 5,
                  objective: str | None = None, share_structure: bool = True, online: bool = False,
                  dependence: str = "independent", frontier_path=None):
        """Phase 3: a federated consortium — N data-sensitive institutions each work the
        SAME domain on their OWN private slice of candidates, exporting only redacted
        findings to a shared frontier that controls the cumulative false-discovery rate
        across all sites and warm-starts leads across orgs (no raw data exchange).

        In this in-process shape every site shares the domain's one oracle, so a site label is a
        slice of one candidate pool, not an independent institution.

        `dependence` picks how the ledger combines site reports of one claim and controls the
        family. 'independent' (the default): Fisher's method per claim, which is valid only when
        the per-site tests are independent (a precondition the caller must guarantee), and
        Benjamini-Hochberg over claims. 'arbitrary': per-claim Bonferroni (reports x min p), valid
        under any dependence between site reports, and Benjamini-Yekutieli over claims; it is the
        mode for sites that share an assay or an oracle, as the shipped sites do.

        With `frontier_path`, the run resumes and saves a durable ledger: its parent directory is
        created (ValueError when it is not writable); an advisory single-host lock on
        '<frontier_path>.lock' (POSIX flock; none where fcntl is unavailable) is held from the
        load until the save, so a second run on the same file raises ValueError instead of losing
        updates; the file's own q/dependence/online must match the request; and the site
        partition of each (domain, objective) is stamped in the file, so resuming it with a
        different site count raises ValueError (re-partitioning re-measures the same candidates
        under new site labels, which is not independent evidence). The frontier is saved before
        the audit event is written. rounds must be >= 1; an unknown domain name raises ValueError
        naming it."""
        from pathlib import Path

        from .federated.campaign import FederatedCampaign, FederatedSite, partition_pool
        from .federated.frontier import FederatedFrontier
        from .federated.records import RedactionPolicy
        from .platform.domains import Domain, build_domains
        rounds = _check_count("rounds", rounds)
        registry = build_domains(self.settings)
        # Default to chemistry when it is registered, else the first registered domain: with a
        # cryptanalysis oracle (AISCI_SIM=lwe) there is no chemistry slot, and a hard-coded default
        # would make the no-argument call fail on a registry that is otherwise fine.
        name = domain_name or ("chemistry" if "chemistry" in registry else next(iter(registry), ""))
        base = registry.get(name)
        if base is None:
            raise ValueError(f"unknown domain {name!r}; available: {list(registry)}")
        obj = objective or base.objectives[0]
        policy = RedactionPolicy.SHARED if share_structure else RedactionPolicy.PRIVATE

        # partition the pool into DISJOINT private per-site slices (each institution's own data;
        # clamped so excess sites can't alias the whole pool)
        slices = partition_pool(base.candidates, n_sites)
        sites = [FederatedSite(
            site_id=f"site{i + 1}",
            domain=Domain(base.name, base.simulator, sl, base.objectives),
            objective=obj, policy=policy) for i, sl in enumerate(slices)]
        # the partition this run uses, keyed by (domain, objective): a resumed ledger must have been
        # built from the same one (see the docstring)
        part_key = json.dumps([base.name, obj])
        part_fp = {"n_sites": len(slices),
                   "pool": hashlib.sha256(json.dumps([str(c) for c in base.candidates]).encode())
                   .hexdigest()[:16]}
        lock = contextlib.nullcontext()
        if frontier_path is not None:
            # create and check the ledger's directory BEFORE any site runs (a missing directory used
            # to fail at the save, after the whole run and its audit events)
            parent = Path(frontier_path).parent
            parent.mkdir(parents=True, exist_ok=True)
            if not os.access(parent, os.W_OK):
                raise ValueError(f"frontier_path={str(frontier_path)!r}: the directory {str(parent)!r} "
                                 "is not writable")
            lock = _exclusive_lock(Path(str(frontier_path) + ".lock"),
                                   f"{frontier_path} is in use by another federated run; wait for it "
                                   "or use a different ledger path")
        with lock:
            # Optional durable ledger: resume the cumulative-FDR family from disk if
            # present; the campaign saves it after the run, so the family accumulates across sessions.
            loaded = None
            if frontier_path is not None and Path(frontier_path).exists():
                loaded = FederatedFrontier.load(frontier_path)
                # A loaded frontier governs with ITS OWN q/dependence/online (the cumulative family's
                # guarantee can't change mid-stream) — so a caller asking for a DIFFERENT guarantee
                # than the file carries must fail loudly, not be silently downgraded (e.g. requesting
                # dependence='arbitrary' while resuming a plain-BH file would silently govern with
                # BH). Start a fresh ledger file to change the guarantee.
                if (loaded.dependence, loaded.online) != (dependence, online):
                    raise ValueError(
                        f"frontier_path={frontier_path!r} was saved with dependence="
                        f"{loaded.dependence!r}, online={loaded.online!r} but this run requested "
                        f"dependence={dependence!r}, online={online!r}; pass matching flags or use a "
                        "fresh ledger path — a cumulative family's guarantee cannot change mid-stream.")
                parts = loaded.meta.get("partitions", {})
                if not isinstance(parts, dict):
                    raise ValueError(f"frontier_path={frontier_path!r}: meta 'partitions' must be a "
                                     f"JSON object; got {parts!r}")
                stored = parts.get(part_key)
                if stored is not None and stored != part_fp:
                    was = stored.get("n_sites") if isinstance(stored, dict) else stored
                    raise ValueError(
                        f"frontier_path={frontier_path!r} already holds domain {base.name!r}, "
                        f"objective {obj!r} under a different site partition ({was!r} site(s) then, "
                        f"{part_fp['n_sites']} now, or a changed candidate pool). Re-partitioning "
                        "re-measures the same candidates under new site labels, which is not "
                        "independent evidence: use the same --sites or a fresh ledger path.")
            camp = FederatedCampaign(sites, build_loop=self._build_loop, rounds=rounds, log=self.log,
                                     online=online, dependence=dependence, frontier=loaded,
                                     frontier_path=frontier_path)
            # stamped before run(), which saves the frontier (with this meta) before its audit event
            camp.frontier.meta.setdefault("partitions", {})[part_key] = part_fp
            return camp.run()

    def ledger_summary(self) -> dict:
        from .reasoning.ledger import HypothesisLedger
        path = self.settings.data_dir / "ledger.json"
        return (HypothesisLedger.load(path) if path.exists() else HypothesisLedger()).summary()

    def research(self, goal: str, *, rounds: int = 3, domains: list[str] | None = None,
                 budget_evaluations: int = 2000, budget_seconds: float = 600.0, q: float = 0.1,
                 replicates: int = 4, k_per_round: int = 8, literature: bool | None = None,
                 should_stop=None, on_progress=None):
        """The research program (architecture/23): a budgeted multi-agent loop —
        propose (domain-structured claims warm-started from the knowledge graph, plus
        literature-grounded hypotheses that get the ledger's lessons() as context) -> dedup -> mechanical critic -> rank -> pre-registered
        design -> parallel oracle test -> stream-level BH -> held-out falsification ->
        promote -> write back to the knowledge graph -> human gate.

        Checked before any work (ValueError): q is a false-discovery RATE strictly between 0 and
        1 (0.1 = 10%); rounds >= 1; budget_evaluations >= 1 and budget_seconds > 0;
        `domains=None` selects every domain, while an empty list or an unknown name is refused
        (repeats are dropped). Holds the data-dir lock while it runs.

        `literature=None` adds the literature proposer only when the corpus is already indexed.
        The ledger's embedding dedup reaches the embedder through `self.embedder`, so a run
        builds the retrieval stack only when it embeds. `should_stop` (a no-argument callable,
        e.g. a job's cancel flag) and `on_progress` (a callable taking one dict) are passed to
        ResearchProgram.run unchanged, which checks the first between oracle batches and tells
        the second each step of a round."""
        from .discovery.claims import DomainHypothesisGenerator
        from .platform.domains import build_domains
        from .platform.program import Budget, LiteratureProposer, ResearchProgram
        if isinstance(q, bool) or not isinstance(q, numbers.Real) or not 0.0 < float(q) < 1.0:
            raise ValueError(f"q is the false-discovery rate and must be strictly between 0 and 1 "
                             f"(0.1 = 10%); got {q!r}")
        rounds = _check_count("rounds", rounds)
        budget = Budget(evaluations=budget_evaluations, seconds=budget_seconds)   # validates both
        reg = build_domains(self.settings)
        requested = list(reg) if domains is None else list(domains)
        if not requested:
            raise ValueError(f"no domains selected; available: {list(reg)}")
        unknown = [n for n in requested if n not in reg]
        if unknown:
            raise ValueError(f"unknown domain(s) {unknown}; available: {list(reg)}")
        sel = {n: reg[n] for n in dict.fromkeys(requested)}
        with self._data_dir_lock():
            self._refresh_kg()
            gens = [DomainHypothesisGenerator(d, warm_start=self.kg.warm_start(d.name, d.objectives[0]))
                    for d in sel.values()]
            prog = ResearchProgram(sel, generators=gens, kg=self.kg, log=self.log, q=q, replicates=replicates,
                                   k_per_round=k_per_round, data_dir=self.settings.data_dir,
                                   max_concurrent=self.settings.max_concurrent, budget=budget,
                                   embed=lambda texts: [list(map(float, v)) for v in self.embedder.embed(texts)])
            if literature or (literature is None and self._indexed):
                prog.generators.append(LiteratureProposer(self.hypotheses, goal, lessons=prog.ledger.lessons))
            try:
                return prog.run(goal, rounds=rounds, should_stop=should_stop,
                                on_progress=on_progress)
            finally:
                self._save_kg()

    def hypothesize(self, goal: str, *, n: int = 5) -> list[Hypothesis]:
        return self.hypothesize_with_relevance(goal, n=n)[0]

    def hypothesize_with_relevance(self, goal: str, *, n: int = 5) -> tuple[list[Hypothesis], float | None]:
        """`hypothesize`, plus the highest relevance among the passages retrieved for the goal
        (HypothesisGenerator.generate_with_relevance), for the API's off-topic caution."""
        n = _check_count("n", n)
        if not self._indexed:
            self.index()
        t0 = time.time()
        hyps, top_rel = self.hypotheses.generate_with_relevance(goal, n=n, belief=self.belief)
        self.log.record("hypothesize", {
            "goal": goal, "n": n,
            "hypotheses": [{"statement": h.statement, "novelty": h.novelty,
                            "feasibility": h.feasibility, "score": round(h.score, 3),
                            "kind": h.kind, "supporting": h.supporting} for h in hyps],
            # which path produced them: 'llm', 'extractive' (stub LLM) or 'extractive-fallback:<why>'
            "generator": hyps[0].generator if hyps else "",
            "ms": round((time.time() - t0) * 1000),
        })
        return hyps, top_rel
