"""The Research Program — the centralized, budgeted orchestrator that closes the loop
the platform is built around, as a small multi-agent system whose shape follows the
2024-2026 literature (architecture/23). One round, in the order the code runs it:

  replicate  : first in every round (a resumed run's first round included), every supported
               claim still waiting for its held-out replication is run (see falsify) before
               anything new is screened; a passing replication is promoted
  generate   : refinements of near-miss claims, then the proposers in turn (domain-structured
               claims; literature-grounded free text). A bare HypothesisGenerator gets the
               ledger's deterministic lessons(for_proposer=True) text as context
               (LiteratureProposer reads it through its `lessons` callable, asking for the
               proposer form when the callable takes `for_proposer`); proposers get supported and refuted
               statements, and unsupported ones only when generate() has an `unsupported`
               parameter. An LLM proposer is skipped once Budget.llm_calls is spent
  proximity  : dedup against the whole ledger (exact / structured / embedding); an evolved
               claim's parent is the supported or promoted ledger entry it builds on
  safety     : each new proposal is screened; a flagged one is kept 'untestable' with a note
               (routed to human review) and never designed or run
  critic     : MECHANICAL verdicts only — testable? (a Designer accepts it) grounded? duplicate
               of a refuted claim? An LLM critique, when present, is advisory text, never a gate
  design     : done by the critic for every testable claim: Hypothesis -> pre-registered
               ExperimentDesign, queued as pending until rank selects it
  rank       : decides who gets oracle budget (_select): the claim domains take turns in order
               of first appearance, each turn its next design by _priority (refinements, then
               evolved claims, then higher score first), so every domain gets a share of the round;
               when more designs are pending than k_per_round, the turns after the first
               k_per_round - n_old (n_old = max(1, k_per_round // 4)) take an oldest pending
               design instead: the first of them the oldest of any domain, the later ones a due
               domain's oldest (each counts as that domain's turn); a round takes at most
               k_per_round designs, only those whose cost fits the evaluations left after the
               waiting held-out replications, and whose own held-out replication would still
               fit one run's budget
  execute    : the selected designs (not every pending one) x arms x replicates in one
               parallel, content-addressed batch, each design on its own per-hypothesis seed
               block (designer.seed_base)
  analyze    : p-value + effect, and the oracle's name, into the ledger; an oracle outage is
               not a test result (the design is retried, then marked untestable)
  FDR        : Benjamini-Hochberg over the entire stream as it stands now
  falsify    : every BH-supported claim (not superseded by a refinement) is re-run on HELD-OUT
               seeds at holdout_factor x its replicates, under its own pre-registration hash;
               BH is then applied again and only survivors promote. A promotion is never
               withdrawn: a promoted claim that a later, larger stream no longer BH-rejects
               stays promoted and is reported separately (summary 'promoted_not_significant')
  write-back : promoted + refuted findings into the knowledge graph; at the start of every
               run (after the safety screen) every promoted and refuted ledger claim is
               written again (idempotent), so claims a crashed run never wrote reach the graph
  meta-review: once, after the loop: ledger.lessons() (the reader form) plus the optional
               meta_reviewer's text, returned as ProgramResult.lessons only (it is not fed back
               to proposers)

Termination is explicit (MAST): rounds | budget (evaluations or time spent, named by
ProgramResult.budget_kind, or no pending design fits what the waiting held-out replications
leave) | cancelled (run()'s should_stop said so) | no_new_testable (nothing pending to screen) |
oracle_failed (a screening batch with no successful evaluation) | safety (human gate). The
time budget and should_stop are checked between oracle batches (see run()), so a halt can come
between a screening batch and its held-out replication. `rounds_run` counts rounds whose
screening ran, so it can be 0 on a normal exit. The ledger (and the knowledge graph, when the
program has one and a data_dir) is saved after every round and on every exit after the safety
screen, an exception included (a goal, domain name or objective the safety screen flags
returns before anything is proposed, run or saved).
A result separates this run (promoted_new, tested_new, evaluations, rounds_run) from the
cumulative ledger (promoted, supported, tested, summary) and is returned for a HUMAN GATE —
in-silico only (architecture 11 §A1).
"""
from __future__ import annotations

import dataclasses
import inspect
import math
import numbers
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..discovery.designer import (ComparisonExecutor, ExperimentDesigner, claim_statement, parse_claim,
                                  seed_base)
from ..discovery.governance import preregister
from ..reasoning.ledger import HypothesisLedger, LedgerEntry, _check_level


@dataclass
class Budget:
    """Per-run limits. `evaluations` is a hard bound on oracle calls: a screening or held-out
    batch is trimmed to the designs whose full cost still fits, and held-out replications of
    supported claims take it before new screening. `seconds` is checked between oracle batches
    (see ResearchProgram.run), so one batch can run past it. `llm_calls` gates LLM proposers and
    the meta-reviewer: once spent, they are skipped (with a caveat) but the run goes on, so
    already pre-registered designs still run."""
    evaluations: int = 500
    seconds: float = 600.0
    llm_calls: int = 100

    def __post_init__(self):
        if (isinstance(self.evaluations, bool) or not isinstance(self.evaluations, numbers.Integral)
                or self.evaluations < 1):
            raise ValueError(f"Budget.evaluations must be an integer >= 1 (got {self.evaluations!r})")
        if (isinstance(self.seconds, bool) or not isinstance(self.seconds, numbers.Real)
                or not float(self.seconds) > 0):
            raise ValueError(f"Budget.seconds must be a number > 0 (got {self.seconds!r})")
        if (isinstance(self.llm_calls, bool) or not isinstance(self.llm_calls, numbers.Integral)
                or self.llm_calls < 0):
            raise ValueError(f"Budget.llm_calls must be an integer >= 0 (got {self.llm_calls!r})")

    def limit_reached(self, spent: "Spent") -> str | None:
        """Which limit is spent: 'evaluations', 'seconds' (checked in that order) or None. The
        LLM-call budget is never one: it only stops further LLM calls."""
        if spent.evaluations >= self.evaluations:
            return "evaluations"
        if spent.seconds >= self.seconds:
            return "seconds"
        return None

    def exhausted(self, spent: "Spent") -> str | None:
        """'budget' when the evaluations or the time are spent (limit_reached names which),
        else None."""
        return "budget" if self.limit_reached(spent) else None


@dataclass
class Spent:
    evaluations: int = 0
    seconds: float = 0.0
    llm_calls: int = 0


@dataclass
class ProgramResult:
    goal: str
    rounds_run: int
    # cumulative over the whole ledger (earlier runs on the same data_dir included):
    promoted: list = field(default_factory=list)        # every promoted LedgerEntry (passed BH + held-out replication)
    supported: int = 0                                  # len(summary['supported_statements']): 'supported' entries plus
    #                                                     promoted ones BH still rejects (or never re-checked), minus
    #                                                     entries superseded by a refinement
    tested: int = 0                                     # ledger entries with a p-value
    # this run only:
    evaluations: int = 0                                # oracle calls attempted (failed ones too), minus cache hits
    stopped_reason: str = "rounds"                      # rounds | budget | cancelled | no_new_testable |
    #                                                     oracle_failed | safety
    lessons: str = ""
    summary: dict = field(default_factory=dict)
    gate: str = "pending-human-review"
    caveats: list = field(default_factory=list)
    failed_evaluations: int = 0                         # oracle calls that errored or returned no number
    promoted_new: list = field(default_factory=list)    # LedgerEntry promoted during this run
    tested_new: int = 0                                 # entries that got their p-value during this run
    budget_kind: str = ""                               # with stopped_reason 'budget': 'evaluations' | 'seconds'
    entries_new: list = field(default_factory=list)     # LedgerEntry added during this run
    tested_entries_new: list = field(default_factory=list)  # LedgerEntry that got their p-value during this run
    domains: dict = field(default_factory=dict)         # the selected Domain plugins by name
    fdr: dict = field(default_factory=dict)             # HypothesisLedger.fdr_info() at the end of the run
    first_round: int = 0                                # the ledger round tag of this run's round 1


def _n(count: int, one: str, many: str) -> str:
    """'1 claim' / '2 claims': a count with its noun in the right number."""
    return f"{count} {one if count == 1 else many}"


def _claim_of(e: LedgerEntry) -> dict | None:
    """The entry's structured claim, or the one its free-text statement parses to (the
    designer tests a parsable statement the same way, so the program must handle it too)."""
    return e.claim or parse_claim(e.statement)


def _seen_statements(entries) -> set:
    """Every statement already in the ledger, plus the canonical statement of each entry's
    claim (stored, or parsed from a free-text statement stored without one), so a generator
    skips the canonical form of a claim first proposed as prose."""
    seen = set()
    for e in entries:
        seen.add(e.statement)
        try:
            claim = _claim_of(e)
            if claim:
                seen.add(claim_statement(claim))
        except (KeyError, TypeError, AttributeError):    # a malformed claim from an edited ledger
            pass
    return seen


_KEYWORD_PARAMS = frozenset({"k", "round", "supported", "refuted", "seen"})


def _gen_name(g) -> str:
    return str(getattr(g, "name", "") or type(g).__name__)


def _convention(g) -> str:
    """How the program calls a proposer: 'bare' (a HypothesisGenerator: generate(goal, n=,
    context=)) or 'keyword' (generate(k=, round=, supported=, refuted=, seen=) or **kwargs).
    ValueError naming the proposer for anything else, so a wrong signature fails before any
    oracle call instead of with a TypeError mid-run."""
    fn = getattr(g, "generate", None)
    if not callable(fn):
        raise ValueError(f"proposer {_gen_name(g)!r} has no generate() method")
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError) as exc:
        raise ValueError(f"proposer {_gen_name(g)!r}: cannot read the generate() signature ({exc})") from exc
    if "goal" in params:
        return "bare"
    if _KEYWORD_PARAMS <= set(params) or any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return "keyword"
    raise ValueError(f"proposer {_gen_name(g)!r}: generate() must take `goal` (goal, n=, context=) or the "
                     f"keywords {', '.join(sorted(_KEYWORD_PARAMS))} (or **kwargs)")


def _takes_unsupported(g) -> bool:
    """Whether proposer `g`'s generate() names an `unsupported` parameter. Only such a proposer
    is handed the unsupported (not BH-significant) statements: they are not refuted, so they
    are never merged into `refuted`."""
    try:
        return "unsupported" in inspect.signature(g.generate).parameters
    except (TypeError, ValueError, AttributeError):
        return False


def _uses_llm(g, conv: str) -> bool:
    """Whether calling proposer `g` costs an LLM call: it says so (`uses_llm`), or it is a bare
    HypothesisGenerator (generate(goal, ...)), which drafts with the configured LLM."""
    return conv == "bare" or bool(getattr(g, "uses_llm", False))


def _design_cost(d) -> int:
    """Oracle calls one run of design `d` makes: every arm and control, `replicates` times."""
    return (len(d.arms) + len(d.controls)) * d.replicates


def _arm_means(d, res) -> dict:
    """The finite mean of each treatment arm of design `d` in result `res`."""
    out = {}
    for a in d.arms:
        v = res.means.get(a)
        if isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v):
            out[a] = float(v)
    return out


def _screen_text(h) -> str:
    """What the safety screen reads of a proposal: its statement and, for a structured claim,
    the candidates and objective it would put in front of the oracle."""
    parts = [str(h.statement or "")]
    claim = h.claim if isinstance(h.claim, dict) else None
    if claim:
        for key in ("arms", "controls"):
            v = claim.get(key)
            if isinstance(v, (list, tuple)):
                parts.extend(str(x) for x in v)
        parts.extend(str(claim.get(k)) for k in ("objective", "domain") if claim.get(k))
    return " | ".join(parts)


def _first_error(res) -> str:
    return f" ({res.errors[0]})" if getattr(res, "errors", None) else ""


class LiteratureProposer:
    """Adapter: the literature-grounded HypothesisGenerator as a program proposer.
    Passes `lessons()` (the caller supplies it; Copilot.research passes the ledger's
    deterministic lessons) as `context`, called with for_proposer=True when the callable takes
    that parameter (HypothesisLedger.lessons does), and drops proposals already in `seen`.
    Each call counts against Budget.llm_calls (`uses_llm`)."""
    name = "literature"
    uses_llm = True

    def __init__(self, hypothesis_generator, goal: str, *, lessons=lambda: ""):
        self.gen = hypothesis_generator
        self.goal = goal
        self._lessons = lessons
        try:
            self._proposer_form = "for_proposer" in inspect.signature(lessons).parameters
        except (TypeError, ValueError):
            self._proposer_form = False

    def generate(self, *, k: int, round: int, supported, refuted, seen) -> list:
        ctx = (self._lessons(for_proposer=True) if self._proposer_form else self._lessons()) or None
        hyps = self.gen.generate(self.goal, n=k, context=ctx)
        return [h for h in hyps if h.statement not in seen]


class ResearchProgram:
    def __init__(self, domains: dict, *, generators: list, ledger: HypothesisLedger | None = None,
                 kg=None, log=None, q: float = 0.1, holdout_alpha: float = 0.05, replicates: int = 4,
                 k_per_round: int = 8, budget: Budget | None = None, holdout_seed0: int = 100_000,
                 max_concurrent: int = 8, data_dir: Path | str | None = None, embed=None,
                 meta_reviewer=None, refine: bool = True, refine_p: float = 0.3, refine_factor: int = 2,
                 max_refine: int = 2, max_oracle_retries: int = 1, holdout_factor: int = 2):
        # a bad --q / alpha fails here, before any oracle call
        q = _check_level("q", q)
        holdout_alpha = _check_level("holdout_alpha", holdout_alpha)
        if not domains:
            raise ValueError("a research program needs at least one domain")
        if isinstance(k_per_round, bool) or not isinstance(k_per_round, numbers.Integral) or k_per_round < 1:
            raise ValueError(f"k_per_round must be an integer >= 1 (got {k_per_round!r})")
        self.domains = domains
        self.generators = list(generators)
        self.kg = kg
        self.log = log
        self.q = q
        self.holdout_alpha = holdout_alpha
        self.k_per_round = k_per_round
        self.budget = budget or Budget()
        self.meta_reviewer = meta_reviewer              # optional LLM: lessons text -> richer lessons (advisory)
        # adaptive refinement (sequential design): an unsupported claim with a small-ish p is
        # re-proposed with more replicates as a NEW pre-registered design in the same BH stream
        self.refine, self.refine_p, self.refine_factor, self.max_refine = refine, refine_p, refine_factor, max_refine
        self._refined: set[str] = set()
        self.replicates = max(2, replicates)
        self.data_dir = Path(data_dir) if data_dir else None
        self.ledger = ledger or self._load_ledger(embed)
        self._bind_fdr()
        self.designer = ExperimentDesigner(domains, replicates=replicates)
        self.executor = ComparisonExecutor(domains, max_concurrent=max_concurrent, log=log)
        self._designs: dict[str, object] = {}
        self._pending: dict[str, tuple] = {}            # designed-but-not-yet-tested: id -> (hyp, design)
        # oracle outages are never test outcomes: a screening that the oracle could not evaluate
        # goes back to the queue up to `max_oracle_retries` times, then becomes 'untestable'
        if (isinstance(max_oracle_retries, bool) or not isinstance(max_oracle_retries, numbers.Integral)
                or max_oracle_retries < 0):
            raise ValueError(f"max_oracle_retries must be an integer >= 0 (got {max_oracle_retries!r})")
        self.max_oracle_retries = int(max_oracle_retries)
        # the held-out replication runs each design at holdout_factor x its screening replicates
        # (failing it is permanent, so it gets more power than the screen)
        if (isinstance(holdout_factor, bool) or not isinstance(holdout_factor, numbers.Integral)
                or holdout_factor < 1):
            raise ValueError(f"holdout_factor must be an integer >= 1 (got {holdout_factor!r})")
        self.holdout_factor = int(holdout_factor)
        self.spent = Spent()                            # this run's spend (reset by run())
        self._oracle_failures: dict[str, int] = {}      # id -> failed screening attempts (this process)
        # per run (reset by run()): failed oracle calls, and the screenings / held-out
        # replications the oracle could not evaluate
        self._failed_evaluations = 0
        self._screen_failed: set[str] = set()
        self._holdout_not_run: set[str] = set()
        self._undesigned: set[str] = set()              # designed/supported entries with no design here
        self._proposer_errors: dict[str, tuple] = {}    # proposer name -> (failed calls, last error)
        self._llm_skipped = 0                           # LLM calls skipped: Budget.llm_calls spent
        self._holdout_deferred: set[str] = set()        # held-out replications the evaluations left could not fit
        self._holdout_too_big: dict[str, int] = {}      # id -> held-out cost above Budget.evaluations
        self._unfit_need: int | None = None             # pending design no run's budget can screen + replicate
        self._conventions: list[str] | None = None      # per generator, resolved at the start of run()
        # set by run(): the caller's progress callback and where the run stands, and how many
        # held-out batches have run (so run() knows whether an oracle batch ran)
        self._on_progress = None
        self._round_pos = (0, 0)                        # (this run's round, 1-based; rounds asked for)
        self._holdout_batches = 0
        # `holdout_seed0` is accepted but unused (deprecated): every design draws its screening
        # and held-out seeds from its own blocks, designer.seed_base(design, phase), which are
        # derived from the hypothesis id, so no two hypotheses and no two phases share a seed

    def _load_ledger(self, embed) -> HypothesisLedger:
        # bound to data_dir/ledger.json: a save conflicts (LedgerConflict) instead of erasing
        # entries another run wrote to the same file meanwhile
        if self.data_dir is not None:
            return HypothesisLedger.open(self.data_dir / "ledger.json", embed=embed)
        return HypothesisLedger(embed=embed)

    def _bind_fdr(self) -> None:
        """Bind the ledger to this program's (q, holdout_alpha). apply_fdr re-runs BH over the
        whole persisted stream, so a later run at a looser q would re-label earlier runs'
        claims: a ledger that already has test results and was built at other levels is
        refused (ValueError) before anything runs. A ledger without a binding (new, or written
        before the binding existed) adopts this run's levels."""
        want = {"q": self.q, "holdout_alpha": self.holdout_alpha}
        bound = self.ledger.meta.get("fdr")
        if bound is not None and any(e.p is not None for e in self.ledger.entries.values()):
            have = (bound.get("q"), bound.get("holdout_alpha")) if isinstance(bound, dict) else (bound, None)
            if have != (self.q, self.holdout_alpha):
                raise ValueError(
                    f"this ledger was built at q={have[0]!r}, holdout_alpha={have[1]!r} but this run "
                    f"requested q={self.q!r}, holdout_alpha={self.holdout_alpha!r}; pass the same values "
                    "or use a fresh AISCI_DATA_DIR — a cumulative family's guarantee cannot change "
                    "mid-stream.")
        self.ledger.meta["fdr"] = want

    def _domain_terms(self) -> list:
        """The domain names (registry keys and display names) and objectives the run works in,
        for the safety screen."""
        out = []
        for key, dom in self.domains.items():
            out.append(str(key))
            name = getattr(dom, "name", None)
            if name and str(name) != str(key):
                out.append(str(name))
            out.extend(str(o) for o in (getattr(dom, "objectives", None) or []))
        return out

    def _run_info(self) -> dict:
        """What a 'program' log event records about the run's settings."""
        return {"q": self.q, "holdout_alpha": self.holdout_alpha, "holdout_factor": self.holdout_factor,
                "domains": list(self.domains), "budget": asdict(self.budget)}

    def _save(self) -> None:
        """Save the ledger to data_dir/ledger.json and then, when the program has a knowledge
        graph with a save() method, the graph to data_dir/kg.json (both atomic), so a claim
        the ledger marks promoted or refuted reaches the graph file the same round. Nothing
        is written without a data_dir."""
        if self.data_dir is not None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.ledger.save(self.data_dir / "ledger.json")
            save = getattr(self.kg, "save", None) if self.kg is not None else None
            if callable(save):
                save(self.data_dir / "kg.json")

    def _reconcile_kg(self) -> None:
        """Write every promoted claim, and every refuted claim with a held-out p, back to the
        knowledge graph. add_claim is idempotent (content-addressed nodes, one contribution
        per statement), so this only adds what an earlier run recorded in the ledger but never
        wrote to the graph (e.g. it was killed between the ledger save and the graph save)."""
        if self.kg is None:
            return
        for e in self.ledger.by_status("promoted"):
            self._write_back(e, promoted=True)
        for e in self.ledger.by_status("refuted"):
            if e.holdout_p is not None:
                self._write_back(e, promoted=False)

    def _lineage(self, h) -> str | None:
        """The ledger parent of proposal `h`: its own `parent` when that is a ledger id. For an
        evolved claim (op 'evolve') without one, the first supported or promoted entry of the
        same domain and objective whose claim arms contain the evolved winner (h.parent when it
        names a candidate, else the claim's arms); None when there is none. Any other parent
        that is not a ledger id is dropped, so `parent` is always None or a ledger id."""
        parent = h.parent or None
        if parent is not None and parent in self.ledger.entries:
            return parent
        if h.op != "evolve":
            return None
        claim = h.claim if isinstance(h.claim, dict) else {}
        winners = {str(parent)} if parent else {str(a) for a in claim.get("arms") or []}
        for e in self.ledger.by_status("supported", "promoted"):
            c = _claim_of(e)
            if not isinstance(c, dict):
                continue
            if claim and (c.get("domain") != claim.get("domain") or c.get("objective") != claim.get("objective")):
                continue
            if winners & {str(a) for a in c.get("arms") or []}:
                return e.id
        return None

    # ---- the agents, as pure steps over the ledger ----
    def _generate(self, goal: str, r: int) -> list:
        s = self.ledger.summary()
        seen = _seen_statements(self.ledger.entries.values())
        convs = self._conventions
        if convs is None or len(convs) != len(self.generators):
            convs = self._conventions = [_convention(g) for g in self.generators]
        out = []
        for g, conv in zip(self.generators, convs):
            if _uses_llm(g, conv):
                # the LLM-call budget stops new LLM proposals, never the designs already queued
                if self.spent.llm_calls >= self.budget.llm_calls:
                    self._llm_skipped += 1
                    continue
                self.spent.llm_calls += 1
            # one failing proposer (an LLM outage, a bug) costs its own proposals for this round,
            # not the run: it is logged, counted and reported in a caveat
            try:
                if conv == "bare":                   # HypothesisGenerator(goal, n=, context=)
                    got = g.generate(goal, n=self.k_per_round, context=self.ledger.lessons(for_proposer=True))
                else:
                    kw = {}
                    if _takes_unsupported(g):
                        kw["unsupported"] = s["unsupported_statements"]
                    got = g.generate(k=self.k_per_round, round=r, supported=s["supported_statements"],
                                     refuted=s["refuted_statements"], seen=seen, **kw)
                got = list(got or [])
            except Exception as exc:
                name, err = _gen_name(g), f"{type(exc).__name__}: {exc}"
                count = self._proposer_errors.get(name, (0, ""))[0] + 1
                self._proposer_errors[name] = (count, err)
                if self.log is not None:
                    self.log.record("program_proposer_error", {"proposer": name, "round": r, "error": err})
                continue
            out.extend(got)
        return out

    def _refine_proposals(self) -> list:
        """Analyzer step: near-misses (unsupported, p < refine_p, never falsified) get a
        refined test with `refine_factor`x the replicates, up to `max_refine` deep."""
        from ..types import Hypothesis
        if not self.refine:
            return []
        out = []
        for e in self.ledger.by_status("unsupported"):
            if e.id in self._refined or e.holdout_p is not None or e.p is None or e.p >= self.refine_p:
                continue
            base = _claim_of(e)
            if base is None or base.get("domain") not in self.domains:
                continue
            depth = 0
            cur = e
            while cur.op == "refine" and cur.parent:
                depth += 1
                cur = self.ledger.get(cur.parent)
            if depth >= self.max_refine:
                continue
            reps = int(e.design_replicates or base.get("replicates") or self.replicates) * self.refine_factor
            claim = {**base, "replicates": reps}
            self._refined.add(e.id)
            out.append(Hypothesis(statement=claim_statement(claim), rationale=f"refinement of {e.id} (p={e.p:.3g})",
                                  claim=claim, kind="association", op="refine", parent=e.id, feasibility=1.0))
        return out

    def _hyp_from(self, e: LedgerEntry):
        from ..types import Hypothesis
        return Hypothesis(statement=e.statement, rationale="", claim=e.claim, id=e.id, op=e.op,
                          parent=e.parent or "", supporting=list(e.supporting),
                          feasibility=1.0 if _claim_of(e) else 0.0)

    def _design_for(self, e: LedgerEntry):
        """The design for a ledger entry — cached in-process, else rebuilt from its structured
        claim or parsable statement (a resumed ledger has entries this process never designed).
        None when nothing here can design it.

        A rebuilt design uses the replicates recorded at pre-registration (design_replicates),
        not this run's setting. If its hash still differs from the recorded design_hash (e.g. the
        simulator's configuration changed), the entry gets a note and the new hash is recorded
        BEFORE any oracle call, so nothing is ever tested under an unrecorded hash."""
        d = self._designs.get(e.id)
        if d is not None:
            return d
        claim = _claim_of(e)
        if claim is None:
            return None
        hyp = self._hyp_from(e)
        if e.design_replicates is not None:
            hyp.claim = {**claim, "replicates": e.design_replicates}
        d = self.designer.design(hyp)
        if d is None:
            return None
        if e.design_hash and e.design_hash != d.design_hash:
            e.notes.append(f"pre-registration changed on resume: {e.design_hash} -> {d.design_hash}; "
                           "re-registered")
        e.design_hash, e.design_replicates = d.design_hash, d.replicates
        self._designs[e.id] = d
        return d

    def _note_no_design(self, e: LedgerEntry) -> None:
        """A 'designed' or 'supported' entry this process cannot design (e.g. its domain is not
        loaded) stays as it is, with one note, and is reported in a caveat."""
        claim = _claim_of(e)
        dom = claim.get("domain") if isinstance(claim, dict) else None
        if dom and dom not in self.domains:
            why = f"domain {dom} not loaded"
        elif claim is None:
            why = "no structured claim"
        else:
            why = "the designer rejected the claim"
        note = f"no design in this process ({why})"
        if note not in e.notes:
            e.notes.append(note)
        self._undesigned.add(e.id)

    def _rehydrate_pending(self) -> None:
        """Queue every 'designed' entry of a resumed ledger. One the safety screen flags (it was
        designed before proposals were screened) becomes 'untestable' instead."""
        from .governance import safety_screen
        for e in self.ledger.by_status("designed"):
            if e.id not in self._pending:
                flag = safety_screen(_screen_text(self._hyp_from(e)))
                if flag["flagged"]:
                    self.ledger.mark(e.id, "untestable")
                    e.notes.append(f"safety: flagged ({', '.join(flag['reasons'])}) - routed to human review")
                    continue
                d = self._design_for(e)
                if d is not None:
                    self._pending[e.id] = (self._hyp_from(e), d)
                else:
                    self._note_no_design(e)

    def _critic(self, entry: LedgerEntry, hyp, *, free_text: bool = False) -> object | None:
        """Mechanical verdicts. Returns the design when testable. `free_text`: the proposer
        gave only a statement (its claim, if any, was parsed from it)."""
        hyp.id = entry.id
        design = self.designer.design(hyp)
        if design is None:
            self.ledger.mark(entry.id, "untestable", "no experiment designer accepted the claim")
            return None
        if not hyp.supporting and (free_text or hyp.claim is None):
            entry.notes.append("critic: ungrounded free text")
        self.ledger.mark(entry.id, "designed", design.design_hash)
        # the registration itself, so a resumed run can rebuild exactly this design
        entry.design_hash, entry.design_replicates = design.design_hash, design.replicates
        return design

    @staticmethod
    def _priority(hyp) -> tuple:
        rank = {"refine": 0, "evolve": 1}.get(hyp.op, 2)
        return (rank, -hyp.score)

    def _select(self, room: int, reserve: int | None = None) -> list:
        """This round's screening batch from the pending queue, as (hyp, design) pairs.

        Order: the queue sorted by _priority is grouped by claim domain (design.domain), and
        the domains take turns in order of first appearance, one design per turn, so every
        domain the run works in gets a share of the round. The first k_per_round - n_old turns
        take a domain's next design by priority; the later turns take an oldest design (smallest
        ledger round, ties by ledger insertion order), and that design counts as its domain's
        turn. The first of these oldest-first turns takes the oldest pending design of any
        domain, so no domain's oldest design waits forever behind the other domains' turns; the
        later ones take the oldest design among the domains still due a turn in the current
        cycle. n_old = max(1, k_per_round // 4) when more designs are pending than k_per_round
        (else 0), so a steady supply of refinements and evolved claims cannot keep older designs
        waiting forever. With one domain this is the first k_per_round - n_old designs by
        priority, then the rest oldest first.

        Walking that order, a design is taken while the batch has fewer than k_per_round designs,
        its full screening cost still fits in `room` (the evaluations left after the held-out
        replications still waiting) and, when `reserve` is given, its held-out replication cost
        still fits in `reserve` (one run's budget minus the waiting replications), so what the
        batch leaves to replicate fits the next run's budget (a claim that a later BH pass newly
        supports is not reserved for). A design that does not fit is passed over. What is not
        taken stays pending."""
        queue = sorted(self._pending.values(), key=lambda hd: self._priority(hd[0]))
        k = self.k_per_round
        n_old = max(1, k // 4) if len(queue) > k else 0
        pos = {hid: i for i, hid in enumerate(self.ledger.entries)}

        def age(hd):
            hid = hd[1].hypothesis_id
            e = self.ledger.entries.get(hid)
            return (e.round if e is not None else 0, pos.get(hid, len(pos)))

        # per domain (in order of first appearance): its designs by priority and by age
        by_prio: dict = {}
        for hd in queue:
            by_prio.setdefault(getattr(hd[1], "domain", None), []).append(hd)
        by_age = {g: sorted(items, key=age) for g, items in by_prio.items()}
        left = {g: len(items) for g, items in by_prio.items()}
        taken: set = set()                          # id() of the designs already in the order

        def next_of(items):
            while id(items[0]) in taken:
                items.pop(0)
            return items[0]

        def order():
            served: set = set()
            for i in range(len(queue)):
                live = [g for g in by_prio if left[g]]
                due = [g for g in live if g not in served]
                if not due:                         # every live domain had its turn: next cycle
                    served.clear()
                    due = live
                if i < k - n_old:
                    g = due[0]
                    hd = next_of(by_prio[g])
                else:
                    # the first oldest-first turn looks at every live domain, so a domain's
                    # oldest design cannot wait behind the other domains' turns
                    pool = live if i == k - n_old else due
                    hd = min((next_of(by_age[g]) for g in pool), key=age)
                    g = getattr(hd[1], "domain", None)
                taken.add(id(hd))
                left[g] -= 1
                served.add(g)
                yield hd
        chosen, cost, held = [], 0, 0
        for h, d in order():
            if len(chosen) >= k:
                break
            c = _design_cost(d)
            hc = c * self.holdout_factor
            if cost + c > room or (reserve is not None and held + hc > reserve):
                continue
            chosen.append((h, d))
            cost += c
            held += hc
        return chosen

    def _execute(self, designs: list, phase: str) -> list:
        """Run `designs` in one batch, each on its own seed block for `phase` ('screen' or
        'holdout'); a re-run of the same design in the same phase reuses its seeds (and the
        scheduler's cache of the evaluations that succeeded)."""
        if not designs:
            return []
        return self.executor.run_many(designs, seed_bases=[seed_base(d, phase) for d in designs])

    def _holdout_design(self, d):
        """The held-out replication of design `d`: the same comparison at holdout_factor x its
        replicates, pre-registered under the hash of that plan (with holdout_factor 1 it is the
        screening hash). Its seeds come from the design's own held-out block, which depends on
        the hypothesis id only, so a resumed run draws the same seeds."""
        hd = dataclasses.replace(d, replicates=d.replicates * self.holdout_factor)
        hd.design_hash = preregister(hd.plan())
        return hd

    def _waiting_holdouts(self) -> list:
        """(entry, held-out design) for every 'supported' entry not yet replicated, oldest
        first. A claim superseded by a refinement gets a note and is left out; so is an entry
        this process cannot design (_note_no_design)."""
        superseded = self.ledger.superseded_ids()
        pairs = []
        for e in self.ledger.by_status("supported"):
            if e.holdout_p is not None:
                continue
            if e.id in superseded:
                note = f"superseded by {superseded[e.id]}"
                if note not in e.notes:
                    e.notes.append(note)
                continue
            d = self._design_for(e)
            if d is None:
                self._note_no_design(e)
                continue
            pairs.append((e, self._holdout_design(d)))
        return pairs

    def _falsify(self, spent: Spent | None = None) -> int:
        """Held-out-seed replication of every supported claim not yet replicated, at
        holdout_factor x the screening replicates; then promote EVERY 'supported' entry whose
        recorded replication passed (holdout_p <= holdout_alpha), not only this call's: an entry
        replicated by an earlier run that stopped before promoting it (e.g. a knowledge-graph
        write-back raised) is promoted here on resume. A promoted entry is written back first
        and promoted after, so a failing write-back leaves it 'supported' (retried next time)
        rather than promoted but missing from the KG.

        A claim superseded by a refinement (ledger.superseded_ids) is neither replicated,
        promoted nor written back: its refined child is the test of that comparison. Its p
        stays in the BH family. The held-out batch takes the waiting entries oldest first while
        their full cost fits the evaluations left; the rest stay 'supported' with holdout_p
        None. Before the oracle runs, each entry in the batch gets a note with the held-out
        plan's own pre-registration hash and replicates.

        Returns the evaluations the replications still waiting would cost (an outage's retry
        included), counting only those whose cost fits Budget.evaluations: one that does not
        can never run at this budget and must not block screening."""
        spent = self.spent if spent is None else spent
        superseded = self.ledger.superseded_ids()
        room = self.budget.evaluations - spent.evaluations
        batch, cost = [], 0
        for e, hd in self._waiting_holdouts():
            c = _design_cost(hd)
            if c > self.budget.evaluations:
                self._holdout_too_big[e.id] = c
                continue
            self._holdout_too_big.pop(e.id, None)
            if cost + c > room:
                self._holdout_deferred.add(e.id)
                continue
            self._holdout_deferred.discard(e.id)
            batch.append((e, hd))
            cost += c
        for e, hd in batch:
            note = f"held-out replication pre-registered: {hd.design_hash} (replicates={hd.replicates})"
            if note not in e.notes:
                e.notes.append(note)
        fresh = []
        if batch:
            self._holdout_batches += 1
            self._progress("replicating")
            results = self._execute([hd for _, hd in batch], "holdout")
            for (e, hd), res in zip(batch, results):
                self._charge(spent, res)
                if not res.assessable:
                    # an outage is not a failed replication: no holdout_p, no refutation, no
                    # write-back; the entry stays 'supported' and the next _falsify retries it
                    e.notes.append(f"held-out replication not run: oracle failed "
                                   f"{res.failed}/{res.n + res.failed}{_first_error(res)}")
                    self._holdout_not_run.add(e.id)
                    continue
                self._holdout_not_run.discard(e.id)
                self.ledger.record_holdout(e.id, p=res.p, arm_means=_arm_means(hd, res))
                fresh.append((e, hd.replicates))
        self.ledger.apply_fdr(self.q, holdout_alpha=self.holdout_alpha)
        for e in self.ledger.by_status("supported"):
            if e.id in superseded:
                continue
            if e.holdout_p is not None and e.holdout_p <= self.holdout_alpha:
                self._write_back(e, promoted=True)
                self.ledger.promote(e.id, reason=f"held-out replication p={e.holdout_p:.3g}",
                                    holdout_alpha=self.holdout_alpha)
        for e, reps in fresh:
            if e.status == "refuted":
                e.notes.append(f"did not replicate on held-out seeds (p={e.holdout_p:.3g}, "
                               f"n={reps} per candidate)")
                self._write_back(e, promoted=False)
        return sum(c for c in (_design_cost(hd) for _, hd in self._waiting_holdouts())
                   if c <= self.budget.evaluations)

    def _charge(self, spent: Spent, res) -> None:
        """Every attempted oracle call costs budget; a successful sample served from the
        scheduler cache is free. A failed evaluation is always charged, even when the scheduler
        served it from its cache (e.g. a cached non-finite output): run_many counts `cached`
        only over successful samples."""
        spent.evaluations += res.n + res.failed - res.cached
        self._failed_evaluations += res.failed

    def _screening_failed(self, hyp, design, res) -> None:
        """A screening the oracle could not evaluate is not a test: nothing is recorded, the
        entry stays 'designed' and is queued again, until it has failed more than
        `max_oracle_retries` times; then it is 'untestable' (never 'unsupported')."""
        hid = design.hypothesis_id
        e = self.ledger.get(hid)
        k = self._oracle_failures.get(hid, 0) + 1
        self._oracle_failures[hid] = k
        self._screen_failed.add(hid)
        total = res.n + res.failed
        e.notes.append(f"oracle failed {res.failed}/{total} evaluations{_first_error(res)}; not tested")
        if k <= self.max_oracle_retries:
            self._pending[hid] = (hyp, design)
        else:
            self.ledger.mark(hid, "untestable", f"oracle failure: {res.failed} of {total} evaluations failed")

    def _failure_caveat(self) -> str | None:
        if not self._failed_evaluations:
            return None
        hit = [self.ledger.get(h) for h in self._screen_failed if h in self.ledger.entries]
        waiting = sum(1 for e in hit if e.status == "designed")
        dead = sum(1 for e in hit if e.status == "untestable")
        held = sum(1 for h in self._holdout_not_run
                   if h in self.ledger.entries and self.ledger.get(h).holdout_p is None)
        return (f"{_n(self._failed_evaluations, 'oracle evaluation', 'oracle evaluations')} failed in this "
                f"run. Hypotheses the oracle could not evaluate are not counted as tested: {waiting} still "
                f"designed (retried next run), {dead} marked untestable; "
                f"{_n(held, 'held-out replication', 'held-out replications')} could not run and stay "
                "pending (neither promoted nor refuted).")

    def _write_back(self, e: LedgerEntry, *, promoted: bool) -> None:
        claim = _claim_of(e)
        if self.kg is None or claim is None:
            return
        fn = getattr(self.kg, "add_claim", None)
        if callable(fn):
            # each arm is scored by its own mean, from the held-out run when there is one (it is
            # independent of the selection the screening mean was chosen on)
            means = e.holdout_arm_means or e.arm_means
            source = "held-out" if e.holdout_arm_means else ("screening" if e.arm_means else None)
            fn(statement=e.statement, domain=claim["domain"], objective=claim["objective"],
               arms=list(claim["arms"]), effect=e.effect or 0.0, p=e.p, arm_mean=e.arm_mean,
               arm_means=dict(means) if means else None, holdout_p=e.holdout_p, score_source=source,
               status="promoted" if promoted else "refuted")

    def _meta_review(self) -> str:
        lessons = self.ledger.lessons()
        if self.meta_reviewer is not None:
            if self.spent.llm_calls >= self.budget.llm_calls:
                self._llm_skipped += 1
                return lessons
            self.spent.llm_calls += 1
            try:
                extra = self.meta_reviewer(lessons)
                if extra:
                    lessons += "\nMeta-review: " + str(extra).strip()
            except Exception as exc:                      # advisory only — never blocks the loop
                lessons += f"\n(meta-reviewer unavailable: {type(exc).__name__})"
        return lessons

    def _progress(self, phase: str, **extra) -> None:
        """Tell the run's on_progress callback (if any) where the run stands. A failing callback
        never stops the run."""
        if self._on_progress is None:
            return
        i, n = self._round_pos
        try:
            self._on_progress({"phase": phase, "round": i, "rounds": n, **extra})
        except Exception:
            pass

    def _halt(self, should_stop, t0: float, spent: Spent) -> tuple | None:
        """Checked between oracle batches: ('cancelled', '') when should_stop() is true, else
        ('budget', 'seconds') when the time budget is spent, else None. Updates spent.seconds."""
        if should_stop is not None and should_stop():
            return "cancelled", ""
        spent.seconds = time.time() - t0
        if spent.seconds >= self.budget.seconds:
            return "budget", "seconds"
        return None

    def _new_counts(self, was_promoted: set, was_tested: set) -> tuple:
        """(tested, promoted) during this run: entries that got their p-value, and promotions."""
        tested = sum(1 for e in self.ledger.entries.values() if e.p is not None and e.id not in was_tested)
        promoted = sum(1 for e in self.ledger.by_status("promoted") if e.id not in was_promoted)
        return tested, promoted

    # ---- the loop ----
    def run(self, goal: str, *, rounds: int = 3, should_stop=None, on_progress=None) -> ProgramResult:
        """Run up to `rounds` (>= 1) rounds. The ledger (and the knowledge graph, see _save) is
        saved after every round and on every exit after the safety screen, including an
        exception (logged as a 'program' event with stopped='error'). When the safety screen
        flags the goal, a domain name or an objective, the run returns before the loop and
        saves nothing.

        `should_stop` (a no-argument callable) and the time budget (Budget.seconds) are checked
        between oracle batches: at the top of each round, after the round's held-out batch of
        waiting replications (when one ran) and after the screening batch, before the held-out
        replication. On a halt the rest of the round is skipped, BH is applied to what was
        recorded, the ledger is saved and the run stops with stopped_reason 'cancelled' or
        'budget' (budget_kind 'seconds'); tested entries keep their results, and supported ones
        wait for a later run's held-out replication.

        `on_progress` (a callable taking one dict) is told each step of a round: {'phase':
        'replicating' | 'proposing' | 'testing', 'round': i, 'rounds': n} (i counts this run's
        rounds from 1), and after each round's save {'phase': 'round done', 'round', 'rounds',
        'evaluations', 'budget_evaluations', 'seconds', 'budget_seconds', 'tested', 'promoted'},
        where tested and promoted are this run's counts. An exception it raises is ignored."""
        from .governance import safety_screen
        if isinstance(rounds, bool) or not isinstance(rounds, numbers.Integral) or rounds < 1:
            raise ValueError(f"rounds must be an integer >= 1 (got {rounds!r})")
        rounds = int(rounds)
        for name, fn in (("should_stop", should_stop), ("on_progress", on_progress)):
            if fn is not None and not callable(fn):
                raise ValueError(f"{name} must be a callable or None (got {fn!r})")
        # resolve every proposer's calling convention before any work (a bad signature is a
        # ValueError naming it, not a TypeError in the first round)
        self._conventions = [_convention(g) for g in self.generators]
        t0 = time.time()
        spent = self.spent = Spent()
        self._failed_evaluations = 0
        self._screen_failed, self._holdout_not_run = set(), set()
        self._undesigned = set()
        self._proposer_errors = {}
        self._llm_skipped = 0
        self._holdout_deferred = set()
        self._holdout_too_big = {}
        self._unfit_need = None
        self._on_progress = on_progress
        self._round_pos = (0, rounds)
        stopped = "rounds"
        rounds_run = 0
        saved = False                     # True while the file holds everything recorded so far
        safety = safety_screen(" | ".join([goal, *self._domain_terms()]))
        if safety["flagged"]:
            # dual-use: route to the human biosecurity gate BEFORE any proposal or evaluation
            s = self.ledger.summary()
            promoted = self.ledger.by_status("promoted")
            if self.log is not None:
                self.log.record("program", {"goal": goal, "rounds": 0, "stopped": "safety", "safety": safety,
                                            "gate": safety["action"], "tested": s["tested"], "tested_new": 0,
                                            "evaluations": 0, "promoted": 0, "promoted_statements": [],
                                            "ledger_promoted": len(promoted), **self._run_info()})
            return ProgramResult(goal=goal, rounds_run=0, stopped_reason="safety", gate=safety["action"],
                                 promoted=promoted, supported=len(s["supported_statements"]),
                                 tested=s["tested"], summary=s, domains=dict(self.domains),
                                 fdr=self.ledger.fdr_info(),
                                 caveats=[f"SAFETY: goal or domains flagged ({', '.join(safety['reasons'])}) — "
                                          f"no experiments were run; {safety['action']}."])
        # what the ledger held before this run, so the result can tell this run's work apart
        was_promoted = {e.id for e in self.ledger.by_status("promoted")}
        was_tested = {e.id for e in self.ledger.entries.values() if e.p is not None}
        was_present = set(self.ledger.entries)
        budget_kind = ""
        halted = False                    # stopped between oracle batches (should_stop or time)
        try:
            # every promoted / refuted claim the ledger holds reaches the graph, including ones
            # an earlier run recorded but never wrote back (idempotent re-writes otherwise)
            self._reconcile_kg()
            # round tags continue from the highest round recorded in the ledger; a round that
            # added no entry leaves no tag, so a resumed run can reuse its number (seeds come
            # from each hypothesis's own blocks, never from the round number)
            r0 = max((e.round for e in self.ledger.entries.values()), default=-1) + 1
            self._rehydrate_pending()
            for r in range(r0, r0 + rounds):
                saved = False
                self._round_pos = (r - r0 + 1, rounds)
                halt = self._halt(should_stop, t0, spent)
                if halt is None:
                    # held-out replication of supported claims comes first: a claim screened by an
                    # earlier round or run is replicated (and promoted) before anything new is screened
                    batches = self._holdout_batches
                    waiting = self._falsify(spent)
                    if self._holdout_batches != batches:
                        halt = self._halt(should_stop, t0, spent)
                if halt is not None:
                    (stopped, budget_kind), halted = halt, True
                    break
                self._progress("proposing")
                hyps = self._refine_proposals() + self._generate(goal, r)
                for h in hyps:
                    free_text = h.claim is None
                    if free_text:
                        # a parsable statement is stored with its claim, so the ledger dedups it
                        # against the canonical structured form of the same comparison
                        parsed = parse_claim(h.statement)
                        if parsed and parsed.get("domain") in self.domains:
                            h.claim = parsed
                    e = self.ledger.add(h.statement, claim=h.claim, round=r, parent=self._lineage(h),
                                        op=h.op, supporting=h.supporting)
                    if e.status != "proposed":
                        continue
                    flag = safety_screen(_screen_text(h))
                    if flag["flagged"]:
                        # a proposer's claim (an LLM's included) gets the goal's screen: it is
                        # kept for the human reviewer but never designed or run
                        self.ledger.mark(e.id, "untestable")
                        e.notes.append(f"safety: flagged ({', '.join(flag['reasons'])}) - routed to human review")
                        continue
                    d = self._critic(e, h, free_text=free_text)
                    if d is not None:
                        self._designs[e.id] = d
                        self._pending[e.id] = (h, d)
                if not self._pending:
                    stopped = "no_new_testable"
                    break
                # everything designed and not yet tested competes for what the waiting held-out
                # replications leave of this round's oracle budget; what is not selected stays
                # pending (never stranded)
                chosen = self._select(self.budget.evaluations - spent.evaluations - waiting,
                                      self.budget.evaluations - waiting)
                if not chosen:
                    stopped, budget_kind = "budget", "evaluations"   # no pending design fits what is left
                    need = min((_design_cost(d) * self.holdout_factor for _, d in self._pending.values()),
                               default=None)
                    if need is not None and need > self.budget.evaluations:
                        self._unfit_need = need
                    break
                selected = [d for _, d in chosen]
                for d in selected:
                    self._pending.pop(d.hypothesis_id, None)
                self._progress("testing")
                results = self._execute(selected, "screen")
                rounds_run += 1                   # a round counts once its screening has run
                succeeded = 0
                for (h, d), res in zip(chosen, results):
                    self._charge(spent, res)
                    succeeded += res.n
                    if not res.assessable:
                        self._screening_failed(h, d, res)
                        continue
                    self.ledger.record_test(d.hypothesis_id, p=res.p, effect=res.effect, n=res.n,
                                            design_hash=d.design_hash, arm_mean=res.means.get(d.arms[0]),
                                            arm_means=_arm_means(d, res),
                                            oracle=str(getattr(d, "simulator", "") or ""))
                if selected and succeeded == 0:
                    # the oracle returned nothing for a whole batch: stop instead of spending the
                    # budget on retries (the designs stay queued for the next run)
                    stopped = "oracle_failed"
                    break
                self.ledger.apply_fdr(self.q, holdout_alpha=self.holdout_alpha)
                halt = self._halt(should_stop, t0, spent)
                if halt is not None:
                    # the screening results stand; their held-out replication waits for a later run
                    (stopped, budget_kind), halted = halt, True
                    if self.log is not None:
                        # a round whose screening ran is recorded, halted or not
                        self.log.record("program_round", {"goal": goal, "round": r, **{k: v for k, v in
                                        self.ledger.summary().items() if isinstance(v, int)},
                                        "evaluations": spent.evaluations, "halted": stopped})
                    break
                self._falsify(spent)
                spent.seconds = time.time() - t0
                if self.log is not None:
                    self.log.record("program_round", {"goal": goal, "round": r, **{k: v for k, v in
                                    self.ledger.summary().items() if isinstance(v, int)},
                                    "evaluations": spent.evaluations})
                self._save()
                saved = True
                tested_now, promoted_now = self._new_counts(was_promoted, was_tested)
                self._progress("round done", evaluations=spent.evaluations,
                               budget_evaluations=self.budget.evaluations, seconds=spent.seconds,
                               budget_seconds=self.budget.seconds, tested=tested_now, promoted=promoted_now)
                kind = self.budget.limit_reached(spent)
                if kind:
                    stopped, budget_kind = "budget", kind
                    break
            if halted:
                # what the round recorded before the halt goes through BH and into the file
                self.ledger.apply_fdr(self.q, holdout_alpha=self.holdout_alpha)
                self._save()
                saved = True
            lessons = self._meta_review()
            s = self.ledger.summary()
            promoted = self.ledger.by_status("promoted")
            res = ProgramResult(goal=goal, rounds_run=rounds_run, promoted=promoted, first_round=r0,
                                supported=len(s["supported_statements"]), tested=s["tested"],
                                evaluations=spent.evaluations, stopped_reason=stopped, lessons=lessons,
                                summary=s,
                                failed_evaluations=self._failed_evaluations,
                                promoted_new=[e for e in promoted if e.id not in was_promoted],
                                tested_new=sum(1 for e in self.ledger.entries.values()
                                               if e.p is not None and e.id not in was_tested),
                                budget_kind=budget_kind,
                                entries_new=[e for e in self.ledger.entries.values() if e.id not in was_present],
                                tested_entries_new=[e for e in self.ledger.entries.values()
                                                    if e.p is not None and e.id not in was_tested],
                                domains=dict(self.domains), fdr=self.ledger.fdr_info(),
                                caveats=["These are in-silico estimates, not experimental validation. Promoted "
                                         "claims still need a human review.",
                                         f"Each claim was promoted when Benjamini-Hochberg at q={self.q} over the "
                                         "hypotheses tested so far rejected it and it replicated on held-out seeds "
                                         f"at alpha={self.holdout_alpha}; promotions are not withdrawn when later "
                                         "tests are added."])
            lapsed = s.get("promoted_not_significant", 0)
            if lapsed:
                res.caveats.append(f"{_n(lapsed, 'promoted claim is', 'promoted claims are')} no longer "
                                   f"BH-significant over the current {s['tested']}-hypothesis stream.")
            failure = self._failure_caveat()
            if failure:
                res.caveats.append(failure)
            for name, (count, err) in self._proposer_errors.items():
                res.caveats.append(f"Proposer {name} failed in {_n(count, 'round', 'rounds')}: {err}")
            deferred = sum(1 for h in self._holdout_deferred
                           if h in self.ledger.entries and self.ledger.get(h).status == "supported"
                           and self.ledger.get(h).holdout_p is None)
            if deferred:
                res.caveats.append(f"{_n(deferred, 'supported claim was', 'supported claims were')} not replicated on held-out seeds: the "
                                   "evaluations left in this run could not fit the replication. They stay "
                                   "'supported' (not promoted); a later run replicates them before it "
                                   "screens any new design (the next run, when they fit its budget).")
            too_big = {h: c for h, c in self._holdout_too_big.items()
                       if h in self.ledger.entries and self.ledger.get(h).status == "supported"
                       and self.ledger.get(h).holdout_p is None}
            if too_big:
                res.caveats.append(f"{_n(len(too_big), 'supported claim', 'supported claims')} can never be replicated at this budget: "
                                   f"a held-out replication needs up to {max(too_big.values())} evaluations, "
                                   f"more than Budget.evaluations={self.budget.evaluations}. They stay "
                                   "'supported' (not promoted); a run with a larger budget replicates them.")
            if self._unfit_need is not None:
                res.caveats.append(f"No pending design could be screened: the cheapest one's held-out replication "
                                   f"would need {self._unfit_need} evaluations, more than "
                                   f"Budget.evaluations={self.budget.evaluations}, so it stays 'designed'.")
            if self._llm_skipped:
                res.caveats.append(f"{_n(self._llm_skipped, 'LLM call', 'LLM calls')} (LLM proposers or the meta-reviewer) "
                                   f"{'was' if self._llm_skipped == 1 else 'were'} "
                                   f"skipped: the LLM-call budget (llm_calls={self.budget.llm_calls}) was "
                                   "spent; designs already queued still ran.")
            if halted:
                superseded = self.ledger.superseded_ids()
                waiting_now = sum(1 for e in self.ledger.by_status("supported")
                                  if e.holdout_p is None and e.id not in superseded)
                why = "stopped by request" if stopped == "cancelled" else "time budget reached"
                note = (f"The run stopped between oracle batches ({why}) after "
                        f"{_n(rounds_run, 'screening round', 'screening rounds')}; "
                        "what was tested is saved.")
                if waiting_now:
                    note += (f" {_n(waiting_now, 'supported claim awaits its', 'supported claims await their')} held-out replication (not "
                             f"promoted); a later run replicates {'it' if waiting_now == 1 else 'them'} before it screens any new design.")
                res.caveats.append(note)
            if self._undesigned:
                res.caveats.append(f"{_n(len(self._undesigned), 'designed or supported hypothesis has', 'designed or supported hypotheses have')} no design in "
                                   "this process (e.g. their domain is not loaded) and were neither tested nor "
                                   "replicated; see their ledger notes.")
            if self.log is not None:
                # 'promoted' / 'promoted_statements' are this run's; 'ledger_promoted' the ledger's
                self.log.record("program", {"goal": goal, "rounds": rounds_run, "promoted": len(res.promoted_new),
                                            "promoted_statements": [e.statement for e in res.promoted_new],
                                            "ledger_promoted": len(res.promoted),
                                            "tested": res.tested, "tested_new": res.tested_new,
                                            "evaluations": res.evaluations,
                                            "failed_evaluations": res.failed_evaluations,
                                            "stopped": stopped, "budget_kind": budget_kind,
                                            "gate": "pending-human-review", **self._run_info()})
            return res
        except BaseException as exc:
            if self.log is not None:
                self.log.record("program", {"goal": goal, "rounds": rounds_run,
                                            "stopped": "error" if isinstance(exc, Exception) else "interrupted",
                                            "error": f"{type(exc).__name__}: {exc}",
                                            "tested": self.ledger.summary()["tested"],
                                            "evaluations": spent.evaluations,
                                            "failed_evaluations": self._failed_evaluations,
                                            "gate": "pending-human-review", **self._run_info()})
            raise
        finally:
            # every exit (no_new_testable, oracle_failed, an exception) leaves the evaluations
            # already recorded in the ledger file
            if not saved:
                self._save()
