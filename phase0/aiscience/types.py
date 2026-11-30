"""Shared data types. Kept dependency-free (stdlib only)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Paper:
    """A source document from the corpus."""
    id: str                      # stable id (arxiv_id | doi | hashed title)
    title: str
    abstract: str
    year: Optional[int] = None
    venue: str = ""
    authors: tuple[str, ...] = ()
    doi: str = ""
    arxiv_id: str = ""
    url: str = ""
    citations: Optional[int] = None
    categories: tuple[str, ...] = ()
    source: str = ""             # collector source (arxiv/openalex/pubmed/...), for corpus stats

    @property
    def cite_key(self) -> str:
        return self.arxiv_id or self.doi or self.id


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text with provenance back to its Paper.

    Ids: '<paper_id>::t' for the title (ordinal 0), '<paper_id>::N' for abstract chunks (ordinal N),
    '<paper_id>::ftN' for full-text body chunks (ordinal 1000+N). Use `paper_id` to get the paper;
    do not parse it out of the id."""
    id: str
    paper_id: str
    text: str
    section: str = "abstract"
    ordinal: int = 0


@dataclass
class Hit:
    """A retrieval result. `score` is the reciprocal-rank-fused (dense + sparse) score; a
    cross-encoder's score goes in the separate `rerank` field. `summary` and `relevance` are
    filled by the RCS (retrieve-contextual-summarize) stage."""
    chunk: Chunk
    paper: Paper
    score: float
    dense: float = 0.0
    sparse: float = 0.0
    rerank: float = 0.0                   # cross-encoder rerank score (0 when no reranker)
    relevance: Optional[float] = None     # RCS LLM relevance 0..10
    summary: str = ""                     # RCS contextual summary
    promoted: bool = False                # title hit swapped for its paper's body passage

    @property
    def citation(self) -> str:
        y = f", {self.paper.year}" if self.paper.year else ""
        return f"{self.paper.title}{y} [{self.paper.cite_key}]"


@dataclass
class Claim:
    """One assertion in a generated answer, mapped to the passage it cites.

    Two distinct integrity properties (architecture/16):
      grounded      : some retrieved passage supports the claim (anti-fabrication).
      cited_precise : the model's original [P#] supported it (writer attribution).
    `passage_id` is the *attributed* passage (re-cited to the supporting one when
    sentence-grounded attribution is on); `supported` == grounded is the trust verdict.
    """
    text: str
    passage_id: Optional[str]    # Chunk.id this claim is attributed to (its support)
    supported: Optional[bool] = None
    entailment: float = 0.0
    grounded: Optional[bool] = None       # any retrieved passage supports it
    cited_precise: Optional[bool] = None  # the model's original citation was correct


@dataclass
class Answer:
    """A grounded answer: prose + inline [P#] citations + verification verdict."""
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    degraded: bool = False        # LLM was flaky/unavailable -> rerank/synthesis fell back
    relevance_unverified: bool = False  # RCS fully degraded -> relevance floor couldn't run
    relevance_marginal: bool = False    # lead hit only marginally cleared the floor -> may be off-topic
    top_relevance: Optional[float] = None  # max RCS relevance over every surviving hit, cited or not (0..10)
    rcs_failures: int = 0         # retrieval-stage failures (RCS scoring/summary and reranker), per answer
    verifier: str = ""            # which claim verifier checked this answer (stub/llm/nli)
    verifier_failures: int = 0    # claims the verifier could not check because it raised (not "unsupported")
    degraded_reason: str = ""     # first error behind `degraded` (exception type + message), "" when none
    reranker: str = ""            # name of the reranker that ran for this answer ('none' when absent)
    reranker_failed: bool = False  # the reranker raised or returned unusable scores; fused order kept

    @property
    def grounding(self) -> float:
        """Fraction of extracted claims whose text is supported by (traceable to) a cited passage.
        This is a FAITHFULNESS / anti-fabrication signal — NOT a correctness or relevance score. It
        is ~1.0 for the extractive stub (every sentence is quoted from its source), so it must not be
        presented to a user as answer-confidence."""
        if not self.claims:
            return 0.0
        # Conservative: an unverified claim (supported is None) counts as unsupported, so a
        # degraded/absent verifier lowers grounding rather than silently inflating it.
        return sum(1 for c in self.claims if c.supported) / len(self.claims)

    # Back-compat alias — historically called "confidence", but the number measures grounding, not
    # confidence-in-correctness; kept so existing callers/tests keep working. Prefer `.grounding`.
    @property
    def confidence(self) -> float:
        return self.grounding


@dataclass
class Hypothesis:
    """A candidate hypothesis grounded in retrieved evidence."""
    statement: str
    rationale: str
    supporting: list[str] = field(default_factory=list)   # citation keys
    # 1 - max similarity to the retrieved passages of papers other than the hypothesis's source(s),
    # 0..1. Not a prior-art search. When no other paper's passage was retrieved there is nothing to
    # compare against and the value is a fixed placeholder (see HypothesisGenerator._novelties).
    novelty: float = 0.0
    feasibility: float = 0.0      # heuristic 0..1
    kind: str = "association"     # "association" | "proposed-mechanism" (see 11 §A4)
    # Structured, machine-testable form (discovery/designer.py). None = free text; the
    # ExperimentDesigner decides testability. {kind, domain, objective, arms, controls}
    claim: Optional[dict] = None
    id: str = ""                  # ledger id once registered
    parent: str = ""              # ledger id this was evolved/combined from
    op: str = "generate"          # generate | evolve | combine | domain
    # which path produced it: 'llm', 'extractive' (stub LLM) or 'extractive-fallback:<reason>'
    generator: str = ""

    @property
    def score(self) -> float:
        # w_f >= 0.4 per Si et al. (corpus 2409.04109): don't reward untestable novelty.
        return 0.6 * self.novelty + 0.4 * self.feasibility
