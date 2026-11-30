"""Hypothesis scoring: feasibility must vary with evidence, novelty must not be
an artefact of title length, `kind` must come from an explicit label, and the
stub statement must carry the retrieved finding rather than a restated title."""
from __future__ import annotations

import pytest

from aiscience.knowledge.ingest import build_chunks
from aiscience.knowledge.retrieval import Retriever
from aiscience.knowledge.store import InMemoryVectorStore
from aiscience.models.embeddings import StubEmbedder
from aiscience.models.gateway import StubLLM
from aiscience.reasoning.hypotheses import HypothesisGenerator, _parse_kind, feasibility, is_specific
from aiscience.types import Paper


def _retriever(papers: list[Paper]) -> Retriever:
    store = InMemoryVectorStore(StubEmbedder(dim=128))
    store.index(papers, build_chunks(papers))
    return Retriever(store, StubLLM())


# ---- (a) feasibility: monotone in distinct supporting papers, < 1 when vague ----
def test_feasibility_increases_with_support_and_is_below_one_when_vague():
    vague = "Test whether the approach can advance the goal: improve yield."
    f1 = feasibility(vague, 1, is_specific(vague))
    f2 = feasibility(vague, 2, is_specific(vague))
    f3 = feasibility(vague, 3, is_specific(vague))
    assert f1 < f2 < f3
    assert f1 < 1.0
    assert not is_specific(vague)
    # same evidence, concrete object + measurable cue -> higher feasibility
    specific = "Test whether Bayesian optimization increases palladium catalyst yield by 12%."
    assert is_specific(specific)
    assert feasibility(specific, 1, True) > f1
    assert feasibility(specific, 3, True) <= 1.0


# ---- (b) stub hypotheses from one goal do not all share one feasibility ----
def test_stub_feasibility_varies_across_hypotheses():
    papers = [
        Paper(id="a", arxiv_id="a", title="Bayesian optimization for catalyst yield",
              abstract="Bayesian optimization improves the reaction yield of a palladium catalyst "
                       "with fewer experiments."),
        Paper(id="b", arxiv_id="b", title="Active learning for catalyst yield",
              abstract="Active learning improves the reaction yield of a palladium catalyst, "
                       "reducing experiments."),
        Paper(id="c", arxiv_id="c", title="Microwave heating for catalyst yield",
              abstract="Microwave heating raises catalyst yield through uniform thermal "
                       "gradients in flow reactors."),
    ]
    r = _retriever(papers)
    hyps = HypothesisGenerator(r, r.llm).generate("improve catalyst yield", n=3)
    assert len(hyps) == 3
    assert len({h.feasibility for h in hyps}) > 1
    # a and b corroborate each other (palladium / reaction / experiments); c stands alone
    by_key = {h.supporting[0]: h for h in hyps}
    assert by_key["a"].feasibility == by_key["b"].feasibility > by_key["c"].feasibility
    assert set(by_key["a"].supporting) == {"a", "b"}
    assert by_key["c"].supporting == ["c"]


# ---- (c) novelty is not a function of title length ----
def test_novelty_independent_of_title_length():
    abstract = ("Bayesian optimization improves the reaction yield of a palladium catalyst "
                "with fewer experiments.")
    papers = [
        Paper(id="s", arxiv_id="s", title="Yield", abstract=abstract),
        Paper(id="l", arxiv_id="l", abstract=abstract,
              title="A very long and descriptive title about improving palladium catalyst "
                    "yield with Bayesian optimization over many sequential experiments"),
    ]
    r = _retriever(papers)
    hyps = HypothesisGenerator(r, r.llm).generate("improve catalyst yield", n=2)
    assert len(hyps) == 2
    by_key = {h.supporting[0]: h for h in hyps}
    # identical content -> identical novelty, whatever the title length
    assert abs(by_key["s"].novelty - by_key["l"].novelty) < 1e-6


def test_novelty_excludes_source_paper():
    # one relevant paper: the source is excluded (self-similarity to its own indexed passage would
    # give ~0), which leaves nothing to compare against -> a neutral, flagged value, not the maximum
    papers = [Paper(id="a", arxiv_id="a", title="Bayesian optimization for catalyst yield",
                    abstract="Bayesian optimization improves the reaction yield of a palladium "
                             "catalyst with fewer experiments.")]
    r = _retriever(papers)
    hyps = HypothesisGenerator(r, r.llm).generate("improve catalyst yield", n=1)
    assert len(hyps) == 1
    assert hyps[0].novelty == 0.5                      # not 1.0, and not the ~0 of self-similarity
    assert "Novelty not assessed" in hyps[0].rationale
    assert "not a prior-art search" in hyps[0].rationale


# ---- (d) kind is parsed from an explicit `Kind:` line ----
class _FakeLLM(StubLLM):
    name = "fake"

    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> str:
        assert "Kind: association" in prompt and "Kind: proposed-mechanism" in prompt
        assert "association | proposed-mechanism" not in prompt      # no two-choice line to echo
        return (
            "1. Hypothesis ALPHA: the mechanism of ligand exchange raises yield [a].\n"
            "Kind: association\n"
            "\n"
            "2. Hypothesis BETA: solvent polarity gates the rate-limiting step [a].\n"
            "Kind: mechanism\n"
            "\n"
            "3. Hypothesis GAMMA: a proposed mechanism with no label line [a].\n"
        )


def test_kind_parsed_from_label_not_from_word_mechanism():
    papers = [Paper(id="a", arxiv_id="a", title="Bayesian optimization for catalyst yield",
                    abstract="Bayesian optimization improves the reaction yield of a palladium "
                             "catalyst with fewer experiments.")]
    r = _retriever(papers)
    hyps = HypothesisGenerator(r, _FakeLLM()).generate("improve catalyst yield", n=3)
    kinds = {}
    for h in hyps:
        for tag in ("ALPHA", "BETA", "GAMMA"):
            if tag in h.statement:
                kinds[tag] = h.kind
    assert kinds == {"ALPHA": "association", "BETA": "proposed-mechanism", "GAMMA": "association"}
    for h in hyps:
        assert "Kind:" not in h.statement
        assert h.supporting == ["a"]


# ---- (e) stub statements carry the finding, not just the title ----
def test_stub_statement_contains_finding_not_only_title():
    papers = [Paper(id="a", arxiv_id="a", title="Bayesian optimization for catalyst yield",
                    abstract="Bayesian optimization improves the reaction yield of a palladium "
                             "catalyst with fewer experiments.")]
    r = _retriever(papers)
    hyps = HypothesisGenerator(r, r.llm).generate("improve catalyst yield", n=1)
    assert len(hyps) == 1
    stmt = hyps[0].statement
    assert "palladium" in stmt.lower()                 # the finding, not the title
    assert "improve catalyst yield" in stmt            # the goal
    assert "[a]" in stmt                               # the citation
    assert len(stmt) <= 300


def test_stub_skips_hypothesis_whose_only_passage_is_the_title():
    # a paper with no body: its only passage IS the title -> a restated-title
    # hypothesis would be vacuous, so none is emitted
    papers = [Paper(id="a", arxiv_id="a", title="Improve catalyst yield", abstract="")]
    r = _retriever(papers)
    assert HypothesisGenerator(r, r.llm).generate("improve catalyst yield", n=1) == []


def test_llm_blocks_that_are_only_a_kind_label_are_dropped(store):
    """Seen on a real qwen2.5:3b run: a trailing block containing only `Kind: association`
    became an empty-statement hypothesis."""
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.models.gateway import StubLLM
    from aiscience.reasoning.hypotheses import HypothesisGenerator

    class FakeLLM(StubLLM):
        name = "fake"
        def complete(self, prompt, max_tokens=0, **kw):
            return ("Bayesian optimization improves palladium catalyst yield by 12% via acquisition tuning. "
                    "[1]\nKind: association\n\nKind: mechanism\n")
    gen = HypothesisGenerator(Retriever(store, StubLLM()), FakeLLM())
    hyps = gen.generate("improve catalyst yield with Bayesian optimization", n=5)
    assert hyps and all(len(h.statement.split()) >= 3 for h in hyps)


def test_is_specific_ignores_digits_inside_citation_tags():
    from aiscience.reasoning.hypotheses import is_specific
    assert not is_specific("Test whether the approach improves things [2301.12345] can advance: goal")
    assert is_specific("Test whether the approach improves yield by 12% [2301.12345] can advance: goal")


# ---- KIND is read against an exact vocabulary ----
class _KindLLM(StubLLM):
    name = "fake"

    def __init__(self, kind_value: str):
        self.kind_value = kind_value

    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> str:
        return ("HYPOTHESIS: Solvent polarity gates the rate-limiting step of palladium catalysis.\n"
                "CITES: a\n"
                f"KIND: {self.kind_value}\n")


@pytest.mark.parametrize("value, expected", [
    ("association | proposed-mechanism", "association"),       # the old prompt's template line, echoed
    ("association (no mechanism established)", "association"),
    ("not a mechanism", "association"),
    ("association; mechanism unknown", "association"),
    ("association", "association"),
    ("", "association"),
    ("proposed-mechanism", "proposed-mechanism"),
    ("mechanism", "proposed-mechanism"),
    ("**Proposed mechanism.**", "proposed-mechanism"),
    ("causal mechanism (hypothesised)", "proposed-mechanism"),
])
def test_kind_uses_an_exact_vocabulary(value, expected):
    papers = [Paper(id="a", arxiv_id="a", title="Bayesian optimization for catalyst yield",
                    abstract="Bayesian optimization improves the reaction yield of a palladium "
                             "catalyst with fewer experiments.")]
    r = _retriever(papers)
    hyps = HypothesisGenerator(r, _KindLLM(value)).generate("improve catalyst yield", n=1)
    assert len(hyps) == 1 and hyps[0].supporting == ["a"]
    assert hyps[0].kind == expected
    assert _parse_kind(value) == expected


# ---- Novelty uses the same reference set for LLM and extractive hypotheses ----
_RC08_PAPERS = [
    Paper(id="a", arxiv_id="2301.00001", title="Bayesian optimization for catalyst yield",
          abstract="Bayesian optimization improves palladium catalyst yield with fewer experiments."),
    Paper(id="b", arxiv_id="2301.00002", title="Ligand screening for catalyst yield",
          abstract="Ligand screening increases palladium catalyst yield in cross-coupling reactions."),
    Paper(id="c", arxiv_id="2301.00003", title="Microwave heating for catalyst yield",
          abstract="Microwave heating raises catalyst yield through uniform heating in flow reactors."),
]


class _CitingLLM(StubLLM):
    name = "fake"

    def __init__(self, cites: str):
        self.cites = cites

    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> str:
        return ("HYPOTHESIS: Bayesian optimization improves palladium catalyst yield with fewer experiments.\n"
                f"CITES: {self.cites}\nKIND: association\n")


def test_citing_more_papers_does_not_raise_novelty():
    r = _retriever(list(_RC08_PAPERS))
    one = HypothesisGenerator(r, _CitingLLM("2301.00001")).generate("improve palladium catalyst yield", n=1)
    many = HypothesisGenerator(r, _CitingLLM("2301.00001, 2301.00002, 2301.00003")).generate(
        "improve palladium catalyst yield", n=1)
    assert len(one) == len(many) == 1
    assert many[0].supporting == ["2301.00001", "2301.00002", "2301.00003"]
    assert many[0].novelty == one[0].novelty < 1.0
    assert "Novelty not assessed" not in many[0].rationale


def test_novelties_tolerate_an_embedder_failure():
    r = _retriever(list(_RC08_PAPERS))
    hits = r.retrieve("improve palladium catalyst yield", k_final=8)
    gen = HypothesisGenerator(r, r.llm)

    class _Broken:
        name = "broken"
        def embed(self, texts): raise RuntimeError("embedder down")
        def embed_query(self, texts): raise RuntimeError("embedder down")

    class _StoreProxy:                          # the same store, with an embedder that fails
        embedder = _Broken()
        vectors_for = None                      # force the embed() path
        def __getattr__(self, name): return getattr(r.store, name)

    gen.retriever = type("R", (), {"store": _StoreProxy()})()
    unknown: list[int] = []
    out = gen._novelties(["s one", "s two"], [{"a"}, {"b"}], hits, unknown=unknown)
    assert out == [0.5, 0.5] and unknown == [0, 1]


def test_generate_tolerates_a_store_without_an_embedder():
    r = _retriever(list(_RC08_PAPERS))

    class _NoEmbedderStore:                     # delegates everything except `embedder`
        def __getattr__(self, name):
            if name == "embedder":
                raise AttributeError(name)
            return getattr(r.store, name)

    r2 = Retriever(_NoEmbedderStore(), StubLLM())
    hyps = HypothesisGenerator(r2, StubLLM()).generate("improve palladium catalyst yield", n=2)
    assert hyps and all(0.0 <= h.novelty <= 1.0 for h in hyps)


# ---- Extractive specificity is judged on the finding, not on how the goal was typed ----
def test_extractive_specificity_ignores_the_goal_text():
    papers = [Paper(id="a", arxiv_id="a", title="Notes on yield",
                    abstract="Yield was discussed at length in earlier work on the topic.")]
    r = _retriever(papers)
    gen = HypothesisGenerator(r, r.llm)
    feas = {}
    for goal in ("improve yield", "Improve yield", "improve catalyst yield"):
        hyps = gen.generate(goal, n=1)
        assert len(hyps) == 1 and hyps[0].supporting == ["a"]
        feas[goal] = hyps[0].feasibility
    assert len(set(feas.values())) == 1, feas          # the goal alone no longer makes it 'specific'
    assert feas["improve yield"] == feasibility("", 1, False)


def test_extractive_skips_title_only_hits_without_starving_the_output():
    from aiscience.types import Chunk, Hit
    gen = HypothesisGenerator.__new__(HypothesisGenerator)          # _extractive is pure over hits

    def hit(pid, title, text):
        return Hit(chunk=Chunk(id=f"{pid}::0", paper_id=pid, text=text),
                   paper=Paper(id=pid, arxiv_id=pid, title=title, abstract=""), score=1.0, summary=text)
    hits = [hit("t1", "Catalyst yield", "Catalyst yield"),
            hit("t2", "Palladium catalysis", "Palladium catalysis"),
            hit("x", "Ligand screening", "Ligand screening increases palladium catalyst yield.")]
    out = gen._extractive("improve catalyst yield", hits, n=1)
    assert [h.supporting[0] for h in out] == ["x"]
