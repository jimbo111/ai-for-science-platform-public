"""Sentence-grounded attribution in the trust layer.

A weak self-hosted writer (e.g. qwen2.5:3b) produces faithful prose but
misattributes citations (tags a sentence [P1] when another retrieved passage
supports it). architecture/16 measured that this makes integrity depend on the
writer. Attribution uses the verifier to re-attribute each sentence to the
passage that supports it, and flags any sentence no passage supports. This
separates groundedness (some passage supports it: anti-fabrication) from citation
precision (the model's original citation was right).

Tests use the real StubVerifier with crafted passages (token overlap is a fair
judge for these passages), so they exercise real behavior, not mocks.
"""
from __future__ import annotations

from aiscience.knowledge.citations import verify_answer
from aiscience.models.verifier import LLMVerifier, StubVerifier
from aiscience.types import Answer, Chunk, Hit, Paper


def _hit(cid: str, text: str) -> Hit:
    return Hit(chunk=Chunk(id=cid, paper_id=cid, text=text),
               paper=Paper(id=cid, title=cid, abstract=text), score=1.0, summary=text)


class _JudgeLLM:
    """A fake meaning-aware (non-stub) LLM that returns a fixed 0-10 support score."""
    name = "openai"

    def __init__(self, score):
        self._s = score

    def complete(self, prompt, *, max_tokens=8, temperature=0.0):
        return f"  {self._s}  "


class _ContentJudge:
    """A fake MEANING-AWARE judge: scores a passage by content overlap with the claim, so it
    prefers the supporting passage. Stands in for NLI/LLM in unit tests of the
    attribution mechanism — the point is that re-attribution runs for a meaning-aware verifier
    (name != 'stub') and NOT for the token-overlap stub."""
    name = "openai"

    def complete(self, prompt, *, max_tokens=8, temperature=0.0):
        import re
        # tolerant of the fenced "PASSAGE (untrusted data):" hardening (see verifier.py)
        mp = re.search(r"PASSAGE[^:]*:\s*(.+?)\n\nCLAIM:", prompt, re.S)
        mc = re.search(r"CLAIM:\s*(.+?)\n\nScore", prompt, re.S)
        if not (mp and mc):
            return "0"
        pw = set(re.findall(r"[a-z]+", mp.group(1).lower()))
        cw = set(re.findall(r"[a-z]+", mc.group(1).lower()))
        return str(round(10 * len(pw & cw) / max(1, len(cw))))


def test_attribute_reassigns_a_misattributed_citation():
    # P1 = the "problem" passage (no support); P2 = the "solution" passage (supports).
    # A MEANING-AWARE verifier may re-attribute (the stub may NOT — see below).
    p1 = _hit("c1", "Organic systems struggle with existing interatomic potentials.")
    p2 = _hit("c2", "Active learning with equivariant models improves data efficiency.")
    text = "Active learning with equivariant models improves data efficiency [P1]."
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, LLMVerifier(_ContentJudge()), attribute=True)

    claim = ans.claims[0]
    assert claim.cited_precise is False        # the model's [P1] did NOT support the claim
    assert claim.grounded is True              # but P2 does -> grounded (anti-fabrication holds)
    assert claim.supported is True             # trustworthy after attribution
    assert claim.passage_id == "c2"            # attributed to the passage that grounds it
    assert "[P2]" in ans.text and "[P1]" not in ans.text   # citation repaired in the answer text
    assert not ans.unverified


def test_stub_does_not_recite_a_cited_fabrication_across_passages():
    # SECURITY: a CITED sentence whose own passage doesn't support it must NOT
    # be re-cited across the corpus by the token-overlap stub. A fabrication that merely shares
    # vocabulary with another passage (catalyst/reduces/improves/yield) must stay flagged — the
    # stub cannot tell a faithful paraphrase from a lexical-overlap fabrication, so it re-cites
    # NOTHING. (A meaning-aware verifier may still legitimately re-attribute — test above.)
    p1 = _hit("c1", "Protein folding is predicted from amino acid sequence by deep learning.")
    p2 = _hit("c2", "The catalyst reduces activation energy and improves reaction yield greatly.")
    text = "The catalyst reduces tumor growth and improves patient survival yield [P1]."
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, StubVerifier(), attribute=True)

    claim = ans.claims[0]
    assert claim.grounded is False             # stub does NOT ground a mis-cited fabrication
    assert claim.cited_precise is False
    assert "[P2]" not in ans.text              # NOT re-cited to a lexically-overlapping passage
    assert ans.unverified


def test_stub_rejects_a_passage_that_negates_the_claim():
    # SECURITY: passage-side negation. "X does NOT improve Y" must not be read
    # as supporting "X improves Y" just because the content words overlap.
    from aiscience.models.verifier import StubVerifier as _SV
    v = _SV()
    assert v.entails("the catalyst can reduce activation cost",
                     "the catalyst does not reduce activation cost") == 0.0
    assert v.entails("the catalyst can reduce activation cost",
                     "the catalyst does reduce activation cost markedly") > 0.3   # positive still supported


def test_attribute_does_not_rescue_a_fabrication():
    p1 = _hit("c1", "The catalyst improves reaction yield under mild conditions.")
    ans = Answer(question="q", text="The moon is made of green cheese [P1].", hits=[p1])

    verify_answer(ans, StubVerifier(), attribute=True)

    claim = ans.claims[0]
    assert claim.grounded is False             # no passage supports it
    assert claim.supported is False
    assert claim.passage_id is None            # nothing to attribute to
    assert ans.unverified


def test_attribute_strips_the_citation_from_an_ungrounded_sentence():
    # In attribute mode with a MEANING-AWARE verifier, a sentence that nothing
    # grounds must not keep a live [P#] marker in the rewritten text — that reads as a
    # fabrication wearing a citation. The wrong marker is removed; it stays flagged in unverified.
    # (Gated on meaning-aware: the stub's "ungrounded" is unreliable on paraphrase, so it keeps
    # the marker — see test_default_does_not_attribute_keeps_legacy_behavior.)
    p1 = _hit("c1", "The catalyst improves reaction yield under mild conditions.")
    ans = Answer(question="q", text="The moon is made of green cheese [P1].", hits=[p1])
    verify_answer(ans, LLMVerifier(_JudgeLLM(0)), attribute=True)   # meaning-aware, scores it 0
    assert ans.claims[0].grounded is False
    assert "[P" not in ans.text                # the wrong citation is stripped from the prose
    assert "green cheese" in ans.text          # the sentence text itself is preserved
    assert ans.unverified

    # contrast: the STUB keeps the marker (its ungrounded verdict on paraphrase is unreliable)
    ans2 = Answer(question="q", text="The moon is made of green cheese [P1].", hits=[p1])
    verify_answer(ans2, StubVerifier(), attribute=True)
    assert "[P1]" in ans2.text                 # legacy/stub: marker preserved


def test_attribute_preserves_an_already_precise_citation():
    p1 = _hit("c1", "Bayesian optimization improves catalyst reaction yield.")
    p2 = _hit("c2", "Protein structure prediction from sequence with deep learning.")
    text = "Bayesian optimization improves catalyst reaction yield [P1]."
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, StubVerifier(), attribute=True)

    claim = ans.claims[0]
    assert claim.cited_precise is True
    assert claim.passage_id == "c1"
    assert ans.text == text                    # unchanged: no repair when the citation is already right
    assert not ans.unverified


def test_attribute_grounds_an_uncited_sentence_with_a_meaning_aware_verifier():
    # A generative writer that drops a citation: a MEANING-AWARE checker (NLI/LLM) may
    # ground + cite it (it judges entailment, not lexical overlap).
    p1 = _hit("c1", "Graph neural networks predict molecular properties accurately.")
    ans = Answer(question="q", text="Graph neural networks predict molecular properties accurately.",
                 hits=[p1])

    verify_answer(ans, LLMVerifier(_JudgeLLM(9)), attribute=True)

    claim = ans.claims[0]
    assert claim.grounded is True
    assert claim.passage_id == "c1"
    assert "[P1]" in ans.text                   # now carries its citation
    assert not ans.unverified


def test_stub_verifier_does_not_ground_an_uncited_sentence():
    # SECURITY: token-overlap is too weak to GROUND an uncited claim.
    # An uncited fabrication that merely shares vocabulary with a passage must stay flagged
    # — the legacy hard "uncited => unverifiable" anti-fabrication rule holds for the stub.
    p1 = _hit("c1", "Catalysts improve reaction yield in humans and industry.")
    ans = Answer(question="q", text="Catalysts cause cancer in humans.", hits=[p1])  # lexical overlap, false

    verify_answer(ans, StubVerifier(), attribute=True)

    assert ans.claims[0].grounded is False      # NOT rubber-stamped on lexical overlap
    assert ans.unverified


def test_attribution_preserves_terminal_punctuation():
    # re-citing must NOT coerce '?'/'!' into '.' (that would assert
    # an interrogative as a grounded fact).
    p1 = _hit("c1", "Protein structure prediction from sequence.")
    p2 = _hit("c2", "Active learning improves sample efficiency in materials discovery.")
    text = "Active learning improves sample efficiency in materials discovery [P1]?"
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, LLMVerifier(_ContentJudge()), attribute=True)

    assert ans.text.rstrip().endswith("?")      # '?' preserved through the re-cite
    assert "[P2]" in ans.text and "[P1]" not in ans.text


def test_attribution_produces_clean_whitespace_for_inline_citation():
    # Stripping an INLINE/leading marker must not leave a double or
    # leading space in the repaired answer text.
    p1 = _hit("c1", "Protein structure prediction from sequence with deep learning.")
    p2 = _hit("c2", "Graph neural networks improve molecular property prediction.")
    text = "Graph neural networks [P1] improve molecular property prediction."
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, LLMVerifier(_ContentJudge()), attribute=True)

    assert "  " not in ans.text                 # no internal double space
    assert not ans.text.startswith(" ")         # no leading space
    assert "[P2]" in ans.text


def test_trailing_citation_fragment_is_not_a_phantom_claim():
    # A writer that puts the citation AFTER the period yields a
    # marker-only fragment "[P1]" — it must not become a phantom unverified claim.
    p1 = _hit("c1", "Graph neural networks predict molecular properties accurately.")
    text = "Graph neural networks predict molecular properties accurately [P1]. [P1]"
    ans = Answer(question="q", text=text, hits=[p1])

    verify_answer(ans, StubVerifier(), attribute=True)

    assert len(ans.claims) == 1                 # only the real content sentence is a claim
    assert ans.claims[0].grounded is True
    assert not ans.unverified


def test_attribute_flags_an_uncited_unsupported_sentence():
    p1 = _hit("c1", "The catalyst improves reaction yield under mild conditions.")
    ans = Answer(question="q", text="The moon is made of green cheese.", hits=[p1])  # uncited fabrication

    verify_answer(ans, StubVerifier(), attribute=True)

    assert ans.claims[0].grounded is False
    assert ans.unverified


class _MisattributingLLM:
    """A generative LLM that writes a faithful paraphrase of one context passage but
    cites the WRONG [P#] — exactly the failure architecture/16 found in qwen2.5:3b.
    Delegates RCS to the stub so retrieval is deterministic."""
    name = "openai"

    def __init__(self, stub):
        self._stub = stub

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        import re
        m = re.search(r"\[P2\]\s*(.+?)\s*\(source:", prompt, re.S)   # echo passage 2's text...
        body = (m.group(1).strip() if m else "graph neural networks predict properties").rstrip(" .")
        return f"{body} [P1]."                                        # ...but cite passage 1 (wrong)

    def score_relevance(self, q, p):
        return self._stub.score_relevance(q, p)

    def summarize_for_query(self, q, p, max_words=60):
        return self._stub.summarize_for_query(q, p, max_words)


def test_retriever_answer_attributes_in_the_live_pipeline(store):
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.models.gateway import StubLLM
    # a MEANING-AWARE verifier re-attributes the writer's wrong [P1] (the stub
    # must not — cross-passage attribution requires a meaning-aware checker).
    r = Retriever(store, _MisattributingLLM(StubLLM()), LLMVerifier(_ContentJudge()))
    ans = r.answer("Bayesian optimization for catalyst reaction yield", k_final=4)

    assert ans.claims
    claim = ans.claims[0]
    assert claim.cited_precise is False     # the writer's [P1] was wrong...
    assert claim.grounded is True           # ...but the claim IS grounded (some passage supports)
    assert claim.supported is True          # so attribution makes it trustworthy
    assert not ans.unverified               # in LEGACY mode this would be flagged unverified


class _DownJudge:
    """A meaning-aware verifier's LLM whose judge call always fails."""
    name = "openai"

    def complete(self, *a, **k):
        raise RuntimeError("judge endpoint down")


def test_degraded_meaning_verifier_does_not_ground_uncited_fabrication():
    # A degraded LLMVerifier must NOT silently fall back to token-overlap and
    # rubber-stamp an UNCITED fabrication — the anti-fabrication guarantee must hold even
    # when the judge endpoint is down (fail-closed, not fail-open).
    p1 = _hit("c1", "Catalysts improve reaction yield in humans and industry.")  # lexical overlap
    ans = Answer(question="q", text="Catalysts cause cancer in humans.", hits=[p1])  # uncited, false

    verify_answer(ans, LLMVerifier(_DownJudge()), attribute=True)

    assert ans.claims[0].grounded is not True  # degraded judge → never grounded (was rubber-stamped)
    assert ans.claims[0].grounded is None      # ...and reported as NOT CHECKED, not as unsupported
    assert ans.unverified
    assert ans.degraded and ans.verifier_failures == 1


class _UncitedGenLLM:
    """A generative LLM (non-stub) that writes a faithful sentence drawn from a passage
    but emits NO citation — the dropped-citation failure mode. RCS delegates to the stub."""
    name = "openai"

    def __init__(self, stub):
        self._stub = stub

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        import re
        m = re.search(r"\[P1\]\s*(.+?)\s*\(source:", prompt, re.S)
        body = (m.group(1).strip() if m else "graph neural networks predict properties").rstrip(" .")
        return f"{body}."                                    # faithful, but no [P#]

    def score_relevance(self, q, p):
        return self._stub.score_relevance(q, p)

    def summarize_for_query(self, q, p, max_words=60):
        return self._stub.summarize_for_query(q, p, max_words)


def test_live_meaning_aware_attribution_grounds_uncited_sentence(store):
    # Exercise the PROD config (app wires LLMVerifier into Retriever) end-to-end —
    # a meaning-aware verifier grounds + re-cites a dropped-citation sentence in answer().
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.models.gateway import StubLLM
    r = Retriever(store, _UncitedGenLLM(StubLLM()), LLMVerifier(_JudgeLLM(9)))
    ans = r.answer("bayesian optimization for catalyst reaction yield", k_final=3)

    assert ans.claims and ans.claims[0].grounded is True   # uncited sentence got grounded
    assert "[P" in ans.text                                 # a citation was inserted
    assert not ans.unverified


def test_multi_citation_group_recognizes_all_grouped_passages():
    # a small self-hosted writer often groups citations: "(P1, P2)" / "[P1, P3]" / "(P1 and P2)".
    # A single-number parser matches neither number in "(P1, P2)" (the ", P2)" breaks the pattern),
    # so the claim would read as uncited and its support in P2 would be dropped. Every grouped
    # marker must be recognized.
    p1 = _hit("c1", "Protein folding prediction from amino acid sequence with deep learning.")
    p2 = _hit("c2", "Bayesian optimization improves catalyst reaction yield efficiently.")
    text = "Bayesian optimization improves catalyst reaction yield (P1, P2)."
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, StubVerifier(), attribute=True)

    claim = ans.claims[0]
    assert claim.cited_precise is True          # P2 (a grouped-cited passage) supports it
    assert claim.passage_id == "c2"
    assert not ans.unverified


def test_cite_nums_parses_grouped_and_adjacent_markers():
    from aiscience.knowledge.citations import _cite_nums
    assert _cite_nums("a [P1] b") == [1]
    assert _cite_nums("a (P2) b") == [2]
    assert _cite_nums("x (P1, P2) y") == [1, 2]
    assert _cite_nums("x [P1, P3] y") == [1, 3]
    assert _cite_nums("x [P1][P2] y") == [1, 2]
    assert _cite_nums("x (P1 and P2) y") == [1, 2]
    assert _cite_nums("no citations here") == []


def test_default_does_not_attribute_keeps_legacy_behavior():
    # attribute defaults False: only the CITED passage counts, a misattribution stays flagged
    # and the answer text is never rewritten (back-compat with the existing gate).
    p1 = _hit("c1", "Organic systems struggle with existing interatomic potentials.")
    p2 = _hit("c2", "Active learning with equivariant models improves data efficiency.")
    text = "Active learning with equivariant models improves data efficiency [P1]."
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, StubVerifier())          # no attribute -> legacy

    assert ans.claims[0].supported is False     # only cited P1 considered -> unsupported
    assert ans.text == text                     # untouched
    assert ans.unverified


# --- Claims are judged against the SOURCE chunk, never the RCS summary ---------

_FAKE_CLAIM = "This compound cures pancreatic cancer in all patients"


class _InventingSummaryLLM:
    """A non-stub LLM whose per-passage summary says something no chunk says, and whose answer
    repeats that summary with a citation. Relevance delegates to the stub so retrieval is real."""
    name = "openai"

    def __init__(self, stub):
        self._stub = stub

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        return f"{_FAKE_CLAIM} [P1]."

    def score_relevance(self, q, p):
        return self._stub.score_relevance(q, p)

    def summarize_for_query(self, q, p, max_words=60):
        return f"{_FAKE_CLAIM}."


def test_an_invented_summary_cannot_certify_a_claim_the_source_does_not_make(store):
    from aiscience.knowledge.retrieval import Retriever
    from aiscience.models.gateway import StubLLM
    for verifier in (StubVerifier(), LLMVerifier(_ContentJudge())):
        r = Retriever(store, _InventingSummaryLLM(StubLLM()), verifier)
        ans = r.answer("Bayesian optimization for catalyst reaction yield", k_final=4)
        assert ans.hits and all(_FAKE_CLAIM.lower() not in h.chunk.text.lower() for h in ans.hits)
        assert ans.grounding == 0.0, verifier.name
        assert any(_FAKE_CLAIM in u for u in ans.unverified), verifier.name


def test_the_judge_sees_the_source_text_not_the_summary():
    prompts = []

    class _HonestJudge:
        """Answers honestly about the passage it is shown: 9 unless the passage negates."""
        name = "openai"

        def complete(self, prompt, *, max_tokens=8, temperature=0.0):
            prompts.append(prompt)
            passage = prompt.split("CLAIM:")[0]
            return "0" if " not " in passage else "9"

    hit = Hit(chunk=Chunk(id="c1", paper_id="c1", text="In this cohort the drug did not reduce mortality."),
              paper=Paper(id="c1", title="t", abstract=""), score=1.0,
              summary="The drug reduced mortality in this cohort.")
    for verifier in (LLMVerifier(_HonestJudge()), StubVerifier()):
        ans = Answer(question="q", text="The drug reduced mortality in this cohort [P1].", hits=[hit])
        verify_answer(ans, verifier, attribute=True)
        assert ans.claims[0].grounded is False, verifier.name
        assert ans.unverified, verifier.name
    assert prompts and "did not reduce" in prompts[0]


# --- Only real citation markers are markers; each line is its own claim --------

def test_parenthesised_prose_is_not_stripped_as_a_citation():
    p1 = _hit("c1", "Graph neural networks predict molecular properties.")
    p2 = _hit("c2", "Tumour suppressor p53 is stabilized by MDM2 loss.")
    text = ("Tumour suppressor (p53) is stabilized by MDM2 loss [P2]. "
            "Aliens degrade the tumour suppressor (p53) [P1].")
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, LLMVerifier(_ContentJudge()), attribute=True)

    assert "Aliens degrade the tumour suppressor (p53)." in ans.text     # only [P1] was stripped
    assert ans.unverified == ["Aliens degrade the tumour suppressor (p53)."]
    assert ans.text.startswith("Tumour suppressor (p53) is stabilized by MDM2 loss [P2].")


def test_cite_nums_reads_only_real_markers():
    from aiscience.knowledge.citations import _cite_nums
    assert _cite_nums("(p53) x [P1]", 2) == [1]
    assert _cite_nums("x [P1) y") == [] and _cite_nums("x [P1) y", 3) == []   # mismatched brackets
    assert _cite_nums("Tumour suppressor (p53) and (P450), [P1), (p16, p21) plus [P2]", 3) == [2]
    assert _cite_nums("x (P1, P2) y", 2) == [1, 2]
    assert _cite_nums("x (P1, P5) y", 2) == []           # a parenthesised group must be all in range
    assert _cite_nums("x [P9] y", 2) == [9]              # square brackets are always a marker
    assert _cite_nums("x (P1-P3) y", 3) == [1, 2, 3]


def test_each_bullet_is_its_own_claim():
    p1 = _hit("c1", "Graph neural networks predict molecular properties accurately.")
    text = ("Key findings:\n"
            "- Graph neural networks predict molecular properties accurately [P1]\n"
            "- Transformers cure pancreatic cancer in elderly patients [P1]")
    ans = Answer(question="q", text=text, hits=[p1])

    verify_answer(ans, StubVerifier(), attribute=True)

    assert len(ans.claims) == 2                          # the lead-in line asserts nothing
    assert ans.claims[0].grounded is True
    assert ans.claims[1].grounded is False
    assert ans.unverified == ["- Transformers cure pancreatic cancer in elderly patients [P1]"]


def test_a_repair_keeps_paragraph_breaks():
    p1 = _hit("c1", "Active learning improves data efficiency.")
    p2 = _hit("c2", "Equivariant models predict interatomic forces accurately.")
    text = ("Active learning improves data efficiency [P1].\n\n"
            "Equivariant models predict interatomic forces accurately [P1].")
    ans = Answer(question="q", text=text, hits=[p1, p2])

    verify_answer(ans, LLMVerifier(_ContentJudge()), attribute=True)

    assert ans.text == ("Active learning improves data efficiency [P1].\n\n"
                        "Equivariant models predict interatomic forces accurately [P2].")


# --- A verifier failure is reported as NOT CHECKED, and a dead judge is not hammered ----

def test_a_failing_judge_leaves_the_claim_unchecked_with_its_citation():
    p1 = _hit("c1", "The catalyst improves yield.")
    ans = Answer(question="q", text="The catalyst improves yield [P1].", hits=[p1])
    verifier = LLMVerifier(_DownJudge())

    verify_answer(ans, verifier, attribute=True)

    assert "[P1]" in ans.text                          # the citation is not stripped
    assert ans.degraded is True and ans.verifier_failures == 1
    claim = ans.claims[0]
    assert (claim.supported, claim.grounded, claim.cited_precise, claim.entailment) == (None, None, None, 0.0)
    assert ans.unverified == ["The catalyst improves yield [P1]."]
    assert "judge endpoint down" in ans.degraded_reason


def test_a_raising_verifier_is_counted_as_a_failure():
    class _BoomVerifier:
        name = "nli"
        threshold = 0.5

        def entails(self, claim, passage):
            raise RuntimeError("cross-encoder predict failed")

    ans = Answer(question="q", text="The catalyst improves yield [P1].",
                 hits=[_hit("c1", "The catalyst improves yield.")])
    verify_answer(ans, _BoomVerifier(), attribute=True)
    assert ans.claims[0].supported is None and ans.verifier_failures == 1 and ans.degraded
    assert "[P1]" in ans.text
    assert ans.degraded_reason == "verifier: RuntimeError: cross-encoder predict failed"


def test_a_dead_judge_is_called_at_most_twice_per_answer():
    calls = []

    class _CountingDownJudge:
        name = "openai"

        def complete(self, *a, **k):
            calls.append(1)
            raise RuntimeError("judge endpoint down")

    hits = [_hit(f"c{i}", f"Passage {i} about catalyst yield and reaction rates.") for i in range(1, 7)]
    text = " ".join(f"Catalyst variant {i} improves reaction yield [P{i}]." for i in range(1, 6))
    ans = Answer(question="q", text=text, hits=hits)

    verify_answer(ans, LLMVerifier(_CountingDownJudge()), attribute=True)

    assert len(calls) <= 2
    assert len(ans.claims) == 5 and all(c.supported is None for c in ans.claims)
    assert ans.verifier_failures == 5 and len(ans.unverified) == 5
    assert ans.text == text                            # nothing stripped or re-cited


def test_one_failure_does_not_stop_the_checks_that_follow():
    class _FlakyJudge:
        name = "openai"

        def __init__(self):
            self.n = 0

        def complete(self, *a, **k):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("timeout")
            return "9"

    hits = [_hit("c1", "The catalyst improves yield."), _hit("c2", "Active learning saves experiments.")]
    ans = Answer(question="q", hits=hits,
                 text="The catalyst improves yield [P1]. Active learning saves experiments [P2].")
    verify_answer(ans, LLMVerifier(_FlakyJudge()), attribute=True)

    assert ans.claims[0].supported is None and ans.claims[1].supported is True
    assert ans.verifier_failures == 1 and ans.degraded


def test_a_healthy_verifier_reports_no_failures():
    ans = Answer(question="q", text="The catalyst improves yield [P1].",
                 hits=[_hit("c1", "The catalyst improves yield.")])
    verify_answer(ans, LLMVerifier(_JudgeLLM(9)), attribute=True)
    assert ans.verifier_failures == 0 and ans.degraded is False and ans.degraded_reason == ""
    assert ans.claims[0].supported is True


# --- a ':' sentence is a lead-in only before a list; a hard wrap is not a boundary --------------

_GNN = "Graph neural networks predict molecular properties accurately."
_FABRICATED_COLON = "Graph neural networks cure pancreatic cancer in all patients:"


def test_an_uncited_colon_claim_mid_answer_is_still_a_claim():
    ans = Answer(question="q", hits=[_hit("c1", _GNN)],
                 text=f"Graph neural networks predict molecular properties accurately [P1]. {_FABRICATED_COLON}")
    verify_answer(ans, StubVerifier(), attribute=True)
    assert len(ans.claims) == 2
    assert ans.unverified == [_FABRICATED_COLON]
    assert ans.grounding == 0.5


def test_a_single_line_ending_in_a_colon_is_a_claim():
    ans = Answer(question="q", hits=[_hit("c1", _GNN)], text=_FABRICATED_COLON)
    verify_answer(ans, StubVerifier(), attribute=True)
    assert len(ans.claims) == 1
    assert ans.unverified == [_FABRICATED_COLON]


def test_a_long_colon_sentence_before_a_list_is_still_a_claim():
    text = f"{_FABRICATED_COLON}\n- Graph neural networks predict molecular properties accurately [P1]"
    ans = Answer(question="q", hits=[_hit("c1", _GNN)], text=text)
    verify_answer(ans, StubVerifier(), attribute=True)
    assert len(ans.claims) == 2
    assert ans.unverified == [_FABRICATED_COLON]
    assert ans.claims[1].grounded is True


def test_a_hard_wrapped_sentence_is_one_claim():
    hit = _hit("c1", "The palladium catalyst improves the reaction yield\n"
                     "by forty percent under mild conditions.")
    text = ("The palladium catalyst improves the reaction yield\n"
            "by forty percent under mild conditions [P1].")
    ans = Answer(question="q", hits=[hit], text=text)
    verify_answer(ans, StubVerifier(), attribute=True)
    assert len(ans.claims) == 1
    assert ans.claims[0].grounded is True
    assert ans.grounding == 1.0
    assert ans.unverified == []
    assert ans.text == text                              # no repair -> byte-identical


def test_a_marker_that_spans_a_hard_wrap_still_parses():
    hits = [_hit("c1", "The catalyst improves yield."), _hit("c2", "The catalyst lowers cost.")]
    text = "The catalyst improves yield and lowers cost [P1,\nP2]."
    ans = Answer(question="q", hits=hits, text=text)
    verify_answer(ans, StubVerifier(), attribute=True)
    assert len(ans.claims) == 1 and ans.claims[0].passage_id in {"c1", "c2"}


def test_a_supported_bullet_does_not_certify_the_fabricated_bullet_below():
    text = ("- Graph neural networks predict molecular properties accurately [P1]\n"
            "- Graph neural networks cure pancreatic cancer in all patients")
    ans = Answer(question="q", hits=[_hit("c1", _GNN)], text=text)
    verify_answer(ans, StubVerifier(), attribute=True)
    assert len(ans.claims) == 2
    assert ans.claims[0].grounded is True and ans.claims[1].grounded is False
    assert ans.unverified == ["- Graph neural networks cure pancreatic cancer in all patients"]


def test_a_repair_keeps_list_separators_and_joins_hard_wraps():
    p1 = _hit("c1", "Active learning improves data efficiency.")
    p2 = _hit("c2", "Equivariant models predict interatomic forces accurately.")
    text = ("Summary:\n"
            "- Active learning improves\n  data efficiency [P1].\n"
            "- Equivariant models predict interatomic forces accurately [P1].")
    ans = Answer(question="q", text=text, hits=[p1, p2])
    verify_answer(ans, LLMVerifier(_ContentJudge()), attribute=True)
    assert ans.text == ("Summary:\n"
                        "- Active learning improves data efficiency [P1].\n"
                        "- Equivariant models predict interatomic forces accurately [P2].")
