"""POST /ask: who wrote the answer, the cited passage per source and what the relevance
number measures. End-to-end cases use the real Copilot of `real_api` (stub models); the
cases a stub cannot produce (a named model, a long chunk) put a small Copilot stand-in in
`api._copilot`."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from conftest import API_CORPUS  # noqa: E402

from aiscience.routes.ask import PASSAGE_MAX  # noqa: E402
from aiscience.types import Answer, Chunk, Hit, Paper  # noqa: E402

COVERED = "Bayesian optimization catalyst yield"            # every content word in paper 1
HALF = "Bayesian optimization pancakes waffles"            # two of four content words


def ask(client, question, k=3):
    r = client.post("/ask", json={"question": question, "k": k})
    assert r.status_code == 200, r.text
    return r.json()


# ---- end to end, stub models ----

def test_stub_answer_is_labelled_extractive(real_api):
    a = ask(real_api, COVERED)
    assert a["writer"] == "extractive-stub"
    assert a["relevance_method"] == "word-overlap"


def test_each_source_carries_its_passage_title_and_year(real_api):
    a = ask(real_api, COVERED)
    assert a["sources"]
    by_title = {p["title"]: p for p in API_CORPUS}
    for s in a["sources"]:
        assert isinstance(s["passage"], str) and s["passage"].strip()
        assert len(s["passage"]) <= PASSAGE_MAX
        assert s["title"] in by_title and s["year"] == by_title[s["title"]]["year"]
    lead = a["sources"][0]
    assert lead["title"] == "Bayesian optimization for catalyst yield"
    # the passage is chunk text of that paper, not the RCS summary or the citation string
    assert lead["passage"] in by_title[lead["title"]]["title"] + " " + by_title[lead["title"]]["abstract"]


def test_a_well_covered_question_is_not_weak(real_api):
    a = ask(real_api, COVERED)
    assert a["top_relevance"] >= 7.0
    assert a["relevance_weak"] is False


def test_a_half_covered_question_is_weak_but_still_answered(real_api):
    a = ask(real_api, HALF)
    assert a["sources"], "the retrieval floor is unchanged: a 5/10 overlap still returns passages"
    assert 3.0 <= a["top_relevance"] < 7.0
    assert a["relevance_weak"] is True


# ---- a stand-in Copilot for what the stub cannot produce ----

class _Model:
    name = "custom"
    model = "qwen2.5:3b-instruct"


class _Cop:
    def __init__(self, llm, answer):
        self.llm, self._answer = llm, answer

    def ask(self, question, *, k=6):
        return self._answer


def _answer(text_len=2000, top=5.0):
    paper = Paper(id="p1", title="A long paper", abstract="x", year=2024, url="https://example.org/p1")
    chunk = Chunk(id="p1::1", paper_id="p1", text="w" * text_len)
    hit = Hit(chunk=chunk, paper=paper, score=1.0, relevance=top, summary="short summary")
    return Answer(question="q", text="A claim [P1].", hits=[hit], top_relevance=top)


def test_a_named_model_is_the_writer_and_relevance_is_model_scored(real_api, monkeypatch):
    monkeypatch.setattr(real_api.api, "_copilot", _Cop(_Model(), _answer(top=5.0)))
    a = ask(real_api, "q")
    assert a["writer"] == "qwen2.5:3b-instruct"
    assert a["relevance_method"] == "model"
    assert a["relevance_weak"] is False           # the caution applies to word overlap only


def test_the_passage_is_cut_to_the_limit(real_api, monkeypatch):
    monkeypatch.setattr(real_api.api, "_copilot", _Cop(None, _answer(text_len=2000, top=9.0)))
    a = ask(real_api, "q")
    (s,) = a["sources"]
    assert len(s["passage"]) == PASSAGE_MAX == 800
    assert s["title"] == "A long paper" and s["year"] == 2024 and s["cited"] is True
    assert a["writer"] == "extractive-stub" and a["relevance_weak"] is False


def test_no_top_relevance_is_never_weak(real_api, monkeypatch):
    monkeypatch.setattr(real_api.api, "_copilot", _Cop(None, _answer(top=None)))
    a = ask(real_api, "q")
    assert a["top_relevance"] is None and a["relevance_weak"] is False
