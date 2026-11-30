"""The hypothesis ledger: every hypothesis ever generated, with status, lineage and
stream-level false-discovery control (Benjamini-Hochberg over the whole campaign)."""
import json

import pytest

from aiscience.reasoning.ledger import HypothesisLedger, benjamini_hochberg


def test_bh_matches_textbook_example():
    # m=10: thresholds k*q/m. At q=0.05 only p(1)=0.001<=0.005 and p(2)=0.008<=0.010 clear;
    # at q=0.25 the largest k with p(k)<=k*0.025 is k=10 (0.216<=0.25), so ALL are rejected.
    ps = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    assert benjamini_hochberg(ps, q=0.05) == [True, True] + [False] * 8
    assert benjamini_hochberg(ps, q=0.25) == [True] * 10
    # order-preserving on unsorted input
    assert benjamini_hochberg([0.5, 0.001, 0.3], q=0.05) == [False, True, False]


def test_bh_rejects_nothing_when_all_large_and_everything_when_tiny():
    assert benjamini_hochberg([0.5, 0.9], q=0.1) == [False, False]
    assert benjamini_hochberg([1e-9, 1e-8, 1e-7], q=0.1) == [True, True, True]
    assert benjamini_hochberg([], q=0.1) == []


def test_ledger_dedups_exact_and_structured_claims():
    led = HypothesisLedger()
    a = led.add("Candidate X beats Y on qed", claim={"kind": "superiority", "domain": "chemistry",
                                                     "objective": "qed", "arms": ["X"], "controls": ["Y"]}, round=0)
    b = led.add("candidate x beats y on QED.", round=0)              # same text modulo case/punct
    c = led.add("totally different", claim={"kind": "superiority", "domain": "chemistry",
                                             "objective": "qed", "arms": ["X"], "controls": ["Y"]}, round=0)
    d = led.add("reverse", claim={"kind": "superiority", "domain": "chemistry",
                                  "objective": "qed", "arms": ["Y"], "controls": ["X"]}, round=0)
    assert b.status == "duplicate" and b.parent == a.id
    assert c.status == "duplicate" and c.parent == a.id
    assert d.status == "proposed"                       # opposite direction = a different one-sided claim
    assert len(led.active()) == 2


def test_ledger_embedding_dedup_uses_threshold():
    # a toy embedder: identical first word -> identical vector
    def embed(texts):
        return [[1.0, 0.0] if t.split()[0] == "alpha" else [0.0, 1.0] for t in texts]
    led = HypothesisLedger(embed=embed, dedup_cosine=0.95)
    led.add("alpha one", round=0)
    d = led.add("alpha two", round=0)
    e = led.add("beta one", round=0)
    assert d.status == "duplicate" and e.status == "proposed"


def test_record_test_then_fdr_sets_supported_and_refuted():
    led = HypothesisLedger()
    ids = [led.add(f"h{i}", round=0).id for i in range(6)]
    ps = [0.001, 0.002, 0.3, 0.4, 0.5, 0.6]
    for i, p in zip(ids, ps):
        led.record_test(i, p=p, effect=0.1, n=6, design_hash="preg:x")
    sig = led.apply_fdr(q=0.1)
    assert set(sig) == set(ids[:2])
    assert led.get(ids[0]).status == "supported" and led.get(ids[3]).status == "unsupported"
    # a later test with a huge p shifts the BH threshold: statuses are recomputed over the STREAM
    extra = [led.add(f"g{i}", round=1).id for i in range(20)]
    for i in extra:
        led.record_test(i, p=0.9, effect=0.0, n=6, design_hash="preg:y")
    sig2 = led.apply_fdr(q=0.1)
    assert set(sig2) <= set(ids[:2])
    assert led.summary()["tested"] == 26


def test_promote_requires_supported_and_persists_roundtrip(tmp_path):
    led = HypothesisLedger()
    h = led.add("h", round=0)
    with pytest.raises(ValueError):
        led.promote(h.id, reason="replicated")
    led.record_test(h.id, p=1e-6, effect=0.5, n=6, design_hash="preg:z")
    led.apply_fdr(q=0.1)
    with pytest.raises(ValueError):                     # supported, but no held-out replication yet
        led.promote(h.id, reason="replicated")
    led.record_holdout(h.id, p=0.01)
    led.apply_fdr(q=0.1)
    led.promote(h.id, reason="replicated on held-out seeds")
    assert led.get(h.id).status == "promoted"
    path = tmp_path / "ledger.json"
    led.save(path)
    led2 = HypothesisLedger.load(path)
    assert led2.get(h.id).status == "promoted" and led2.get(h.id).notes[-1].startswith("promoted")
    assert json.loads(path.read_text())["entries"]


def test_summary_is_meta_review_ready():
    led = HypothesisLedger()
    a = led.add("A > B on qed", claim={"kind": "superiority", "domain": "chemistry", "objective": "qed",
                                        "arms": ["A", "B"]}, round=0)
    b = led.add("C > D on qed", claim={"kind": "superiority", "domain": "chemistry", "objective": "qed",
                                        "arms": ["C", "D"]}, round=0)
    led.add("untestable prose", round=0)
    led.mark(b.id, "untestable", "no designer accepted it")
    led.record_test(a.id, p=1e-4, effect=0.3, n=6, design_hash="preg:a")
    led.apply_fdr(q=0.1)
    s = led.summary()
    assert s["proposed"] == 1 and s["untestable"] == 1 and s["supported"] == 1
    assert "A > B on qed" in s["supported_statements"]
    assert isinstance(led.lessons(), str) and "supported" in led.lessons()


def test_failed_holdout_replication_is_never_resupported_by_bh():
    led = HypothesisLedger()
    h = led.add("h", round=0)
    led.record_test(h.id, p=1e-6, effect=0.5, n=6, design_hash="preg:z")
    assert led.apply_fdr(q=0.1) == [h.id]
    led.record_holdout(h.id, p=0.7)                      # falsified on held-out seeds
    assert led.apply_fdr(q=0.1) == [] and led.get(h.id).status == "refuted"
    with pytest.raises(ValueError):
        led.promote(h.id, reason="x")


def test_embedding_dedup_never_applies_to_structured_claims():
    def embed(texts):                       # everything looks identical to this embedder
        return [[1.0, 0.0] for _ in texts]
    led = HypothesisLedger(embed=embed, dedup_cosine=0.9)
    a = led.add("A > B on q in d", claim={"kind": "superiority", "domain": "d", "objective": "q",
                                           "arms": ["A"], "controls": ["B"]})
    b = led.add("A > C on q in d", claim={"kind": "superiority", "domain": "d", "objective": "q",
                                           "arms": ["A"], "controls": ["C"]})
    c = led.add("free text one")
    d = led.add("free text two")
    assert a.status == b.status == "proposed" and c.status == "proposed" and d.status == "duplicate"


def test_ledger_rejects_empty_statement():
    led = HypothesisLedger()
    with pytest.raises(ValueError):
        led.add("   ")


# ---------------------------------------------------------------------------------------------
# Identity: normalization keeps meaning; two structured claims are compared by key only.
# ---------------------------------------------------------------------------------------------
from aiscience.discovery.designer import claim_statement  # noqa: E402


def _claim(arms, controls, objective="qed", domain="chemistry"):
    return {"kind": "superiority", "domain": domain, "objective": objective,
            "arms": list(arms), "controls": list(controls)}


@pytest.mark.parametrize("c1,c2", [
    (_claim(["A", "B"], ["C"]), _claim(["A"], ["B", "C"])),                 # 'A + B > C' vs 'A > B + C'
    (_claim(["CCCO"], ["c1ccccc1"]), _claim(["CCCO"], ["C1CCCCC1"])),       # benzene vs cyclohexane
    (_claim(["C[C@@H](N)C(=O)O"], ["CC"]), _claim(["C[C@H](N)C(=O)O"], ["CC"])),   # alanine enantiomers
    (_claim(["CC=O"], ["CCC"]), _claim(["CCO"], ["CCC"])),                  # aldehyde vs alcohol
])
def test_distinct_structured_claims_are_not_duplicates(c1, c2):
    led = HypothesisLedger()
    a = led.add(claim_statement(c1), claim=c1)
    b = led.add(claim_statement(c2), claim=c2)
    assert a.status == "proposed" and b.status == "proposed"
    assert a.id != b.id and len(led.entries) == 2


@pytest.mark.parametrize("s1,s2", [
    ("Dose 1.5 mg lowers tumour volume", "Dose 15 mg lowers tumour volume"),
    ("IL-6 > 10 pg/mL predicts relapse", "IL-6 < 10 pg/mL predicts relapse"),
    ("β-blockers reduce arrhythmia", "α-blockers reduce arrhythmia"),
])
def test_distinct_free_text_statements_keep_their_own_ids(s1, s2):
    led = HypothesisLedger()
    a = led.add(s1)
    b = led.add(s2)
    assert a.id != b.id
    assert a.statement == s1 and b.statement == s2
    assert a.status == "proposed" and b.status == "proposed"


@pytest.mark.parametrize("text", ["β-катенин ↑", "二甲双胍降低肿瘤体积"])
def test_non_ascii_statements_are_accepted(text):
    led = HypothesisLedger()
    e = led.add(text)
    assert e.statement == text and e.status == "proposed"


def test_punctuation_only_statement_is_rejected():
    led = HypothesisLedger()
    for s in ("...", " ?! ", "--"):
        with pytest.raises(ValueError):
            led.add(s)


def test_resumed_legacy_ids_return_the_existing_entry(tmp_path):
    """A ledger written with the old (regex) ids still recognises a re-proposed statement."""
    import hashlib
    from aiscience.reasoning import ledger as ledger_mod
    from aiscience.reasoning.ledger import _claim_key, _legacy_norm
    claim = _claim(["CCO"], ["CCC"])
    statement = claim_statement(claim)                      # 'CCO > CCC on qed in chemistry'
    legacy = "h:" + hashlib.sha256(f"{_legacy_norm(statement)}|{_claim_key(claim)}".encode()).hexdigest()[:12]
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"entries": [
        {"id": legacy, "statement": statement, "claim": claim, "status": "unsupported", "p": 0.4}]}))
    led = HypothesisLedger.load(path)
    again = led.add(statement, claim=claim)
    assert again.id == legacy and len(led.entries) == 1 and again.status == "unsupported"
    assert ledger_mod._norm(statement) != _legacy_norm(statement)


# ---------------------------------------------------------------------------------------------
# The gate: promotion needs a passed holdout; p-values validated; terminal sticky.
# ---------------------------------------------------------------------------------------------
def _supported(led, statement="h", p=1e-6):
    h = led.add(statement)
    led.record_test(h.id, p=p, effect=0.5, n=6, design_hash="preg:z")
    led.apply_fdr(q=0.1)
    assert h.status == "supported"
    return h


def test_promote_requires_a_recorded_holdout():
    led = HypothesisLedger()
    h = _supported(led)
    with pytest.raises(ValueError):
        led.promote(h.id, reason="no holdout ran")


def test_promote_rejects_a_failed_holdout_even_before_apply_fdr():
    led = HypothesisLedger()
    h = _supported(led)
    led.record_holdout(h.id, p=0.06)
    with pytest.raises(ValueError):
        led.promote(h.id, reason="x")
    assert h.status == "supported"


def test_nan_holdout_fails_closed():
    led = HypothesisLedger()
    h = _supported(led)
    led.record_holdout(h.id, p=float("nan"))
    assert h.holdout_p == 1.0 and any("non-finite" in n for n in h.notes)
    with pytest.raises(ValueError):
        led.promote(h.id, reason="x")
    led.apply_fdr(q=0.1)
    assert h.status == "refuted"


def test_nan_test_p_is_recorded_as_no_evidence():
    led = HypothesisLedger()
    h = led.add("h")
    led.record_test(h.id, p=float("nan"), effect=float("inf"), n=6, design_hash="preg:z",
                    arm_mean=float("nan"))
    assert h.p == 1.0 and h.effect is None and h.arm_mean is None
    assert any("non-finite" in n for n in h.notes)


def test_mark_cannot_set_supported_or_promoted():
    led = HypothesisLedger()
    h = led.add("h")
    for status in ("supported", "promoted"):
        with pytest.raises(ValueError):
            led.mark(h.id, status)
    assert led.summary()["supported_statements"] == []


def test_ledger_bh_is_order_independent_with_nan():
    import itertools
    ps = [0.001, 0.004, 0.02, 0.6, float("nan")]
    expected = {0.001, 0.004, 0.02}
    for perm in itertools.permutations(ps):
        rej = benjamini_hochberg(list(perm), q=0.1)
        assert {p for p, r in zip(perm, rej) if r} == expected


def test_ledger_bh_validates_q():
    for q in (0.0, 1.0, 5.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            benjamini_hochberg([0.3, 0.6], q=q)


def test_record_test_validates_p_and_refuses_a_retest():
    led = HypothesisLedger()
    h = led.add("h")
    for p in (-1.0, 7.0):
        with pytest.raises(ValueError):
            led.record_test(h.id, p=p, effect=0.1, n=6, design_hash="preg:z")
    with pytest.raises(ValueError):
        led.record_test(h.id, p=0.1, effect=0.1, n=-1, design_hash="preg:z")
    assert h.p is None and h.status == "proposed"
    led.record_test(h.id, p=0.1, effect=0.1, n=6, design_hash="preg:z")
    with pytest.raises(ValueError):
        led.record_test(h.id, p=0.01, effect=0.1, n=6, design_hash="preg:z2")
    assert h.p == 0.1
    with pytest.raises(ValueError):
        led.record_holdout(h.id, p=2.0)


def test_manually_refuted_entry_survives_apply_fdr():
    led = HypothesisLedger()
    h = led.add("h")
    led.record_test(h.id, p=1e-6, effect=0.5, n=6, design_hash="preg:z")
    led.mark(h.id, "refuted", "failed an external replication")
    assert led.apply_fdr(q=0.1) == []
    assert h.status == "refuted"


def test_refuted_stays_refuted_under_a_looser_alpha():
    led = HypothesisLedger()
    h = _supported(led)
    led.record_holdout(h.id, p=0.07)
    led.apply_fdr(q=0.1, holdout_alpha=0.05)
    assert h.status == "refuted"
    led.apply_fdr(q=0.1, holdout_alpha=0.1)
    assert h.status == "refuted"


def test_promoted_is_not_demoted_by_a_stricter_alpha():
    led = HypothesisLedger()
    h = _supported(led)
    led.record_holdout(h.id, p=0.04)
    led.promote(h.id, reason="replicated")
    led.apply_fdr(q=0.1, holdout_alpha=0.01)
    assert h.status == "promoted"


def test_apply_fdr_validates_levels():
    led = HypothesisLedger()
    with pytest.raises(ValueError):
        led.apply_fdr(q=1.0)
    with pytest.raises(ValueError):
        led.apply_fdr(q=0.1, holdout_alpha=0.0)
    h = _supported(led)
    led.record_holdout(h.id, p=0.01)
    with pytest.raises(ValueError):
        led.promote(h.id, reason="x", holdout_alpha=1.5)


def test_program_rejects_bad_fdr_levels_before_running():
    from aiscience.platform.program import ResearchProgram
    for kw in ({"q": 1.0}, {"q": 0.0}, {"q": float("nan")}, {"holdout_alpha": 1.0}, {"holdout_alpha": -0.1}):
        with pytest.raises(ValueError):
            ResearchProgram({}, generators=[], **kw)


# ---------------------------------------------------------------------------------------------
# Reporting: a promoted claim that lost BH significance is listed separately.
# ---------------------------------------------------------------------------------------------
def _promoted_then_flooded():
    led = HypothesisLedger()
    h = led.add("h")
    led.record_test(h.id, p=0.004, effect=0.5, n=6, design_hash="preg:h")
    assert led.apply_fdr(q=0.1) == [h.id]
    led.record_holdout(h.id, p=0.01)
    led.promote(h.id, reason="replicated")
    for i in range(50):
        g = led.add(f"null {i}")
        led.record_test(g.id, p=0.9, effect=0.0, n=6, design_hash=f"preg:{i}")
    assert led.apply_fdr(q=0.1) == []
    return led, h


def test_promoted_claim_that_loses_bh_is_reported_separately():
    led, h = _promoted_then_flooded()
    s = led.summary()
    assert h.status == "promoted" and h.bh_significant is False
    assert "h" not in s["supported_statements"]
    assert s["promoted_not_significant"] == 1 and s["promoted_not_significant_statements"] == ["h"]
    lessons = led.lessons()
    assert "Build on" not in lessons
    assert "no longer BH-significant" in lessons and lessons.splitlines()[0].startswith("51 hypotheses tested: 0 promoted")


def test_promoted_and_still_significant_is_supported():
    led = HypothesisLedger()
    h = _supported(led)
    led.record_holdout(h.id, p=0.01)
    led.promote(h.id, reason="replicated")
    s = led.summary()
    assert s["supported_statements"] == ["h"] and s["promoted_not_significant"] == 0
    assert h.bh_significant is True


def test_bh_significant_round_trips_and_old_files_load(tmp_path):
    led, h = _promoted_then_flooded()
    path = tmp_path / "ledger.json"
    led.save(path)
    led2 = HypothesisLedger.load(path)
    assert led2.get(h.id).bh_significant is False
    raw = json.loads(path.read_text())
    for d in raw["entries"]:
        d.pop("bh_significant")
    old = tmp_path / "old.json"
    old.write_text(json.dumps(raw))
    assert HypothesisLedger.load(old).get(h.id).bh_significant is None


# ---------------------------------------------------------------------------------------------
# Persistence: crash-safe write, validated load, conflict detection.
# ---------------------------------------------------------------------------------------------
def test_two_writers_conflict_instead_of_erasing_each_other(tmp_path):
    from aiscience.reasoning.ledger import LedgerConflict
    path = tmp_path / "ledger.json"
    base = HypothesisLedger()
    base.add("h0")
    base.save(path)
    a = HypothesisLedger.open(path)
    b = HypothesisLedger.open(path)
    ha = a.add("tested in process A")
    a.record_test(ha.id, p=0.001, effect=0.4, n=6, design_hash="preg:a")
    a.save(path)
    hb = b.add("tested in process B")
    b.record_test(hb.id, p=0.5, effect=0.0, n=6, design_hash="preg:b")
    with pytest.raises(LedgerConflict):
        b.save(path)
    on_disk = HypothesisLedger.load(path)
    assert ha.id in on_disk.entries and hb.id not in on_disk.entries
    a.add("A again")
    a.save(path)                                   # the writer that won keeps saving normally


def test_open_on_absent_file_conflicts_if_someone_else_creates_it(tmp_path):
    from aiscience.reasoning.ledger import LedgerConflict
    path = tmp_path / "ledger.json"
    a = HypothesisLedger.open(path)
    assert a.entries == {}
    other = HypothesisLedger()
    other.add("x")
    other.save(path)
    a.add("y")
    with pytest.raises(LedgerConflict):
        a.save(path)


def test_failed_save_leaves_no_temp_file_and_keeps_the_old_file(tmp_path):
    path = tmp_path / "ledger.json"
    led = HypothesisLedger()
    led.add("h0")
    led.save(path)
    before = path.read_bytes()
    led.add("bad", claim={"kind": "superiority", "domain": "d", "objective": "q",
                          "arms": ["A"], "controls": ["B"], "extra": {1, 2}})
    with pytest.raises(TypeError):
        led.save(path)
    assert path.read_bytes() == before
    assert not [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_concurrent_saves_of_one_ledger_never_fail(tmp_path):
    import threading
    path = tmp_path / "ledger.json"
    led = HypothesisLedger()
    led.add("h0")
    led.save(path)
    errors = []

    def worker():
        for _ in range(100):
            try:
                led.save(path)
            except Exception as exc:          # noqa: BLE001 - the test collects every failure
                errors.append(exc)
    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert list(HypothesisLedger.load(path).entries) == list(led.entries)


@pytest.mark.parametrize("content", [
    '{"dedup_cosine": 0.9}',                                                    # no 'entries'
    '{"entries": [{"id": "h1", "statement": "x"}, {"id": "h1", "statement": "y"}]}',   # repeated id
    '{"entries": [{"id": "h1", "statement": "x", "status": "bogus"}]}',         # unknown status
    '{"entries": [{"statement": "x"}]}',                                         # missing id
    '{"entries": [{"id": "h1", "statement": "x", "colour": "red"}]}',           # unknown field
    '{"entries": [1, 2]}',
    '[1, 2]',
    '{"entries": [',                                                             # truncated JSON
])
def test_malformed_ledger_file_raises_ledger_error_naming_the_file(tmp_path, content):
    from aiscience.reasoning.ledger import LedgerError
    path = tmp_path / "ledger.json"
    path.write_text(content)
    with pytest.raises(LedgerError) as exc:
        HypothesisLedger.load(path)
    assert "ledger.json" in str(exc.value)
    assert isinstance(exc.value, ValueError)


def test_load_accepts_a_dedup_cosine_override(tmp_path):
    path = tmp_path / "ledger.json"
    HypothesisLedger(dedup_cosine=0.8).save(path)
    assert HypothesisLedger.load(path).dedup_cosine == 0.8
    assert HypothesisLedger.load(path, dedup_cosine=0.97).dedup_cosine == 0.97


# ---------------------------------------------------------------------------------------------
# Indexed duplicate lookup, one batched embed call per add, embedder outage tolerated
# ---------------------------------------------------------------------------------------------
import random  # noqa: E402

from aiscience.reasoning import ledger as _L  # noqa: E402
from aiscience.reasoning.ledger import LedgerEntry  # noqa: E402


def _linear_duplicate(led, statement, claim):
    """The pre-index reference: scan active entries in insertion order (structured pairs by
    claim key only, every other pair by normalized statement)."""
    key, ntext = _L._claim_key(claim), _L._norm(statement)
    for e in led.entries.values():
        if e.status == "duplicate":
            continue
        ekey = _L._claim_key(e.claim)
        if key is not None and ekey is not None:
            if ekey == key:
                return e
            continue
        if _L._norm(e.statement) == ntext:
            return e
    return None


def test_indexed_dedup_matches_the_linear_scan():
    rng = random.Random(7)
    led = HypothesisLedger()
    arms = ["A", "B", "C", "D"]
    texts = ["x beats y", "X beats Y.", "z helps", "w hurts", "IL-6 > 10", "il-6 > 10"]
    for i in range(300):
        roll = rng.random()
        if roll < 0.45:
            a, b = rng.sample(arms, 2)
            claim = _claim([a], [b], objective=rng.choice(["qed", "logp"]))
            statement = rng.choice([f"{a} > {b}", rng.choice(texts)])
        else:
            claim, statement = None, rng.choice(texts + [f"free {rng.randrange(40)}"])
        if rng.random() < 0.03 and led.entries:          # direct mutation the index must notice
            hid = f"h:direct{i}"
            led.entries[hid] = LedgerEntry(hid, rng.choice(texts))
            continue
        if rng.random() < 0.05 and led.active():          # a hand-marked duplicate leaves lookups
            led.mark(rng.choice(led.active()).id, "duplicate")
        hid = _L._hid(_L._norm(statement), _L._claim_key(claim))
        existed = hid in led.entries
        want = _linear_duplicate(led, statement, claim)
        e = led.add(statement, claim=claim)
        if existed:
            continue
        if want is None:
            assert e.status == "proposed", (i, statement, claim)
        else:
            assert e.status == "duplicate" and e.parent == want.id, (i, statement, claim)


class _CountingEmbed:
    """One-hot vector per distinct text (no two texts look alike); records each call's batch size."""

    def __init__(self):
        self.calls, self.dims = [], {}

    def __call__(self, texts):
        self.calls.append(len(texts))
        out = []
        for t in texts:
            v = [0.0] * 512
            v[self.dims.setdefault(t, len(self.dims))] = 1.0
            out.append(v)
        return out


def test_free_text_adds_make_one_batched_embed_call_each(tmp_path):
    emb = _CountingEmbed()
    led = HypothesisLedger(embed=emb, dedup_cosine=0.9)
    for i in range(100):
        led.add(f"statement number {i} about topic {i * 7}")
    assert len(led.active()) == 100
    assert len(emb.calls) <= 100                          # one batched call per add (was 198, size 1)
    path = tmp_path / "ledger.json"
    led.save(path)
    emb2 = _CountingEmbed()
    led2 = HypothesisLedger.load(path, embed=emb2)
    assert led2.add("one more free-text statement").status == "proposed"
    assert emb2.calls == [101]                            # the new statement + all 100 stored, at once (was 101 calls)


def test_add_computes_few_claim_keys_on_a_large_ledger(monkeypatch):
    led = HypothesisLedger()
    for i in range(1000):
        led.add(f"C{i} > C0", claim=_claim([f"C{i}"], ["C0"]))
    calls = []
    orig = _L._claim_key
    monkeypatch.setattr(_L, "_claim_key", lambda c: calls.append(1) or orig(c))
    for i in range(5):
        before = len(calls)
        led.add(f"D{i} > C0", claim=_claim([f"D{i}"], ["C0"]))
        assert len(calls) - before <= 3
    led.add("C3 > C0", claim=_claim(["C3"], ["C0"]))      # an existing hypothesis
    assert len(calls) <= 5 * 3 + 3


def test_embedder_outage_degrades_to_exact_dedup():
    def broken(texts):
        raise ConnectionError("embedder down")
    led = HypothesisLedger(embed=broken)
    led.add("first statement")
    s = led.add("X > Y on qed", claim=_claim(["X"], ["Y"]))
    e = led.add("second statement")                        # raised out of add() before
    assert e.status == "proposed"
    assert "embedding dedup unavailable: ConnectionError" in e.notes
    d = led.add("x > Y on qed")                            # exact dedup still applies
    assert d.status == "duplicate" and d.parent == s.id


def test_save_writes_the_same_bytes_as_asdict(tmp_path):
    # save() builds each entry's dict without dataclasses.asdict (whose deep copy dominated a
    # per-round save); the keys, their order and the values must stay exactly asdict's.
    from dataclasses import asdict

    from aiscience.reasoning.ledger import _entry_json
    led = HypothesisLedger()
    claim = {"kind": "superiority", "domain": "chemistry", "objective": "qed",
             "arms": ["X", "Z"], "controls": ["Y"], "replicates": 6, "extra": {"nested": [1, {"a": None}]}}
    e = led.add("X + Z > Y on qed in chemistry", claim=claim, round=2, supporting=["k1", "k2"])
    led.record_test(e.id, p=0.01, effect=0.3, n=12, design_hash="d1", arm_mean=0.7,
                    arm_means={"X": 0.7, "Z": 0.6})
    e.notes.append("a note")
    led.add("plain prose hypothesis about something", round=1)
    led.meta = {"fdr": {"q": 0.1}, "list": [1, 2]}
    for x in led.entries.values():
        assert list(_entry_json(x)) == list(asdict(x))
        assert json.dumps(_entry_json(x)) == json.dumps(asdict(x))
    path = tmp_path / "ledger.json"
    led.save(path)
    expected = json.dumps({"entries": [asdict(x) for x in led.entries.values()],
                           "dedup_cosine": led.dedup_cosine, "meta": led.meta}).encode("utf-8")
    assert path.read_bytes() == expected
    assert HypothesisLedger.load(path).entries[e.id] == e
