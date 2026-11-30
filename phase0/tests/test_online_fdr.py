"""Phase 3.5 — online FDR control (LORD++) for IRREVOCABLE federated promotion.

The Phase-3 CumulativeFDRLedger re-computes BH over the whole family — a *snapshot* whose
promoted set can change as the family grows (non-monotone). That's fine for a re-computed
view, but a real consortium announces a discovery to a human and CANNOT retract it. LORD++
(Ramdas et al. 2017) is an alpha-investing rule that tests each claim ONCE, makes an
irrevocable reject/keep decision, and still controls FDR over the online stream.
"""
from __future__ import annotations

import random

import pytest

from aiscience.federated.online_fdr import OnlineFDRLedger


def test_promotes_a_strong_claim_and_the_decision_is_irrevocable():
    led = OnlineFDRLedger(alpha=0.05)
    assert led.submit("real", 1e-6) is True          # strong evidence -> promoted now
    assert "real" in led.promoted()
    for i in range(50):                               # a long tail of nulls afterwards
        led.submit(f"null{i}", 0.9)
    assert "real" in led.promoted()                   # STILL promoted — decisions never retract


def test_promotion_set_is_monotone():
    # contrast with snapshot BH: once promoted, a claim stays promoted as the stream grows
    led = OnlineFDRLedger(alpha=0.10)
    seen = set()
    rng = random.Random(1)
    for i in range(200):
        led.submit(f"c{i}", 1e-8 if i % 40 == 0 else rng.random())
        assert seen <= led.promoted()                 # never shrinks
        seen = led.promoted()


def test_controls_realized_fdr_under_the_null():
    # an ALL-NULL online stream: realized FDR (= fraction of promotions that are false, all are)
    # must stay <= alpha. LORD++ controls FDR online for independent uniform nulls.
    alpha, trials, stream = 0.10, 300, 60
    rng = random.Random(20260630)
    any_rej = total_promotions = 0
    for _ in range(trials):
        led = OnlineFDRLedger(alpha=alpha)
        for i in range(stream):
            led.submit(f"c{i}", rng.random())         # null: p ~ U(0,1)
        k = len(led.promoted())
        total_promotions += k
        any_rej += 1 if k else 0
    # all promotions are false (all-null) -> realized FDR ~ P(any). Must be controlled near alpha.
    assert any_rej / trials <= alpha * 1.5            # generous MC band, well under "uncontrolled"


def test_has_power_on_a_stream_with_real_effects():
    led = OnlineFDRLedger(alpha=0.10)
    rng = random.Random(3)
    promoted_real = 0
    for i in range(120):
        if i % 10 == 0:
            promoted_real += 1 if led.submit(f"real{i}", 1e-7) else 0   # strong, real
        else:
            led.submit(f"null{i}", rng.random())
    assert promoted_real >= 8                          # most real effects (12 of them) get promoted


def test_persistence_roundtrip(tmp_path):
    led = OnlineFDRLedger(alpha=0.05)
    led.submit("a", 1e-6, site="S1")
    for i in range(10):
        led.submit(f"n{i}", 0.7)
    p = tmp_path / "online.json"
    led.save(p)
    back = OnlineFDRLedger.load(p)
    assert back.alpha == led.alpha
    assert back.promoted() == led.promoted()
    assert back.t == led.t                             # the online clock resumes where it stopped


# ---- validated load ----


def _stream(alpha=0.10):
    led = OnlineFDRLedger(alpha=alpha)
    led.submit("real", 1e-7)
    for i in range(29):
        led.submit(f"null{i}", 0.9)
    return led


def _mut_t(d):
    d["t"] = 0


def _mut_rejection(d):
    d["rejections"] = [1, 31]


def _mut_rejections_unsorted(d):
    d["claims"]["null0"].update(promoted=True, pvalue=1e-9)
    d["rejections"] = [d["claims"]["null0"]["t"], 1]


def _mut_promoted(d):
    d["claims"]["null0"]["promoted"] = True
    d["rejections"] = sorted(d["rejections"] + [d["claims"]["null0"]["t"]])


def _mut_alpha_t(d):
    d["claims"]["null0"]["alpha_t"] = 0.5


def _mut_dup_t(d):
    d["claims"]["null1"]["t"] = d["claims"]["null0"]["t"]


def _mut_pvalue(d):
    d["claims"]["null0"]["pvalue"] = 0.0


def _mut_alpha(d):
    d["alpha"] = "0.1"


def _mut_unlisted_rejection(d):
    d["rejections"] = []


@pytest.mark.parametrize("mutate", [_mut_t, _mut_rejection, _mut_rejections_unsorted, _mut_promoted,
                                    _mut_alpha_t, _mut_dup_t, _mut_pvalue, _mut_alpha,
                                    _mut_unlisted_rejection])
def test_impossible_online_state_is_refused(mutate):
    d = _stream().to_dict()
    mutate(d)
    with pytest.raises(ValueError):
        OnlineFDRLedger.from_dict(d)


def test_reset_clock_would_have_raised_the_level():
    # the defect the validation blocks: with the clock reset to 0 the next test runs at alpha_1
    # (~0.02 at alpha=0.10), not at the honest ~1e-4 level after 30 tests.
    honest = _stream()
    d = honest.to_dict()
    d["t"] = 0
    with pytest.raises(ValueError, match="t"):
        OnlineFDRLedger.from_dict(d)


def test_online_round_trip_keeps_w0():
    led = OnlineFDRLedger(alpha=0.10, w0=0.02)
    led.submit("a", 1e-6)
    led.submit("b", 0.5)
    back = OnlineFDRLedger.from_dict(led.to_dict())
    assert back.to_dict() == led.to_dict()
    assert back._alpha_t(3) == led._alpha_t(3)


def test_alpha_and_w0_must_be_real_numbers():
    with pytest.raises(ValueError, match="alpha"):
        OnlineFDRLedger(alpha="0.05")
    with pytest.raises(ValueError, match="w0"):
        OnlineFDRLedger(alpha=0.05, w0="0.01")


def test_lord_controls_fdr_on_a_mixed_stream_and_spends_only_earned_wealth():
    # The other online tests are all-null or single-claim. A seeded mixed stream (10%
    # alternatives with a z-shift of 3) pins both the FDR bound and the alpha-investing budget:
    # the levels spent never exceed the initial wealth plus alpha per rejection.
    import math
    rng = random.Random(2024)
    alpha, streams, length = 0.10, 2000, 200
    fdp_sum = 0.0
    any_true = 0
    for _ in range(streams):
        led = OnlineFDRLedger(alpha=alpha)
        truth = {}
        for t in range(length):
            alt = rng.random() < 0.10
            z = rng.gauss(3.0 if alt else 0.0, 1.0)
            p = 0.5 * math.erfc(z / math.sqrt(2.0))          # one-sided p of z
            truth[f"c{t}"] = alt
            led.submit(f"c{t}", p)
        rejected = led.promoted()
        false = sum(1 for c in rejected if not truth[c])
        fdp_sum += false / max(1, len(rejected))
        any_true += any(truth[c] for c in rejected)
        spent = sum(e["alpha_t"] for e in led.claims.values())
        assert spent <= led.w0 + alpha * len(led.rejections) + 1e-12
    assert fdp_sum / streams <= alpha
    assert any_true / streams > 0.5                          # the test has power, not a no-op
