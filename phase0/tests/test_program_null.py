"""All-null calibration of the research program and of eval/benchmark_program.py's null arm.

On an all-null landscape (every candidate has the same true value) every promotion is false, so
P(>=1 promoted per run) is the family-wise rate the stream BH + held-out replication must hold
at <= q. The structured-landscape FDR cannot see a broken procedure (its false claims have
strongly negative effects), so this is the check that bites: with stream BH replaced by a
per-test p <= q cut the rate measured 0.155 at these settings (0.005 as shipped). The noise is
hash-based, so every run here is deterministic."""
import importlib.util
from pathlib import Path

import aiscience.reasoning.ledger as ledger_mod
from aiscience.discovery.claims import DomainHypothesisGenerator
from aiscience.discovery.simulator import StubSimulator
from aiscience.platform.domains import Domain
from aiscience.platform.program import Budget, ResearchProgram

Q = 0.1
_BENCH = Path(__file__).resolve().parents[1] / "eval" / "benchmark_program.py"


class FlatSim(StubSimulator):
    def true_value(self, candidate, objective="quality"):
        return 0.5


def _any_promoted(seed: int, *, rounds: int = 4, reps: int = 3) -> bool:
    sim = FlatSim(noise=0.12)
    cands = [f"N{seed}-{i}" for i in range(12)]
    dom = Domain("chemistry", sim, cands, list(sim.objectives()), "stub")
    prog = ResearchProgram({"chemistry": dom}, generators=[DomainHypothesisGenerator(dom)], q=Q,
                           replicates=reps, k_per_round=8, budget=Budget(evaluations=10 ** 7, seconds=600))
    res = prog.run("null", rounds=rounds)
    assert res.stopped_reason == "rounds"
    return any(e.status == "promoted" for e in prog.ledger.entries.values())


def _per_test_cut(ps, q=0.1):
    return [p <= q for p in ps]


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark_program_under_test", _BENCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_program_all_null_stream_promotes_rarely():
    n = 200
    rate = sum(_any_promoted(s) for s in range(n)) / n
    assert rate <= Q, f"P(>=1 promoted) on an all-null landscape = {rate:.3f} > q={Q}"


def test_benchmark_null_arm_fails_without_stream_bh(monkeypatch):
    """The benchmark's exit code depends on its null arm: replacing the ledger's stream BH with a
    per-test cut must turn it to 1 (and the shipped procedure keeps it at 0, as the test above
    shows for the same settings)."""
    bench = _load_benchmark()
    monkeypatch.setattr(ledger_mod, "benjamini_hochberg", _per_test_cut)
    assert bench.main(["--null-only"]) == 1


def test_benchmark_null_only_reports_the_null_arm(tmp_path, capsys):
    import json
    bench = _load_benchmark()
    out = tmp_path / "b.json"
    assert bench.main(["--null-only", "--null-seeds", "20", "--null-rounds", "2", "--json", str(out)]) == 0
    data = json.loads(out.read_text())
    assert set(data) == {"null"} and data["null"]["runs"] == 20
    assert data["null"]["wilson_lo"] <= data["null"]["rate"] <= data["null"]["wilson_hi"]
    assert "NULL arm" in capsys.readouterr().out


def test_benchmark_json_has_no_nan_with_one_seed(tmp_path):
    """With --seeds 1 the standard errors are undefined; the JSON must carry null for them, not
    a bare NaN (which strict JSON parsers reject)."""
    import json

    def _reject(const):
        raise ValueError(f"non-JSON constant {const!r} in benchmark output")

    bench = _load_benchmark()
    out = tmp_path / "b.json"
    assert bench.main(["--seeds", "1", "--rounds", "1", "--null-seeds", "0", "--permuted",
                       "--json", str(out)]) == 0
    data = json.loads(out.read_text(), parse_constant=_reject)
    assert data["1"]["fdr_se"] is None
    assert data["permuted"]["1"]["true_promoted"][1] is None
    assert data["permuted"]["1"]["permuted_true_promoted"][1] is None
