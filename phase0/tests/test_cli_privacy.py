import sys
import pytest
from aiscience import cli


def _run(monkeypatch, capsys, argv, env):
    """Run the CLI with a spy Copilot that records what stderr held at construction."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen = {}

    class SpyCopilot:
        def __init__(self, settings=None, *, auto_index=True):
            from aiscience.config import load
            self.settings = settings or load()
            # THE point: by the time Copilot exists, indexing has embedded the whole
            # corpus through the configured endpoint. Any egress warning must already
            # have been printed — after this it is decoration, the data is gone.
            seen["stderr_at_construction"] = capsys.readouterr().err
            self.store = type("S", (), {"chunks": [], "size": 0})()
            self.simulator = type("Sim", (), {"name": "stub", "domain": "generic",
                                              "objectives": staticmethod(lambda: ["quality"])})()
            self.discovery = type("D", (), {"generator": type("G", (), {"name": "none"})()})()

        def ask(self, q, k=6): raise AssertionError("unreachable in this test")
        def discover(self, *a, **kw): return type("Disc", (), {"best": "", "caveats": ["x"]})()

    monkeypatch.setattr(cli, "Copilot", SpyCopilot)
    try:
        cli.main(argv)
    except Exception:
        pass
    return seen.get("stderr_at_construction", "")


EXTERNAL = {"AISCI_EMBED": "api", "AISCI_EMBED_BASE_URL": "https://api.openai.com/v1"}


@pytest.mark.parametrize("argv", [["info"], ["discover"], ["ask", "q"]])
def test_egress_warning_precedes_any_indexing(monkeypatch, capsys, argv):
    err = _run(monkeypatch, capsys, argv, EXTERNAL)
    assert "EXTERNAL EMBEDDINGS" in err, (
        f"{argv[0]}: corpus was embedded through a third-party endpoint before "
        f"(or without) any egress warning")


# ---- A remote vector store is egress and is flagged like the others ----

def _warnings(monkeypatch, capsys, env):
    for k in ("AISCI_STORE", "AISCI_QDRANT_URL", "AISCI_EMBED", "AISCI_EMBED_BASE_URL", "AISCI_LLM"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from aiscience.config import load
    s = load()
    capsys.readouterr()
    cli._emit_privacy_warnings(s)
    return s, capsys.readouterr().err


def test_remote_qdrant_is_flagged_as_external(monkeypatch, capsys):
    s, err = _warnings(monkeypatch, capsys, {"AISCI_STORE": "qdrant",
                                            "AISCI_QDRANT_URL": "https://abc.cloud.qdrant.io:6333"})
    assert s.store_external
    assert "EXTERNAL VECTOR STORE" in err and "abc.cloud.qdrant.io" in err
    assert "store=qdrant" in s.summary() and "EXTERNAL" in s.summary()


@pytest.mark.parametrize("url", ["http://localhost:6333", "./qdrant_data", ":memory:"])
def test_local_qdrant_is_not_flagged(monkeypatch, capsys, url):
    s, err = _warnings(monkeypatch, capsys, {"AISCI_STORE": "qdrant", "AISCI_QDRANT_URL": url})
    assert not s.store_external
    assert "EXTERNAL" not in err and "EXTERNAL" not in s.summary()


def test_external_embeddings_marked_in_summary(monkeypatch, capsys):
    s, err = _warnings(monkeypatch, capsys, EXTERNAL)
    assert "embed=api" in s.summary() and "EXTERNAL" in s.summary()
    assert "EXTERNAL EMBEDDINGS" in err


def test_default_config_prints_no_egress_warning(monkeypatch, capsys):
    s, err = _warnings(monkeypatch, capsys, {})
    assert err == "" and "EXTERNAL" not in s.summary()
