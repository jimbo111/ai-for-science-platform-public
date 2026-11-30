"""Browser checks of the web UI: every tests/ui/check_*.js script runs in node against a real
server and a real browser.

The module starts `uvicorn aiscience.api:app` on a free local port with a 3-paper fixture corpus
and a temporary AISCI_DATA_DIR, then runs each script with `node`, passing the base URL in
AISCI_UI_URL; a script signals failure with a non-zero exit code. Scripts are discovered by glob,
so a new check needs no edit here.

Nothing is installed: the module skips unless node is on PATH, the `playwright` node package is in
the global node_modules (`npm root -g`, passed to the scripts as NODE_PATH) and its browser is
present. There is no package.json."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

PHASE0 = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((Path(__file__).parent / "ui").glob("check_*.js"))

_CORPUS = [
    {"title": "Bayesian optimization for catalyst yield", "year": 2020, "arxiv_id": "2001.00001",
     "abstract": "We use Bayesian optimization to improve the reaction yield of a palladium catalyst. "
                 "The method increases yield and reduces the number of experiments.",
     "venue": "ICML", "source": "arxiv", "categories": ["03_experiment-design-automation"]},
    {"title": "Machine learning interatomic potentials for molecular dynamics", "year": 2022,
     "arxiv_id": "2201.00002",
     "abstract": "Machine-learned force fields give fast and accurate molecular dynamics, "
                 "enabling efficient simulation surrogates for materials discovery.",
     "source": "arxiv", "categories": ["04_simulation-testing-environments"]},
    {"title": "Protein structure prediction with deep learning", "year": 2025, "arxiv_id": "2501.00003",
     "abstract": "A deep learning model predicts protein structure with high accuracy from sequence.",
     "source": "openalex", "categories": ["06_foundation-models-for-science"]},
]


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60, **kw)


@pytest.fixture(scope="module")
def node_env() -> dict:
    """The environment the check scripts run in; skips the module when a piece is missing."""
    if shutil.which("node") is None or shutil.which("npm") is None:
        pytest.skip("node/npm is not on PATH")
    root = _run(["npm", "root", "-g"]).stdout.strip()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AISCI_", "AI4SCI_"))}
    env["NODE_PATH"] = os.pathsep.join(p for p in (root, env.get("NODE_PATH", "")) if p)
    probe = ("const { chromium } = require('playwright');"
             "process.exit(require('fs').existsSync(chromium.executablePath()) ? 0 : 3);")
    r = _run(["node", "-e", probe], env=env)
    if r.returncode == 3:
        pytest.skip("the playwright node package has no browser installed")
    if r.returncode != 0:
        pytest.skip("the playwright node package is not in the global node_modules")
    return env


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(node_env, tmp_path_factory):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    tmp = tmp_path_factory.mktemp("ui")
    corpus = tmp / "papers.json"
    corpus.write_text(json.dumps(_CORPUS), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AISCI_", "AI4SCI_"))}
    env.update(AISCI_CORPUS=str(corpus), AISCI_DATA_DIR=str(tmp / ".aiscience"),
               PYTHONPATH=os.pathsep.join(p for p in (str(PHASE0), env.get("PYTHONPATH", "")) if p))
    port = _free_port()
    log = (tmp / "server.log").open("w")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "aiscience.api:app",
                             "--host", "127.0.0.1", "--port", str(port)],
                            cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never via an HTTP proxy
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                # /health builds the Copilot (indexes the fixture corpus) before any script runs.
                with direct.open(url + "/health", timeout=30) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if proc.poll() is not None or time.monotonic() > deadline:
                log.flush()
                pytest.fail("the server did not start:\n" + (tmp / "server.log").read_text())
            time.sleep(0.25)
        yield {"url": url, "log": tmp / "server.log"}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


@pytest.mark.skipif(not SCRIPTS, reason="no tests/ui/check_*.js scripts")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_ui_script(script, node_env, server):
    env = dict(node_env, AISCI_UI_URL=server["url"])
    r = subprocess.run(["node", str(script)], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (f"{script.name} failed ({r.returncode})\n--- stdout\n{r.stdout}\n"
                               f"--- stderr\n{r.stderr}\n--- server log\n{server['log'].read_text()[-4000:]}")
