"""Config-matrix battery — runs the Phase-1/2/3 loops under many env configurations
(landscapes, surrogates, generators, pool-AL, batch-diversity, online-FDR, dependence,
site counts), one CLI subprocess per case, asserting each completes with exit 0, no traceback,
non-empty output, and that the configuration took effect: a case may name `expect` substrings
that must appear in stdout+stderr and `reject` substrings that must not (e.g. the surrogate
banner, the FDR procedure the federated run reports). Invalid configurations must be rejected
with exit != 0, a named message and no traceback. Keyless (stub sim). Exit 1 on any failure.

Each case runs in an isolated environment: the caller's AISCI_* variables are removed (an
exported AISCI_FIDELITY or AISCI_SURROGATE would otherwise fail or silently retarget every
case), AISCI_DATA_DIR is a fresh temporary directory removed afterwards (the battery never
writes ./.aiscience), and AISCI_ENV_FILE names an empty file so a ./.env is not read.

  PYTHONPATH=. python3 eval/config_matrix.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_GP = {"expect": ["surrogate: gp"]}
_ENSEMBLE = {"expect": ["surrogate: ensemble"]}

# (label, extra_env, cli_args, checks); checks = {"expect": [...], "reject": [...]}, both optional
CONFIGS = [
    ("discover:default",                 {}, ["discover", "--rounds", "4"], {}),
    ("discover:structured+gp",           {"AISCI_SIM_LANDSCAPE": "structured", "AISCI_SURROGATE": "gp"}, ["discover", "--rounds", "4"], _GP),
    ("discover:structured+ensemble",     {"AISCI_SIM_LANDSCAPE": "structured", "AISCI_SURROGATE": "ensemble"}, ["discover", "--rounds", "4"], _ENSEMBLE),
    ("discover:multimodal+gp+diversity", {"AISCI_SIM_LANDSCAPE": "multimodal", "AISCI_SURROGATE": "gp", "AISCI_BATCH_DIVERSITY": "0.5"}, ["discover", "--rounds", "4"], _GP),
    ("discover:gp+mutate+screen2",       {"AISCI_SURROGATE": "gp", "AISCI_GENERATE": "mutate", "AISCI_SCREEN_FACTOR": "2"}, ["discover", "--rounds", "4"], _GP),
    # Pool-based AL needs a generalizing surrogate: with the default independent surrogate the CLI
    # prints 'seed_size=5 did NOT enable pool-based AL' and screens the whole pool. So this case
    # sets gp and fails if that note appears.
    ("discover:pool-AL-gp-seed5",        {"AISCI_SURROGATE": "gp", "AISCI_SEED_SIZE": "5"}, ["discover", "--rounds", "2", "--batch", "4"],
     {"expect": ["surrogate: gp"], "reject": ["did NOT enable pool-based AL"]}),
    ("discover:independent+mutate",      {"AISCI_SURROGATE": "independent", "AISCI_GENERATE": "mutate"}, ["discover", "--rounds", "4"], {}),
    ("discover:batch16",                 {}, ["discover", "--rounds", "3", "--batch", "16"], {}),
    ("campaign:default",                 {}, ["campaign", "--rounds", "3"], {}),
    ("campaign:optimization",            {}, ["campaign", "optimization", "--rounds", "3"], {}),
    ("campaign:biology",                 {}, ["campaign", "biology", "--rounds", "3"], {}),
    ("campaign:chemistry",               {}, ["campaign", "chemistry", "--rounds", "3"], {}),
    ("campaign:cryptography",            {}, ["campaign", "cryptography", "--rounds", "3"], {}),
    ("campaign:multi",                   {}, ["campaign", "optimization", "biology", "--rounds", "3"], {}),
    ("boundary:proxy",                   {}, ["boundary", "--budget", "60", "--batch", "3"],
     {"expect": ["boundary map @ threshold=0.50", "not a hardness estimate"]}),
    ("boundary:baseline+margin",         {}, ["boundary", "--pool", "n=16,h=1;n=16,h=2;n=24,h=6",
                                              "--budget", "40", "--batch", "2",
                                              "--attack", "baseline", "--margin"],
     {"expect": ["attack-reach margin", "not a security margin"]}),
    ("boundary:sweep-gp",                {}, ["boundary", "--n", "16,24", "--h", "1-3",
                                              "--beta", "5", "--budget", "60", "--batch", "3",
                                              "--surrogate", "gp"], {}),
    ("discover:lwe-oracle",              {"AISCI_SIM": "lwe"}, ["discover", "crack", "--rounds", "2",
                                                                "--batch", "4"], {}),
    # AISCI_SIM=lwe registers no chemistry domain, so the no-argument default must fall back to a
    # domain that is registered rather than failing on a registry that is otherwise fine.
    ("federated:lwe-oracle",             {"AISCI_SIM": "lwe"}, ["federated", "--rounds", "2",
                                                                "--sites", "2"], {}),
    ("federated:default",                {}, ["federated", "--rounds", "3"], {"expect": ["Benjamini-Hochberg"]}),
    ("federated:online",                 {}, ["federated", "--rounds", "3", "--online"], {}),
    ("federated:arbitrary-dep",          {}, ["federated", "--rounds", "3", "--dependence", "arbitrary"],
     {"expect": ["Benjamini-Yekutieli"]}),
    ("federated:private",                {}, ["federated", "--rounds", "3", "--private"], {}),
    ("federated:5sites",                 {}, ["federated", "--rounds", "3", "--sites", "5"], {}),
    ("federated:optimization",           {}, ["federated", "optimization", "--rounds", "3"], {}),
]

# Configs that MUST be rejected gracefully (exit != 0 + a helpful message, never a crash).
# (label, extra_env, cli_args, expected_message_substring)
INVALID = [
    ("reject:unknown-domain",   {}, ["campaign", "nosuchdomain", "--rounds", "2"], "unknown domain"),
    ("reject:online+arbitrary", {}, ["federated", "--rounds", "2", "--online", "--dependence", "arbitrary"], "not supported with online"),
    ("reject:bad-sim-selector", {"AISCI_SIM": "bogus"}, ["discover", "--rounds", "2"], "unknown AISCI_SIM"),
    ("reject:bad-verify",       {"AISCI_VERIFY": "nope"}, ["ask", "x"], "unknown AISCI_VERIFY"),
    ("reject:bad-fidelity",     {"AISCI_FIDELITY": "hi"}, ["discover", "--rounds", "2"], "unknown AISCI_FIDELITY"),
    ("reject:bad-surrogate",    {"AISCI_SURROGATE": "gpp"}, ["discover", "--rounds", "2"], "unknown AISCI_SURROGATE"),
    ("reject:verify-llm-without-llm", {"AISCI_VERIFY": "llm"}, ["ask", "x"], "AISCI_VERIFY=llm needs a real LLM"),
    ("reject:half-specified-sweep", {}, ["boundary", "--n", "24,32"], "needs both --n and --h"),
    ("reject:sweep-h-above-n",    {}, ["boundary", "--n", "8", "--h", "20"], "h > n"),
]


def child_env(extra_env: dict, data_dir: Path) -> dict:
    """The case's environment: os.environ without any AISCI_* key, plus PYTHONPATH=., the case's
    variables, AISCI_DATA_DIR=data_dir and AISCI_ENV_FILE=<data_dir>/empty.env (created empty)."""
    empty = Path(data_dir) / "empty.env"
    empty.write_text("")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AISCI_")}
    return {**env, "PYTHONPATH": ".", **extra_env,
            "AISCI_DATA_DIR": str(data_dir), "AISCI_ENV_FILE": str(empty)}


def check_text(out: str, checks: dict) -> str | None:
    """None when every `expect` substring is in `out` and no `reject` substring is; else why not."""
    missing = [w for w in checks.get("expect", ()) if w not in out]
    if missing:
        return f"output missing {missing} (the configuration did not take effect)"
    found = [w for w in checks.get("reject", ()) if w in out]
    if found:
        return f"output contains {found}"
    return None


def _cli(extra_env: dict, args: list[str], timeout: int) -> subprocess.CompletedProcess:
    """Run the CLI in a fresh temporary data dir (removed afterwards); may raise TimeoutExpired."""
    d = Path(tempfile.mkdtemp(prefix="aisci-config-matrix-"))
    try:
        return subprocess.run([sys.executable, "-m", "aiscience.cli", *args], cwd=ROOT,
                              env=child_env(extra_env, d), capture_output=True, text=True, timeout=timeout)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run(label: str, extra_env: dict, args: list[str], checks: dict | None = None) -> str | None:
    try:
        r = _cli(extra_env, args, timeout=300)
    except subprocess.TimeoutExpired:
        return "timed out"
    if r.returncode != 0:
        return f"exit={r.returncode}: {(r.stderr or r.stdout).strip().splitlines()[-1:]}"
    if "Traceback" in r.stderr or "Traceback" in r.stdout:
        return "traceback in output"
    if not r.stdout.strip():
        return "empty output"
    return check_text((r.stdout or "") + (r.stderr or ""), checks or {})


def run_invalid(env: dict, args: list[str], want: str) -> str | None:
    """An invalid config must exit non-zero with `want` in its message and NO traceback."""
    try:
        r = _cli(env, args, timeout=120)
    except subprocess.TimeoutExpired:
        return "timed out"
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0:
        return "was accepted (expected graceful rejection)"
    if "Traceback" in out:
        return "crashed with a traceback (should be a clean error)"
    if want not in out:
        return f"rejected but message missing {want!r}"
    return None


def main() -> int:
    fails = []
    print("== valid configs (must complete, exit 0) ==")
    for label, env, args, checks in CONFIGS:
        err = run(label, env, args, checks)
        (fails.append(label), print(f"  FAIL  {label}\n        {err}")) if err else print(f"  PASS  {label}")

    print("\n== invalid configs (must be rejected gracefully, no crash) ==")
    for label, env, args, want in INVALID:
        err = run_invalid(env, args, want)
        (fails.append(label), print(f"  FAIL  {label}\n        {err}")) if err else print(f"  PASS  {label}")

    total = len(CONFIGS) + len(INVALID)
    print(f"\n=== RESULT: {'PASS' if not fails else 'FAIL'} === ({len(fails)}/{total} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
