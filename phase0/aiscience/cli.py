"""CLI:  python -m aiscience.cli <command>   (`-h`, `help <command>` or no command: the help)

  info [--index]            show config + corpus size (--index: also index and count chunks)
  ask "<question>" [-k N]   grounded answer with [P#] citations + verification
  hypothesize "<goal>" [-n] grounded, ranked hypotheses
  discover [objective]      Phase-1 closed loop: in-silico screen over candidates
  campaign [domains...]     Phase-2 durable cross-domain campaign (discover+gates+feedback)
  federated [domain]        Phase-3 federated consortium (N private sites + cumulative-FDR frontier)
  research "<goal>"         budgeted multi-agent research program (stream-level BH + held-out
                            replication); --domains takes a comma-separated list (a,b)
  review <entry-id> --approve|--reject [--note TEXT] [--reviewer NAME]
                            record a human review of a promoted ledger entry (reviews.jsonl)
  review --list             promoted ledger entries that have no review yet
  log [-n] [--json]         the audit log, one readable line per event (--json: the raw events)

main() first copies a .env file into the environment (`config.load_env_file()`: AISCI_ENV_FILE,
else ./.env when present; a variable already set wins). The parser then checks the arguments
before anything is built: counts (-k, -n, --rounds, --batch, --budget, --sites) must be >= 1,
--budget-seconds > 0, research --q strictly between 0 and 1 and research --domains a non-empty
comma-separated list; a bad one exits 2 with the usage line. _run() then refuses a blank question
or goal with a one-line 'error: the question is empty' (or '... goal is empty'), exit 2, before
anything is built. The help names each simulator's objectives and each domain's; those lists are
built only while the help is printed (never while the parser is built or arguments are parsed),
and a configuration that cannot be loaded prints a fallback with the error's first line instead.
Commands that build models print the effective configuration (`Copilot.effective_summary()`: a
component that fell back shows as '<requested>-><effective>') to stderr; ask, hypothesize, `info
--index` and `research --literature` build the retrieval stack first so the verifier and reranker
show what was built, while info, discover, campaign and federated never build it (they show the
requested values). ask, hypothesize and `research --literature` then announce the index build on
stderr and report how long it took.

Results go to stdout and read on their own (a redirected results file keeps everything needed to
interpret it): ask, hypothesize, discover, campaign, research and federated print a 'Run context:'
line first (who wrote the answer, which claim check ran, which oracle scored, the FDR method and
q, the data directory: the parts the command uses), then a verdict line before any number
('RESULT: ...'), and every warning about how to read the result (degraded model calls, unchecked
claims, weak or unverified relevance, extractive fallback hypotheses) next to it. stderr carries
the configuration line, progress, notes about substituted arguments and the egress warnings.
Every command that writes results prints a 'Saved:' line naming, as absolute paths, the files it
wrote (the audit log runlog.jsonl and, where written, the research ledger ledger.json, the
knowledge graph kg.json, the federated --ledger file and reviews.jsonl); it is the last line,
except that research then ends with the promoted/unsupported/refuted glossary.
main() sets both streams to replace what their encoding cannot show ('±' prints as '+/-', '·' as
'-', anything else unknown as '?'), so a cp1252 or ASCII console never stops a run mid-output.

`log` and `review` read the data directory without building a Copilot (`log` never creates
it), and `info` without --index neither indexes the corpus nor writes to the run log. A value
only the facade can check (unknown domain or objective), a config or data error, an OS error,
an HTTP error from a model endpoint, a missing optional package (ImportError, with the pip extra
to install) or a RuntimeError exits 2 with a one-line 'error: ...' on stderr instead of a traceback;
Ctrl-C prints 'interrupted' (for research, the ledger file that keeps the finished rounds) and
exits 130. AISCI_DEBUG=1 re-raises all of these for the traceback.
"""
from __future__ import annotations

import argparse
import codecs
import contextvars
import json
import math
import os
import shutil
import sys
import textwrap
import time

from .app import Copilot
from .config import _env_bool, load, load_env_file
from .knowledge.citations import _cite_nums   # the CANONICAL citation parser the answer pipeline uses
from .surface import (EXTRACTIVE_STUB, coverage_text, event_time, literature_counts, oracle_info,
                      relevance_method, run_coverage, summarise_event, weak_relevance, writer_label)

# optional module -> the pyproject extra that installs it (for the ImportError hint)
_EXTRAS = {"sentence_transformers": "embed", "qdrant_client": "store", "httpx": "serve",
           "pypdf": "fulltext", "rdkit": "chem", "selfies": "chem", "fastapi": "api",
           "uvicorn": "api", "pydantic": "api"}

# ---- encoding-safe output -------------------------------------------------------------------
# What a console that cannot encode a character prints instead: ASCII stand-ins for the symbols
# the printers use, '?' for anything else. Registered as a codec error handler and set on stdout
# and stderr by main(), so a cp1252 or ASCII stream never raises UnicodeEncodeError mid-run.
_ASCII_STANDINS = {"±": "+/-", "·": "-", "—": "-", "–": "-", "…": "...", "→": "->", "←": "<-",
                   "≥": ">=", "≤": "<=", "×": "x", "≈": "~", "§": "S", "‘": "'", "’": "'",
                   "“": '"', "”": '"', "⚠": "WARNING", "\ufe0f": ""}
_ERRORS = "aiscience-replace"


def _replace_unencodable(exc):
    """Codec error handler: an ASCII stand-in for each character the stream cannot encode."""
    if not isinstance(exc, UnicodeEncodeError):
        raise exc
    bad = exc.object[exc.start:exc.end]
    return "".join(_ASCII_STANDINS.get(ch, "?") for ch in bad), exc.end


codecs.register_error(_ERRORS, _replace_unencodable)


def _safe_streams() -> None:
    """Make sys.stdout and sys.stderr replace what their encoding cannot show instead of raising
    (a stream without reconfigure, e.g. a test's StringIO, is left as it is)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors=_ERRORS)
        except (AttributeError, ValueError, LookupError, OSError):
            pass


# ---- the run-context line -------------------------------------------------------------------
_FDR_NAMES = {"independent": "Benjamini-Hochberg", "arbitrary": "Benjamini-Yekutieli"}


def _writer(llm) -> str:
    """Who writes answers and hypotheses: 'extractive (stub LLM)' or the model's name."""
    w = writer_label(llm)
    return "extractive (stub LLM)" if w == EXTRACTIVE_STUB else w


def _oracle_text(info: dict) -> str:
    """'<name> (<label>)' for one surface.oracle_info dict."""
    return f"{info.get('name') or 'unnamed'} ({info.get('label', '')})"


def _oracles_part(infos: list) -> str:
    """The oracle part of the run context: one oracle with its label; several (one per selected
    domain) as 'domain: name (kind)' so the line stays readable."""
    if not infos:
        return ""
    unique = {(i["name"], i["kind"]) for _, i in infos}
    if len(unique) == 1:
        return f"oracle={_oracle_text(infos[0][1])}"
    return "oracles=" + ", ".join(f"{d}: {i['name'] or 'unnamed'} ({i['kind']})" for d, i in infos)


def _settings_of(cop):
    s = getattr(cop, "settings", None)
    return s if s is not None else load()


def _domain_oracles(cop, names) -> list:
    """[(domain, oracle_info)] for the named domains (all registered ones when `names` is None);
    [] when the registry cannot be built (the facade reports that error itself) and names the
    registry does not have are skipped (the facade rejects them)."""
    try:
        from .platform.domains import build_domains
        reg = build_domains(_settings_of(cop))
    except Exception:  # noqa: BLE001 - a context line must not replace the facade's own error
        return []
    names = list(reg) if not names else [n for n in dict.fromkeys(names) if n in reg]
    return [(n, oracle_info(reg[n].simulator)) for n in names]


def _run_context(cop, cmd: str, args=None) -> str:
    """The first stdout line of a command: 'Run context: ' and the parts the command uses, joined
    with ' | ': answers/hypotheses (the writer), claim check (the verifier that was built, else
    the requested one), oracle(s), FDR method and q, data dir (absolute). A part that cannot be
    read (a stand-in Copilot in a test) is left out; this never raises."""
    parts = []

    def add(fn):
        try:
            text = fn()
        except Exception:  # noqa: BLE001 - one unreadable part must not hide the others
            return
        if text:
            parts.append(text)

    if cmd == "ask":
        add(lambda: f"answers={_writer(cop.llm)}")
        add(lambda: f"claim check={_verifier_name(cop)}")
    elif cmd == "hypothesize":
        add(lambda: f"hypotheses={_writer(cop.llm)}")
    elif cmd == "discover":
        add(lambda: f"oracle={_oracle_text(oracle_info(cop.simulator))}")
    elif cmd == "boundary":
        # the oracle is the LWE one whatever AISCI_SIM says, so name the tier that will run
        add(lambda: f"oracle=lwe ({'placeholder crack formula, no attack run' if args.attack == 'proxy' else 'brute-force sparse-secret search'})")
        add(lambda: f"FDR={_FDR_NAMES.get(args.dependence, args.dependence)} over the config pool, "
                    f"q={args.q:g}")
    elif cmd == "campaign":
        add(lambda: _oracles_part(_domain_oracles(cop, getattr(args, "domains", None))))
        add(lambda: "FDR=Benjamini-Hochberg over the campaign's domains")
    elif cmd == "research":
        if getattr(args, "literature", False):
            add(lambda: f"literature proposals={_writer(cop.llm)}")
        add(lambda: _oracles_part(_domain_oracles(cop, getattr(args, "domains", None))))
        add(lambda: f"FDR=Benjamini-Hochberg over the ledger stream, q={args.q:g}")
    elif cmd == "federated":
        add(lambda: _oracles_part(_domain_oracles(cop, [getattr(args, "domain", None) or "chemistry"])))
        add(lambda: _federated_fdr(args))
    add(lambda: f"data dir={os.path.abspath(_settings_of(cop).data_dir)}")
    return "Run context: " + " | ".join(parts)


def _verifier_name(cop) -> str:
    """The claim verifier that was built (the retrieval stack), else the requested one."""
    stack = getattr(cop, "_stack", None)
    if isinstance(stack, dict) and stack.get("verifier") is not None:
        return getattr(stack["verifier"], "name", "unknown")
    return _settings_of(cop).verify


def _federated_fdr(args) -> str:
    """'FDR=<method>, q=<q>' for a federated run: LORD++ (alpha) online, else BH or BY by
    --dependence. q is the frontier default (0.05), or the existing --ledger file's own q, which
    governs a resumed family."""
    level = 0.05
    if getattr(args, "ledger", None):
        try:
            with open(args.ledger, encoding="utf-8") as f:
                stored = json.load(f).get("q")
            if isinstance(stored, (int, float)) and not isinstance(stored, bool):
                level = stored
        except (OSError, ValueError, AttributeError):
            pass                                          # a new or unreadable file: the run says why
    if getattr(args, "online", False):
        return f"FDR=LORD++ online, alpha={level:g}"
    return f"FDR={_FDR_NAMES.get(args.dependence, args.dependence)}, q={level:g}"


def _source_id(paper) -> str:
    """How a source is named in the answer's source list: 'arXiv:<id>', else 'doi:<doi>', else the
    corpus id (a PubMed or hashed-title id)."""
    arxiv = getattr(paper, "arxiv_id", "") or ""
    doi = getattr(paper, "doi", "") or ""
    if arxiv:
        return f"arXiv:{arxiv}"
    if doi:
        return f"doi:{doi}"
    return str(getattr(paper, "id", "") or "")


def _hit_line(i: int, h) -> str:
    rel = f" rel={h.relevance}" if h.relevance is not None else ""
    p = h.paper
    year = f", {p.year}" if p.year else ""
    return f"  [P{i}]{rel}  {p.title}{year} [{_source_id(p)}]"


_WRAP_MAX = 100


def _wrap(text: str) -> str:
    """`text` wrapped to min(100, terminal width) when stdout is a terminal, paragraph by paragraph
    (line breaks are kept and no word or [P#] citation is split); unchanged when stdout is a file
    or pipe, so a redirected result keeps its lines as the model wrote them."""
    try:
        tty = sys.stdout.isatty()
    except (AttributeError, ValueError):
        tty = False
    if not tty:
        return text
    width = max(20, min(_WRAP_MAX, shutil.get_terminal_size().columns))
    return "\n".join(textwrap.fill(line, width=width, break_long_words=False, break_on_hyphens=False)
                     if line.strip() else line for line in text.split("\n"))


# transport failures that _http.post_json retries before giving up: the endpoint did not answer
_UNREACHABLE = ("ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
                "TimeoutException", "RemoteProtocolError", "ReadError", "WriteError", "NetworkError")


def _unreachable(reason: str) -> bool:
    """True when the degraded reason is a transport failure (the model endpoint did not answer),
    with or without the stage prefix ('verifier: ', 'reranker: ') retrieval and citations add."""
    head = reason.split(": ", 1)
    name = head[1] if head[0] in ("verifier", "reranker") and len(head) > 1 else reason
    return name.split(":", 1)[0].strip() in _UNREACHABLE


def _print_answer(ans, *, llm=None, endpoint: str = "") -> None:
    """The answer, then (all on stdout, next to the grounding line) what the numbers mean and every
    warning about how to read it. `llm` is the model that scored relevance (None or the StubLLM:
    word overlap), `endpoint` the model base URL named when a call could not reach it."""
    print(f"\nQ: {ans.question}\n")
    print(_wrap(ans.text) + "\n")
    # "grounding", not "confidence": the number is the fraction of claims traceable to a cited
    # passage (anti-fabrication / faithfulness), which is ~100% for the extractive stub and says
    # nothing about correctness or on-topic relevance. With no claims (a refusal)
    # there is nothing to trace, so no percentage is shown.
    if ans.claims:
        print(f"grounding: {ans.grounding:.0%} of claims traceable to a cited passage "
              f"(faithfulness — NOT a correctness or relevance score)")
    else:
        print("grounding: n/a (no claims made)")
    if ans.verifier:
        print(f"verifier: {ans.verifier}")
    if ans.verifier == "stub":
        print('claim check: lexical stub; "grounded" means word overlap with the source, not same '
              "meaning")
    method = relevance_method(llm)
    if ans.top_relevance is not None:
        what = ("word overlap under the stub; 10 = every content word present"
                if method == "word-overlap" else "model-scored, max over surviving passages")
        print(f"top relevance: {ans.top_relevance:.1f}/10 ({what})")
    if weak_relevance(ans.top_relevance, method):
        print("WARNING: possibly off-topic: fewer than 70% of your question's words appear in any "
              "cited passage; the answer may be stitched from unrelated papers.")
    reason = ans.degraded_reason
    if ans.verifier_failures > 0:
        why = reason[len("verifier: "):] if reason.startswith("verifier: ") else ""
        print(f"WARNING: {ans.verifier_failures} claim(s) NOT CHECKED: the fact-checker "
              f"({ans.verifier or 'verifier'}) failed" + (f" ({why})" if why else "")
              + "; they are listed as unverified, not as unsupported.")
    if ans.reranker_failed:
        print(f"WARNING: reranker failed ({ans.reranker or 'reranker'}): the fused retrieval order "
              "was kept.")
    if ans.degraded:
        # degraded covers retrieval-stage (RCS/reranker), synthesis and verifier failures; the
        # first error is in degraded_reason. Rejected requests (HTTP 4xx other than 429) are not
        # retried (models/_http.py), so they are reported as a rejection, not as flakiness; a
        # transport failure (retried, then given up) says the endpoint was unreachable.
        rejected = reason.startswith("HTTPStatusError: HTTP 4") and not reason.startswith(
            "HTTPStatusError: HTTP 429")
        if rejected:
            print("WARNING: degraded mode: the model endpoint rejected the request (check the API "
                  "key, model name and base URL); ranking/synthesis fell back to retrieval-only "
                  "(answer still grounded).")
        elif _unreachable(reason):
            where = f" ({endpoint})" if endpoint else ""
            print(f"WARNING: degraded: the model endpoint was unreachable after retries{where}; "
                  "the failed stage fell back (answer still grounded in the retrieved passages).")
        else:
            print("WARNING: degraded mode: a model call failed (a transient error is retried "
                  "first); the failed stage fell back (answer still grounded in the retrieved "
                  "passages).")
        if reason:
            print(f"   cause: {reason}")
    if ans.relevance_unverified:
        print("WARNING: relevance UNVERIFIED: the reranker fully degraded, so relevance-to-question "
              "could not be assessed — the answer is grounded in the top-retrieved passages, but "
              "they may be off-topic.")
    elif ans.relevance_marginal:
        print("WARNING: relevance MARGINAL: the most relevant passage only barely cleared the floor "
              "— the cited papers may be a stray lexical match rather than on-topic evidence; treat "
              "the answer as low-confidence.")
    if ans.unverified:
        print(f"WARNING: {len(ans.unverified)} unverified claim(s) flagged (not silently passed).")
    # Use the parser the verifier uses (ranges [P1-P3], groups [P1,P3], parentheses (P1)), so a
    # cited source on the real-LLM path is not listed as "not used as evidence".
    cited = set(_cite_nums(ans.text, len(ans.hits)))
    hits = list(enumerate(ans.hits, 1))
    if not cited:
        # refusal / no-citation path: these passages support nothing in the answer, so listing them
        # under "Sources" would read as supporting evidence, so they are labelled as nearest matches.
        if hits:
            print("\nNearest matches (below the relevance floor — shown for transparency, "
                  "NOT used as evidence):")
            for i, h in hits:
                print(_hit_line(i, h))
        return
    used = [(i, h) for i, h in hits if i in cited]
    extra = [(i, h) for i, h in hits if i not in cited]
    print("\nSources (cited in the answer):")
    for i, h in used:
        print(_hit_line(i, h))
    if extra:   # retrieved but not cited -> they support nothing; separate so they aren't read as sources
        print("\nAlso retrieved (not cited in the answer):")
        for i, h in extra:
            print(_hit_line(i, h))


# what the three hypothesis numbers are (reasoning/hypotheses.py: _novelties, feasibility;
# types.Hypothesis.score); the web UI's hypothesize.js says the same
_HYP_LEGEND = ("numbers: novelty = 1 - highest similarity to a retrieved passage of another paper "
               "(0.5 when none could be compared; not a prior-art search); feasibility = 0.6 x "
               "specific-claim check (1 or 0.4) + 0.4 x supporting papers / 3 (at most 1); "
               "score = 0.6 x novelty + 0.4 x feasibility. All are 0-1 heuristics, not model "
               "judgements.")


def _print_hyps(hyps) -> None:
    """Ranked hypotheses: statement, the three numbers, the rationale and the citation keys of
    the supporting papers, then one legend line saying what the numbers are."""
    if not hyps:
        print("No grounded hypotheses (no relevant evidence).")
        return
    gen = getattr(hyps[0], "generator", "") or ""
    if gen.startswith("extractive-fallback"):
        why = gen.partition(":")[2] or "unknown"
        print(f"NOTE: the LLM produced no usable hypotheses ({why}); these are EXTRACTIVE fallback "
              "hypotheses built from the retrieved passages, not generated by the model.")
    for i, h in enumerate(hyps, 1):
        print(f"\n{i}. {h.statement}")
        print(f"   score={h.score:.3f}  novelty={h.novelty:.2f}  feasibility={h.feasibility:.2f}  kind={h.kind}")
        print(f"   {h.rationale}")
        support = [str(k) for k in (getattr(h, "supporting", None) or [])]
        print(f"   support: [{', '.join(support)}]" if support else "   support: none")
    print(f"\n{_HYP_LEGEND}")


_NEXT_STEP = "Next step: human review before any claim is made"


def _fmt_p(p) -> str:
    return f"{p:.3g}" if isinstance(p, (int, float)) and not isinstance(p, bool) else str(p)


def _score_text(est) -> str:
    """'score 0.897 (±0.016 over 15 evaluations)': a belief estimate's mean, its std and the
    number of evaluations behind it."""
    n = getattr(est, "n", None)
    over = f" over {n} evaluation{'' if n == 1 else 's'}" if isinstance(n, int) else ""
    return f"score {est.mean:.3f} (±{est.std:.3f}{over})"


def _more(total: int, shown: int, where: str = "") -> str | None:
    """The line after a list cut to `shown` of `total` items: '… and N more' (plus where the full
    list is, when given); None when nothing was cut."""
    if total <= shown:
        return None
    return f"  … and {total - shown} more" + (f" (full list: {where})" if where else "")


def _leaderboard_more(shown: int, n_tested) -> str | None:
    """The line after a discovery leaderboard of `shown` rows when `n_tested` (the gate's
    n_compared: every candidate screened) is larger: '… and N more tested candidates (top
    <shown> of <n_tested> shown)'; None when nothing is left out or the count is unknown."""
    if not isinstance(n_tested, int) or isinstance(n_tested, bool) or n_tested <= shown:
        return None
    return (f"  … and {n_tested - shown} more tested candidate{'' if n_tested - shown == 1 else 's'}"
            f" (top {shown} of {n_tested} shown)")


def _discovery_verdict(d, name: str) -> str:
    """The 'RESULT:' line of a discovery run with a best candidate: a candidate lead when the
    statistical gate passed, else no discovery (with the corrected p, or why the test could not
    run) and the reminder that the ranking is a screen."""
    g = d.stat_gate or {}
    if g.get("pass"):
        return (f"RESULT: candidate lead. {name} is significantly ahead of the runner-up "
                f"(corrected p={_fmt_p(g.get('p_bonferroni'))}). In silico only; needs human review.")
    head = (f"RESULT: no discovery. {name} scored highest ({d.estimate.mean:.3f}, higher is "
            "better) but ")
    if g.get("p_bonferroni") is not None:
        why = (f"its lead is not statistically significant after correcting for "
               f"{g.get('n_compared')} candidates (p={_fmt_p(g.get('p_bonferroni'))})")
    else:
        why = f"no significance test could be run ({g.get('reason') or 'no gate result'})"
    return head + why + ". Treat this as a screening ranking."


def _print_discovery(d, oracle: dict | None = None) -> None:
    """A discovery run: the 'RESULT:' verdict first, then the objective, the oracle (`oracle`, a
    surface.oracle_info dict, when given), the winner, the ranking, the gate and the caveats."""
    from .discovery.library import name_of
    if not d.best:
        # every caveat, not just the first: when all evaluations failed, the actionable one (which
        # setting to check) comes last
        print("RESULT: No discovery. No candidate was scored; see the caveats.")
        for cv in (d.caveats or ["no candidates"]):
            print(f"  caveat: {cv}")
        return
    print(_discovery_verdict(d, name_of(d.best)))
    print(f"\nObjective: {d.objective}  (unitless in-silico desirability in [0,1], higher is better)")
    if oracle:
        print(f"oracle: {_oracle_text(oracle)}")
    print(f"Best candidate: {name_of(d.best)}  ({d.best})")
    # `confident` is the loop's early-stop rule (belief.lead_is_confident: the leader's lead over
    # the runner-up is at least 0.1 and 2 combined standard deviations), not the significance
    # test, which has a best-of-k correction and is printed below
    print(f"  {_score_text(d.estimate)}; leader clearly separated: "
          f"{'yes' if d.confident else 'no'} (early-stop rule, not the significance test)")
    cal = d.calibrated
    if cal and cal.get("abstained"):
        print(f"  calibrated interval: abstained ({cal.get('reason', 'too few calibration points')})")
    elif cal and "interval" in cal:
        # a measurement-repeatability band from held-out replicates of the OTHER candidates, centred
        # on the winner's estimate: an error scale, not a coverage guarantee for the winner (A2)
        # The loop clips the band (and the point) to the objective's value range, so [lo, hi] is
        # not always point ± half_width: print both, and say when the band was clipped.
        lo, hi = cal["interval"]
        point, half = cal["point"], cal["half_width"]
        clipped = abs(lo - (point - half)) > 5e-4 or abs(hi - (point + half)) > 5e-4
        clip_s = ", clipped to the objective's range" if clipped else ""
        print(f"  calibrated interval: [{lo:.3f}, {hi:.3f}]{clip_s}; point {point:.3f}, "
              f"half-width {half:.3f}  ({int(round(cal['coverage'] * 100))}% measurement-repeatability "
              f"band; {cal['method']}, n_calib={cal['n_calib']}; not a coverage guarantee for the "
              f"winner's true value)")
    print(f"  loop: {d.rounds} rounds · {d.evaluations} in-silico evaluations")
    if len(d.objectives) > 1:
        print(f"\nObjectives: {', '.join(d.objectives)}  — Pareto front ({len(d.pareto)} non-dominated):")
        for c, means, stds in d.pareto[:8]:
            print("  " + "  ".join(f"{o}={means[o]:.3f}" for o in d.objectives) + f"   {name_of(c)}")
        more = _more(len(d.pareto), 8)
    else:
        # the loop keeps only the top 10 rows (loop.py: ranked[:10]), so the leaderboard's length
        # is not the number tested: every row it carries is printed, and the remainder is counted
        # against the gate's n_compared (every candidate ever screened) when that is larger
        print("\nLeaderboard (score ± std):")
        for c, m, s in d.leaderboard:
            print(f"  {m:.3f} ± {s:.3f}  {name_of(c)}")
        more = _leaderboard_more(len(d.leaderboard), (d.stat_gate or {}).get("n_compared"))
    if more:
        print(more)
    if d.next_experiment:
        # the acquisition rule's pick (highest mean + exploration * std); after a run this is
        # usually the winner itself, not an untested candidate
        same = "  (the best candidate)" if d.next_experiment == d.best else ""
        print(f"\nHighest-UCB candidate: {name_of(d.next_experiment)}{same}")
    g = d.stat_gate
    if g:
        verdict = "PASS" if g.get("pass") else "NOT PASSED"
        # format p at a fixed precision (was full float noise like 0.660163243368) matching z
        z, pb = g.get("z"), g.get("p_bonferroni")
        z_s = f"{z:.3f}" if isinstance(z, (int, float)) else z
        pb_s = f"{pb:.3g}" if isinstance(pb, (int, float)) else pb
        print(f"\nGovernance: prereg {d.preregistration} | statistical gate: {verdict} "
              f"(z={z_s}, p_bonferroni={pb_s}, n_compared={g.get('n_compared')})")
    print("\nCAVEATS (human review required):")
    for cv in d.caveats:
        print(f"  - {cv}")
    print(_NEXT_STEP if d.gate == "pending-human-review" else f"Gate: {d.gate}")


def _boundary_pool(args) -> list[str]:
    """The configs `boundary` will map: --pool verbatim, else the --n x --h sweep, else the
    cryptography domain's built-in pool. A sweep drops h > n, which is not a valid LWE config."""
    if args.pool:
        return list(dict.fromkeys(args.pool))
    if args.n is None and args.h is None:
        from .platform.domains import _LWE_LIBRARY
        if args.beta is None and args.secret is None:
            return list(_LWE_LIBRARY)
        raise ValueError("--beta and --secret describe a sweep; give --n and --h too (or --pool), "
                         "since they cannot be applied to the built-in pool without changing "
                         "which configs it holds")
    if args.n is None or args.h is None:
        raise ValueError("a sweep needs both --n and --h (e.g. --n 24,32,48 --h 1-5); "
                         "give --pool for explicit configs")
    tail = ""
    if args.secret is not None:
        tail += f",secret={args.secret}"
    if args.beta is not None:
        tail += f",beta={args.beta}"
    pool = [f"n={n},h={h}{tail}" for n in args.n for h in args.h if h <= n]
    if not pool:
        raise ValueError(f"every config in the sweep has h > n (n: {args.n}, h: {args.h}), "
                         "which is not a valid LWE configuration")
    return pool


def _print_boundary(result, args, pool: list[str]) -> None:
    """The boundary map, then the gap report when --margin was given."""
    # Two different causes, counted apart: a config the parser rejects, and two spellings of the
    # same config that the canonicaliser collapses. Reporting a collapsed duplicate as "not valid"
    # sends the reader looking for a typo that is not there.
    from .discovery.lwe import canonical_config
    canon = [canonical_config(c) for c in pool]
    invalid = sum(1 for c in canon if c is None)
    collapsed = len(pool) - invalid - len({c for c in canon if c is not None})
    if invalid > 0:
        print(f"note: {invalid} of {len(pool)} configs were not valid LWE configurations and were "
              f"dropped", file=sys.stderr)
    if collapsed > 0:
        print(f"note: {collapsed} of {len(pool)} configs were duplicate spellings of another "
              f"config and were merged", file=sys.stderr)
    print(result.summary())
    if result.stopped_early:
        print(f"  stopped early: {result.evaluations} of the {args.budget} evaluations were enough")
    if args.margin:
        from .discovery.margin import attack_reach_margin
        label = ("placeholder crack formula (no attack ran)" if args.attack == "proxy"
                 else "brute-force sparse-secret search, budget 5000*beta")
        print()
        print(attack_reach_margin(result, attack=label).summary())
    print()
    print(_CAVEAT_BOUNDARY)


_CAVEAT_BOUNDARY = _wrap(
    "This is a measurement of one attack at one evaluation budget over the configurations in the "
    "pool, on instances this code generated. It is not a hardness estimate and says nothing about "
    "the security of any deployed scheme (architecture/11 A1). A configuration not reported as "
    "crackable is unsupported at this budget, not safe.")


def _molecule_name(candidate) -> str | None:
    """The library name of a chemistry candidate (discovery.library.name_of), or None when it has
    none or the lookup fails on an odd string."""
    from .discovery.library import name_of
    try:
        name = name_of(candidate)
    except Exception:  # noqa: BLE001 - a display label must never break a result
        return None
    return name if isinstance(name, str) and name and name != candidate else None


def _candidate_text(candidate, domain: str = "chemistry") -> str:
    """'toluene (Cc1ccccc1)' for a chemistry candidate with a library name, else the candidate
    as it is (other domains' candidates are never looked up)."""
    name = _molecule_name(candidate) if domain == "chemistry" else None
    return f"{name} ({candidate})" if name else str(candidate)


def _short_name(candidate, domain: str = "chemistry") -> str:
    """The library name of a chemistry candidate, else the candidate itself."""
    return (_molecule_name(candidate) if domain == "chemistry" else None) or str(candidate)


def _replication_failed(r) -> bool:
    """The step ran and passed the statistical gate, but THIS winner was not reproduced on the
    held-out replicate seeds (the same test campaign._accepted applies)."""
    d = r.discovery
    rep = r.replication or {}
    return bool(d.stat_gate.get("pass")) and not (rep.get("reproduced") and rep.get("winner") == d.best)


def _campaign_verdict(n_prom: int, n_ran: int, n_not_run: int) -> str:
    """The campaign's 'RESULT:' line: how many domains were promoted for human review."""
    if n_prom:
        return (f"RESULT: {n_prom} of {n_ran} domain step(s) that ran promoted for human review "
                "(in silico only; none is a discovery until a human reviews it).")
    if n_ran:
        return f"RESULT: no domain promoted ({n_ran} step(s) ran; see each domain's verdict below)."
    return (f"RESULT: nothing ran; {n_not_run} step(s) were routed to human biosecurity review."
            if n_not_run else "RESULT: nothing ran.")


def _campaign_line(r) -> str:
    """The per-domain verdict line of a step that ran."""
    if getattr(r, "promoted", False):
        return "  => promoted for human review (portfolio-FDR-controlled, in silico only)"
    if _replication_failed(r):
        return "  => not promoted: failed held-out replication"
    if r.discovery.stat_gate.get("pass") and r.safety.get("flagged"):
        return "  => not promoted: blocked by a safety flag (routed to human review)"
    if r.accepted:
        return ("  => not promoted: not significant after portfolio FDR (unsupported, not "
                "refuted)")
    return "  => not promoted: not significant (unsupported, not refuted)"


def _print_campaign(results, oracles: dict | None = None) -> None:
    """A campaign: the 'RESULT:' line, the portfolio-FDR summary, then per domain its oracle
    (`oracles`: domain -> surface.oracle_info, when given), best candidate, gates and verdict."""
    oracles = oracles or {}
    ran = [r for r in results if getattr(r, "ran", True)]
    n_not_run = len(results) - len(ran)
    n_prom = sum(1 for r in ran if getattr(r, "promoted", False))
    n_rep_fail = sum(1 for r in ran if not getattr(r, "promoted", False) and _replication_failed(r))
    # ran with run_flagged=True, passed the stat gate and replication, but a safety flag blocks it
    n_flagged = sum(1 for r in ran if not getattr(r, "promoted", False) and not _replication_failed(r)
                    and r.discovery.stat_gate.get("pass") and r.safety.get("flagged"))
    # the rest of the ran steps failed the statistical gate or were held back by portfolio BH
    n_unsup = len(ran) - n_prom - n_rep_fail - n_flagged
    parts = []
    if n_unsup:
        parts.append(f"{n_unsup} not significant at the statistical gate or after portfolio FDR: "
                     "unsupported, not refuted")
    if n_rep_fail:
        parts.append(f"{n_rep_fail} failed held-out replication")
    if n_flagged:
        parts.append(f"{n_flagged} ran but blocked by a safety flag")
    rest = f" ({'; '.join(parts)})" if parts else ""
    print(_campaign_verdict(n_prom, len(ran), n_not_run))
    print(f"\n=== Cross-domain discovery campaign ({len(results)} domain(s)) ===")
    print(f"Portfolio FDR (Benjamini-Hochberg): {n_prom}/{len(ran)} step(s) that ran promoted to the "
          f"human frontier{rest}.")
    if n_not_run:
        print(f"{n_not_run} step(s) not run (safety flag): routed to human biosecurity review.")
    for r in results:
        d = r.discovery
        if not getattr(r, "ran", True):
            # a safety-flagged step that ran no experiments: no best, no gates, no ranking
            print(f"\n[{r.domain}] objective={r.objective}")
            print("  not run - routed to human biosecurity review")
            print(f"  safety reasons: {', '.join(r.safety.get('reasons', []))} -> "
                  f"{r.safety.get('action')}")
            print("  => not promoted: not run")
            continue
        print(f"\n[{r.domain}] objective={r.objective}")
        if r.domain in oracles:
            print(f"  oracle: {_oracle_text(oracles[r.domain])}")
        print(f"  best: {_candidate_text(d.best, r.domain)}  {_score_text(d.estimate)}")
        rep = r.replication or {}
        if rep.get("reproduced") and rep.get("winner") == d.best:
            rep_s = "reproduced"
        elif rep.get("reproduced"):
            rep_s = "no (a different winner reproduced)"
        else:
            rep_s = "no"
        print(f"  gates: stat={'pass' if d.stat_gate.get('pass') else 'no'} | "
              f"replication={rep_s} "
              f"(agreement {rep.get('agreement')}) | "
              f"safety={'FLAGGED' if r.safety['flagged'] else 'clear'}")
        if r.safety["flagged"]:
            print(f"  safety reasons: {', '.join(r.safety['reasons'])} -> {r.safety['action']}")
        if r.elo:
            # pairwise ratings only: the campaign computes no rating deviation, so none is shown
            # '; ' between entries: a comma-separated candidate (an optimization vector) would
            # otherwise run into the next rating
            print("  Elo top-3: " + "; ".join(f"{_short_name(c, r.domain)} {rt:.0f}"
                                              for c, rt in r.elo[:3]))
        print(_campaign_line(r))


def _num(v, spec: str) -> str:
    """`v` formatted with `spec`, or 'n/a' when it is None (an effect can be non-finite -> None)."""
    return "n/a" if v is None else format(v, spec)


_PLACEHOLDER_NOTE = ("{n} claim(s) passed the statistical gate on a PLACEHOLDER oracle (random "
                     "scores). They demonstrate the pipeline and are not evidence about these "
                     "candidates. Set AISCI_SIM=rdkit for computed chemistry scores.")
_GOAL_NOTE = ("Note: the goal is a label and a safety-screen input here; claims come from the "
              "selected domains.")


def _program_verdict(r) -> str:
    """The research run's first line: how many claims passed the statistical gate this run."""
    if r.stopped_reason == "safety":
        return f"RESULT: stopped by the safety screen before any test (gate: {r.gate})."
    n = len(r.promoted_new)
    if n:
        return (f"RESULT: {n} claim(s) passed the statistical gate in silico. None is a discovery "
                "until a human reviews it.")
    return ("RESULT: no claim passed the statistical gate in silico this run (not significant "
            "means unsupported, not refuted).")


def _entry_oracle_kind(entry, domains: dict) -> str:
    """The oracle kind of a run's ledger entry: its claim's domain's simulator in this run."""
    claim = getattr(entry, "claim", None)
    dom = domains.get(claim.get("domain")) if isinstance(claim, dict) else None
    return oracle_info(getattr(dom, "simulator", None))["kind"] if dom is not None else "unknown"


_GLOSSARY = ("promoted = significant across all hypotheses tested so far and reproduced on new "
             "seeds; unsupported = not significant on the budget spent (not disproved); refuted = "
             "failed the held-out replication.")
_PROMOTED_SHOWN = 10


def _claim_text(entry) -> str:
    """A ledger entry's statement for reading: a chemistry claim with library molecules is
    rewritten with their names ('naproxen > paracetamol on quality (chemistry)'); anything else
    (other domains, free text, unnamed molecules) is the stored statement."""
    claim = getattr(entry, "claim", None)
    stmt = str(getattr(entry, "statement", ""))
    if not isinstance(claim, dict) or claim.get("domain") != "chemistry":
        return stmt
    arms, controls = claim.get("arms"), claim.get("controls")
    if not isinstance(arms, (list, tuple)) or not isinstance(controls, (list, tuple)):
        return stmt
    if not any(_molecule_name(c) for c in [*arms, *controls]):
        return stmt
    reps = claim.get("replicates")
    tail = f" (replicates={reps})" if isinstance(reps, int) and not isinstance(reps, bool) else ""
    return (f"{' + '.join(_short_name(a) for a in arms)} > "
            f"{' + '.join(_short_name(c) for c in controls)} on {claim.get('objective')} "
            f"(chemistry){tail}")


def _effect_text(entry, domains: dict) -> str:
    """'effect=+0.162 on a 0-1 score (higher is better)': the arm-minus-control difference of
    the objective's score, with the scale its domain reports (Domain.objective_info)."""
    eff = getattr(entry, "effect", None)
    if eff is None:
        return "effect=n/a"
    claim = getattr(entry, "claim", None)
    info = None
    if isinstance(claim, dict):
        dom = domains.get(claim.get("domain"))
        try:
            info = dom.objective_info(claim.get("objective")) if dom is not None else None
        except Exception:  # noqa: BLE001 - a label must never break a result
            info = None
    scale = info.get("scale") if isinstance(info, dict) else "0-1"
    better = ("higher is better" if not isinstance(info, dict) or info.get("higher_is_better", True)
              else "lower is better")
    where = f"on a {scale} score" if scale else "on the objective's score"
    return f"effect={eff:+.3f} {where} ({better})"


def _fdr_line(fdr) -> str | None:
    """'FDR: Benjamini-Hochberg at q=0.1 over 24 tests; held-out alpha=0.05; p-values shown are
    unadjusted' from HypothesisLedger.fdr_info(); None when the result carries none."""
    if not isinstance(fdr, dict) or not fdr:
        return None
    q, alpha = fdr.get("q"), fdr.get("holdout_alpha")
    q_s = f"q={q:g}" if isinstance(q, (int, float)) else "q not recorded"
    a_s = (f"held-out alpha={alpha:g}" if isinstance(alpha, (int, float))
           else "held-out alpha not recorded")
    return (f"FDR: {fdr.get('method') or 'Benjamini-Hochberg'} at {q_s} over "
            f"{fdr.get('family_size', 0)} tests; {a_s}; p-values shown are unadjusted")


def _print_program(r, literature: bool | None = None, ledger_path=None, *,
                   glossary: bool = True) -> None:
    """A research run: the 'RESULT:' line, this run's numbers, the placeholder-oracle warning
    before the promoted claims when any of them was scored by the placeholder oracle, what the
    run did per selected domain (surface.run_coverage), this run's promoted claims (the first
    10, then '… and N more' with where the full list is: `ledger_path`, the research ledger,
    when given), the FDR line, then the cumulative ledger, and (unless `glossary=False`, when
    the caller prints it after its own lines) a closing glossary line of the three verdicts. With
    `literature=False` (no --literature) a note says the goal only labels and screens the run."""
    s = r.summary
    domains = getattr(r, "domains", None) or {}
    print(_program_verdict(r))
    print(f"\n=== Research program: {r.goal} ===")
    # this run first (the ledger in data_dir accumulates over runs, so its totals are not this run's)
    stopped = r.stopped_reason + (f" ({r.budget_kind})" if r.budget_kind else "")
    print(f"this run: rounds={r.rounds_run} stopped={stopped} | {r.tested_new} newly tested, "
          f"{r.evaluations} evaluations | promoted (BH-significant when promoted + held-out "
          f"replication): {len(r.promoted_new)}")
    if literature is False:
        print(_GOAL_NOTE)
    added = getattr(r, "entries_new", None)
    tested = getattr(r, "tested_entries_new", None)
    if domains and added is not None and tested is not None:
        rows = run_coverage(added, domains, tested=tested, promoted=r.promoted_new)
        print("coverage (this run, per selected domain):")
        for row in rows:
            print(f"  {coverage_text(row)}")
        lit = literature_counts(added)
        if lit["untestable"]:
            print(f"  {lit['untestable']} literature proposal(s) could not be turned into an oracle "
                  "test and stay untestable.")
    n_placeholder = sum(1 for e in r.promoted_new if _entry_oracle_kind(e, domains) == "placeholder")
    if n_placeholder:
        print("WARNING: " + _PLACEHOLDER_NOTE.format(n=n_placeholder))
    for e in r.promoted_new[:_PROMOTED_SHOWN]:
        print(f"  - {_claim_text(e)}  (p={_num(e.p, '.2g')}, held-out p={_num(e.holdout_p, '.2g')}, "
              f"{_effect_text(e, domains)})")
    where = "aiscience log --json" + (f", or {ledger_path}" if ledger_path else
                                      ", or ledger.json in the data directory")
    more = _more(len(r.promoted_new), _PROMOTED_SHOWN, where)
    if more:
        print(more)
    fdr = _fdr_line(getattr(r, "fdr", None))
    if fdr:
        print(fdr)
    print(f"ledger (cumulative; stream-level BH FDR): {s.get('total', 0)} entries in total, "
          f"{s.get('tested', r.tested)} tested, {len(r.promoted)} promoted, "
          f"{s.get('supported', 0)} supported, not yet promoted, "
          f"{len(s.get('unsupported_statements', []))} unsupported, "
          f"{len(s.get('refuted_statements', []))} refuted, {s.get('untestable', 0)} untestable, "
          f"{s.get('duplicate', 0)} duplicates")
    lapsed = s.get("promoted_not_significant", 0)
    if lapsed:
        print(f"  {lapsed} promoted claim(s) are no longer BH-significant over the current stream "
              "(promotions are not withdrawn; see the caveats)")
    if r.lessons:
        print("meta-review:\n  " + r.lessons.replace("\n", "\n  "))
    for c in r.caveats:
        print(f"  caveat: {c}")
    print(_NEXT_STEP if r.gate == "pending-human-review" else f"  => gate: {r.gate}")
    if glossary:
        print(_GLOSSARY)


def _clock(seconds) -> str:
    """Seconds as m:ss (h:mm:ss from an hour)."""
    seconds = float(seconds)
    if not math.isfinite(seconds):
        return "no limit"
    t = max(0, int(round(seconds)))
    h, rem = divmod(t, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _round_line(p: dict) -> str | None:
    """The stderr line for a research on_progress update: one line per finished round
    ('round done'), None for the in-round phases."""
    if p.get("phase") != "round done":
        return None
    return (f"round {p.get('round')} of {p.get('rounds')} finished · "
            f"{p.get('evaluations', 0):,} of {p.get('budget_evaluations', 0):,} evaluations · "
            f"{_clock(p.get('seconds', 0))} of {_clock(p.get('budget_seconds', 0))} · "
            f"{p.get('tested', 0)} claim(s) tested, {p.get('promoted', 0)} promoted so far this run")


def _print_round(p: dict) -> None:
    line = _round_line(p)
    if line:
        print(line, file=sys.stderr, flush=True)


def _frontier_name(rec) -> str:
    """How a frontier record is named: its candidate (with the library name for a chemistry
    molecule), or, for a record exported without structure (--private), 'claim:<id> (structure
    not in the shared frontier: --private)'. Only the shared record lacks the structure: each
    site's own '[site] ... best=' line is that site's local output and still names it."""
    if rec.candidate:
        return _candidate_text(rec.candidate, getattr(rec, "domain", "") or "")
    cid = str(rec.claim_id)
    label = cid if cid.startswith("claim:") else "claim:" + cid
    return f"{label} (structure not in the shared frontier: --private)"


def _print_federated(result, persisted: bool = False, policy: str | None = None,
                     oracle: dict | None = None, domain: str = "") -> None:
    """A federated run: the 'RESULT:' line, then the header. `policy` is the export policy that
    took effect ('SHARED' or 'PRIVATE'), shown in the header; `oracle` (a surface.oracle_info
    dict, when given) is the domain's oracle, which every site shares; `domain` (the federated
    domain) decides whether site winners are shown with their library molecule names."""
    fr = result.frontier
    st = fr.stats()
    fdr = st["fdr"]
    n_asserted = sum(1 for r in result.site_results.values() if getattr(r, "accepted", False))
    scope = "cumulative across sessions" if persisted else "family = this run only (no --ledger)"
    pol = f"; export policy: {policy}" if policy else ""
    n_prom = len(result.promoted)
    if n_prom:
        print(f"RESULT: {n_prom} claim(s) on the shared frontier after cumulative FDR, pending "
              "consortium human review (in silico only; none is a discovery until then).")
    else:
        print("RESULT: no claim survived cumulative FDR; the shared frontier is empty.")
    print(f"\n=== Federated discovery consortium ({len(result.site_results)} site(s); {scope}{pol}) ===")
    if oracle:
        print(f"oracle: {_oracle_text(oracle)} (shared by every site)")
    # `family` is every tested claim (accepted or not — they all enter the family so the nulls stay
    # ~Uniform and the FDR procedure controls it); `promoted` is rejected and claimed by its own
    # site (the site's local gate accepted it).
    level = f"q={fdr['q']}" if "q" in fdr else f"alpha={fdr.get('alpha')}"
    print(f"Cumulative FDR ({fdr['method']}): promoted {st['promoted']} of {st['family']} tested "
          f"claim(s) ({n_asserted} site lead(s), each claimed by its own site) to the SHARED "
          f"frontier (pending consortium human review; {level}).")
    if persisted:
        n_reporting = sum(1 for r in result.site_results.values() if r.discovery.best)
        print(f"This run reported {len(result.run_claim_ids)} claim(s) from {n_reporting} site(s); "
              f"the ledger's family now holds {st['family']} claim(s).")
        if fr.online:
            print("Online (LORD++): promotions are irrevocable; each claim is tested once, on its "
                  "first report.")
        else:
            print("Snapshot: the family is re-decided over the whole ledger each run, so an earlier "
                  "promotion can be withdrawn as the family grows.")
    for sid, r in result.site_results.items():
        d = r.discovery
        local = "claimed by its own site" if r.accepted else "not claimed by its own site"
        best = _candidate_text(d.best, domain) if d.best else "none"
        print(f"\n[{sid}] objective={r.objective}  best={best}  "
              f"{_score_text(d.estimate)}  => {local}")
    promoted = result.promoted
    if promoted:
        # the decision-relevant numbers a consortium reviewer needs: score, the p the decision was
        # made on, and how many site reports stand behind it (a count, never site names)
        print("\nShared frontier (cumulative-FDR-controlled; pending consortium human review):")
        for rec in sorted(promoted, key=lambda r: (-r.score, r.claim_id)):
            n = fr.reporting_sites(rec.claim_id)
            name = _frontier_name(rec)
            if fr.online:
                line = f"tested-p={rec.pvalue:.2e} (first report)"
                cor = fr.corroboration(rec.claim_id)
                if n > 1 and cor:
                    line += (f" +{n - 1} later site report(s), best p={cor['best_p']:.2e} "
                             "(display-only, not FDR-tested)")
            elif n > 1:
                line = f"combined p={rec.pvalue:.2e} over {n} site reports"
            else:
                line = f"p={rec.pvalue:.2e} reported by 1 site"           # nothing was combined
            print(f"  {name}  score={rec.score:.3f}  {line}")
    else:
        print("\nShared frontier: empty (no finding passed the cumulative FDR test).")
    if fr.online:
        promoted_ids = {r.claim_id for r in promoted}
        extra = [(cid, e) for cid, e in sorted(st.get("corroboration", {}).items())
                 if e.get("n_sites", 0) > 1 and cid not in promoted_ids]
        if extra:
            print("\nCorroborated by several sites but NOT promoted (display-only, not FDR-tested; "
                  "the online decision was made on the first report):")
            for cid, e in extra:
                rec = fr.records.get(cid)
                name = _frontier_name(rec) if rec is not None else cid
                print(f"  {name}  reported by {e['n_sites']} site(s), best p={e['best_p']:.2e}")


def _emit_privacy_warnings(s) -> None:
    """Egress warnings for EVERY command, emitted BEFORE any Copilot/index work so the corpus
    is never POSTed to a third party before the user is warned."""
    if s.external:
        print(f"WARNING: EXTERNAL LLM MODE ({s.llm}): queries + retrieved text are sent to a third-party "
              "API. Use a self-hosted provider for private data.\n", file=sys.stderr)
    if s.embed_external:
        print(f"WARNING: EXTERNAL EMBEDDINGS ({s.embed_base_url}): the corpus + queries are embedded by a "
              "third-party API — data leaves your environment. Use local Ollama for private data.\n",
              file=sys.stderr)
    if s.store_external:
        print(f"WARNING: EXTERNAL VECTOR STORE ({s.qdrant_url}): corpus text + vectors are stored off-host. "
              "Use a local Qdrant (localhost or a path) for private data.\n", file=sys.stderr)


# ---- the parser (help text and argument types) ---------------------------------------------
# Every argument check here runs inside parse_args, before any Copilot, model or index is built.

def positive_int(text: str) -> int:
    """argparse type: an integer >= 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number, 1 or more (got {text!r})") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more (got {value})")
    return value


def positive_seconds(text: str) -> float:
    """argparse type: a number of seconds > 0 ('inf' = no wall-clock limit)."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number of seconds (got {text!r})") from None
    if not value > 0:                                   # also rejects nan
        raise argparse.ArgumentTypeError(f"must be more than 0 seconds (got {text})")
    return value


def rate(text: str) -> float:
    """argparse type for --q: a rate strictly between 0 and 1."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0.0 < value < 1.0:                           # also rejects nan and inf
        raise argparse.ArgumentTypeError(
            f"q is the false-discovery rate and must be between 0 and 1, exclusive, e.g. 0.1 "
            f"(0.1 = 10%); got {text!r}")
    return value


def unit_interval(text: str) -> float:
    """argparse type for boundary --threshold: a probability strictly between 0 and 1."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0.0 < value < 1.0:                           # also rejects nan and inf
        raise argparse.ArgumentTypeError(
            f"the threshold is a crack probability and must be between 0 and 1, exclusive, "
            f"e.g. 0.5; got {text!r}")
    return value


def int_spec(text: str) -> list[int]:
    """argparse type for boundary --n / --h: whole numbers >= 0 as a list, a range, or both.

    '24,32,48' -> [24, 32, 48]; '1-5' -> [1, 2, 3, 4, 5]; '1-3,8' -> [1, 2, 3, 8]. Duplicates are
    dropped and the result is sorted, so the pool a run builds does not depend on the spelling."""
    out: set[int] = set()
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        lo_hi = part.split("-", 1) if not part.startswith("-") else [part]
        try:
            bounds = [int(b.strip()) for b in lo_hi]
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"expected whole numbers, a range, or both (e.g. 24,32,48 or 1-5); got {part!r}"
            ) from None
        if any(b < 0 for b in bounds):
            raise argparse.ArgumentTypeError(f"must not be negative (got {part!r})")
        if len(bounds) == 1:
            out.add(bounds[0])
            continue
        lo, hi = bounds
        if hi < lo:
            raise argparse.ArgumentTypeError(f"range runs backwards (got {part!r})")
        if hi - lo > 4096:
            raise argparse.ArgumentTypeError(f"range is too wide, at most 4096 values (got {part!r})")
        out.update(range(lo, hi + 1))
    if not out:
        raise argparse.ArgumentTypeError(f"expected at least one number; got {text!r}")
    return sorted(out)


def config_list(text: str) -> list[str]:
    """argparse type for boundary --pool: ';'-separated LWE configs ('n=24,h=1;n=32,h=2').

    Semicolons separate, because a config itself contains commas. Validity is the oracle's check:
    `BoundaryMapper.map` drops a config `parse_config` rejects, and `boundary` says how many."""
    items = [c.strip() for c in text.split(";") if c.strip()]
    if not items:
        raise argparse.ArgumentTypeError(
            f"expected at least one config, semicolon-separated (e.g. 'n=24,h=1;n=32,h=2'); "
            f"got {text!r}")
    return items


def domain_list(text: str) -> list[str]:
    """argparse type for research --domains: comma-separated names ('biology,chemistry').
    Blank items are dropped; nothing left is an error. Unknown names are the facade's check."""
    names = [n.strip() for n in text.split(",") if n.strip()]
    if not names:
        raise argparse.ArgumentTypeError(
            f"expected at least one domain, comma-separated (e.g. chemistry,biology); got {text!r}")
    return names


# Help text that needs the configured simulator or domains holds a placeholder; the formatter
# fills it in only while _Parser.format_help runs (the flag below), so building the parser and
# parsing arguments never build a simulator, and a broken configuration (load() or a builder
# raising) prints a fallback instead of failing. The flag matters on Python 3.14+, whose
# add_argument validates each help string through the formatter (ArgumentParser._check_help).
_OBJECTIVES = "<<objectives>>"
_DOMAINS = "<<domains>>"
_PRINTING_HELP: contextvars.ContextVar[bool] = contextvars.ContextVar("aiscience_printing_help",
                                                                      default=False)


def _help_value(key: str) -> str:
    """The text for a help placeholder, computed when help is printed (one argument per help
    page names each, so nothing is cached: a test or a later call sees the current settings)."""
    try:
        if key == _OBJECTIVES:
            from .discovery.simulator import build_simulator
            text = ", ".join(build_simulator(load()).objectives())
        else:
            from .platform.domains import build_domains
            text = "; ".join(f"{name} ({', '.join(d.objectives)})"
                             for name, d in build_domains(load()).items())
    except Exception as e:                              # noqa: BLE001 - help must always print
        first = (str(e).strip().splitlines() or [type(e).__name__])[0]
        text = f"not available with the current configuration ({first})"
    return text.replace("%", "%%")                      # help strings are %-formatted by argparse


class _HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Keeps the description/epilog line breaks, appends '(default: X)' to an argument's help
    when X is a real value (not None, False, an empty string or an empty list), and fills the
    placeholders, but only while _Parser.format_help runs; elsewhere they stay as they are."""

    def _get_help_string(self, action):
        text = action.help or ""
        d = action.default
        shows_default = (d is not None and d is not False and d is not argparse.SUPPRESS
                         and not (isinstance(d, (list, str)) and not d)
                         and (action.option_strings or action.nargs in ("?", "*")))
        if shows_default and "%(default)" not in text:
            text += " (default: %(default)s)"
        if _PRINTING_HELP.get():
            for key in (_OBJECTIVES, _DOMAINS):
                if key in text:
                    text = text.replace(key, _help_value(key))
        return text


class _Parser(argparse.ArgumentParser):
    """An ArgumentParser whose format_help (behind -h, `help <command>` and the bare command)
    is the one place the help placeholders are filled. add_subparsers makes the subcommand
    parsers of this class too (its parser_class defaults to type(self))."""

    def format_help(self):
        token = _PRINTING_HELP.set(True)
        try:
            return super().format_help()
        finally:
            _PRINTING_HELP.reset(token)


_DESCRIPTION = ("Self-hosted research platform: ask the literature, propose hypotheses, and run\n"
                "in-silico discovery loops with statistical gates. Runs offline with stub models by\n"
                "default.")
_EPILOG = """Examples:
  aiscience ask "which electrolytes slow lithium dendrite growth?"
  aiscience discover quality --rounds 5
  aiscience research "find a more stable peptide" --domains biology,chemistry

Data is written to $AISCI_DATA_DIR (default ./.aiscience in the current directory); each
command that writes there prints a 'Saved:' line giving the full paths.
`aiscience help <command>` (or `aiscience <command> -h`) explains one command.

Exit codes: 0 the command ran; 2 a usage, configuration or runtime error (one 'error:' line on
stderr); 130 interrupted (Ctrl-C)."""

_COMMANDS = {
    "info": "show the active models and corpus size",
    "ask": "answer a question from the paper corpus with citations (builds the search index on "
           "first run: a few seconds for titles only, about 20 s with abstracts)",
    "hypothesize": "propose ranked, literature-grounded hypotheses for a goal",
    "discover": "run one in-silico screening loop on the configured simulator",
    "boundary": "map where an attack on lattice cryptography stops working, and how far that "
                "frontier sits from a standardised parameter set",
    "campaign": "screen several domains with significance, replication and safety gates",
    "research": "run a budgeted propose-test-replicate program with false-discovery control",
    "federated": "simulate N private sites pooling findings under a shared false-discovery limit",
    "review": "record a human review (approve or reject) of a promoted research claim, or list "
              "the promoted claims awaiting one",
    "log": "show the most recent audit-log entries",
}


def _parser() -> argparse.ArgumentParser:
    from . import __version__
    p = _Parser(prog="aiscience", description=_DESCRIPTION, epilog=_EPILOG,
                formatter_class=_HelpFormatter)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="command", title="commands")

    def command(name: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=_COMMANDS[name], description=_COMMANDS[name] + ".",
                              formatter_class=_HelpFormatter)

    inf = command("info")
    inf.add_argument("--index", action="store_true",
                     help="also index the corpus (minutes on the full corpus; logs an 'index' event) "
                          "and print the chunk counts")
    a = command("ask")
    a.add_argument("question", help="the question, in quotes")
    a.add_argument("-k", type=positive_int, default=6, metavar="N", help="passages to retrieve and cite")
    h = command("hypothesize")
    h.add_argument("goal", help="the research goal, in quotes")
    h.add_argument("-n", type=positive_int, default=5, metavar="COUNT", help="hypotheses to return")
    d = command("discover")
    d.add_argument("objective", nargs="?", default=None,
                   help="objective to maximise; comma-separate several (a Pareto run). Available "
                        f"with the current simulator: {_OBJECTIVES} (default: "
                        "AISCI_DISCOVER_OBJECTIVE, else the simulator's first objective)")
    d.add_argument("--rounds", type=positive_int, default=5, help="screening rounds")
    d.add_argument("--batch", type=positive_int, default=8, help="candidates tested per round")
    bd = command("boundary")
    bd.add_argument("--attack", choices=("proxy", "baseline"), default="proxy",
                    help="which tier runs: 'proxy' = the placeholder crack formula in the LWE "
                         "parameters (no attack runs, so the frontier measures the formula); "
                         "'baseline' = generate an instance and search sparse secrets under a "
                         "budget of 5000*beta (a real attack, toy parameters only)")
    bd.add_argument("--n", type=int_spec, default=None, metavar="N[,N|LO-HI]",
                    help="LWE dimensions to sweep, e.g. 24,32,48 (default: the built-in pool)")
    bd.add_argument("--h", type=int_spec, default=None, metavar="H[,H|LO-HI]",
                    help="secret Hamming weights to sweep, e.g. 1-5 (default: the built-in pool)")
    bd.add_argument("--beta", type=positive_int, default=None, metavar="B",
                    help="attack-effort knob for every config in the sweep (2 to 120)")
    bd.add_argument("--secret", choices=("binary", "ternary", "gaussian"), default=None,
                    help="secret distribution for every config in the sweep (default: binary; the "
                         "baseline attack scores gaussian 0.0, it does not handle it)")
    bd.add_argument("--pool", type=config_list, default=None, metavar="CFG;CFG...",
                    help="explicit configs, semicolon-separated ('n=24,h=1;n=32,h=2'); overrides "
                         "--n/--h/--beta/--secret")
    bd.add_argument("--budget", type=positive_int, default=240,
                    help="evaluation budget, a hard bound on oracle calls")
    bd.add_argument("--batch", type=positive_int, default=1, help="evaluations requested per round")
    bd.add_argument("--threshold", type=unit_interval, default=0.5,
                    help="crack probability that separates crackable from safe, strictly between "
                         "0 and 1")
    bd.add_argument("--surrogate", choices=("beta", "gp"), default="beta",
                    help="'beta' = independent Beta posterior per config; 'gp' = a Gaussian "
                         "process over (n, h) that also predicts untested configs")
    bd.add_argument("--q", type=rate, default=0.1,
                    help="false-discovery rate for Benjamini-Hochberg over the pool")
    bd.add_argument("--dependence", choices=("independent", "arbitrary"), default="independent",
                    help="'independent' = Benjamini-Hochberg; 'arbitrary' = Benjamini-Yekutieli, "
                         "valid under any correlation and more conservative")
    bd.add_argument("--margin", action="store_true",
                    help="also report how far the measured frontier sits from each reference "
                         "parameter set, in dimension and in secret weight")
    cm = command("campaign")
    cm.add_argument("domains", nargs="*",
                    help=f"domains to screen (default: all). Available: {_DOMAINS}")
    cm.add_argument("--objective", default=None,
                    help="objective for every domain that offers it; the others run their first "
                         "objective (default: each domain's first objective)")
    cm.add_argument("--rounds", type=positive_int, default=5, help="screening rounds per domain")
    cm.add_argument("--goal", default="", help="research goal (safety-screened with the objectives)")
    rs = command("research")
    rs.add_argument("goal", help="the research goal, in quotes. The oracle tests candidates from "
                                 "the selected domains on their fixed objectives; the goal is "
                                 "safety-screened and seeds literature proposals (--literature), "
                                 "it does not choose what is tested")
    rs.add_argument("--rounds", type=positive_int, default=3, help="propose-test-replicate rounds")
    rs.add_argument("--domains", type=domain_list, default=None, metavar="DOMAIN[,DOMAIN...]",
                    help="comma-separated domains, e.g. --domains chemistry,biology (default: all). "
                         "The space-separated form `--domains chemistry biology` is not accepted: "
                         f"the second name would be read as the goal. Available: {_DOMAINS}")
    rs.add_argument("--budget", type=positive_int, default=2000,
                    help="oracle-evaluation budget, a hard bound on oracle calls (batches are trimmed to fit)")
    rs.add_argument("--budget-seconds", type=positive_seconds, default=600.0,
                    help="wall-clock budget in seconds, checked at the end of each round")
    rs.add_argument("--q", type=rate, default=0.1,
                    help="false-discovery rate for Benjamini-Hochberg, strictly between 0 and 1 (0.1 = 10%%)")
    rs.add_argument("--literature", action="store_true",
                    help="also propose literature-grounded hypotheses (indexes the corpus)")
    fd = command("federated")
    fd.add_argument("domain", nargs="?", default=None,
                    help=f"domain to federate (default: the first available). Available: {_DOMAINS}")
    fd.add_argument("--sites", type=positive_int, default=3, help="private sites to simulate")
    fd.add_argument("--objective", default=None, help="objective (default: the domain's first objective)")
    fd.add_argument("--rounds", type=positive_int, default=5, help="screening rounds per site")
    fd.add_argument("--private", action="store_true", help="share no structure (governance signal only)")
    fd.add_argument("--online", action="store_true",
                    help="LORD++ irrevocable online FDR (default: re-computable BH snapshot)")
    fd.add_argument("--dependence", choices=("independent", "arbitrary"), default="independent",
                    help="how site reports are combined and the family is controlled: "
                         "'independent' = Benjamini-Hochberg (Fisher's method per claim), valid "
                         "when site findings are independent; 'arbitrary' = Benjamini-Yekutieli "
                         "(per-claim Bonferroni), valid under any correlation, more conservative. "
                         "The shipped sites share one simulator, so their reports are not "
                         "independent")
    fd.add_argument("--ledger", default=None,
                    help="path to persist/resume the cumulative-FDR ledger across sessions "
                         "(the family accumulates; omit for a single-run family)")
    rv = command("review")
    rv.add_argument("entry_id", nargs="?", default=None, metavar="entry-id",
                    help="the ledger id of a promoted claim (see `review --list`)")
    decision = rv.add_mutually_exclusive_group()
    decision.add_argument("--approve", dest="decision", action="store_const", const="approved",
                          help="record that a human approved the claim")
    decision.add_argument("--reject", dest="decision", action="store_const", const="rejected",
                          help="record that a human rejected the claim")
    rv.add_argument("--note", default="", metavar="TEXT", help="why (at most 2000 characters)")
    rv.add_argument("--reviewer", default="", metavar="NAME",
                    help="who reviewed (free text, at most 80 characters; not verified)")
    rv.add_argument("--list", dest="list_awaiting", action="store_true",
                    help="list the promoted claims that have no review yet, instead of recording one")
    lg = command("log")
    lg.add_argument("-n", type=positive_int, default=20, metavar="LINES", help="entries to show")
    lg.add_argument("--json", action="store_true",
                    help="print each event as one JSON object per line instead of a readable line")
    hp = sub.add_parser("help", help="show the help for one command",
                        description="show the help for one command.", formatter_class=_HelpFormatter)
    hp.add_argument("command", nargs="?", choices=list(_COMMANDS), metavar="command",
                    help=f"one of: {', '.join(_COMMANDS)}")
    p.commands = dict(sub.choices)                      # for `help <command>`
    return p


def main(argv: list[str] | None = None) -> int:
    debug = False
    args = None
    try:
        # AISCI_DEBUG (1/true/yes/on: re-raise for the traceback) is read from the real environment
        # first, so a malformed .env or a missing AISCI_ENV_FILE re-raises too, then again after
        # load_env_file(), since the .env may set it.
        _safe_streams()                                   # a cp1252/ASCII console never aborts a run
        debug = _env_bool("AISCI_DEBUG")
        load_env_file()                                   # before anything else reads AISCI_*
        debug = _env_bool("AISCI_DEBUG")
        parser = _parser()
        try:
            args = parser.parse_args(argv)
        except SystemExit as e:                           # -h, --version, or a bad argument (2)
            return e.code if isinstance(e.code, int) else (0 if e.code is None else 2)
        if args.cmd is None:                              # bare `aiscience`: the full help
            parser.print_help()
            return 0
        if args.cmd == "help":
            (parser.commands[args.command] if args.command else parser).print_help()
            return 0
        return _run(args)
    except KeyboardInterrupt:
        if debug:
            raise
        return _interrupted(args)
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        # Operator-facing failures -> one line, exit 2: ValueError (bad argument, config, malformed
        # .env or data file; JSONDecodeError is one), OSError (missing file, read-only data_dir),
        # RuntimeError (e.g. an embedding request that failed after retries, another run saved the
        # ledger first, AISCI_FULLTEXT=1 without pypdf) and ImportError (an optional extra is not
        # installed). httpx errors are not OSErrors; they are caught below.
        if debug:
            raise
        return _fail(e)
    except Exception as e:                                # noqa: BLE001 - httpx errors only
        if debug or not _is_http_error(e):
            raise                                          # anything else is a bug: keep the traceback
        return _fail(e)


def _interrupted(args) -> int:
    """Ctrl-C: one line instead of a traceback, exit 130 (128 + SIGINT). research saves its ledger
    after every round and on the way out, so name the file that holds what was recorded."""
    print("\ninterrupted", file=sys.stderr)
    if args is not None and getattr(args, "cmd", None) == "research":
        try:
            path = load().data_dir / "ledger.json"
        except Exception:                                 # noqa: BLE001 - only for the message
            path = None
        if path is not None and path.exists():
            print(f"rounds completed before this are saved in {path}", file=sys.stderr)
    return 130


def _is_http_error(e: BaseException) -> bool:
    """True for an httpx error (connection refused, timeout, HTTP status) from a model endpoint."""
    try:
        import httpx
    except ImportError:
        return False
    return isinstance(e, httpx.HTTPError)


def _fail(e: BaseException) -> int:
    msg = str(e) or type(e).__name__
    if isinstance(e, ImportError) and "pip install" not in msg:
        extra = _EXTRAS.get((getattr(e, "name", None) or "").split(".")[0])
        if extra:
            msg += f' (install it with: pip install "phase0[{extra}]")'
    elif not isinstance(e, (ValueError, OSError, RuntimeError, ImportError)):
        msg = f"{type(e).__name__}: {msg}"
    print(f"error: {msg}", file=sys.stderr)
    return 2


def _index_with_banner(cop) -> None:
    """Index the corpus with a line before (the build can take a while) and one after."""
    print("Indexing the corpus (first run builds embeddings; later runs reuse the cache)…",
          file=sys.stderr, flush=True)
    t0 = time.monotonic()
    cop.index()
    print(f"ready in {time.monotonic() - t0:.1f} s", file=sys.stderr, flush=True)


def _data_dir_of(cop=None):
    """The absolute data directory (the Copilot's settings, else the loaded configuration)."""
    return os.path.abspath(_settings_of(cop).data_dir if cop is not None else load().data_dir)


# the files a command writes, by label, relative to the data directory
_WRITES = {
    "ask": ("audit log",), "hypothesize": ("audit log",), "discover": ("audit log",),
    "campaign": ("audit log", "knowledge graph"),
    "research": ("audit log", "research ledger", "knowledge graph"),
    "federated": ("audit log",), "review": ("review record", "audit log"),
}
_FILES = {"audit log": "runlog.jsonl", "research ledger": "ledger.json",
          "knowledge graph": "kg.json", "review record": "reviews.jsonl"}


def _print_saved(cmd: str, cop=None, *, data_dir=None, extra: tuple = ()) -> None:
    """'Saved: audit log <abs>/runlog.jsonl; knowledge graph <abs>/kg.json': the files `cmd`
    writes in the data directory (`data_dir`, else the Copilot's), each named only when it
    exists (a run that wrote nothing names nothing), plus `extra` (label, path) pairs such as
    the federated --ledger file. A data directory that cannot be read (a stand-in Copilot in a
    test) prints nothing; this never raises after the result was printed."""
    if data_dir is None:
        try:
            data_dir = _data_dir_of(cop)
        except Exception:  # noqa: BLE001 - the result is already printed; the line is optional
            return
    parts = []
    for label in _WRITES.get(cmd, ()):
        path = os.path.join(str(data_dir), _FILES[label])
        if os.path.exists(path):
            parts.append(f"{label} {path}")
    for label, path in extra:
        if path and os.path.exists(path):
            parts.append(f"{label} {os.path.abspath(path)}")
    if parts:
        print("Saved: " + "; ".join(parts))


def _corpus_line(corpus_path) -> str:
    """'corpus: N papers in M files (<first file> …)' for `info`, read without indexing."""
    from .knowledge.ingest import count_corpus
    count, files = count_corpus(corpus_path)
    first = f" ({files[0]}{' …' if len(files) > 1 else ''})" if files else ""
    n = len(files)
    return f"corpus: {count} papers in {n} file{'' if n == 1 else 's'}{first}"


def _print_log(n: int, as_json: bool) -> int:
    """`log`: the last `n` run-log events, oldest first, one line each: '<local ISO time>  <event>
    <summary>' (surface.summarise_event, the summary GET /log serves), or with `as_json` one
    json.dumps(event, ensure_ascii=True) per line (lossless on any console). An absent or empty
    log prints 'No events yet in <path>'; the data directory is never created here."""
    from .governance.provenance import RunLog
    data_dir = _data_dir_of()
    path = os.path.join(data_dir, "runlog.jsonl")
    events = RunLog(data_dir).tail(n) if os.path.exists(path) else []
    if not events:
        print(f"No events yet in {path}")
        return 0
    for e in events:
        if as_json:
            # ASCII-escaped so the line survives any console encoding losslessly (main() sets
            # stdout to replace what it cannot encode, which would turn characters into '?')
            print(json.dumps(e, ensure_ascii=True, default=str))
            continue
        kind = e.get("event") if isinstance(e, dict) else None
        when = event_time(e) or "(no time)"
        print(f"{when}  {kind if isinstance(kind, str) else '?'}  {summarise_event(e)}")
    return 0


def _review(args) -> int:
    """`review <entry-id> --approve|--reject [--note] [--reviewer]` appends one review to
    <data_dir>/reviews.jsonl and a 'review' event to the run log (as POST /ledger/{id}/review
    does); the entry must exist in ledger.json and be 'promoted'. `review --list` prints the
    promoted entries with no review yet. A review records a human decision; it changes no
    p-value or status. Errors (no such entry, not promoted, bad field) exit 2 via ValueError."""
    from . import reviews
    from .reasoning.ledger import HypothesisLedger
    data_dir = _data_dir_of()
    ledger_path = os.path.join(data_dir, "ledger.json")
    ledger = HypothesisLedger.load(ledger_path) if os.path.exists(ledger_path) else HypothesisLedger()
    if args.list_awaiting:
        # --note and --reviewer default to "" (the parser's default), so a bare --list passes
        if args.entry_id or args.decision or args.note or args.reviewer:
            raise ValueError("review --list takes no entry id, --approve, --reject, --note or "
                             "--reviewer")
        waiting = reviews.awaiting_review(ledger.entries.values(), reviews.latest(data_dir))
        if not waiting:
            print(f"No promoted claims are awaiting review in {ledger_path}")
            return 0
        print(f"{len(waiting)} promoted claim(s) awaiting human review ({ledger_path}):")
        for e in waiting:
            print(f"  {e.id}  {_claim_text(e)}  (p={_num(e.p, '.2g')}, "
                  f"held-out p={_num(e.holdout_p, '.2g')})")
        print("Record a decision with: aiscience review <entry-id> --approve|--reject "
              "[--note TEXT] [--reviewer NAME]")
        return 0
    if not args.entry_id:
        raise ValueError("review needs an entry id (or --list to see the claims awaiting review)")
    if not args.decision:
        raise ValueError("review needs --approve or --reject")
    entry = ledger.entries.get(args.entry_id)
    if entry is None:
        raise ValueError(f"no ledger entry {args.entry_id!r} in {ledger_path}")
    if entry.status != "promoted":
        raise ValueError(f"ledger entry {args.entry_id!r} is {entry.status!r}; only promoted "
                         "entries are reviewed")
    record = reviews.add(data_dir, args.entry_id, args.decision, note=args.note,
                         reviewer=args.reviewer)
    from .governance.provenance import RunLog
    RunLog(data_dir).record("review", {"entry_id": record["entry_id"], "decision": record["decision"],
                                       "reviewer": record["reviewer"], "note": record["note"]})
    who = f" by {record['reviewer']}" if record["reviewer"] else ""
    print(f"Recorded: {record['decision']}{who} for {entry.id}: {_claim_text(entry)}")
    print("A review records a human decision. It does not change the statistics.")
    _print_saved("review", data_dir=data_dir)
    return 0


def _run(args) -> int:
    # a blank question or goal is an argument error: refuse it before anything is built
    for cmd, field in (("ask", "question"), ("hypothesize", "goal"), ("research", "goal")):
        if args.cmd == cmd and not getattr(args, field).strip():
            raise ValueError(f"the {field} is empty")
    _emit_privacy_warnings(load())                        # warn on egress before any indexing/network

    if args.cmd == "info":
        # Read-only by default: the configuration and the corpus size, without building the
        # retrieval stack or indexing (which also appends an 'index' event to the run log).
        cop = Copilot(load(), auto_index=False)
        print("config:", cop.effective_summary(build=args.index))   # before indexing (minutes)
        print(f"data dir: {_data_dir_of(cop)}")
        if not args.index:
            print(f"{_corpus_line(cop.settings.corpus_path)} "
                  "(not indexed; `info --index` builds the index and counts chunks)")
            return 0
        cop.index()
        from collections import Counter
        secs = Counter(c.section for c in cop.store.chunks)
        breakdown = ", ".join(f"{n} {sec}" for sec, n in sorted(secs.items()))
        print(f"indexed: {cop.store.size} chunks from {len(cop.papers)} papers ({breakdown})")
        return 0

    if args.cmd == "campaign":
        cop = Copilot(auto_index=False)
        from .platform.domains import build_domains
        print(f"config: {cop.effective_summary()}", file=sys.stderr)
        print(f"domains available: {list(build_domains(cop.settings))}", file=sys.stderr)
        print(_run_context(cop, "campaign", args))
        results = cop.campaign(args.domains or None, objective=args.objective, rounds=args.rounds,
                               goal=args.goal)
        if args.objective:
            for r in results:
                if r.objective != args.objective:
                    print(f"note: [{r.domain}] does not offer objective {args.objective!r}; "
                          f"it ran its default objective {r.objective!r}", file=sys.stderr)
        _print_campaign(results, oracles=dict(_domain_oracles(cop, [r.domain for r in results])))
        _print_saved("campaign", cop)
        return 0

    if args.cmd == "research":
        cop = Copilot(auto_index=False)
        if args.literature:
            # --literature indexes the corpus: check the domain names first (the facade checks
            # them again) so a misspelt one fails before the build, not after it
            from .platform.domains import build_domains
            reg = build_domains(cop.settings)
            unknown = [n for n in args.domains or () if n not in reg]
            if unknown:
                raise ValueError(f"unknown domain(s) {unknown}; available: {list(reg)}")
        # with --literature the config line builds the retrieval stack, so it names what will run
        print(f"config: {cop.effective_summary(build=bool(args.literature))}", file=sys.stderr)
        print(_run_context(cop, "research", args))
        if args.literature:
            _index_with_banner(cop)
        try:
            ledger_path = os.path.join(_data_dir_of(cop), "ledger.json")
        except Exception:  # noqa: BLE001 - only names where the full list is
            ledger_path = None
        _print_program(cop.research(args.goal, rounds=args.rounds, domains=args.domains,
                                    budget_evaluations=args.budget, budget_seconds=args.budget_seconds,
                                    q=args.q, literature=args.literature, on_progress=_print_round),
                       literature=args.literature, ledger_path=ledger_path, glossary=False)
        _print_saved("research", cop)
        print(_GLOSSARY)                                  # the research output's last line
        return 0

    if args.cmd == "federated":
        cop = Copilot(auto_index=False)
        print(f"config: {cop.effective_summary()}", file=sys.stderr)
        print(_run_context(cop, "federated", args))
        if args.ledger:
            print(f"ledger: {args.ledger} (cumulative FDR family persists/accumulates across runs)",
                  file=sys.stderr)
        policy = "PRIVATE" if args.private else "SHARED"
        if args.private:
            print("export policy: PRIVATE — no candidate structure is exported", file=sys.stderr)
        else:
            print("export policy: SHARED — candidate structures are written to the shared frontier "
                  "and to --ledger; pass --private to export hashed claim ids only", file=sys.stderr)
        result = cop.federated(args.domain, n_sites=args.sites, objective=args.objective,
                               rounds=args.rounds, share_structure=not args.private,
                               online=args.online, dependence=args.dependence,
                               frontier_path=args.ledger)
        if len(result.site_results) < args.sites:
            print(f"note: only {len(result.site_results)} site(s) were formed: the pool has fewer "
                  f"candidates than the {args.sites} sites requested (each site gets at least one)",
                  file=sys.stderr)
        # Same default Copilot.federated applied: chemistry when registered, else the first
        # domain there (AISCI_SIM=lwe registers no chemistry slot).
        from .platform.domains import build_domains
        _reg = build_domains(cop.settings)
        name = args.domain or ("chemistry" if "chemistry" in _reg else next(iter(_reg), ""))
        _print_federated(result, persisted=bool(args.ledger), policy=policy,
                         oracle=dict(_domain_oracles(cop, [name])).get(name), domain=name)
        _print_saved("federated", cop,
                     extra=(("federated ledger", args.ledger),) if args.ledger else ())
        return 0

    if args.cmd == "log":
        # Read-only tail of the audit log, without a Copilot: building one would build the LLM
        # client (refused for an external provider without a key) and could index the corpus,
        # which appends an "index" event to the append-only log we are here to read.
        return _print_log(args.n, args.json)

    if args.cmd == "review":
        # no Copilot either: a review reads ledger.json and appends to reviews.jsonl and the log
        return _review(args)

    if args.cmd == "discover":
        # discovery needs no corpus index — skip it for a fast start
        cop = Copilot(auto_index=False)
        print(f"simulator: {cop.simulator.name} ({cop.simulator.domain}) | "
              f"objectives: {cop.simulator.objectives()} | "
              f"surrogate: {cop.settings.surrogate} | generate: {cop.discovery.generator.name}",
              file=sys.stderr)
        print(_run_context(cop, "discover", args))
        _print_discovery(cop.discover(args.objective, rounds=args.rounds, batch=args.batch),
                         oracle=oracle_info(cop.simulator))
        _print_saved("discover", cop)
        return 0

    if args.cmd == "boundary":
        cop = Copilot(auto_index=False)                   # no corpus index needed
        pool = _boundary_pool(args)
        print(f"attack: {args.attack} | configs: {len(pool)} | budget: {args.budget} "
              f"evaluations | threshold: {args.threshold:.2f} | surrogate: {args.surrogate}",
              file=sys.stderr)
        print(_run_context(cop, "boundary", args))
        result = cop.boundary(pool, budget=args.budget, batch=args.batch,
                              threshold=args.threshold, surrogate=args.surrogate,
                              attack=args.attack, fdr_q=args.q, dependence=args.dependence)
        _print_boundary(result, args, pool)
        _print_saved("boundary", cop)
        return 0

    # ask / hypothesize: the arguments were checked by the parser and _run, before anything was
    # built. The Copilot is built without indexing so the config line comes first; it builds the
    # retrieval stack (not the index) so it names what will run. Then the corpus is indexed with
    # a banner, since the first build can take a while.
    cop = Copilot(auto_index=False)
    # Disclose the running config on the two flagship commands (info, campaign, research and
    # federated print it too; discover prints its simulator, surrogate and generator).
    print(f"config: {cop.effective_summary(build=True)}", file=sys.stderr)
    # The run context (stdout, first line) says who wrote the output: under the keyless default
    # the "intelligence" is stubbed, answers are EXTRACTIVE (sentences quoted from sources), not
    # generatively synthesized, so fluent, cited, high-grounding output is not mistaken for a
    # real model's.
    print(_run_context(cop, args.cmd, args))
    _index_with_banner(cop)
    if args.cmd == "ask":
        llm = getattr(cop, "llm", None)
        endpoint = "" if writer_label(llm) == EXTRACTIVE_STUB else \
            getattr(getattr(cop, "settings", None), "llm_base_url", "") or ""
        _print_answer(cop.ask(args.question, k=args.k), llm=llm, endpoint=endpoint)
    elif args.cmd == "hypothesize":
        _print_hyps(cop.hypothesize(args.goal, n=args.n))
    _print_saved(args.cmd, cop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
