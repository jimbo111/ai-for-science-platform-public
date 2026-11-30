"""Retrieval matrix — embedder x reranker x pipeline stage, per-query ranks to JSON.

The shipped evals (run_probes.py, run_grounding_check.py) score the FULL pipeline, where the
stub RCS relevance (lexical) dominates the final sort and so partly masks both the embedder and
the cross-encoder. This script scores the same two query sets at every stage, so a change can be
attributed to the stage that made it:

  dense         dense-only ranking (store.dense_search), one passage per paper
  fused         dense + BM25 by RRF, no reranker, no RCS      (retrieve(rcs=False), no-op reranker)
  fused+ce      the same, cross-encoder reranked              (only when AISCI_RERANK=cross-encoder)
  full          fused -> RCS (the configured LLM; stub = lexical), k_final=10
  full+ce       fused -> cross-encoder -> RCS, k_final=10
  shipped5      EXACTLY what run_probes.py / run_grounding_check.py call today
                (retrieve(k_final=5) for the probes, ask(k=5) for the domain questions), no reranker
  shipped5+ce   the same with the cross-encoder
  fused+ce-ta   EVAL-ONLY variant, not a platform path: the same fused candidates as `fused+ce`,
                but the cross-encoder scores (query, paper title + ". " + abstract) instead of the
                candidate's chunk text. The platform's _apply_reranker scores h.chunk.text and most
                fused candidates are TITLE chunks, so `fused+ce` is mostly query-vs-title; this stage
                measures whether that matters. The candidate step is re-implemented here
                (fused_hits); a self-check asserts that the re-implementation with CHUNK text
                reproduces the platform's `fused+ce` ranking exactly before `-ta` is trusted.
                tests/test_eval_matrix.py runs the same replication keyless with a fake reranker,
                so a change to the platform's candidate step fails CI until fused_hits follows.

With --query-instruction every stage is repeated with that string prefixed to the QUERY before it
is embedded (documents are untouched); those stages carry the suffix "+qi". bge v1.5 documents
"Represent this sentence for searching relevant passages: " — the platform applies none today
(SentenceTransformerEmbedder.embed_query == embed).

Query sets and metric definitions are imported from the shipped evals, not re-derived:
  eval/run_probes.py           PROBES (10 easy + 5 hard) and concept_rank
  eval/run_grounding_check.py  PROBES (16 domain questions) and its category-hit rule

Configuration is the platform's own environment (AISCI_EMBED, AISCI_EMBED_MODEL, AISCI_RERANK,
AISCI_RERANK_MODEL, AISCI_CORPUS, AISCI_DATA_DIR). The script ABORTS unless what loaded is what was
asked for: build_reranker degrades to a no-op with one stderr line when the model cannot load, and
Retriever._apply_reranker swallows a reranker exception, ignores a score list of the wrong length
and demotes non-finite scores — any of these would otherwise produce a "cross-encoder" row that
silently measured the fused order. So every '+ce' stage (and the replication check) aborts when
the cross-encoder raised, was not called once per query, or returned unusable scores (wrong
length, a non-finite value, or one constant for several passages).

Document vectors of a sentence-transformers model are cached by text hash under
--vec-cache-dir (default <AISCI_DATA_DIR>/vec-cache). Each cache file stores a fingerprint of
the model that wrote it (its vector for a fixed probe text, max_seq_length and the
sentence-transformers version); a file whose fingerprint is missing or differs from the live
model is discarded and re-embedded.

  PYTHONPATH=. python3 eval/run_retrieval_matrix.py --out eval/results/x.json            # stub
  AISCI_EMBED=sentence AISCI_EMBED_MODEL=BAAI/bge-small-en-v1.5 \
  AISCI_RERANK=cross-encoder AISCI_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2 \
  PYTHONPATH=. python3 eval/run_retrieval_matrix.py --out eval/results/y.json \
      --query-instruction "Represent this sentence for searching relevant passages: "

  python3 eval/run_retrieval_matrix.py --diff a.json:fused b.json:fused+ce   # per-query rank changes only

Sample sizes are 15 and 16 queries: one query is 6-7 points. Read the counts, not the percentages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiscience.app import Copilot                                    # noqa: E402
from aiscience.knowledge.ingest import build_chunks, load_corpus     # noqa: E402
from aiscience.knowledge.reranker import NoOpReranker                # noqa: E402
from aiscience.knowledge.retrieval import Retriever, _rrf            # noqa: E402
from aiscience.types import Hit                                      # noqa: E402
from aiscience.models.embeddings import SentenceTransformerEmbedder, StubEmbedder  # noqa: E402
from eval.run_grounding_check import PROBES as DOMAIN_PROBES         # noqa: E402
from eval.run_probes import PROBES, concept_rank                     # noqa: E402

K = 10            # papers kept per stage, so @10 is meaningful
DENSE_CHUNKS = 200  # dense chunks fetched before per-paper dedup (>= K distinct papers in practice)
_FP_PROBE = "aiscience retrieval-matrix vec-cache fingerprint v1"   # fixed text whose vector fingerprints the model


class Abort(SystemExit):
    def __init__(self, msg: str):
        print(f"ABORT: {msg}", file=sys.stderr)
        super().__init__(2)


# ---------------------------------------------------------------- embedder wrapper
class MeasuredEmbedder:
    """Wraps the platform's embedder WITHOUT changing what it computes for documents.

    - identity attributes (name, dim, _model_id) are proxied so the store's on-disk matrix cache
      keys exactly as it would for the bare embedder;
    - for a call of >= 1000 texts with a `vec_cache` path, document vectors are cached by
      sha1(text) in that .npz (so the three corpora, which share most chunks, are embedded once)
      and the uncached remainder is timed -> chunks/second. `cache_hits` counts texts served from
      the file, `dedup_in_call` texts repeated within the same call (embedded once, not counted as
      cache hits). The file also holds a fingerprint of the model (`fp`: its vector for
      _FP_PROBE rounded to 4 decimals; `fp_meta`: max_seq_length and the sentence-transformers
      version). A file whose fingerprint is missing or differs from the live model (np.allclose,
      atol 1e-4) is discarded, so a new revision behind the same model id is re-embedded instead
      of being served the old vectors. Writes go to a per-process temp file, then os.replace;
      there is no lock, so two concurrent runs on one file can drop each other's additions;
    - for a sentence-transformers model the encode call uses an explicit batch size (the platform
      uses the library default of 32); vectors are the same up to float noise;
    - `query_prefix` (default "") is prepended to queries only. "" reproduces the platform."""

    def __init__(self, inner, *, vec_cache: Path | None, batch_size: int = 64):
        self._inner = inner
        self.name = inner.name
        self.dim = inner.dim
        mid = getattr(inner, "_model_id", None)
        if mid is not None:
            self._model_id = mid
        self._vec_cache = vec_cache
        self._batch = batch_size
        self.query_prefix = ""
        self.embed_seconds = 0.0
        self.embedded_chunks = 0
        self.cache_hits = 0
        self.dedup_in_call = 0
        self.cache_discarded = 0          # cache files dropped for a missing/mismatched fingerprint
        self._fp: tuple[np.ndarray, str] | None = None

    def _raw(self, texts: list[str]) -> np.ndarray:
        st = getattr(self._inner, "_model", None)
        if isinstance(self._inner, SentenceTransformerEmbedder) and st is not None:
            v = st.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                          batch_size=self._batch, show_progress_bar=len(texts) > 5000)
            return v.astype(np.float32)
        return self._inner.embed(texts)

    def fingerprint(self) -> tuple[np.ndarray, str]:
        """(the live model's vector for _FP_PROBE rounded to 4 decimals, 'max_seq_length=..|
        sentence-transformers=..'); computed once."""
        if self._fp is None:
            vec = np.round(np.asarray(self._raw([_FP_PROBE])[0], dtype=np.float64).ravel(), 4)
            msl = getattr(getattr(self._inner, "_model", None), "max_seq_length", None)
            stm = sys.modules.get("sentence_transformers")
            ver = getattr(stm, "__version__", "") if stm is not None else ""
            self._fp = (vec, f"max_seq_length={msl}|sentence-transformers={ver}")
        return self._fp

    def _load_cache(self) -> dict[str, np.ndarray]:
        """The cached vectors, or {} when there is no file, it is unreadable, or its fingerprint
        is missing or differs from the live model."""
        path = self._vec_cache
        if path is None or not path.exists():
            return {}
        fp, meta = self.fingerprint()
        try:
            with np.load(path) as z:
                ok = ("fp" in z.files and "fp_meta" in z.files and str(z["fp_meta"]) == meta
                      and z["fp"].shape == fp.shape and np.allclose(z["fp"], fp, atol=1e-4))
                if ok:
                    return dict(zip(z["k"].tolist(), z["m"]))
        except Exception:   # noqa: BLE001 - corrupt/partial file: re-embed
            pass
        self.cache_discarded += 1
        return {}

    def _save_cache(self, known: dict[str, np.ndarray]) -> None:
        path = self._vec_cache
        fp, meta = self.fingerprint()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, k=np.array(list(known.keys())), m=np.stack(list(known.values())),
                 fp=fp, fp_meta=np.array(meta))
        os.replace(tmp, path)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._vec_cache is None or len(texts) < 1000:
            t = time.time()
            out = self._raw(texts)
            if len(texts) >= 1000:
                self.embed_seconds += time.time() - t
                self.embedded_chunks += len(texts)
            return out
        keys = [hashlib.sha1((t or "").encode("utf-8")).hexdigest() for t in texts]
        known = self._load_cache()
        todo_keys, todo_texts, seen = [], [], set()
        for k, t in zip(keys, texts):
            if k in known:
                self.cache_hits += 1
            elif k in seen:
                self.dedup_in_call += 1
            else:
                seen.add(k); todo_keys.append(k); todo_texts.append(t)
        if todo_texts:
            t0 = time.time()
            new = self._raw(todo_texts)
            self.embed_seconds += time.time() - t0
            self.embedded_chunks += len(todo_texts)
            known.update(zip(todo_keys, new))
            self._save_cache(known)
        return np.stack([known[k] for k in keys]).astype(np.float32)

    def embed_query(self, texts: list[str]) -> np.ndarray:
        return self._raw([self.query_prefix + t for t in texts])


# ---------------------------------------------------------------- reranker wrapper
class MeasuredReranker:
    """Times every rerank call, RECORDS exceptions before re-raising them, and records calls whose
    scores the platform cannot use. Retriever._apply_reranker swallows a reranker exception and
    keeps the fused order, ignores a score list of the wrong length, and demotes a non-finite
    score to the bottom; each would turn a broken cross-encoder into a silent no-op row.

    `bad` gets one entry per successful call that returned scores that are not floats, a list of
    the wrong length, a non-finite score, or one constant for more than one passage."""

    def __init__(self, inner):
        self._inner = inner
        self.name = inner.name
        self.calls: list[tuple[int, float]] = []    # (candidates, seconds)
        self.errors: list[str] = []
        self.bad: list[str] = []

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        t = time.time()
        try:
            out = self._inner.rerank(query, passages)
        except Exception as e:   # noqa: BLE001 - recorded, then surfaced by the caller's check
            self.errors.append(f"{type(e).__name__}: {e}")
            raise
        self.calls.append((len(passages), time.time() - t))
        why = _unusable(out, len(passages))
        if why:
            self.bad.append(f"query {query[:60]!r}: {why}")
        return out


def _unusable(scores, n: int) -> str:
    """Why `scores` (for n passages) cannot rank them, or '' when they can."""
    try:
        vals = [float(x) for x in scores]
    except Exception as e:   # noqa: BLE001 - not a sequence of numbers
        return f"scores are not numbers ({type(e).__name__}: {e})"
    if len(vals) != n:
        return f"returned {len(vals)} scores for {n} passages"
    if not all(np.isfinite(vals)):
        return f"{sum(not np.isfinite(v) for v in vals)} of {n} scores are not finite"
    if n > 1 and len(set(vals)) == 1:
        return f"the same score {vals[0]!r} for all {n} passages"
    return ""


def check_reranker(where: str, *rerankers) -> None:
    """Abort when any MeasuredReranker (None entries skipped) raised or returned unusable scores."""
    live = [m for m in rerankers if m is not None]
    errors = [e for m in live for e in m.errors]
    if errors:
        raise Abort(f"the cross-encoder raised during {where}: {errors[0]}")
    bad = [b for m in live for b in m.bad]
    if bad:
        raise Abort(f"the cross-encoder returned unusable scores during {where} ({len(bad)} call(s); "
                    f"first: {bad[0]}); the platform would keep the fused order, so a '+ce' row "
                    "would silently measure no reranker")


def check_ce_stage(name: str, ce, ce_ta, calls_before: int, ta_calls_before: int, n_queries: int) -> None:
    """The guard run after each stage. Any stage: abort when a reranker raised. A stage whose name
    contains '+ce': abort unless its reranker (ce_ta for 'fused+ce-ta', else ce) was called once
    per query during the stage and every call returned usable scores."""
    for m in (ce, ce_ta):
        if m is not None and m.errors:
            raise Abort(f"the cross-encoder raised during stage {name}: {m.errors[0]}")
    if "+ce" not in name:
        return
    m, before = (ce_ta, ta_calls_before) if name.startswith("fused+ce-ta") else (ce, calls_before)
    made = len(m.calls) - before if m is not None else 0
    if made != n_queries:
        raise Abort(f"stage {name}: {made} reranker calls for {n_queries} queries — the cross-encoder did not run")
    check_reranker(f"stage {name}", m)


# ---------------------------------------------------------------- assertions: what loaded?
def assert_loaded(cop: Copilot, sanity_pair: bool = True) -> dict:
    s = cop.settings
    info: dict = {"embed": s.embed, "rerank": s.rerank, "llm": getattr(cop.llm, "name", "?")}
    if s.embed == "sentence":
        if not isinstance(cop.embedder, SentenceTransformerEmbedder):
            raise Abort(f"AISCI_EMBED=sentence but embedder is {type(cop.embedder).__name__}")
        if cop.embedder._model_id != s.embed_model:
            raise Abort(f"embedder model {cop.embedder._model_id!r} != requested {s.embed_model!r}")
        st = cop.embedder._model
        info.update(embed_model=s.embed_model, embed_dim=cop.embedder.dim,
                    embed_max_seq_length=int(getattr(st, "max_seq_length", 0) or 0))
    elif s.embed == "stub":
        if not isinstance(cop.embedder, StubEmbedder):
            raise Abort(f"AISCI_EMBED=stub but embedder is {type(cop.embedder).__name__}")
        info.update(embed_model="stub", embed_dim=cop.embedder.dim)
    else:
        raise Abort(f"this script measures AISCI_EMBED=stub|sentence, got {s.embed!r}")
    if s.rerank == "none":
        if cop.reranker.name != "none":
            raise Abort(f"AISCI_RERANK=none but reranker is {cop.reranker.name!r}")
        info["rerank_model"] = None
    else:
        if cop.reranker.name != "cross-encoder":
            raise Abort(f"AISCI_RERANK={s.rerank} but the reranker that loaded is {cop.reranker.name!r} "
                        "(the platform fell back to the no-op; the model did not load)")
        ce = cop.reranker._m
        loaded = getattr(getattr(ce, "config", None), "_name_or_path", None) \
            or getattr(getattr(getattr(ce, "model", None), "config", None), "_name_or_path", None)
        if loaded != s.rerank_model:
            raise Abort(f"cross-encoder loaded {loaded!r}, requested {s.rerank_model!r}")
        probe = cop.reranker.rerank("protein structure prediction",
                                    ["AlphaFold predicts protein structures.", "A recipe for bread."])
        if sanity_pair and not (len(probe) == 2 and all(np.isfinite(probe)) and probe[0] > probe[1]):
            raise Abort(f"cross-encoder sanity pair scored {probe} (expected finite, relevant > irrelevant)")
        info.update(rerank_model=s.rerank_model, rerank_sanity_scores=[round(float(x), 4) for x in probe])
    return info


# ---------------------------------------------------------------- stages
def dense_papers(cop: Copilot, query: str) -> list:
    rows = cop.store.dense_search(query, DENSE_CHUNKS)
    seen, out = set(), []
    for row, _ in rows:
        p = cop.store.paper_of(cop.store.chunk_at(row))
        if p.id not in seen:
            seen.add(p.id); out.append(p)
            if len(out) >= K:
                break
    return out


def fused_hits(cop: Copilot, query: str, stats: dict | None = None, k_final: int = K, k_first: int = 30) -> list:
    """The fused candidate list exactly as Retriever._retrieve builds it (dense + sparse top
    k_first, RRF, the max(3*k_final, k_first) best fused rows); tests/test_eval_matrix.py checks
    that script_rerank over it reproduces the platform's rcs=False ranking."""
    st = cop.store
    dense = st.dense_search(query, k_first)
    sparse = st.sparse_search(query, k_first)
    fused = _rrf([[r for r, _ in dense], [r for r, _ in sparse]])
    hits = []
    for row in sorted(fused, key=lambda r: -fused[r])[: max(k_final * 3, k_first)]:
        chunk = st.chunk_at(row)
        hits.append(Hit(chunk=chunk, paper=st.paper_of(chunk), score=fused[row]))
    if stats is not None:
        stats["candidates"] = stats.get("candidates", 0) + len(hits)
        stats["title_chunks"] = stats.get("title_chunks", 0) + sum(h.chunk.section == "title" for h in hits)
        stats["distinct_papers"] = stats.get("distinct_papers", 0) + len({h.paper.id for h in hits})
        stats["queries"] = stats.get("queries", 0) + 1
    return hits


def title_abstract(p) -> str:
    return f"{p.title}. {p.abstract}" if (p.abstract or "").strip() else p.title


def script_rerank(cop: Copilot, rr, query: str, text_of, *, unique: bool, stats: dict | None = None) -> list:
    """Rerank the fused candidates on text_of(hit); same sort key (rerank, fused score) and per-paper
    dedup as the platform's rcs=False path (Retriever._apply_reranker's sort, then _dedup; its
    RERANK_TOP window always covers K distinct papers, so it does not change the top K). unique=True
    scores each distinct text once (title+abstract is the same for every chunk of a paper);
    unique=False passes the list exactly as the platform does."""
    hits = fused_hits(cop, query, stats)
    texts = [text_of(h) for h in hits]
    if unique:
        uniq = list(dict.fromkeys(texts))
        by_text = dict(zip(uniq, rr.rerank(query, uniq)))
        scores = [by_text[t] for t in texts]
    else:
        scores = rr.rerank(query, texts)
    for h, sc in zip(hits, scores):
        h.rerank = float(sc) if np.isfinite(sc) else float("-inf")
    hits.sort(key=lambda h: (h.rerank, h.score), reverse=True)
    return [h.paper for h in Retriever._dedup(hits, K)]


def stage_fns(cop: Copilot, ce, noop, ce_ta=None, cand_stats: dict | None = None) -> dict:
    """stage name -> (probe_fn, domain_fn); each returns the ranked list of Paper objects."""
    r = cop.retriever

    def with_reranker(rr, fn):
        def run(q):
            r.reranker = rr
            return fn(q)
        return run

    fused = lambda q: [h.paper for h in r.retrieve(q, k_final=K, rcs=False)]      # noqa: E731
    full = lambda q: [h.paper for h in r.retrieve(q, k_final=K)]                  # noqa: E731
    ship_probe = lambda q: [h.paper for h in r.retrieve(q, k_final=5)]            # noqa: E731  run_probes.py
    ship_domain = lambda q: [h.paper for h in cop.ask(q, k=5).hits]               # noqa: E731  run_grounding_check.py
    dense = lambda q: dense_papers(cop, q)                                        # noqa: E731
    stages = {
        "dense": (dense, dense),
        "fused": (with_reranker(noop, fused),) * 2,
        "full": (with_reranker(noop, full),) * 2,
        "shipped5": (with_reranker(noop, ship_probe), with_reranker(noop, ship_domain)),
    }
    if ce is not None:
        stages["fused+ce"] = (with_reranker(ce, fused),) * 2
        stages["full+ce"] = (with_reranker(ce, full),) * 2
        stages["shipped5+ce"] = (with_reranker(ce, ship_probe), with_reranker(ce, ship_domain))
    if ce_ta is not None:
        ta = lambda q: script_rerank(cop, ce_ta, q, lambda h: title_abstract(h.paper),   # noqa: E731
                                     unique=True, stats=cand_stats)
        stages["fused+ce-ta"] = (ta, ta)
    order = ["dense", "fused", "fused+ce", "fused+ce-ta", "full", "full+ce", "shipped5", "shipped5+ce"]
    return {k: stages[k] for k in order if k in stages}


def run_stage(cop: Copilot, by_key: dict, probe_fn, domain_fn) -> dict:
    probes = []
    for query, expect, diff in PROBES:
        papers = probe_fn(query)
        keys = [p.cite_key for p in papers]
        rank = keys.index(expect) + 1 if expect in keys else 0
        lm = by_key.get(expect)
        crank = concept_rank(set(lm.categories) if lm else set(), papers)
        probes.append({"query": query, "expect": expect, "difficulty": diff, "rank": rank,
                       "concept_rank": crank, "in_corpus": lm is not None,
                       "top1": keys[0] if keys else None, "top1_title": papers[0].title[:90] if papers else None,
                       "top": keys})
    domain = []
    for query, cats in DOMAIN_PROBES:
        papers = domain_fn(query)
        on = [any(c in cat for cat in p.categories for c in cats) for p in papers]   # run_grounding_check's rule
        first = on.index(True) + 1 if True in on else 0
        domain.append({"query": query, "cat_rank": first, "n_hits": len(papers),
                       "top1": papers[0].cite_key if papers else None,
                       "top1_title": papers[0].title[:90] if papers else None,
                       "top1_categories": list(papers[0].categories) if papers else [],
                       "top": [p.cite_key for p in papers]})
    return {"probes": probes, "domain": domain}


def summarize(stage: dict) -> dict:
    out = {}
    for label in ("easy", "hard", "ALL"):
        a = [p for p in stage["probes"] if label == "ALL" or p["difficulty"] == label]
        n = len(a)
        out[label] = {
            "n": n,
            "exact_hit1": sum(p["rank"] == 1 for p in a),
            "exact_hit5": sum(0 < p["rank"] <= 5 for p in a),
            "exact_hit10": sum(0 < p["rank"] <= 10 for p in a),
            "mrr": round(sum(1.0 / p["rank"] for p in a if p["rank"]) / n, 3) if n else 0.0,
            "concept_hit1": sum(p["concept_rank"] == 1 for p in a),
            "concept_hit5": sum(0 < p["concept_rank"] <= 5 for p in a),
        }
    d = stage["domain"]
    out["domain"] = {"n": len(d), "cat_hit1": sum(x["cat_rank"] == 1 for x in d),
                     "cat_hit5": sum(0 < x["cat_rank"] <= 5 for x in d)}
    return out


def print_table(results: dict) -> None:
    def c(k, n):
        return f"{k}/{n}"
    hdr = (f"{'stage':<16}{'split':<6}{'ex@1':>7}{'ex@5':>7}{'ex@10':>7}{'MRR':>7}"
           f"{'con@1':>7}{'con@5':>7}   {'cat@1':>7}{'cat@5':>7}")
    print(hdr); print("-" * len(hdr))
    for name, st in results.items():
        s = st["summary"]
        for label in ("easy", "hard", "ALL"):
            a = s[label]; n = a["n"]
            dom = (f"   {c(s['domain']['cat_hit1'], s['domain']['n']):>7}"
                   f"{c(s['domain']['cat_hit5'], s['domain']['n']):>7}") if label == "ALL" else ""
            print(f"{name if label == 'easy' else '':<16}{label:<6}{c(a['exact_hit1'], n):>7}"
                  f"{c(a['exact_hit5'], n):>7}{c(a['exact_hit10'], n):>7}{a['mrr']:>7.2f}"
                  f"{c(a['concept_hit1'], n):>7}{c(a['concept_hit5'], n):>7}{dom}")
    print("\n(ex = exact landmark, con = CONCEPT, cat = domain category hit; counts are hits/queries;"
          "\n shipped5 ranks are capped at 5, so its ex@10 equals ex@5)")


def _stage_depth(rows: list) -> int:
    """How deep a stored stage ranks: the longest 'top' list in it (0 when 'top' is missing)."""
    return max((len(q.get("top") or []) for q in rows), default=0)


def print_diff(a_spec: str, b_spec: str) -> int:
    """Per-query rank changes between two (result file, stage) pairs, matched by query text and
    listed in A's order. 0 is shown as '-' (not in top-k). The two stages must hold the same query
    set (else SystemExit naming the queries on one side only). When they rank to different depths
    (shipped5 against a 10-deep stage), every rank beyond the shallower depth, including 0, is
    the same outcome ('>5'), so a 10-deep rank of 7 is not counted as better than shipped5's 0."""
    def load(spec):
        path, _, stage = spec.rpartition(":")
        st = json.loads(Path(path).read_text())["stages"]
        if stage not in st:
            raise SystemExit(f"{path} has no stage {stage!r}; stages: {', '.join(st)}")
        return st[stage]
    a, b = load(a_spec), load(b_spec)
    print(f"A = {a_spec}\nB = {b_spec}")
    for metric, key, sect in (("exact", "rank", "probes"), ("con", "concept_rank", "probes"),
                              ("cat", "cat_rank", "domain")):
        ia = {q["query"]: q for q in a[sect]}
        ib = {q["query"]: q for q in b[sect]}
        if len(ia) != len(a[sect]) or len(ib) != len(b[sect]):
            raise SystemExit(f"{sect}: a stage lists the same query twice; cannot align A and B")
        if ia.keys() != ib.keys():
            only_a = [q for q in ia if q not in ib]
            only_b = [q for q in ib if q not in ia]
            raise SystemExit(f"{sect}: A and B hold different queries; only in A: {only_a}; only in B: {only_b}")
        da, db = _stage_depth(a[sect]), _stage_depth(b[sect])
        cap = min(da, db) if da and db and da != db else 0      # 0: same depth, no capping

        def norm(x):                                # None = not in the compared top-k
            return x if x and (not cap or x <= cap) else None

        def show(x):
            n = norm(x)
            return str(n) if n is not None else (f">{cap}" if cap else "-")

        def better(x, y):                           # rank y vs x: +1 better, -1 worse, 0 same
            x, y = norm(x) or 99, norm(y) or 99
            return (y < x) - (y > x)
        up = down = 0
        lines = []
        for query, qa in ia.items():
            qb = ib[query]
            d = better(qa[key], qb[key])
            if d:
                up += d > 0; down += d < 0
                lines.append(f"  {metric:<5} {show(qa[key]):>3} -> {show(qb[key]):<3} "
                             f"{'better' if d > 0 else 'worse '}  {query[:60]}")
        n = len(ia)
        h1a = sum(q[key] == 1 for q in ia.values()); h1b = sum(q[key] == 1 for q in ib.values())
        depth = f" (ranks beyond {cap} compared as '>{cap}')" if cap else ""
        print(f"{metric}: {up} better, {down} worse, {n - up - down} unchanged; "
              f"@1 {h1a}/{n} -> {h1b}/{n}{depth}")
        print("\n".join(lines) if lines else "  (no change on any query)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="result JSON path (required unless --diff)")
    ap.add_argument("--diff", nargs=2, metavar=("A.json:stage", "B.json:stage"),
                    help="print per-query rank changes between two stored stages and exit (runs nothing)")
    ap.add_argument("--label", default="", help="free-text label stored in the JSON")
    ap.add_argument("--query-instruction", default="",
                    help="also run every stage with this prefix on the embedded query (stages '+qi')")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--vec-cache-dir", default=None,
                    help="per-model text-hash vector cache shared across corpora "
                         "(default <AISCI_DATA_DIR>/vec-cache; '' disables)")
    ap.add_argument("--no-sanity-pair", action="store_true",
                    help="skip the relevant>irrelevant cross-encoder check (wiring tests with untrained weights ONLY)")
    ap.add_argument("--stages", default="",
                    help="comma-separated subset of stages to run (default: all); for slow rerankers")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if args.diff:
        return print_diff(*args.diff)
    if not args.out:
        ap.error("--out is required")

    torch_version = None
    if os.environ.get("AISCI_EMBED") == "sentence" or os.environ.get("AISCI_RERANK", "none") != "none":
        import torch
        torch.set_num_threads(args.threads)
        torch_version = torch.__version__

    t0 = time.time()
    cop = Copilot(auto_index=False)
    info = assert_loaded(cop, sanity_pair=not args.no_sanity_pair)
    s = cop.settings
    # assert_loaded aborted unless a cross-encoder loaded whenever AISCI_RERANK != none
    info["sanity_pair_checked"] = s.rerank != "none" and not args.no_sanity_pair

    vec_cache = None
    cache_dir = Path(s.data_dir) / "vec-cache" if args.vec_cache_dir is None else args.vec_cache_dir
    if cache_dir and s.embed == "sentence":     # the stub is cheap and the store caches it
        # the file name keys on the model id; the fingerprint inside it catches a changed model
        tag = hashlib.sha1(f"{s.embed}|{s.embed_model}".encode()).hexdigest()[:12]
        vec_cache = Path(cache_dir) / f"vec-{tag}.npz"
    emb = MeasuredEmbedder(cop.embedder, vec_cache=vec_cache, batch_size=args.batch_size)
    cop.embedder = emb
    cop.store.embedder = emb                     # same identity attrs -> same store cache key
    noop = NoOpReranker()
    ce = MeasuredReranker(cop.reranker) if cop.reranker.name == "cross-encoder" else None
    ce_ta = MeasuredReranker(cop.reranker) if ce is not None else None     # title+abstract variant, timed apart

    t_index = time.time()
    n_papers = cop.index()
    index_seconds = time.time() - t_index
    by_key = {p.cite_key: p for p in cop.store.papers.values()}
    print(f"corpus: {n_papers} papers, {cop.store.size} chunks | {info} | index {index_seconds:.0f}s "
          f"(embedded {emb.embedded_chunks} chunks in {emb.embed_seconds:.0f}s, {emb.cache_hits} from cache, "
          f"{emb.dedup_in_call} in-call duplicates, {emb.cache_discarded} stale cache file(s) discarded)\n",
          flush=True)

    # Self-check for the eval-only variant: the script-side candidate step + rerank on CHUNK text
    # must reproduce the platform's own fused+ce ranking, query for query (else `-ta` compares
    # against something other than the platform).
    replication = None
    if ce is not None:
        ce_rep = MeasuredReranker(cop.reranker)
        cop.retriever.reranker = ce
        bad = []
        queries = [q for q, _, _ in PROBES] + [q for q, _ in DOMAIN_PROBES]
        for q in queries:
            plat = [h.paper.id for h in cop.retriever.retrieve(q, k_final=K, rcs=False)]
            mine = [p.id for p in script_rerank(cop, ce_rep, q, lambda h: h.chunk.text, unique=False)]
            if plat != mine:
                bad.append(q)
        check_reranker("the replication check", ce, ce_rep)
        if bad:
            raise Abort(f"script-side rerank does not reproduce the platform's fused+ce on {len(bad)} "
                        f"queries (first: {bad[0]!r}); fused+ce-ta would not be comparable")
        replication = {"queries": len(queries), "identical_rankings": len(queries)}
        ce.calls.clear()
        print(f"replication check: script-side chunk-text rerank == platform fused+ce on {len(queries)}/{len(queries)} queries",
              flush=True)

    results: dict = {}
    cand_stats: dict = {}
    variants = [("", "")] + ([("+qi", args.query_instruction)] if args.query_instruction else [])
    for suffix, prefix in variants:
        emb.query_prefix = prefix
        cs = cand_stats.setdefault(suffix or "base", {})
        fns = stage_fns(cop, ce, noop, ce_ta, cs)
        if args.stages:
            want = [x.strip() for x in args.stages.split(",") if x.strip()]
            unknown = [x for x in want if x not in fns]
            if unknown:
                raise Abort(f"--stages: unknown or unavailable stage(s) {unknown}; available: {list(fns)}")
            fns = {k: v for k, v in fns.items() if k in want}
        for name, (pf, df) in fns.items():
            t = time.time()
            n_calls = len(ce.calls) if ce else 0
            n_ta_calls = len(ce_ta.calls) if ce_ta else 0
            st = run_stage(cop, by_key, pf, df)
            st["seconds"] = round(time.time() - t, 2)
            check_ce_stage(name, ce, ce_ta, n_calls, n_ta_calls, len(PROBES) + len(DOMAIN_PROBES))
            st["summary"] = summarize(st)
            results[name + suffix] = st
            print(f"  stage {name + suffix:<16} {st['seconds']:>7.1f}s", flush=True)
    emb.query_prefix = ""
    cop.retriever.reranker = cop.reranker

    print()
    print_table(results)

    def latency(m):
        if m is None or not m.calls:
            return None
        secs = [c[1] for c in m.calls]; cands = [c[0] for c in m.calls]
        return {"calls": len(secs), "candidates_mean": round(float(np.mean(cands)), 1),
                "candidates_min": int(min(cands)), "candidates_max": int(max(cands)),
                "seconds_mean": round(float(np.mean(secs)), 3), "seconds_median": round(float(np.median(secs)), 3),
                "seconds_max": round(float(max(secs)), 3),
                "ms_per_candidate": round(1000 * float(sum(secs)) / max(sum(cands), 1), 1)}
    rer, rer_ta = latency(ce), latency(ce_ta)
    if rer:
        print(f"\nreranker latency (chunk text, platform path): {rer}")
    if rer_ta:
        print(f"reranker latency (title+abstract, one text per distinct paper): {rer_ta}")
    if cand_stats:
        print(f"fused candidates: {cand_stats}")
    thr = None
    if emb.embedded_chunks:
        thr = {"chunks_embedded": emb.embedded_chunks, "seconds": round(emb.embed_seconds, 1),
               "chunks_per_second": round(emb.embedded_chunks / max(emb.embed_seconds, 1e-9), 1),
               "from_text_cache": emb.cache_hits, "dedup_in_call": emb.dedup_in_call,
               "cache_files_discarded": emb.cache_discarded, "batch_size": args.batch_size}
        print(f"embedding throughput: {thr}")
    peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0)
    print(f"peak RSS: {peak_mb:.0f} MB | total {time.time() - t0:.0f}s")

    out = {
        "label": args.label, "config": info, "settings_summary": s.summary(),
        "corpus": {"path": str(s.corpus_path), "papers": n_papers, "chunks": cop.store.size},
        "k": K, "query_instruction": args.query_instruction, "stages_requested": args.stages or "all",
        "landmarks_missing_from_corpus": sorted({e for _, e, _ in PROBES if e not in by_key}),
        "index_seconds": round(index_seconds, 1), "embedding": thr, "reranker_latency": rer,
        "reranker_latency_title_abstract": rer_ta, "fused_candidate_stats": cand_stats,
        "replication_check": replication,
        "peak_rss_mb": peak_mb, "threads": args.threads, "torch": torch_version,
        "stages": results,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
