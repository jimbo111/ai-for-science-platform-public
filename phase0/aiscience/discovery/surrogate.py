"""Generalizing surrogate (Phase 1.2) — a GP `Belief` that predicts UNSEEN candidates.

`SimpleBelief` models each candidate independently: testing A says nothing about B.
`GPBelief` instead fits a Gaussian process over candidate *features*, so it predicts
mean±std for any candidate from its features — including ones never tested. That's
what turns "rank a list" into "guided search": proposed candidates get a predicted
value before any expensive evaluation, and uncertainty is high in unexplored feature
regions (proper active learning).

It satisfies the same `Belief` Protocol (predict/update/most_informative_next/
confident_enough), so it drops into the loop with no caller changes — exactly the
swap `reasoning/belief.py` was written to allow.

Kernel: Tanimoto (scale-free, natural for fingerprints and hashed counts). Numpy-only
(keyless/offline); a production build can swap in BoTorch/GPyTorch or a Bayesian GNN.
"""
from __future__ import annotations

import logging
import math
import zlib
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..reasoning.belief import Estimate, lead_is_confident

log = logging.getLogger(__name__)

# Replicate noise is estimated from within-group scatter only once there are at least this many
# replicate degrees of freedom (sum over groups of size-1); below it the fixed `noise` prior is used.
_MIN_NOISE_DOF = 5


def _tanimoto_ratio(ab, den):
    """Tanimoto ratio ab / (aa + bb - ab), defined for all-zero feature rows.

    den is 0 only when both rows are all-zero (e.g. MorganFeaturizer on an empty or unparseable
    SMILES). Two such rows are the same point to the featurizer, so their similarity is 1, not 0:
    with 0, k(x, x) = 0 and the candidate could never be learned (it kept its prior 0.5 +/- 0.5 and
    could win on it). One zero row against a non-zero row keeps ab = 0, so similarity 0. Where
    den > 0 the value is exactly the old ab / (den + 1e-9)."""
    return np.where(den > 0, ab / (den + 1e-9), 1.0)


# scipy is optional (not a declared dependency, not installed in CI). Probe it once here: a failed
# import is not cached by Python, so probing inside _kinv_from_chol re-searched sys.path every fit.
try:
    from scipy.linalg import cho_solve as _cho_solve
except Exception:
    _cho_solve = None


def _kinv_from_chol(L):
    """K⁻¹ from its Cholesky factor L (K = L·Lᵀ); used once per fit by GPBelief and BoundaryGP.

    Without scipy (CI, the default install) the numpy branch runs: invert L with np.linalg.inv (a
    general LU, O(m³)) and form K⁻¹ = L⁻ᵀL⁻¹ with one gemm. If scipy is importable, cho_solve against
    the identity is used instead, falling back to numpy if it raises. Either way the result is the
    full dense K⁻¹ (no triangular factor is kept)."""
    if _cho_solve is not None:
        try:
            return _cho_solve((L, True), np.eye(L.shape[0]), check_finite=False)
        except Exception:
            pass
    Linv = np.linalg.inv(L)
    return Linv.T @ Linv


class Featurizer(Protocol):
    name: str
    dim: int
    def featurize(self, candidate: str) -> np.ndarray: ...


class HashFeaturizer:
    """Generic, keyless: character n-grams hashed with crc32 -> fixed-dim count vector.
    (simulator._features uses its own hash on purpose: it defines the stub test landscape.)"""
    name = "hash"

    def __init__(self, dim: int = 256, ngram: int = 3):
        self.dim = dim
        self.n = ngram

    def featurize(self, candidate: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        s = candidate or ""
        for i in range(max(0, len(s) - self.n + 1) or 1):
            g = s[i:i + self.n] or s
            # crc32 mixes every bit of the n-gram before the modulus. The old linear polynomial
            # (h*131 + ord) kept only its low bits mod dim, so e.g. 'c060' and 'c200' got identical
            # rows (640 of the 1000 names c000..c999 shared a row with another name) and the GP
            # treated distinct candidates as one point.
            h = zlib.crc32(g.encode("utf-8"))
            v[h % self.dim] += 1.0
        return v


class MorganFeaturizer:
    """Chemistry (optional RDKit): SMILES -> Morgan/ECFP fingerprint bit vector."""
    name = "morgan"

    def __init__(self, dim: int = 1024, radius: int = 2):
        self.dim = dim
        self.radius = radius
        self._gen = None                  # rdFingerprintGenerator, built on first use

    def featurize(self, candidate: str) -> np.ndarray:
        from rdkit import Chem            # lazy
        v = np.zeros(self.dim, dtype=np.float32)
        m = Chem.MolFromSmiles(candidate)
        if m is None:
            return v                      # unparseable -> all-zero row (see _tanimoto_ratio)
        if self._gen is None:
            # the generator API replaces the deprecated AllChem.GetMorganFingerprintAsBitVect,
            # which logged a deprecation line per molecule; same bits for the same radius/size
            from rdkit.Chem import rdFingerprintGenerator
            self._gen = rdFingerprintGenerator.GetMorganGenerator(radius=self.radius, fpSize=self.dim)
        fp = self._gen.GetFingerprint(m)
        for b in fp.GetOnBits():
            v[b] = 1.0
        return v


def _confident_from(cands, means, stds, counts, *, margin: float, max_std: float) -> bool:
    """confident_enough's rule over already-predicted tested candidates (parallel lists).

    Picks the leader and runner-up by mean (ties keep the first in `cands` order, as a stable
    descending sort does) and applies `belief.lead_is_confident`, which also weighs the
    runner-up's std. An early-stop heuristic, not the A2 gate."""
    if not cands:
        return False
    order = sorted(range(len(cands)), key=lambda i: means[i], reverse=True)
    est = [Estimate(means[i], stds[i], counts[i]) for i in order[:2]]
    return lead_is_confident(est[0], est[1] if len(est) > 1 else None,
                             margin=margin, max_std=max_std)


@dataclass
class GPBelief:
    """Gaussian-process belief over featurized candidates (Tanimoto kernel).

    Observation noise: `noise` is a prior. Once the observations hold at least 5 replicate degrees
    of freedom (repeated measurements of the same feature row), _fit replaces it with the pooled
    within-replicate standard deviation (floored at 0.01) and records it in `fit_noise`; `noise`
    itself is never changed. The posterior std at a tested point scales with that noise, so
    confident_enough's max_std is only meaningful relative to the estimated noise.

    `fit_jitter_scale` is the factor the diagonal noise was multiplied by for the Cholesky factor
    to succeed (1.0 normally; 10, 100, ... if K was numerically singular, logged as a warning)."""
    generalizes = True                 # predicts UNSEEN candidates from features (enables screening)
    featurizer: Featurizer
    exploration: float = 1.0
    noise: float = 0.08                # prior observation-noise std (see class docstring)
    signal_var: float = 0.25          # kernel amplitude == prior variance (prior std = 0.5)
    prior_mean: float = 0.5
    _counts: dict = field(default_factory=dict)   # candidate -> observations (n), incl. untested = 0
    _x: list = field(default_factory=list)
    _y: list = field(default_factory=list)
    _fcache: dict = field(default_factory=dict)
    _pcache: dict = field(default_factory=dict)   # candidate -> Estimate, valid for one fit epoch
    _dirty: bool = False
    _L: object = None
    _alpha: object = None
    _Kinv: object = None
    _X: object = None
    fit_noise: float = field(default=None, init=False)       # noise std the last fit used
    fit_jitter_scale: float = field(default=1.0, init=False)  # diagonal escalation of the last fit
    _jitter_warned: bool = field(default=False, init=False)

    def _feat(self, c: str) -> np.ndarray:
        f = self._fcache.get(c)
        if f is None:
            f = self.featurizer.featurize(c)
            self._fcache[c] = f
        return f

    def register(self, candidate: str, *, prior_mean: float = 0.0, prior_std: float = 1.0) -> None:
        self._counts.setdefault(candidate, 0)
        self._feat(candidate)

    def update(self, candidate: str, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            return                                  # reject a poisoned (NaN/inf) observation —
                                                    # a single NaN row would corrupt the GP solve
        self._counts[candidate] = self._counts.get(candidate, 0) + 1
        self._x.append(self._feat(candidate))
        self._y.append(value)
        self._dirty = True
        self._pcache.clear()

    def _tanimoto(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Extended (real-valued/count) Tanimoto kernel MATRIX between row-sets A and B, scaled by the
        signal_var amplitude — so k(x,x)=signal_var, the prior variance (see _kvec for the query row)."""
        ab = A @ B.T
        aa = (A * A).sum(1)[:, None]
        bb = (B * B).sum(1)[None, :]
        return self.signal_var * _tanimoto_ratio(ab, aa + bb - ab)

    def _kvec(self, x: np.ndarray) -> np.ndarray:
        """Kernel vector between the FIXED training set self._X and a single query feature x ((1,d)),
        reusing the cached training norms self._aa instead of recomputing (X*X).sum(1) per call.
        Used by the per-candidate predict()/predict_mean() path; whole-pool ranking (acquisition,
        confident_enough) goes through predict_batch."""
        ab = (self._X @ x.T)[:, 0]
        bb = float((x * x).sum())
        return self.signal_var * _tanimoto_ratio(ab, self._aa + bb - ab)

    def _fit(self) -> None:
        Xall = np.asarray(self._x, dtype=np.float32)
        yall = np.asarray(self._y, dtype=np.float64)
        # Aggregate identical feature rows into GP sufficient statistics: g observations of the same
        # candidate (identical features) with iid noise τ² are exactly equivalent to one observation
        # at their mean with noise τ²/g. With replicates>1 and candidates re-tested across rounds the
        # training set is heavily duplicated (e.g. 420 rows for 140 distinct candidates), so this
        # shrinks the m×m kernel + Cholesky + solves from #observations to #DISTINCT candidates — the
        # O(m³) GP bottleneck, ~(dup-ratio)³ fewer flops — and is posterior-identical.
        # No duplicates -> len(groups)==len(yall) -> a no-op keeping the raw rows and scalar noise.
        groups: dict[bytes, list[int]] = {}
        for i in range(len(yall)):
            groups.setdefault(Xall[i].tobytes(), []).append(i)
        if len(groups) == len(yall):
            self._X, ybar = Xall, yall
            gsz = np.ones(len(yall), dtype=np.float64)
        else:
            members = list(groups.values())
            self._X = Xall[[g[0] for g in members]]
            ybar = np.array([yall[g].mean() for g in members], dtype=np.float64)
            gsz = np.array([len(g) for g in members], dtype=np.float64)
        self._aa = (self._X * self._X).sum(1)             # cached training-row norms (predict hot path)
        K0 = self._tanimoto(self._X, self._X)
        # Observation noise τ²: the pooled within-replicate variance once there are enough replicate
        # degrees of freedom, else the fixed `noise` prior. A fixed τ made the posterior std at a
        # tested point a function of the replicate count alone (0.079 after one observation whatever
        # the oracle's real scatter), so the reported mean±std and confident_enough carried no
        # information about it. No replicates -> dof 0 -> the prior, exactly as before.
        dof = sum(len(g) - 1 for g in groups.values())
        if dof >= _MIN_NOISE_DOF:
            ss = sum(float(((yall[g] - yall[g].mean()) ** 2).sum()) for g in groups.values())
            tau2 = max(ss / dof, 1e-4)
        else:
            tau2 = self.noise ** 2
        self.fit_noise = math.sqrt(tau2)
        # per-group observation noise τ²/g keeps K positive-definite; a group of size 1 gives the
        # scalar τ² exactly. Escalate ×10 if Cholesky still fails (numerical safety under
        # near-duplicate DISTINCT rows); after 6 failures raise rather than fit a different model.
        jitter = (tau2 + 1e-6) / gsz                      # vector; uniform when there are no groups
        scale = 1.0
        for _ in range(6):
            try:
                self._L = np.linalg.cholesky(K0 + np.diag(jitter))
                break
            except np.linalg.LinAlgError:
                jitter = jitter * 10.0
                scale *= 10.0
        else:
            raise np.linalg.LinAlgError(
                f"GPBelief: kernel matrix not positive-definite even with noise x{scale:g}")
        self.fit_jitter_scale = scale
        if scale > 1.0 and not self._jitter_warned:
            self._jitter_warned = True
            log.warning("GPBelief: Cholesky needed the observation noise multiplied by %g "
                        "(near-singular kernel over %d rows); posterior is noisier than modelled",
                        scale, len(ybar))
        # K^{-1} is formed once per fit (dense, via _kinv_from_chol); predict()'s O(m^2) variance
        # matvec reuses it, and alpha = K^{-1}(y - prior) is one matvec off it.
        self._Kinv = _kinv_from_chol(self._L)
        self._alpha = self._Kinv @ (ybar - self.prior_mean)
        self._dirty = False
        self._pcache.clear()

    def _predict_uncached(self, candidate: str) -> Estimate:
        """The posterior solve itself — O(m^2) per call. `predict` memoizes it."""
        n = self._counts.get(candidate, 0)
        if not self._y:
            return Estimate(self.prior_mean, math.sqrt(self.signal_var), n)
        if self._dirty:
            self._fit()
        ks = self._kvec(self._feat(candidate)[None, :])       # (m,) — cached training norms
        mean = self.prior_mean + float(ks @ self._alpha)
        var = self.signal_var - float(ks @ (self._Kinv @ ks))  # O(m^2) matvec (== ks^T K^{-1} ks)
        return Estimate(mean, math.sqrt(max(var, 1e-9)), n)

    def predict(self, candidate: str) -> Estimate:
        # Whole-pool ranking goes through predict_batch and mean-only sorts through
        # predict_mean; predict() serves the per-candidate callers (UCB of one candidate,
        # the A2 gate's scalarised estimate, pruning checks, the final report), which ask
        # for the same candidates repeatedly. The posterior only changes on `update`, so
        # memoize per fit epoch (cleared by update/_fit).
        if self._dirty:
            self._fit()                                       # also clears the cache
        e = self._pcache.get(candidate)
        if e is None:
            e = self._predict_uncached(candidate)
            self._pcache[candidate] = e
        return e

    def predict_mean(self, candidate: str) -> float:
        """Posterior MEAN only — skips the variance matvec for sort sites that discard
        std. Same value as predict(c).mean."""
        if not self._y:
            return self.prior_mean
        if self._dirty:
            self._fit()
        e = self._pcache.get(candidate)
        if e is not None:
            return e.mean                                     # already solved this epoch
        ks = self._kvec(self._feat(candidate)[None, :])
        return self.prior_mean + float(ks @ self._alpha)

    def predict_batch(self, candidates: list[str]) -> tuple[list[float], list[float]]:
        """Posterior (means, stds) for MANY candidates in two matmuls instead of one O(m^2) solve per
        candidate. Whole-pool ranking (UCB / screening / most_informative_next) runs n of
        these; stacking the query features turns n gemv+matvec pairs into two gemms. Equal to calling
        predict() per candidate up to the matmul/einsum reduction order (Δmean ~1e-15, Δstd ~1e-14) —
        the UCB argsort is identical, so acquisition is unaffected."""
        if not candidates:
            return [], []
        if not self._y:
            m, s = self.prior_mean, math.sqrt(self.signal_var)
            return [m] * len(candidates), [s] * len(candidates)
        if self._dirty:
            self._fit()
        Xq = np.stack([self._feat(c) for c in candidates]).astype(np.float32)   # (n, d)
        ab = self._X @ Xq.T                                    # (m, n)
        bb = (Xq * Xq).sum(1)                                  # (n,)
        Ks = self.signal_var * _tanimoto_ratio(ab, self._aa[:, None] + bb[None, :] - ab)   # (m, n)
        means = self.prior_mean + Ks.T @ self._alpha           # (n,)
        var = self.signal_var - np.einsum("mn,mn->n", Ks, self._Kinv @ Ks)   # ks^T K^{-1} ks per column
        stds = np.sqrt(np.maximum(var, 1e-9))
        return means.tolist(), stds.tolist()

    def count(self, candidate: str) -> int:
        return self._counts.get(candidate, 0)

    def similarity(self, a: str, b: str) -> float:
        """Tanimoto feature similarity in [0,1] — the diversity signal for batch
        selection (q-acquisition). Scale-free (drops the signal_var amplitude)."""
        s = self._tanimoto(self._feat(a)[None, :], self._feat(b)[None, :])[0, 0]
        return float(s / self.signal_var) if self.signal_var else 0.0

    def most_informative_next(self, *, pool=None, exclude=()):
        """Highest-UCB candidate (mean + exploration*std): an uncertain candidate
        outranks a confidently-known one of equal mean. `pool` restricts the
        ranking to the caller's live candidates — the belief keeps every key it
        was ever asked about, including ones the loop has since pruned; `exclude`
        skips blacklisted (dead) candidates."""
        cands = [c for c in (self._counts if pool is None else pool) if c not in exclude]
        if not cands:
            return None
        means, stds = self.predict_batch(cands)                 # one batched pass over the pool
        best, best_ucb = None, -math.inf
        for c, m, s in zip(cands, means, stds):
            ucb = m + self.exploration * s
            if ucb > best_ucb:
                best, best_ucb = c, ucb
        return best

    def confident_enough(self, *, margin: float = 0.1, max_std: float = 0.2) -> bool:
        # Declare confidence only about tested candidates, never about an untested
        # proposal whose GP posterior std happens to be small. One batched
        # prediction over the tested set instead of one O(m^2) predict per candidate.
        tested = [c for c in self._counts if self._counts[c] > 0]
        if not tested:
            return False
        means, stds = self.predict_batch(tested)
        return _confident_from(tested, means, stds, [self._counts[c] for c in tested],
                               margin=margin, max_std=max_std)


@dataclass
class EnsembleGPBelief:
    """Query-by-committee ensemble of GPs (GNoME's ensemble-disagreement acquisition, made keyless).

    Fits the SAME observations with several GPs, each under its own featurizer (different hash
    n-gram sizes/dims, or Morgan radii/sizes for chemistry). predict() returns the mixture moments
        mean = mean_i(μ_i),   std = sqrt( mean_i(σ_i²) + var_i(μ_i) ),
    i.e. the members' average latent-function posterior variance plus their disagreement. Both
    terms are epistemic (each member's σ_i is the GP posterior of the latent function, not
    observation noise). The ensemble variance is at least the members' mean variance, but the
    ensemble std is NOT guaranteed to exceed a single default GPBelief's: the members' own stds
    differ from that GP's, and in practice the ensemble is often the less uncertain of the two.
    Satisfies the Belief Protocol (AISCI_SURROGATE=ensemble). count() and similarity() read
    member 0 only."""
    generalizes = True
    members: list                       # list[GPBelief], each with a distinct featurizer
    exploration: float = 1.0

    def _c0(self):
        return self.members[0]

    def register(self, candidate: str, *, prior_mean: float = 0.0, prior_std: float = 1.0) -> None:
        for m in self.members:
            m.register(candidate, prior_mean=prior_mean, prior_std=prior_std)

    def update(self, candidate: str, value: float) -> None:
        for m in self.members:
            m.update(candidate, value)

    def predict(self, candidate: str) -> Estimate:
        mus, vs, n = [], [], 0
        for m in self.members:
            e = m.predict(candidate)
            mus.append(e.mean); vs.append(e.std ** 2); n = e.n
        mu = float(np.mean(mus))
        var = float(np.mean(vs) + np.var(mus))           # mean member variance + disagreement
        return Estimate(mu, math.sqrt(max(var, 1e-9)), n)

    def predict_mean(self, candidate: str) -> float:
        return float(np.mean([m.predict_mean(candidate) for m in self.members]))

    def predict_batch(self, candidates: list[str]) -> tuple[list[float], list[float]]:
        if not candidates:
            return [], []
        # one predict_batch per member (each is the O(m^2*n) variance pass) — reused for both the
        # mean stack and the variance stack, not called twice (would double the acquisition cost).
        pb = [m.predict_batch(candidates) for m in self.members]
        mus = np.stack([np.asarray(mm) for mm, _ in pb])       # (M, n)
        vs = np.stack([np.asarray(ss) ** 2 for _, ss in pb])   # (M, n)
        mu = mus.mean(0)
        var = vs.mean(0) + mus.var(0)                          # mean member variance + disagreement
        return mu.tolist(), np.sqrt(np.maximum(var, 1e-9)).tolist()

    def count(self, candidate: str) -> int:
        return self._c0().count(candidate)

    def similarity(self, a: str, b: str) -> float:
        return self._c0().similarity(a, b)               # member 0's featurizer only (members differ)

    def most_informative_next(self, *, pool=None, exclude=()):
        cands = [c for c in (self._c0()._counts if pool is None else pool) if c not in exclude]
        if not cands:
            return None
        means, stds = self.predict_batch(cands)
        best, best_ucb = None, -math.inf
        for c, mn, sd in zip(cands, means, stds):
            ucb = mn + self.exploration * sd
            if ucb > best_ucb:
                best, best_ucb = c, ucb
        return best

    def confident_enough(self, *, margin: float = 0.1, max_std: float = 0.2) -> bool:
        counts = self._c0()._counts
        tested = [c for c in counts if counts[c] > 0]
        if not tested:
            return False
        means, stds = self.predict_batch(tested)          # one batched pass, as in GPBelief
        return _confident_from(tested, means, stds, [counts[c] for c in tested],
                               margin=margin, max_std=max_std)


def _has_rdkit() -> bool:
    try:
        import rdkit  # noqa: F401
        return True
    except Exception:
        return False


def _ensemble_featurizers(chem: bool) -> list:
    """Decorrelated featurizers for the committee — different bases so members disagree off-support.
    Distinct n-gram sizes + dims for the generic hasher; distinct Morgan radius/dims for chemistry."""
    if chem:
        return [MorganFeaturizer(dim=1024, radius=2), MorganFeaturizer(dim=2048, radius=3),
                HashFeaturizer(dim=256, ngram=3)]
    return [HashFeaturizer(dim=256, ngram=3), HashFeaturizer(dim=512, ngram=4),
            HashFeaturizer(dim=128, ngram=2)]


_SURROGATES = ("independent", "gp", "ensemble")


def build_belief_factory(settings, simulator, *, exploration: float = 1.0):
    """Return a zero-arg factory producing a fresh Belief per discovery run.

    `settings.surrogate` (default 'independent' when absent) must be one of independent|gp|ensemble;
    anything else raises ValueError instead of silently running SimpleBelief. `exploration` is the
    UCB weight given to every belief built (and to each ensemble member)."""
    from ..reasoning.belief import SimpleBelief
    surrogate = getattr(settings, "surrogate", "independent")
    if surrogate not in _SURROGATES:
        raise ValueError(f"unknown surrogate {surrogate!r}; expected independent|gp|ensemble")
    chem = getattr(simulator, "domain", "") == "chemistry" and _has_rdkit()
    if surrogate == "ensemble":
        return lambda: EnsembleGPBelief(
            members=[GPBelief(f, exploration=exploration) for f in _ensemble_featurizers(chem)],
            exploration=exploration)
    if surrogate == "gp":
        feat = MorganFeaturizer() if chem else HashFeaturizer()
        return lambda: GPBelief(feat, exploration=exploration)
    return lambda: SimpleBelief(exploration=exploration)
