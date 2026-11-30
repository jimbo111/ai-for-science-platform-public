"""A small RBF Gaussian process over LWE configs so the crack/safe boundary GENERALIZES.

The base boundary mapper models each config with an independent Beta posterior — it learns nothing
about a config until it tests it. This GP fits a smooth surface over (dimension n, Hamming weight h)
and predicts the crack rate + uncertainty at ANY config, tested or not. That (a) lets acquisition
skip configs it can already predict confidently (fewer expensive attack runs) and (b) yields a smooth
boundary you can read off at untested (n, h).

numpy-only (CI installs no scikit-learn), RBF kernel over standardized (n, h) features, fixed
hyperparameters — matching how `surrogate.py` hand-rolls its GP; reuses its `_kinv_from_chol`. Other
config parameters (q, secret, beta) are not features: configs that differ only in them share a point.

Each config enters with its Beta posterior mean as the target and its Beta posterior variance as that
row's noise, so a config's predictive std shrinks as it is retested (a fixed noise term kept the std
of a 144-trial config at 0.143 and let gp-mode straddle spend 70% of a budget on it). A feature with
zero spread (e.g. a pool with a single n) is left unscaled rather than divided by ~0.

Limit: a GP fit on a few noisy toy measurements is an interpolating heuristic; its std is not
calibrated by anything. Its predictions are a screen and the expensive attack remains the oracle.
boundary.conformalize_boundary calibrates the simulator's cheap proxy (`true_value`), not this GP.
"""
from __future__ import annotations

import math

import numpy as np

from .lwe import parse_config
from .surrogate import _kinv_from_chol


def _rbf(A: np.ndarray, B: np.ndarray, ell: float, var: float) -> np.ndarray:
    """Squared-exponential kernel matrix between row-sets A (n×d) and B (m×d)."""
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return var * np.exp(-0.5 * d2 / (ell * ell))


class BoundaryGP:
    """RBF GP regression: config (n, h) -> crack rate in [0,1] with uncertainty.

    `noise` is the default per-row observation noise VARIANCE, used when fit() gets no noise_var."""

    def __init__(self, *, length_scale: float = 1.0, signal_var: float = 0.25, noise: float = 0.05):
        self.ell = length_scale
        self.var = signal_var
        self.noise = noise
        self._fitted = False

    def fit(self, feats_raw: np.ndarray, y: np.ndarray, noise_var=None) -> "BoundaryGP":
        """feats_raw: (m, d) raw features (e.g. [n, h]); y: (m,) observed rates; noise_var: optional
        (m,) per-row observation noise variance (default: `self.noise` for every row)."""
        feats_raw = np.asarray(feats_raw, dtype=float)
        y = np.asarray(y, dtype=float)
        m = len(feats_raw)
        self._mu_f = feats_raw.mean(0)
        sd = feats_raw.std(0)
        # standardize so length_scale~1 is sensible; a constant feature stays in raw units (dividing
        # by ~1e-9 put every other value of it ~1e9 units away, so prediction there was the prior).
        self._sd_f = np.where(sd > 0, sd, 1.0)
        X = (feats_raw - self._mu_f) / self._sd_f
        self._X = X
        self._ymu = float(y.mean())
        nv = np.full(m, float(self.noise)) if noise_var is None else np.asarray(noise_var, dtype=float)
        if nv.shape != (m,):
            raise ValueError(f"noise_var must have shape ({m},), got {nv.shape}")
        K = _rbf(X, X, self.ell, self.var) + np.diag(nv + 1e-8)
        self._L = np.linalg.cholesky(K)
        # Precompute K^{-1} once, as surrogate.py does, so predict's variance is an O(m^2) product
        # instead of a solve per call.
        self._Kinv = _kinv_from_chol(self._L)
        self._alpha = self._Kinv @ (y - self._ymu).reshape(-1, 1)
        self._fitted = True
        return self

    def predict(self, n: float, h: float) -> tuple[float, float]:
        """Predicted (crack rate clipped to [0,1], std) at config (n, h)."""
        if not self._fitted:
            raise RuntimeError("BoundaryGP.predict before fit")
        x = (np.array([[float(n), float(h)]]) - self._mu_f) / self._sd_f
        k = _rbf(x, self._X, self.ell, self.var)         # (1, m)
        mean = self._ymu + (k @ self._alpha).item()
        var = self.var - (k @ (self._Kinv @ k.T)).item()  # O(m^2) matvec off the precomputed K^{-1}
        std = math.sqrt(max(var, 1e-9))
        return min(1.0, max(0.0, mean)), std

    def predict_many(self, feats) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised predict over a (q, 2) array of raw (n, h): one kernel block and one K^{-1}
        product instead of q calls. Returns (means clipped to [0,1], stds)."""
        if not self._fitted:
            raise RuntimeError("BoundaryGP.predict before fit")
        Xq = (np.asarray(feats, dtype=float).reshape(-1, self._X.shape[1]) - self._mu_f) / self._sd_f
        k = _rbf(Xq, self._X, self.ell, self.var)        # (q, m)
        means = self._ymu + (k @ self._alpha).ravel()
        var = self.var - np.einsum("ij,ij->i", k @ self._Kinv, k)
        return np.clip(means, 0.0, 1.0), np.sqrt(np.maximum(var, 1e-9))


def fit_boundary_gp(stats, *, min_trials: int = 1, **gp_kwargs) -> BoundaryGP | None:
    """Fit a BoundaryGP from ConfigStats: target = the Beta posterior mean, per-row noise variance =
    the Beta posterior variance (ConfigStat.std**2), so a 150-trial config weighs far more than a
    2-trial one. Returns None with < 3 points (a GP needs a few anchors to interpolate)."""
    rows = []
    for st in stats:
        cfg = parse_config(st.candidate)
        if cfg is not None and st.trials >= max(1, min_trials):
            rows.append((cfg["n"], cfg["h"], st.mean, st.std ** 2))
    if len(rows) < 3:
        return None
    feats = np.array([[n, h] for n, h, _, _ in rows], dtype=float)
    y = np.array([r[2] for r in rows], dtype=float)
    nv = np.array([r[3] for r in rows], dtype=float)
    return BoundaryGP(**gp_kwargs).fit(feats, y, noise_var=nv)
