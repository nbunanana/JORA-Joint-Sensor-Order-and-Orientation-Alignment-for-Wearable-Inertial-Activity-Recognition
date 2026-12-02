"""Classical Random-Forest baseline with hand-crafted window features.

Feature set per window (task spec: mean / variance / extrema / frequency /
correlation):
    mean, std, var, min, max, range, median, iqr, rms, mean_abs,
    skewness, kurtosis, zero-crossing-rate, energy,
    dominant frequency, spectral centroid, spectral entropy
  + pairwise inter-channel correlation (upper triangle).

NOTE: the WHAR Arena reference uses ``tsfresh.MinimalFCParameters`` on every
window.  ``tsfresh`` is not installed in this environment, so a hand-crafted set
(superset of the tsfresh-minimal statistics) is used instead; this is one of the
documented deviations in runs/BASELINE_REPORT.md.  The RandomForestClassifier
hyper-parameters are exactly the WHAR reference ones:
    n_estimators=100, random_state=42, n_jobs=-1, max_depth=8, min_samples_leaf=10
"""
from __future__ import annotations

import numpy as np


def _fft_features(x, eps=1e-12):
    # x: (N, C, T)
    F = np.fft.rfft(x, axis=-1)
    mag = np.abs(F)
    nfreq = mag.shape[-1]
    freqs = np.arange(nfreq)
    total = mag.sum(-1) + eps
    dom = mag.argmax(-1) / max(x.shape[-1], 1)
    centroid = (mag * freqs).sum(-1) / total / max(nfreq, 1)
    p = mag / total[..., None]
    ent = -(p * np.log(p + eps)).sum(-1) / np.log(nfreq + eps)
    return dom, centroid, ent


def extract_features(X, eps=1e-12):
    """X: (N, C, T) array -> (N, D) feature matrix (float32)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X = X[None]
    N, C, T = X.shape

    mean = X.mean(-1)
    std = X.std(-1)
    var = std ** 2
    mn = X.min(-1)
    mx = X.max(-1)
    rng = mx - mn
    med = np.median(X, axis=-1)
    q75 = np.percentile(X, 75, axis=-1)
    q25 = np.percentile(X, 25, axis=-1)
    iqr = q75 - q25
    rms = np.sqrt((X ** 2).mean(-1))
    mean_abs = np.abs(X).mean(-1)
    energy = (X ** 2).sum(-1)

    c = X - mean[..., None]
    s2 = (c ** 2).mean(-1) + eps
    s3 = (c ** 3).mean(-1)
    s4 = (c ** 4).mean(-1)
    skew = s3 / (s2 ** 1.5)
    kurt = s4 / (s2 ** 2) - 3.0

    zcr = ((X[:, :, 1:] * X[:, :, :-1]) < 0).mean(-1)
    dom, centroid, ent = _fft_features(X, eps)

    feats = [mean, std, var, mn, mx, rng, med, iqr, rms, mean_abs,
             skew, kurt, zcr, energy, dom, centroid, ent]   # each (N, C)

    # inter-channel correlation (upper triangle, flattened)
    if C > 1:
        cc = c / (std[..., None] + eps)
        corr = np.einsum("nct,ndt->ncd", cc, cc) / T
        iu = np.triu_indices(C, k=1)
        feats.append(corr[:, iu[0], iu[1]])                 # (N, C*(C-1)/2)

    F = np.concatenate([f.reshape(N, -1) for f in feats], axis=1)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class RandomForestHAR:
    """sklearn RandomForest over hand-crafted features; API: fit / predict / score."""

    name = "random_forest"

    def __init__(self, n_estimators=100, max_depth=8, min_samples_leaf=10,
                 random_state=42, n_jobs=-1):
        from sklearn.ensemble import RandomForestClassifier
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, random_state=random_state,
            n_jobs=n_jobs)

    def fit(self, X, y):
        self.clf.fit(extract_features(X), np.asarray(y))
        return self

    def predict(self, X):
        return self.clf.predict(extract_features(X))


def build_random_forest(**kwargs) -> RandomForestHAR:
    return RandomForestHAR(**kwargs)
