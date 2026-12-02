"""cmttta_probe2.py -- INDEPENDENT AUDIT / EXTENSION of `cmttta_probe.py`.

WHY THIS FILE EXISTS
--------------------
The first probe concluded "density is not better than A4" from three arms:
  * 7-dim Gaussian on [g, eigvalsh(Cov), log trace(Cov)]
  * 9-dim Gaussian on [g, vech(Cov)]
  * equal-weight min-max fusion
with the TRUE BLOCK ORDER FIXED.  This file tests whether that conclusion is
an artefact of (a) a density model that cannot represent the CM-TTA claim,
(b) testing only half of G_exact, (c) pooled-vs-sequential scoring, or
(d) lack of power.

ARMS
----
Within-block (48 signed axis permutations), block order either fixed (oracle
Tb) or decoded by the SAME scoring function (approximate full G_exact):
  A4        : deep3.axis_scores (deployed baseline, two moments)
  G7        : Gaussian on [g, eigvalsh(C), logtr(C)]        (probe v1 primary)
  G9raw     : Gaussian on [g, vech(C)]                      (probe v1 sensitivity)
  G9sa      : Gaussian on [g, vech(C)] after scalar domain alignment
  M11       : Gaussian MIXTURE on [unit(g), log|g|, logtr(C), vech(shape C)]
              -- a flexible density over the ORIENTATION-CARRYING coordinates;
              K selected by BIC; optional scalar calibration of log|g|/logtr
  K11       : Gaussian KDE on the same 11-dim features (Scott bandwidth)
  W         : parametric density: Gaussian on g x Wishart on shape(C)
  FUSE_*    : A4 + M11 (min-max / z-score / rank), plus an oracle lambda sweep

G_exact (full) is approximated as:
    p(g_1..g_M | target) propto prod_t [ sum_{sigma} prior(sigma) prod_t p(x_t | P_{sigma(t), pi_t}) ]
The within-block 48 are marginalised per block (uniform prior) and the M!
block orders are enumerated exactly (M <= 7 -> 5040).  This is exact under
block independence; it is the natural tractable approximation of M! * 48^M.

CONVENTIONS
-----------
axis_scores uses (P u_s ~ u_t), so P = SP48[k] maps source -> target.  A target
window feature f_t must be inverse-transformed with P^T before evaluating the
SOURCE density:  p(f_t | P) = p_S(P^T f_t).  We verify this with a synthetic
non-Gaussian test, including the deliberately flipped direction as a control.

All numbers are produced by actually running this file; no hand-entered values.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

HAR = os.environ["JORA_HAR_CODE"]
for _p in (os.path.join(HAR, "par"), os.path.join(HAR, "fair")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import fair_lib as FL           # noqa: E402  (also puts har sub-dirs on sys.path)
import deep3_lib as D3          # noqa: E402
import deep5_lib as D5          # noqa: E402
import par_lib as PAR           # noqa: E402

from sklearn.mixture import GaussianMixture      # noqa: E402
from scipy.stats import t as tdist, norm        # noqa: E402

LIB9 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi", "xd_UCI_HAR_multi",
        "xd_WISDM_multi", "xd_RealWorld_multi", "xd_Opportunity_multi",
        "xd_HHAR", "xd_Capture24")
TRI = np.triu_indices(3)
N48 = len(D3.SP48)
assert N48 == 48
PERMS = {m: list(itertools.permutations(range(m))) for m in range(1, 8)}
SQ2PI = math.log(2.0 * math.pi)


# ======================================================================== #
# 0.  features
# ======================================================================== #
def block_window_feats(Xraw, M):
    """(n,C,T) -> per-window block DC g (n,M,3) and covariance C (n,M,3,3)."""
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    assert C == 3 * M
    g = X.mean(axis=2).reshape(n, M, 3)
    Cov = np.empty((n, M, 3, 3), np.float64)
    for m in range(M):
        Y = X[:, 3 * m:3 * m + 3, :]
        Y = Y - Y.mean(axis=2, keepdims=True)
        Cov[:, m] = np.einsum("nat,nbt->nab", Y, Y) / T
    return g, Cov


def feat_g7(g, C):
    ev = np.linalg.eigvalsh(C)
    le = np.log(np.maximum(np.trace(C, axis1=1, axis2=2), 1e-12))[:, None]
    return np.nan_to_num(np.concatenate([g, ev, le], axis=1), nan=0.0,
                         posinf=0.0, neginf=0.0)


def feat_g9(g, C):
    return np.nan_to_num(np.concatenate([g, C[:, TRI[0], TRI[1]]], axis=1),
                         nan=0.0, posinf=0.0, neginf=0.0)


def feat_m11(g, C):
    """[unit(g)(3), log|g|(1), logtr(C)(1), vech(shape C)(6)]."""
    nrm = np.linalg.norm(g, axis=1)
    u = g / np.maximum(nrm, 1e-12)[:, None]
    logn = np.log(np.maximum(nrm, 1e-12))[:, None]
    tr = np.maximum(np.trace(C, axis1=1, axis2=2), 1e-12)
    logtr = np.log(tr)[:, None]
    shape = C * (3.0 / tr)[:, None, None]
    vec = shape[:, TRI[0], TRI[1]]
    return np.nan_to_num(np.concatenate([u, logn, logtr, vec], axis=1),
                         nan=0.0, posinf=0.0, neginf=0.0)


def feat_s6(C):
    """vech of the trace-normalised covariance (pure 2nd-moment orientation)."""
    tr = np.maximum(np.trace(C, axis1=1, axis2=2), 1e-12)
    shape = C * (3.0 / tr)[:, None, None]
    return np.nan_to_num(shape[:, TRI[0], TRI[1]], nan=0.0,
                         posinf=0.0, neginf=0.0)


def vech_to_mat(v):
    n = len(v)
    M = np.zeros((n, 3, 3), np.float64)
    M[:, 0, 0] = v[:, 0]
    M[:, 0, 1] = M[:, 1, 0] = v[:, 1]
    M[:, 0, 2] = M[:, 2, 0] = v[:, 2]
    M[:, 1, 1] = v[:, 3]
    M[:, 1, 2] = M[:, 2, 1] = v[:, 4]
    M[:, 2, 2] = v[:, 5]
    return M


# ---- hypothesis transforms (P maps source -> target; inverse is P^T) ----- #
def T_g7(F, P):
    out = F.copy()
    out[:, :3] = F[:, :3] @ P
    return out


def T_g9(F, P):
    out = F.copy()
    out[:, :3] = F[:, :3] @ P
    # inverse congruence: P^T C P  (third operand indices must be "cd")
    Cq = np.einsum("ab,nbc,cd->nad", P.T, vech_to_mat(F[:, 3:9]), P)
    out[:, 3:9] = Cq[:, TRI[0], TRI[1]]
    return out


def T_m11(F, P):
    out = F.copy()
    out[:, :3] = F[:, :3] @ P
    Cq = np.einsum("ab,nbc,cd->nad", P.T, vech_to_mat(F[:, 5:11]), P)
    out[:, 5:11] = Cq[:, TRI[0], TRI[1]]
    return out


def feat_s6_pair(g, C):
    return feat_s6(C)


def T_s6(F, P):
    Cq = np.einsum("ab,nbc,cd->nad", P.T, vech_to_mat(F), P)
    return Cq[:, TRI[0], TRI[1]]


# ======================================================================== #
# 1.  density models
# ======================================================================== #
class GaussModel:
    def __init__(self, jitter=1e-6):
        self.jitter = jitter

    def fit(self, F):
        self.mu = F.mean(0)
        S = np.cov(F.T, bias=False)
        d = len(self.mu)
        S = S + self.jitter * max(float(np.trace(S)) / d, 1e-12) * np.eye(d)
        self.L = np.linalg.cholesky(S)
        self.d = d
        return self

    def logpdf(self, F):
        y = np.linalg.solve(self.L, (F - self.mu).T)
        return -0.5 * (self.d * SQ2PI + 2.0 * np.sum(np.log(np.diag(self.L)))
                       + np.sum(y * y, axis=0))


class GMMModel:
    """Diagonal-standardised Gaussian mixture; K chosen by BIC."""
    KS = (1, 2, 3, 5, 8)

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, F):
        self.mu = F.mean(0)
        self.sd = F.std(0) + 1e-9
        Z = (F - self.mu) / self.sd
        best = None
        bics = {}
        for K in self.KS:
            if len(Z) < 25 * K:
                continue
            gm = GaussianMixture(K, covariance_type="full", reg_covar=1e-4,
                                 max_iter=200, n_init=1, random_state=self.seed,
                                 init_params="kmeans")
            gm.fit(Z)
            b = float(gm.bic(Z))
            bics[K] = b
            if best is None or b < best[0]:
                best = (b, K, gm)
        if best is None:
            gm = GaussianMixture(1, covariance_type="full", reg_covar=1e-4,
                                 max_iter=200, n_init=1, random_state=self.seed)
            gm.fit(Z)
            best = (0.0, 1, gm)
        self.bic, self.K, self.gm = best
        self.bics = bics
        return self

    def logpdf(self, F):
        return self.gm.score_samples((F - self.mu) / self.sd)


class KDEModel:
    """Gaussian KDE with diagonal Scott bandwidth, vectorised over queries."""
    def __init__(self, ncenter=200, chunk=128):
        self.ncenter = ncenter
        self.chunk = chunk

    def fit(self, F):
        self.mu = F.mean(0)
        self.sd = F.std(0) + 1e-9
        Z = (F - self.mu) / self.sd
        n, d = Z.shape
        idx = np.unique(np.linspace(0, n - 1, min(self.ncenter, n)).astype(int))
        self.C = Z[idx]
        scott = len(Z) ** (-1.0 / (d + 4.0))
        self.h = np.maximum(Z.std(0), 1e-6) * scott
        self.d = d
        return self

    def logpdf(self, F):
        Z = (F - self.mu) / self.sd
        out = np.empty(len(Z), np.float64)
        const = -self.d * 0.5 * SQ2PI - np.sum(np.log(self.h)) - math.log(len(self.C))
        for i in range(0, len(Z), self.chunk):
            Q = Z[i:i + self.chunk]
            D = (Q[:, None, :] - self.C[None, :, :]) / self.h
            ll = -0.5 * np.sum(D * D, axis=2)
            mx = ll.max(axis=1, keepdims=True)
            out[i:i + self.chunk] = (mx[:, 0] + np.log(np.exp(ll - mx).sum(1))) + const
        return out


class WishartGauss:
    """Gaussian on g x Wishart on shape(C) (trace-normalised).

    log p = log N(g; mu, Sg) - 0.5*nu*tr(W^{-1} shape).
    The log-det term is invariant under P and the nu prefactor is a constant,
    so nu does not change the ranking; nu=12 is only a placeholder.
    """
    def __init__(self, nu=12.0, jitter=1e-6):
        self.nu = nu
        self.jitter = jitter

    def fit(self, g, shape):
        self.mug = g.mean(0)
        Sg = np.cov(g.T, bias=False) + self.jitter * np.eye(3)
        self.Lg = np.linalg.cholesky(Sg)
        self.W = shape.mean(0) + self.jitter * np.eye(3)
        self.Winv = np.linalg.inv(self.W)
        return self

    def logpdf(self, g, shape):
        y = np.linalg.solve(self.Lg, (g - self.mug).T)
        lg = -0.5 * (3 * SQ2PI + 2 * np.sum(np.log(np.diag(self.Lg)))
                     + np.sum(y * y, axis=0))
        tr = np.einsum("ab,nba->n", self.Winv, shape)
        return lg - 0.5 * self.nu * tr


# ======================================================================== #
# 2.  score tensors
# ======================================================================== #
def a4_cost_tensor(bs, bt, M):
    """Cost[t,s,k] = deep3.axis_scores(bs[s], bt[t])[k]."""
    E = np.empty((M, M, N48), np.float64)
    for t in range(M):
        for s in range(M):
            sc = D3.axis_scores(bs["g"][s], bs["Cov"][s],
                                bt["g"][t], bt["Cov"][t], 1.0, 1.0)
            for v, k, _eg, _ec in sc:
                E[t, s, k] = v
    return E


def density_cost_tensor(models, gt, Ct, M, feat_fn, trans_fn, n_eval,
                        cal=None):
    """Cost[t,s,k] = - mean_w log p_s(T_P f_w^t). Lower is better."""
    E = np.empty((M, M, N48), np.float64)
    for t in range(M):
        g = gt[:, t]
        C = Ct[:, t]
        if cal is not None and cal.get("g_scale") is not None:
            g = g * cal["g_scale"]
            C = C * cal["C_scale"]
        F0 = feat_fn(g, C)
        if cal is not None and cal.get("logn_shift") is not None:
            F0 = F0.copy()
            F0[:, 3] += cal["logn_shift"]
            F0[:, 4] += cal["logtr_shift"]
        if n_eval is not None and len(F0) > n_eval:
            idx = np.unique(np.linspace(0, len(F0) - 1, n_eval).astype(int))
            F0 = F0[idx]
        Ft = [trans_fn(F0, P) for P in D3.SP48]
        for s in range(M):
            lp = np.array([models[s].logpdf(F) .mean() for F in Ft])
            E[t, s] = -lp
    return E


def w_cost_tensor(models, gt, Ct, M, n_eval, cal=None):
    E = np.empty((M, M, N48), np.float64)
    for t in range(M):
        g = gt[:, t]
        C = Ct[:, t]
        if cal is not None and cal.get("g_scale") is not None:
            g = g * cal["g_scale"]
            C = C * cal["C_scale"]
        if n_eval is not None and len(g) > n_eval:
            idx = np.unique(np.linspace(0, len(g) - 1, n_eval).astype(int))
            g = g[idx]
            C = C[idx]
        tr = np.maximum(np.trace(C, axis1=1, axis2=2), 1e-12)
        shape = C * (3.0 / tr)[:, None, None]
        gs = [g @ P for P in D3.SP48]
        ss = [np.einsum("ab,nbc,cd->nad", P.T, shape, P) for P in D3.SP48]
        for s in range(M):
            E[t, s] = -np.array([models[s].logpdf(gk, sk).mean()
                                 for gk, sk in zip(gs, ss)])
    return E


# ======================================================================== #
# 3.  block-order decode (exact enumeration over S_M)
# ======================================================================== #
def block_logcost(E, density=True):
    """(M,M) log-cost to MAXIMISE over block assignments."""
    if density:
        # log mean_k exp(-E)  (uniform prior over the 48 within-block configs)
        m = -E.min(axis=2, keepdims=True)
        return (m[:, :, 0] + np.log(np.exp(-E - m).mean(axis=2)))
    return -E.min(axis=2)


def best_assignment(L):
    M = L.shape[0]
    best, bp = -np.inf, None
    for p in PERMS[M]:
        v = sum(L[t, p[t]] for t in range(M))
        if v > best:
            best, bp = v, p
    return np.asarray(bp, np.int64)


def pi_of(k):
    return tuple(int(x) for x in D3.SP48_CLASS[k])


def full_k_of(pi, sg):
    return int(PAR.KTAB[(tuple(int(x) for x in pi), tuple(int(x) for x in sg))])


def eval_costs(E, bmap, pi_true, sg_true, M):
    """axis / full-k accuracy given a block map."""
    ax, fu = [], []
    for t in range(M):
        k = int(np.argmin(E[t, int(bmap[t])]))
        ax.append(int(pi_of(k) == tuple(pi_true[t])))
        fu.append(int(k == full_k_of(pi_true[t], sg_true[t])))
    return dict(axis=float(np.mean(ax)), full=float(np.mean(fu)),
                axis_all=int(all(ax)), full_all=int(all(fu)),
                axis_vec=[int(x) for x in ax], full_vec=[int(x) for x in fu])


# ======================================================================== #
# 4.  fusion variants
# ======================================================================== #
def _z(E):
    return (E - E.mean()) / (E.std() + 1e-12)


def _mm(E):
    lo, hi = float(E.min()), float(E.max())
    return (E - lo) / (hi - lo) if hi > lo else np.zeros_like(E)


def _rank(E):
    o = np.argsort(np.argsort(E))
    return o.astype(np.float64) / max(len(E) - 1, 1)


# ======================================================================== #
# 5.  per-cell probe
# ======================================================================== #
def process_cell(ds, fold, n_fit=1200, n_eval=1200, n_kde=200, seq_len=800,
                 verbose=True, cal_m11=True):
    t0 = time.perf_counter()
    cell = FL.make_cell(ds, fold, level="signed")
    M = int(cell["M"])
    Tb, pi_true, sg_true = PAR.truth_parts(cell)

    gs, Cs = block_window_feats(cell["Xref_raw"], M)
    gt, Ct = block_window_feats(cell["X_obs_raw"], M)
    bs = D5.block_moment_bundle(cell["Xref_raw"], M, kind="cov")
    bt = D5.block_moment_bundle(cell["X_obs_raw"], M, kind="cov")

    # ---- source fit subsample ------------------------------------------- #
    def sub(a, n):
        if len(a) <= n:
            return a
        idx = np.unique(np.linspace(0, len(a) - 1, n).astype(int))
        return a[idx]

    models = {}
    # G7 / G9raw: exact replication of probe v1 (all source windows)
    models["G7"] = [GaussModel().fit(feat_g7(gs[:, s], Cs[:, s]))
                    for s in range(M)]
    models["G9raw"] = [GaussModel().fit(feat_g9(gs[:, s], Cs[:, s]))
                       for s in range(M)]

    # scalar domain alignment (permutation-invariant, label-free)
    sg = float(np.median(np.linalg.norm(gt.reshape(-1, 3), axis=1))) / \
         max(float(np.median(np.linalg.norm(gs.reshape(-1, 3), axis=1))), 1e-12)
    sC = float(np.median(np.trace(Ct.reshape(-1, 3, 3), axis1=1, axis2=2))) / \
         max(float(np.median(np.trace(Cs.reshape(-1, 3, 3), axis1=1, axis2=2))), 1e-12)
    models["G9sa"] = [GaussModel().fit(feat_g9(gs[:, s], Cs[:, s]))
                      for s in range(M)]

    # M11 GMM (fit on a subsample of source windows)
    models["M11"] = []
    Ks = []
    for s in range(M):
        F = feat_m11(sub(gs[:, s], n_fit), sub(Cs[:, s], n_fit))
        m = GMMModel(seed=0).fit(F)
        models["M11"].append(m)
        Ks.append(m.K)

    # M9: GMM on the raw 9-dim moment vector (direct upgrade of G9raw)
    models["M9"] = []
    Ks9 = []
    for s in range(M):
        F = feat_g9(sub(gs[:, s], n_fit), sub(Cs[:, s], n_fit))
        m = GMMModel(seed=0).fit(F)
        models["M9"].append(m)
        Ks9.append(m.K)

    # S6: GMM on the trace-normalised covariance only (purist 2nd-moment
    # density; immune to the gravity term that can swamp the covariance)
    models["S6"] = []
    Ks6 = []
    for s in range(M):
        F = feat_s6(sub(Cs[:, s], n_fit))
        m = GMMModel(seed=0).fit(F)
        models["S6"].append(m)
        Ks6.append(m.K)

    # M11 without calibration (sensitivity)
    models["M11raw"] = models["M11"]

    # K11 KDE
    models["K11"] = []
    for s in range(M):
        F = feat_m11(sub(gs[:, s], n_fit), sub(Cs[:, s], n_fit))
        models["K11"].append(KDEModel(ncenter=n_kde).fit(F))

    # W: Gaussian g x Wishart shape
    models["W"] = []
    for s in range(M):
        gg = sub(gs[:, s], n_fit)
        cc = sub(Cs[:, s], n_fit)
        tr = np.maximum(np.trace(cc, axis1=1, axis2=2), 1e-12)
        models["W"].append(WishartGauss().fit(gg, cc * (3.0 / tr)[:, None, None]))

    # calibration for M11: shift log|g| and logtr by the median domain gap
    lg_s = np.log(np.maximum(np.linalg.norm(gs.reshape(-1, 3), axis=1), 1e-12))
    lg_t = np.log(np.maximum(np.linalg.norm(gt.reshape(-1, 3), axis=1), 1e-12))
    lt_s = np.log(np.maximum(np.trace(Cs.reshape(-1, 3, 3), axis1=1, axis2=2), 1e-12))
    lt_t = np.log(np.maximum(np.trace(Ct.reshape(-1, 3, 3), axis1=1, axis2=2), 1e-12))
    cal = dict(g_scale=sg, C_scale=sC,
               logn_shift=float(np.median(lg_s) - np.median(lg_t)),
               logtr_shift=float(np.median(lt_s) - np.median(lt_t)))
    cal_scale = dict(g_scale=sg, C_scale=sC)
    cal_shift = dict(g_scale=None, C_scale=None,
                     logn_shift=cal["logn_shift"],
                     logtr_shift=cal["logtr_shift"])

    # ---- cost tensors ---------------------------------------------------- #
    E = {}
    E["A4"] = a4_cost_tensor(bs, bt, M)
    E["G7"] = density_cost_tensor(models["G7"], gt, Ct, M, feat_g7, T_g7, None)
    E["G9raw"] = density_cost_tensor(models["G9raw"], gt, Ct, M, feat_g9, T_g9, None)
    E["G9sa"] = density_cost_tensor(models["G9sa"], gt, Ct, M, feat_g9, T_g9,
                                    None, cal=cal_scale)
    E["M11"] = density_cost_tensor(models["M11"], gt, Ct, M, feat_m11, T_m11,
                                   n_eval, cal=cal_shift if cal_m11 else None)
    E["M9"] = density_cost_tensor(models["M9"], gt, Ct, M, feat_g9, T_g9,
                                  n_eval, cal=cal_scale)
    E["S6"] = density_cost_tensor(models["S6"], gt, Ct, M, feat_s6_pair, T_s6,
                                  n_eval)
    E["M11raw"] = density_cost_tensor(models["M11raw"], gt, Ct, M, feat_m11,
                                      T_m11, n_eval, cal=None)
    E["K11"] = density_cost_tensor(models["K11"], gt, Ct, M, feat_m11, T_m11,
                                   n_kde, cal=cal_shift if cal_m11 else None)
    E["W"] = w_cost_tensor(models["W"], gt, Ct, M, None, cal=cal_scale)

    # ---- block order + end-to-end --------------------------------------- #
    block_res = {}
    for arm, dens in (("A4", False), ("M9", True), ("M11", True), ("S6", True),
                      ("K11", True), ("W", True), ("G9sa", True)):
        L = block_logcost(E[arm], density=dens)
        bm = best_assignment(L)
        block_res[arm] = dict(
            bmap=[int(x) for x in bm],
            frac=float(np.mean(bm == Tb)),
            exact=int(all(bm[t] == Tb[t] for t in range(M))),
            **eval_costs(E[arm], bm, pi_true, sg_true, M))

    # ---- within-block, true block order fixed ---------------------------- #
    within = {}
    for arm in E:
        within[arm] = eval_costs(E[arm], Tb, pi_true, sg_true, M)

    # ---- fusion ---------------------------------------------------------- #
    def fuse_scores(t, s):
        a = E["A4"][t, s]
        b = E["M11"][t, s]
        return dict(minmax=_mm(a) + _mm(b),
                    zscore=_z(a) + _z(b),
                    rank=_rank(a) + _rank(b))

    fuse = {}
    for name in ("minmax", "zscore", "rank"):
        Ef = np.empty_like(E["A4"])
        for t in range(M):
            for s in range(M):
                Ef[t, s] = fuse_scores(t, s)[name]
        fuse[name] = eval_costs(Ef, Tb, pi_true, sg_true, M)

    # oracle lambda sweep (upper bound; uses labels only to CHOOSE lambda)
    lam_grid = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
    lam_rows = []
    for lam in lam_grid:
        Ef = np.empty_like(E["A4"])
        for t in range(M):
            for s in range(M):
                Ef[t, s] = _z(E["A4"][t, s]) + lam * _z(E["M11"][t, s])
        r = eval_costs(Ef, Tb, pi_true, sg_true, M)
        lam_rows.append(dict(lam=lam, axis=r["axis"], full=r["full"]))

    # ---- sequential (prefix) curve -------------------------------------- #
    seq = {}
    n_seq = len(gt) if seq_len <= 0 else min(seq_len, len(gt))
    lens = [L for L in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 800, 1200,
                        1600, 2400, 3200, 4800, 6400, 9600, 12800)
            if L <= n_seq]
    if lens[-1] != n_seq:
        lens.append(n_seq)

    def seq_density(order):
        acc = np.zeros((M, len(lens)))
        for t in range(M):
            s = int(Tb[t])
            F0 = feat_m11(gt[order, t], Ct[order, t])
            if cal_m11:
                F0 = F0.copy()
                F0[:, 3] += cal["logn_shift"]
                F0[:, 4] += cal["logtr_shift"]
            LP = np.empty((len(F0), N48), np.float64)
            for k, P in enumerate(D3.SP48):
                LP[:, k] = models["M11"][s].logpdf(T_m11(F0, P))
            cs = np.cumsum(LP, axis=0)
            for j, L in enumerate(lens):
                k = int(np.argmax(cs[L - 1]))
                acc[t, j] = int(pi_of(k) == tuple(pi_true[t]))
        return acc.mean(axis=0)

    order = np.arange(n_seq)
    seq["density_temporal"] = dict(L=lens, acc=seq_density(order).tolist())
    rng = np.random.default_rng(7)
    seq["density_shuffled"] = dict(L=lens,
                                   acc=seq_density(rng.permutation(n_seq)).tolist())

    a4_acc = np.zeros((M, len(lens)))
    for t in range(M):
        s = int(Tb[t])
        for j, L in enumerate(lens):
            gg = gt[:L, t].mean(0)
            CC = Ct[:L, t].mean(0)
            sc = D3.axis_scores(gs[:, s].mean(0), Cs[:, s].mean(0), gg, CC, 1.0, 1.0)
            a4_acc[t, j] = int(pi_of(sc[0][1]) == tuple(pi_true[t]))
    seq["A4_prefix"] = dict(L=lens, acc=a4_acc.mean(axis=0).tolist())

    # ---- cell record ----------------------------------------------------- #
    row = dict(ds=ds, fold=int(fold), M=M,
               n_ref=int(len(gs)), n_qry=int(len(gt)),
               n_eval=int(min(n_eval, len(gt))), gmm_K=Ks, gmm_K9=Ks9, gmm_K6=Ks6,
               block_order=block_res, within=within, fuse=fuse,
               lambda_sweep=lam_rows, sequential=seq,
               cal=cal, secs=float(time.perf_counter() - t0))
    if verbose:
        print("[cell] %-20s f%d M=%d nref=%d nqry=%d  A4=%.3f G7=%.3f G9raw=%.3f "
              "G9sa=%.3f M9=%.3f M11=%.3f S6=%.3f K11=%.3f W=%.3f  "
              "blk(M11)=%.2f end(M11)=%.3f end(A4)=%.3f  (%.1fs)"
              % (ds, fold, M, len(gs), len(gt),
                 within["A4"]["axis"], within["G7"]["axis"],
                 within["G9raw"]["axis"], within["G9sa"]["axis"],
                 within["M9"]["axis"], within["M11"]["axis"],
                 within["S6"]["axis"], within["K11"]["axis"],
                 within["W"]["axis"],
                 block_res["M11"]["frac"], block_res["M11"]["axis"],
                 block_res["A4"]["axis"], row["secs"]), flush=True)
    return row


# ======================================================================== #
# 6.  synthetic direction / identifiability self-test
# ======================================================================== #
def _synth_features(seed, n=1200, g_informative=True):
    """Per-window (g,C) for M=3 blocks drawn from a 3-activity mixture.

    g_informative=True : activity-specific gravity directions (gravity carries
                         orientation information).
    g_informative=False: gravity is isotropic noise independent of the activity
                         (only the covariance carries orientation information)
                         -> the 7-dim arm is structurally blind to it.
    """
    rng = np.random.default_rng(seed)
    M, K = 3, 3
    gs = np.zeros((n, M, 3))
    Cs = np.zeros((n, M, 3, 3))
    base = np.array([4.0, 1.0, 0.25])
    # fixed, distinct gravity directions per block (realistic: a device is worn
    # in one orientation, so gravity is a per-block constant direction)
    gdir = np.array([[0.83, 0.41, 0.37],
                     [-0.52, 0.79, -0.32],
                     [-0.45, -0.55, 0.70]])
    gdir = gdir / np.linalg.norm(gdir, axis=1, keepdims=True) * 9.8
    for i in range(n):
        k = rng.integers(K)
        # generic 3-D orientations (no residual symmetry under S_3^{+-})
        th = (0.0, 0.63, 1.71)[k]
        ph = (0.0, 0.31, 0.57)[k]
        Rz = np.array([[np.cos(th), -np.sin(th), 0.0],
                       [np.sin(th), np.cos(th), 0.0],
                       [0.0, 0.0, 1.0]])
        Rx = np.array([[1.0, 0.0, 0.0],
                       [0.0, np.cos(ph), -np.sin(ph)],
                       [0.0, np.sin(ph), np.cos(ph)]])
        L = Rz @ Rx @ np.diag(np.sqrt(base))
        A = np.eye(3) + 0.05 * rng.normal(0.0, 1.0, (3, 3))
        A = A @ A.T
        for m in range(M):
            if g_informative:
                gs[i, m] = gdir[m] + rng.normal(0.0, 0.02, 3)
            else:
                gs[i, m] = rng.normal(0.0, 0.3, 3)
            Cs[i, m] = L @ A @ L.T
    return gs, Cs


def selftest(verbose=True):
    out = {}
    KINV = np.empty(N48, np.int64)
    for k in range(N48):
        KINV[k] = [j for j in range(N48)
                   if np.array_equal(D3.SP48[j], D3.SP48[k].T)][0]
    for informative in (True, False):
        rec = {}
        for arm in ("G7", "G9raw", "M11", "S6"):
            hits, flips, invs = [], [], []
            for seed in range(5):
                gs, Cs = _synth_features(100 + seed, g_informative=informative)
                n_fit, n_t = 700, 500
                if arm == "G7":
                    fit = [GaussModel().fit(feat_g7(gs[:n_fit, s], Cs[:n_fit, s]))
                           for s in range(3)]
                    ff, tf = feat_g7, T_g7
                elif arm == "G9raw":
                    fit = [GaussModel().fit(feat_g9(gs[:n_fit, s], Cs[:n_fit, s]))
                           for s in range(3)]
                    ff, tf = feat_g9, T_g9
                elif arm == "S6":
                    fit = [GMMModel(seed=0).fit(feat_s6(Cs[:n_fit, s]))
                           for s in range(3)]
                    ff = feat_s6_pair
                    tf = T_s6
                else:
                    fit = [GMMModel(seed=0).fit(feat_m11(gs[:n_fit, s], Cs[:n_fit, s]))
                           for s in range(3)]
                    ff, tf = feat_m11, T_m11
                for P0 in (3, 11, 17, 23, 31, 35, 41, 45):
                    Pm = D3.SP48[P0]
                    ok, okf, oki = 0, 0, 0
                    for t in range(3):
                        # forward P0 (column convention x_t = P0 x_s):
                        # rows transform with P0^T
                        g2 = gs[n_fit:n_fit + n_t, t] @ Pm.T
                        C2 = np.einsum("ab,nbc,dc->nad", Pm, Cs[n_fit:n_fit + n_t, t], Pm)
                        F = ff(g2, C2)
                        lp = np.array([fit[t].logpdf(tf(F, P)).mean() for P in D3.SP48])
                        kb = int(np.argmax(lp))
                        ok += int(kb == P0)
                        # deliberately WRONG direction: apply P0^T, not P0.
                        # A consistent decoder must then return P0^T (KINV[P0]).
                        g3 = gs[n_fit:n_fit + n_t, t] @ Pm
                        C3 = np.einsum("ab,nbc,dc->nad", Pm.T,
                                       Cs[n_fit:n_fit + n_t, t], Pm.T)
                        F3 = ff(g3, C3)
                        lp3 = np.array([fit[t].logpdf(tf(F3, P)).mean() for P in D3.SP48])
                        kf = int(np.argmax(lp3))
                        okf += int(kf == P0)
                        oki += int(kf == int(KINV[P0]))
                    hits.append(ok / 3.0)
                    if int(KINV[P0]) != P0:
                        flips.append(okf / 3.0)
                        invs.append(oki / 3.0)
            rec[arm] = dict(hit=float(np.mean(hits)), hit_per_run=hits,
                            flipped_as_P0=float(np.mean(flips)) if flips else None,
                            flipped_as_inverse=float(np.mean(invs)) if invs else None,
                            n_nonself_inverse=len(flips))
            if verbose:
                fp = rec[arm]["flipped_as_P0"]
                fi = rec[arm]["flipped_as_inverse"]
                print("[selftest] g_informative=%-5s %-6s hit=%.3f  "
                      "flipped->P0=%s  flipped->P0^-1=%s  (n=%d)"
                      % (informative, arm, rec[arm]["hit"],
                         "n/a" if fp is None else "%.3f" % fp,
                         "n/a" if fi is None else "%.3f" % fi,
                         rec[arm]["n_nonself_inverse"]), flush=True)
        out["g_informative" if informative else "g_isotropic"] = rec
    # replicate probe v1's own 4/4 self-check
    try:
        import cmttta_probe as CP
        old = CP.selftest_direction()
        out["probe_v1_selftest"] = dict(result=[int(x) for x in old],
                                        all_ok=int(all(old)))
        if verbose:
            print("[selftest] probe v1 selftest_direction() = %s" % (old,), flush=True)
    except Exception as exc:                       # noqa: BLE001
        out["probe_v1_selftest"] = dict(error=repr(exc))
    return out


# ======================================================================== #
# 7.  statistics
# ======================================================================== #
def signflip_p(means):
    """Exact sign-flip randomisation test on k cluster means (k<=12)."""
    d = np.asarray(means, np.float64)
    obs = abs(d.mean())
    k = len(d)
    if k > 16:
        rng = np.random.default_rng(0)
        s = rng.choice((-1.0, 1.0), size=(20000, k))
        null = np.abs((s * d).mean(axis=1))
        return float(np.mean(null >= obs - 1e-15))
    s = np.array(list(itertools.product((-1.0, 1.0), repeat=k)))
    null = np.abs((s * d).mean(axis=1))
    return float(np.mean(null >= obs - 1e-15))


def stats_for(d_by_lib, n_boot=8000, seed=17):
    keys = sorted(d_by_lib)
    means = np.array([float(np.mean(d_by_lib[k])) for k in keys])
    cnts = np.array([len(d_by_lib[k]) for k in keys], np.int64)
    allv = np.concatenate([np.asarray(d_by_lib[k], float) for k in keys])
    k = len(keys)
    if k < 2:
        return dict(n_blocks=int(len(allv)), n_clusters=int(k),
                    mean=float(allv.mean()),
                    cluster_means=[float(x) for x in means],
                    se_cluster=float("nan"), ci_t=[float("nan"), float("nan")],
                    ci_boot=[float("nan"), float("nan")], signflip_p=float("nan"),
                    mde80_t=float("nan"), mde80_normal=float("nan"),
                    se_naive=float("nan"), design_effect=float("nan"))
    se = float(np.std(means, ddof=1) / math.sqrt(k))
    df = k - 1
    tc = float(tdist.ppf(0.975, df))
    # cluster bootstrap
    rng = np.random.default_rng(seed)
    sums = np.array([float(np.sum(d_by_lib[kk])) for kk in keys])
    idx = rng.integers(0, k, size=(n_boot, k))
    bm = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    # MDE: two-sided alpha=.05, power=.8, df = k-1
    mde_t = float((tdist.ppf(0.975, df) + tdist.ppf(0.8, df)) * se)
    mde_n = float((norm.ppf(0.975) + norm.ppf(0.8)) * se)
    # design effect vs naive block-level SE
    se_naive = float(np.std(allv, ddof=1) / math.sqrt(len(allv)))
    return dict(n_blocks=int(len(allv)), n_clusters=int(k),
                mean=float(allv.mean()), cluster_means=[float(x) for x in means],
                se_cluster=se, ci_t=[float(allv.mean() - tc * se),
                                     float(allv.mean() + tc * se)],
                ci_boot=[float(lo), float(hi)],
                signflip_p=signflip_p(means),
                mde80_t=mde_t, mde80_normal=mde_n,
                se_naive=se_naive,
                design_effect=float((se / max(se_naive, 1e-12)) ** 2))


def cell_level(diffs_by_cell):
    d = np.asarray(diffs_by_cell, float)
    n = len(d)
    if n < 2:
        return dict(n_cells=int(n), mean=float(d.mean()) if n else float("nan"),
                    sd=float("nan"), se=float("nan"), t=float("nan"),
                    p=float("nan"), ci_t=[float("nan"), float("nan")])
    se = float(np.std(d, ddof=1) / math.sqrt(n))
    tval = float(d.mean() / max(se, 1e-12))
    p = float(2 * (1 - tdist.cdf(abs(tval), n - 1)))
    return dict(n_cells=int(n), mean=float(d.mean()), sd=float(d.std(ddof=1)),
                se=se, t=tval, p=p,
                ci_t=[float(d.mean() - tdist.ppf(0.975, n - 1) * se),
                      float(d.mean() + tdist.ppf(0.975, n - 1) * se)])


# ======================================================================== #
# 8.  main
# ======================================================================== #
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_cmttta2.json"))
    ap.add_argument("--jsonl", default=os.path.join(HAR, "review", "_cmttta2_cells.jsonl"))
    ap.add_argument("--n-fit", type=int, default=1200)
    ap.add_argument("--n-eval", type=int, default=2000)
    ap.add_argument("--n-kde", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=0, help="0 = all target windows")
    ap.add_argument("--no-m11-cal", action="store_true")
    ap.add_argument("--no-selftest", action="store_true")
    ap.add_argument("--selftest-only", action="store_true")
    a = ap.parse_args(argv)

    payload = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"),
                   argv=list(argv), selftest=None, rows=[], stats={})

    if a.selftest_only:
        payload["selftest"] = selftest()
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        print("\n=== selftest JSON ===")
        print(json.dumps(payload["selftest"], indent=1))
        return

    payload["selftest"] = None if a.no_selftest else selftest()
    dss = tuple(x for x in (a.only.split(",") if a.only else LIB9) if x)
    folds = [int(x) for x in a.folds.split(",")]
    rows = []
    with open(a.jsonl, "w", encoding="utf-8") as fh:
        for ds in dss:
            for fo in folds:
                r = process_cell(ds, fo, n_fit=a.n_fit, n_eval=a.n_eval,
                                 n_kde=a.n_kde, seq_len=a.seq_len,
                                 cal_m11=not a.no_m11_cal)
                rows.append(r)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
    payload["rows"] = rows

    # ---- summary tables -------------------------------------------------- #
    arms = ("A4", "G7", "G9raw", "G9sa", "M9", "M11", "M11raw", "S6", "K11", "W")
    print("\n=== within-block (true block order Tb), pooled over cells ===")
    print("arm      axis_top1   full_k")
    for arm in arms:
        v = [r["within"][arm]["axis"] for r in rows]
        vf = [r["within"][arm]["full"] for r in rows]
        print("%-7s  %.4f (%d cells)   %.4f" % (arm, np.mean(v), len(v), np.mean(vf)))

    print("\n=== fusion (true block order) ===")
    for name in ("minmax", "zscore", "rank"):
        v = [r["fuse"][name]["axis"] for r in rows]
        print("%-8s axis_top1=%.4f" % (name, np.mean(v)))
    lam_curve = {}
    for lam in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0):
        v = [next(x["axis"] for x in r["lambda_sweep"] if x["lam"] == lam)
             for r in rows]
        lam_curve[lam] = float(np.mean(v))
        print("  lam=%-4.2f axis_top1=%.4f" % (lam, np.mean(v)))
    # per-cell oracle lambda
    per_cell_best = []
    for r in rows:
        best = max(r["lambda_sweep"], key=lambda x: (x["axis"], -x["lam"]))
        per_cell_best.append(best["axis"])
    print("  per-cell oracle lambda: axis_top1=%.4f (upper bound, uses labels)"
          % np.mean(per_cell_best))

    print("\n=== approximate full G_exact (M! block orders enumerated) ===")
    print("arm   block_frac  block_exact  axis_end2end  full_end2end")
    for arm in ("A4", "G9sa", "M9", "M11", "S6", "K11", "W"):
        bf = [r["block_order"][arm]["frac"] for r in rows]
        be = [r["block_order"][arm]["exact"] for r in rows]
        ax = [r["block_order"][arm]["axis"] for r in rows]
        fu = [r["block_order"][arm]["full"] for r in rows]
        print("%-5s  %.4f      %.4f       %.4f        %.4f"
              % (arm, np.mean(bf), np.mean(be), np.mean(ax), np.mean(fu)))

    print("\n=== sequential (prefix) vs pooled: terminal check ===")
    for r in rows:
        s = r["sequential"]
        print("%-20s f%d M=%d  A4_prefix_term=%.3f dens_temp_term=%.3f "
              "dens_shuf_term=%.3f  dens_mean(L>=32)=%.3f"
              % (r["ds"], r["fold"], r["M"],
                 s["A4_prefix"]["acc"][-1], s["density_temporal"]["acc"][-1],
                 s["density_shuffled"]["acc"][-1],
                 float(np.mean([x for L, x in zip(s["density_temporal"]["L"],
                                                  s["density_temporal"]["acc"])
                                if L >= 32]))))

    # ---- paired statistics ---------------------------------------------- #
    print("\n=== paired block-level differences vs A4 (library-cluster bootstrap) ===")
    stats = {}
    for arm in ("G7", "G9raw", "G9sa", "M9", "M11", "M11raw", "S6", "K11", "W"):
        d_by_lib = {}
        for r in rows:
            d = [b - c for b, c in zip(r["within"][arm]["axis_vec"],
                                       r["within"]["A4"]["axis_vec"])]
            d_by_lib.setdefault(r["ds"], []).extend(d)
        d_by_cell = [r["within"][arm]["axis"] - r["within"]["A4"]["axis"]
                     for r in rows]
        st = stats_for(d_by_lib)
        st["cell_level"] = cell_level(d_by_cell)
        st["per_library"] = {k: float(np.mean(v)) for k, v in d_by_lib.items()}
        stats["within_" + arm] = st
        print("%-7s diff=%+.4f  boot95%%=[%+.4f,%+.4f]  t95%%=[%+.4f,%+.4f]  "
              "signflip_p=%.4f  MDE80=%.4f (t8) / %.4f (norm)  cell_p=%.4f"
              % (arm, st["mean"], st["ci_boot"][0], st["ci_boot"][1],
                 st["ci_t"][0], st["ci_t"][1], st["signflip_p"],
                 st["mde80_t"], st["mde80_normal"], st["cell_level"]["p"]))
        print("        per-library: " + ", ".join(
            "%s=%+.3f" % (k, v) for k, v in sorted(st["per_library"].items())))

    print("\n=== paired end-to-end differences (own block order) vs A4 ===")
    for arm in ("G9sa", "M9", "M11", "S6", "K11", "W"):
        d_by_lib = {}
        for r in rows:
            d = [b - c for b, c in zip(r["block_order"][arm]["axis_vec"],
                                       r["block_order"]["A4"]["axis_vec"])]
            d_by_lib.setdefault(r["ds"], []).extend(d)
        st = stats_for(d_by_lib)
        st["cell_level"] = cell_level(
            [r["block_order"][arm]["axis"] - r["block_order"]["A4"]["axis"]
             for r in rows])
        stats["end_" + arm] = st
        print("%-5s diff=%+.4f  boot95%%=[%+.4f,%+.4f]  signflip_p=%.4f  "
              "MDE80=%.4f  cell_p=%.4f"
              % (arm, st["mean"], st["ci_boot"][0], st["ci_boot"][1],
                 st["signflip_p"], st["mde80_t"], st["cell_level"]["p"]))

    payload["stats"] = stats
    payload["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print("\nwrote %s" % a.out)
    print("wrote %s" % a.jsonl)


if __name__ == "__main__":
    main(sys.argv[1:])
