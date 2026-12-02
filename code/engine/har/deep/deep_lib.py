"""deep_lib -- DEEP dive into the *solving mechanism* of the alignment study.

Builds ONLY on top of  align / align2 / align3 / align4 / align5 / xdom / xdom2 /
sym  (nothing shared is modified).  This module ADDS a broad family of
Gromov-Wasserstein / optimal-transport / EM solver variants plus a single
label-free evaluation harness, so that the *mechanism* (not just one instance)
can be compared under one frozen protocol.

WHAT IS COMPARED
----------------
A. FGW / OT solvers
   1 baseline (the current pipeline: entropic FGW via Sinkhorn-gradient
     iteration + G_exact decode)
   2 entropic FGW, epsilon sweep
   3 semi-relaxed FGW (SR-FGW)
   4 Frank-Wolfe / conditional gradient (vertex + exact line search)
   5 low-rank GW (eigen-factorised gradient)
   6 unbalanced GW (KL marginal penalty, mass rho)
   7 partial GW (dust-bin / unmatched mass)
   8 hierarchical (block) GW
   9 permutation projection strategies (Hungarian / Sinkhorn+Hungarian /
     annealed relaxation / G_exact)
  10 G_exact imposition (hard exhaustive / soft penalty / Lagrangian)
  11 robust graph estimation (Pearson / Spearman / Winsor / Huber / Kendall /
     shrinkage / lagged-peak / unsigned)

B. EM / iterative estimation
   1 naive alternating EM (rounds 1..N)
   2 Sinkhorn-EM (soft assignment + temperature)
   3 deterministic-annealing EM
   4 MM / Frank-Wolfe instance
   5 damped / momentum + spectral or warm initialisation

C. targeted defect probes (D1 M=2 graph lift, D2 block confusion, D3 noise).

LABEL-FREE DISCIPLINE
    every identity estimand touches only target-side inputs (X windows, feature
    bundles); `A2.assert_no_labels` is called on the feature bundles.
    The ONLY label consumers are the downstream heads (not used here).
"""
from __future__ import annotations

import itertools
import math
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in (HAR, os.path.join(HAR, "align"), os.path.join(HAR, "align2"),
           os.path.join(HAR, "align3"), os.path.join(HAR, "align4"),
           os.path.join(HAR, "align5"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "xdom2"), os.path.join(HAR, "sym")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align3_lib as A3          # noqa: E402
import align4_lib as A4          # noqa: E402
import align5_lib as A5          # noqa: E402
import xdom_lib as L             # noqa: E402

ALL_DS = ["xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
          "xd_Opportunity_multi", "xd_RealWorld_multi", "xd_UCI_HAR_multi",
          "xd_WISDM_multi", "xd_DSADS_3pos", "xd_Opportunity_3pos",
          "xd_RealWorld_5pos"]
PROTO = dict(A5.PROTO)
SEEDS = (0, 1, 2)
NF_MAX = int(A5.NF_MAX)

feats = A5.feats
materialize = A5.materialize
window_idx = A5.window_idx
n_folds_for = A5.n_folds_for

# fixed iteration budget for CPU-comparable timing across iterative variants
NOUT = 40
NIN = 80

EPS_GRID = (0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5)
RHO_GRID = (0.05, 0.2, 1.0, 5.0)          # unbalanced KL mass
LAM_GRID = (0.05, 0.1, 0.25, 0.5, 1.0)    # G_exact soft penalty
RANK_GRID = (2, 4, 6)                     # low-rank
TAU_GRID = (0.2, 0.5, 1.0)                # partial dust-bin cost


# =========================================================================== #
# low level helpers (GW objective / gradient / Sinkhorn / permutation)
# =========================================================================== #
def gw_obj(T, Dt, Ds):
    """GW square loss  sum (Ds[i,k]-Dt[j,l])^2 T[j,i] T[l,k]   (T: Ct x Cs)."""
    a = T.sum(0)
    b = T.sum(1)
    t1 = float(np.sum((Ds ** 2) * np.outer(a, a)))
    t2 = float(np.sum((Dt ** 2) * np.outer(b, b)))
    t3 = float(np.sum(Ds * (T.T @ Dt @ T)))
    return t1 + t2 - 2.0 * t3


def gw_grad(T, Dt, Ds):
    """Gradient of `gw_obj` w.r.t T (Ct x Cs)."""
    return A2._gw_grad(Dt, Ds, T)


def fgw_obj(M, Dt, Ds, T, alpha):
    return (1.0 - alpha) * float(np.sum(M * T)) + alpha * gw_obj(T, Dt, Ds)


def fgw_grad(M, Dt, Ds, T, alpha):
    return (1.0 - alpha) * M + alpha * gw_grad(T, Dt, Ds)


def sinkhorn(cost, eps, n_iter=NIN, a=None, b=None):
    """Entropic coupling, target(row) x source(col)."""
    Ct, Cs = cost.shape
    a = np.full(Ct, 1.0 / Ct) if a is None else a
    b = np.full(Cs, 1.0 / Cs) if b is None else b
    return A2.sinkhorn_log(np.asarray(cost, np.float64), a, b, float(eps), int(n_iter))


def sinkhorn_unbalanced(cost, eps, rho, n_iter=NIN):
    """Unbalanced entropic coupling with KL(rho) marginal penalty."""
    Ct, Cs = cost.shape
    K = np.exp(-np.asarray(cost, np.float64) / max(eps, 1e-12))
    K = np.maximum(K, 1e-300)
    a = np.full(Ct, 1.0 / Ct)
    b = np.full(Cs, 1.0 / Cs)
    tau = rho / (rho + eps)
    u = np.ones(Ct)
    v = np.ones(Cs)
    for _ in range(int(n_iter)):
        u = (a / np.maximum(K @ v, 1e-300)) ** tau
        v = (b / np.maximum(K.T @ u, 1e-300)) ** tau
    return (u[:, None] * K) * v[None, :]


def perm_mat(pred, Ct, Cs):
    T = np.zeros((Ct, Cs), np.float64)
    T[np.arange(Ct), np.asarray(pred, np.int64)] = 1.0
    return T


def hungarian(cost):
    return A.hungarian_assign(np.asarray(cost, np.float64))


def eigh_lowrank(D, r):
    w, V = np.linalg.eigh(np.asarray(D, np.float64))
    r = int(min(r, len(w)))
    return V[:, -r:], np.maximum(w[-r:], 0.0)


def gw_grad_lowrank(T, Dt, Ds, r):
    """O(Ct*Cs*r) approximation of `gw_grad` using rank-r eigen factors."""
    Ut, lt = eigh_lowrank(Dt, r)
    Us, ls = eigh_lowrank(Ds, r)
    b = T.sum(1)
    a = T.sum(0)
    t1 = Ut @ (lt ** 2 * (Ut.T @ b))
    t2 = Us @ (ls ** 2 * (Us.T @ a))
    G1 = Ut @ (lt[:, None] * (Ut.T @ T))
    G2 = (G1 @ Us * ls[None, :]) @ Us.T
    return 2.0 * (t1[:, None] + t2[None, :] - 2.0 * G2)


def decode_gex(cost, M):
    return A.gexact_to_pred(int(M), *A.gexact_search(np.asarray(cost, float), int(M))[1:])


def decode_blockonly(cost, M):
    """G_exact restricted to the BLOCK part (axis-identity prior): pick the best
    block bijection and keep the canonical within-block axis order.

    Motivation: in this protocol (`perm_sensor`) the axes are NOT permuted, so a
    correct block order implies axis identity.  Cheap (O(M^3))."""
    C = 3 * int(M)
    cost = np.asarray(cost, float)
    Blk = np.zeros((int(M), int(M)))
    for t in range(int(M)):
        for s in range(int(M)):
            Blk[t, s] = cost[t * 3:t * 3 + 3, s * 3:s * 3 + 3].trace()
    sig = hungarian(Blk)                      # target block t -> source block sig[t]
    pred = np.empty(C, np.int64)
    for t in range(int(M)):
        pred[t * 3:t * 3 + 3] = sig[t] * 3 + np.arange(3)
    return pred


def decode_flat(cost):
    return A.hungarian_assign(np.asarray(cost, np.float64))


# =========================================================================== #
# graph estimators (permutation-covariant) -- used for D3 robustness
# =========================================================================== #
def _sample(X, max_windows):
    X = np.asarray(X)
    if max_windows and X.shape[0] > max_windows:
        return X[np.linspace(0, X.shape[0] - 1, int(max_windows)).astype(int)]
    return X


def _zwin(b):
    b = b - b.mean(2, keepdims=True)
    sd = b.std(2, keepdims=True)
    return b / np.where(sd > 1e-8, sd, 1.0)


def _transform_corr(X, transform, max_windows=1500, chunk=300):
    Xs = _sample(X, max_windows)
    C, T = Xs.shape[1], Xs.shape[2]
    acc = np.zeros((C, C), np.float64)
    n = 0
    for i in range(0, Xs.shape[0], chunk):
        b = _zwin(np.asarray(Xs[i:i + chunk], np.float64))
        b = transform(b)
        acc += np.einsum("bct,bdt->cd", b, b)
        n += b.shape[0]
    return (acc / max(n * T, 1)).astype(np.float32)


def corr_winsor(X, k=2.5, max_windows=1500):
    return _transform_corr(X, lambda b: np.clip(b, -k, k), max_windows)


def corr_huber(X, c=1.345, max_windows=1500):
    def tr(b):
        z = np.abs(b)
        w = np.where(z > c, c / np.maximum(z, 1e-8), 1.0)
        return b * w
    return _transform_corr(X, tr, max_windows)


def corr_kendall(X, max_windows=300, chunk=200):
    """Kendall tau-b per channel pair (rank based, most outlier-robust)."""
    from scipy.stats import kendalltau
    Xs = np.asarray(_sample(X, max_windows), np.float64)
    C = Xs.shape[1]
    R = np.argsort(np.argsort(Xs, axis=2), axis=2).astype(np.float64)
    M = np.eye(C)
    for i in range(C):
        for j in range(i + 1, C):
            t = kendalltau(R[:, i, :].ravel(), R[:, j, :].ravel()).correlation
            t = 0.0 if not np.isfinite(t) else float(t)
            M[i, j] = M[j, i] = t
    return M.astype(np.float32)


def corr_shrink(F, lam=0.1):
    """Soft-thresholded Pearson (sparse graph, weak edges kept only if strong)."""
    G = np.asarray(F["pearson"], np.float64)
    s = np.sign(G) * np.maximum(np.abs(G) - lam, 0.0)
    np.fill_diagonal(s, 1.0)
    return s


def graph_matrix(F, method, X=None):
    """Return a (C,C) correlation-like matrix for the requested estimator."""
    if method == "pearson":
        return np.asarray(F["pearson"], np.float64)
    if method == "unsigned":
        return np.asarray(F["pearson"], np.float64)
    if method == "spearman":
        return np.asarray(F["spearman"], np.float64)
    if method == "xcorrpeak":
        return np.asarray(F["xcorr_peak"], np.float64)
    if method == "shrink":
        return corr_shrink(F)
    if X is None:
        raise ValueError("graph method %s needs raw windows" % method)
    if method == "winsor":
        return corr_winsor(X)
    if method == "huber":
        return corr_huber(X)
    if method == "kendall":
        return corr_kendall(X)
    raise KeyError(method)


# =========================================================================== #
# solver family : all return a DECODE COST (Ct x Cs) with the SAME content as
# the baseline, so that only the *mechanism* differs
# =========================================================================== #
def node_costs(Qn, Rn, Qf, Rf):
    """(cn, Msq): normalised node cost and squared-normalised node cost."""
    cn = A2.node_cost(Qn, Rn, "dim")
    cn = cn / max(cn.max(), 1e-12)
    Mraw = A2.node_cost(Qn, Rn, "dim")
    Msq = (Mraw / max(Mraw.max(), 1e-12)) ** 2
    return cn, Msq


def sol_cg(Msq, cn, Dt, Ds, alpha, eps, n_outer=NOUT, n_inner=NIN, grad_norm=True):
    """BASELINE mechanism: entropic FGW via Sinkhorn-gradient ('mirror') iteration."""
    Ct, Cs = Msq.shape
    b = np.full(Ct, 1.0 / Ct)
    a = np.full(Cs, 1.0 / Cs)
    T = np.outer(b, a)
    hist = []
    for _ in range(int(n_outer)):
        gw = gw_grad(T, Dt, Ds) if alpha > 0 else 0.0
        if alpha > 0 and grad_norm:
            gw = gw / max(np.abs(gw).max(), 1e-12)
        cost = (1.0 - alpha) * Msq + alpha * gw
        T = A2.sinkhorn_log(np.asarray(cost, np.float64), b, a, float(eps), int(n_inner))
        hist.append(fgw_obj(Msq, Dt, Ds, T, alpha))
    gw = gw_grad(T, Dt, Ds)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    return (1.0 - alpha) * cn + alpha * gw, {"obj": hist}


def sol_fw(Msq, cn, Dt, Ds, alpha, n_outer=NOUT, n_grid=21):
    """CLASSIC Frank-Wolfe / conditional gradient with exact line search."""
    Ct, Cs = Msq.shape
    T = np.outer(np.full(Ct, 1.0 / Ct), np.full(Cs, 1.0 / Cs))
    hist = []
    gammas = np.linspace(0.0, 1.0, int(n_grid))
    for _ in range(int(n_outer)):
        G = fgw_grad(Msq, Dt, Ds, T, alpha)
        pred = hungarian(G)
        V = perm_mat(pred, Ct, Cs)
        vals = [fgw_obj(Msq, Dt, Ds, (1.0 - g) * T + g * V, alpha) for g in gammas]
        g = float(gammas[int(np.argmin(vals))])
        T = (1.0 - g) * T + g * V
        hist.append(float(np.min(vals)))
    gw = gw_grad(T, Dt, Ds)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    return (1.0 - alpha) * cn + alpha * gw, {"obj": hist}


def sol_fw_sinkhorn(Msq, cn, Dt, Ds, alpha, eps, n_outer=NOUT, n_grid=11, n_inner=NIN):
    """Entropic FW: Sinkhorn-relaxed direction + line search."""
    Ct, Cs = Msq.shape
    b = np.full(Ct, 1.0 / Ct)
    a = np.full(Cs, 1.0 / Cs)
    T = np.outer(b, a)
    hist = []
    gammas = np.linspace(0.0, 1.0, int(n_grid))
    for _ in range(int(n_outer)):
        G = fgw_grad(Msq, Dt, Ds, T, alpha)
        V = A2.sinkhorn_log(np.asarray(G, np.float64), b, a, float(eps), int(n_inner))
        vals = [fgw_obj(Msq, Dt, Ds, (1.0 - g) * T + g * V, alpha) for g in gammas]
        g = float(gammas[int(np.argmin(vals))])
        T = (1.0 - g) * T + g * V
        hist.append(float(np.min(vals)))
    gw = gw_grad(T, Dt, Ds)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    return (1.0 - alpha) * cn + alpha * gw, {"obj": hist}


def sol_sr(Msq, cn, Dt, Ds, alpha, eps, n_outer=NOUT):
    """Semi-relaxed FGW: only the TARGET marginal is constrained (row-stochastic)."""
    Ct, Cs = Msq.shape
    T = np.full((Ct, Cs), 1.0 / (Ct * Cs))
    hist = []
    for _ in range(int(n_outer)):
        G = fgw_grad(Msq, Dt, Ds, T, alpha)
        Z = -G / max(eps, 1e-12)
        Z = Z - Z.max(1, keepdims=True)
        T = np.exp(Z)
        T = T / np.maximum(T.sum(1, keepdims=True), 1e-300)
        hist.append(fgw_obj(Msq, Dt, Ds, T, alpha))
    G = fgw_grad(Msq, Dt, Ds, T, alpha)
    G = G / max(np.abs(G).max(), 1e-12)
    return (1.0 - alpha) * cn + alpha * G, {"obj": hist}


def sol_unbalanced(Msq, cn, Dt, Ds, alpha, eps, rho, n_outer=NOUT, n_inner=NIN):
    """Unbalanced FGW: KL(rho) relaxed marginals (mass need not be conserved)."""
    Ct, Cs = Msq.shape
    T = np.full((Ct, Cs), 1.0 / (Ct * Cs))
    hist = []
    for _ in range(int(n_outer)):
        gw = gw_grad(T, Dt, Ds) if alpha > 0 else 0.0
        if alpha > 0:
            gw = gw / max(np.abs(gw).max(), 1e-12)
        cost = (1.0 - alpha) * Msq + alpha * gw
        T = sinkhorn_unbalanced(cost, eps, rho, n_inner)
        hist.append(fgw_obj(Msq, Dt, Ds, T, alpha))
    gw = gw_grad(T, Dt, Ds)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    return (1.0 - alpha) * cn + alpha * gw, {"obj": hist}


def sol_lowrank(Msq, cn, Dt, Ds, alpha, r, eps, n_outer=NOUT, n_inner=NIN):
    """Low-rank FGW: eigen-factorised GW gradient (rank r) in the same iteration."""
    Ct, Cs = Msq.shape
    b = np.full(Ct, 1.0 / Ct)
    a = np.full(Cs, 1.0 / Cs)
    T = np.outer(b, a)
    hist = []
    for _ in range(int(n_outer)):
        gw = gw_grad_lowrank(T, Dt, Ds, r)
        gw = gw / max(np.abs(gw).max(), 1e-12)
        cost = (1.0 - alpha) * Msq + alpha * gw
        T = A2.sinkhorn_log(np.asarray(cost, np.float64), b, a, float(eps), int(n_inner))
        hist.append(fgw_obj(Msq, Dt, Ds, T, alpha))
    gw = gw_grad_lowrank(T, Dt, Ds, r)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    return (1.0 - alpha) * cn + alpha * gw, {"obj": hist}


def _block_aff(G, M):
    """(M x M) block affinity: mean |corr| of the 3x3 block pairs of `G`."""
    G = np.abs(np.asarray(G, float))
    AFF = np.zeros((M, M))
    for u in range(M):
        for v in range(M):
            AFF[u, v] = G[u * 3:u * 3 + 3, v * 3:v * 3 + 3].mean()
    return AFF


def sol_hier(Rf, Qf, Rn, Qn, alpha, eps, M):
    """Hierarchical GW: align BLOCK graph, then axes within matched blocks."""
    d = Rn.shape[1]
    Rb = Rn.reshape(M, 3, d).mean(1)
    Qb = Qn.reshape(M, 3, d).mean(1)
    AFFs = _block_aff(Rf["pearson"], M)
    AFFt = _block_aff(Qf["pearson"], M)
    Ds_b = A2.graph_dissim(AFFs)
    Dt_b = A2.graph_dissim(AFFt)
    Msq_b, cn_b = node_costs(Qb, Rb, None, None)
    cb, _ = sol_cg(Msq_b, cn_b, Dt_b, Ds_b, alpha, eps, n_outer=NOUT)
    pi = decode_flat(cb)                                   # target block -> src block
    pred = np.empty(3 * M, np.int64)
    for t in range(M):
        sub = A2.node_cost(Qn[t * 3:t * 3 + 3], Rn[pi[t] * 3:pi[t] * 3 + 3], "dim")
        ax = hungarian(sub)
        pred[t * 3:t * 3 + 3] = pi[t] * 3 + ax
    return pred, {}


def sol_partial(cost, M, tau, Ct=None, Cs=None):
    """Partial GW decode: each target row may take a dust-bin (unmatched)."""
    from scipy.optimize import linear_sum_assignment
    cost = np.asarray(cost, float)
    Ct, Cs = cost.shape
    big = np.full((Ct, Cs + Ct), tau + cost.max(), float)
    big[:, :Cs] = cost
    big[:, Cs:] = 1e6
    for j in range(Ct):
        big[j, Cs + j] = tau
    r, c = linear_sum_assignment(big)
    pred = np.full(Ct, -1, np.int64)
    for j, i in zip(r, c):
        if i < Cs:
            pred[j] = i
    return pred


def decode_sinkhorn_hung(cost, eps, n_iter=150):
    Ct, Cs = cost.shape
    T = sinkhorn(cost, eps, n_iter)
    return A.hungarian_assign(-T)


def decode_annealed(cost, eps0, eps1, n=8, n_inner=NIN):
    Ct, Cs = cost.shape
    C = np.asarray(cost, float)
    for e in np.geomspace(eps0, eps1, int(n)):
        T = sinkhorn(C, e, n_inner)
    return A.hungarian_assign(-T)


def gex_penalty_cost(cost, M, lam):
    C = 3 * M
    jj = np.arange(C)[:, None]
    ii = np.arange(C)[None, :]
    mism = (jj // 3 != ii // 3).astype(np.float64)
    return np.asarray(cost, float) + lam * mism * np.abs(cost).max()


# =========================================================================== #
# EM / iterative estimation family
# =========================================================================== #
def em_struct_cost(M0n, Dt, Ds, T):
    """Soft 'source-order profile' re-pricing (with hard T this == align2.em_cost)."""
    tp = Dt @ T                                        # (Ct,Cs)
    col = np.maximum(T.sum(0), 1e-12)
    tp = tp / col[None, :]
    sc = np.sqrt(np.maximum(((tp[:, None, :] - Ds[None, :, :]) ** 2).sum(2), 0.0))
    sc = sc / max(sc.max(), 1e-12)
    return sc


def em_naive(M0, Dt, Ds, n_iter, w_struct=1.0, w_node=1.0, init_pred=None):
    """BASELINE EM: hard alternating (E=Hungarian, M=profile re-price), fixed rounds."""
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    pred = hungarian(M0n) if init_pred is None else np.asarray(init_pred, np.int64)
    hist = [pred.copy()]
    for _ in range(int(n_iter)):
        T = perm_mat(pred, Ct, Cs)
        sc = em_struct_cost(M0n, Dt, Ds, T)
        cost = w_node * M0n + w_struct * sc
        pred = hungarian(cost)
        hist.append(pred.copy())
    return pred, hist


def em_sinkhorn(M0, Dt, Ds, n_iter, eps, w_struct=1.0, w_node=1.0, T0=None):
    """Soft (Sinkhorn) EM: E=entropic coupling, M=profile re-price from soft T."""
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    T = (np.outer(np.full(Ct, 1.0 / Ct), np.full(Cs, 1.0 / Cs))
         if T0 is None else np.asarray(T0, float))
    hist = []
    for _ in range(int(n_iter)):
        sc = em_struct_cost(M0n, Dt, Ds, T)
        cost = w_node * M0n + w_struct * sc
        T = sinkhorn(cost, eps)
        hist.append(fgw_obj(np.zeros_like(M0n), Dt, Ds, T, 1.0))
    pred = hungarian(-T)
    return pred, hist


def em_anneal(M0, Dt, Ds, n_iter, eps0=0.5, eps1=0.005, w_struct=1.0, w_node=1.0):
    """Deterministic annealing EM: soft -> hard via geometric temperature schedule."""
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    T = np.outer(np.full(Ct, 1.0 / Ct), np.full(Cs, 1.0 / Cs))
    eps_sched = np.geomspace(eps0, eps1, int(n_iter))
    hist = []
    for e in eps_sched:
        sc = em_struct_cost(M0n, Dt, Ds, T)
        cost = w_node * M0n + w_struct * sc
        T = sinkhorn(cost, e)
        hist.append(float(np.sum(np.abs(cost * T))))
    pred = hungarian(-T)
    return pred, hist


def em_fw(M0, Dt, Ds, n_iter, w_struct=1.0, w_node=1.0):
    """MM / Frank-Wolfe instance: linear-majoriser vertex + classic FW step 2/(t+2)."""
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    T = np.outer(np.full(Ct, 1.0 / Ct), np.full(Cs, 1.0 / Cs))
    hist = []
    for t in range(int(n_iter)):
        sc = em_struct_cost(M0n, Dt, Ds, T)
        G = w_node * M0n + w_struct * sc
        V = perm_mat(hungarian(G), Ct, Cs)
        g = 2.0 / (t + 2.0)
        T = (1.0 - g) * T + g * V
        hist.append(float(np.sum(G * T)))
    pred = hungarian(-T)
    return pred, hist


def em_damped(M0, Dt, Ds, n_iter, eta=0.5, w_struct=1.0, w_node=1.0):
    """Damped EM: node cost is slowly replaced by the re-priced cost."""
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    cost = M0n.copy()
    pred = hungarian(cost)
    hist = [pred.copy()]
    for _ in range(int(n_iter)):
        T = perm_mat(pred, Ct, Cs)
        sc = em_struct_cost(M0n, Dt, Ds, T)
        cost = (1.0 - eta) * cost + eta * (w_node * M0n + w_struct * sc)
        pred = hungarian(cost)
        hist.append(pred.copy())
    return pred, hist


def em_momentum(M0, Dt, Ds, n_iter, beta=0.5, eps=0.05, w_struct=1.0, w_node=1.0):
    """Momentum EM: exponential averaging of successive couplings."""
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    T = np.outer(np.full(Ct, 1.0 / Ct), np.full(Cs, 1.0 / Cs))
    hist = []
    for _ in range(int(n_iter)):
        sc = em_struct_cost(M0n, Dt, Ds, T)
        Tn = sinkhorn(w_node * M0n + w_struct * sc, eps)
        T = (1.0 - beta) * Tn + beta * T
        hist.append(float(np.sum(np.abs(T))))
    pred = hungarian(-T)
    return pred, hist


def em_coldwarm(M0, Dt, Ds, n_iter, warm, **kw):
    """EM with cold (node cost) vs warm (FGW coupling) initialisation."""
    if warm is None:
        return em_naive(M0, Dt, Ds, n_iter, **kw)
    init = hungarian(np.asarray(warm, float))
    return em_naive(M0, Dt, Ds, n_iter, init_pred=init, **kw)


# =========================================================================== #
# one evaluation cell
# =========================================================================== #
def cell_bundle(ds, fold, seed, n_folds, cap_ref=None, cap_test=None, perm_seed=None,
                return_windows=False):
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    perm_seed = int(perm_seed if perm_seed is not None else PROTO["perm_seed"])
    st = L.load(ds)
    C = int(st["C"])
    M = C // 3
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])
    Xref = materialize(ds, itr)
    Xq0 = materialize(ds, ite)
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", perm_seed, C))
    Xq = np.ascontiguousarray(A.apply_perm(Xq0, P))
    out = dict(ds=ds, fold=int(fold), seed=int(seed), n_folds=int(n_folds),
               C=C, M=M, P=P, Xref=Xref, Xq=Xq, Xq0=Xq0)
    if not return_windows:
        out.pop("Xref"); out.pop("Xq"); out.pop("Xq0")
    return out


def _rec(pred, P):
    r = A.recovery_stats(np.asarray(pred, np.int64), np.asarray(P, np.int64))
    return dict(exact=bool(r["exact"]), top1=float(r["top1"]),
                block_top1=float(r["block_top1"]))


def _time(fn, *a, **kw):
    t0 = time.perf_counter()
    r = fn(*a, **kw)
    return r, time.perf_counter() - t0


def solver_variants(Rf, Qf, Xref, Xq, P, alpha=None, graphs=("pearson",)):
    """All FGW/OT/EM recovery variants on one (reference, query) cell.

    Returns {name: dict(exact, top1, block_top1, sec)}.
    """
    alpha = float(alpha if alpha is not None else PROTO["alpha"])
    A2.assert_no_labels(Rf)
    A2.assert_no_labels(Qf)
    Rn = A2.node_features(Rf).astype(np.float64)
    Qn = A2.node_features(Qf).astype(np.float64)
    cn, Msq = node_costs(Qn, Rn, Qf, Rf)
    Ds = A2.graph_dissim(Rf["pearson"])
    Dt = A2.graph_dissim(Qf["pearson"])
    C = int(np.asarray(Rf["msig"]).shape[0])
    M = C // 3

    res = {}

    def add(name, fn):
        try:
            (pred, _), dt = _time(fn)
            pred = np.asarray(pred, np.int64)
            res[name] = _rec(pred, P)
            res[name]["sec"] = float(dt)
            res[name]["pred"] = [int(x) for x in pred]
        except Exception as e:               # noqa: BLE001
            res[name] = dict(error=str(e)[:120], exact=False, top1=float("nan"),
                             block_top1=float("nan"), sec=float("nan"))

    # ---- baseline (pipeline) : entropic FGW + G_exact ----
    for g in graphs:
        Dsg = A2.graph_dissim(graph_matrix(Rf, g, Xref), signed=(g != "unsigned"))
        Dtg = A2.graph_dissim(graph_matrix(Qf, g, Xq), signed=(g != "unsigned"))
        pref = "" if g == "pearson" else "graph_%s_" % g
        c, _ = sol_cg(Msq, cn, Dtg, Dsg, alpha, 0.05)
        add(pref + "ours_gex", lambda c=c: (decode_gex(c, M), None))
        add(pref + "blockonly", lambda c=c: (decode_blockonly(c, M), None))
        if g == "pearson":
            add("ours_flat", lambda c=c: (decode_flat(c), None))
    # ---- eps sweep (entropic) ----
    for e in EPS_GRID:
        c, _ = sol_cg(Msq, cn, Dt, Ds, alpha, e)
        add("fgw_eps%.3f_gex" % e, lambda c=c: (decode_gex(c, M), None))
    # ---- Frank-Wolfe ----
    cfw, _ = sol_fw(Msq, cn, Dt, Ds, alpha)
    add("fgw_fw_gex", lambda c=cfw: (decode_gex(c, M), None))
    cfws, _ = sol_fw_sinkhorn(Msq, cn, Dt, Ds, alpha, 0.05)
    add("fgw_fwsink_gex", lambda c=cfws: (decode_gex(c, M), None))
    # ---- semi-relaxed ----
    for e in (0.05, 0.1):
        csr, _ = sol_sr(Msq, cn, Dt, Ds, alpha, e)
        add("sr_fgw_eps%.2f_gex" % e, lambda c=csr: (decode_gex(c, M), None))
    # ---- unbalanced ----
    for rho in RHO_GRID:
        cub, _ = sol_unbalanced(Msq, cn, Dt, Ds, alpha, 0.05, rho)
        add("unbal_rho%g_gex" % rho, lambda c=cub: (decode_gex(c, M), None))
    # ---- low-rank ----
    for r in RANK_GRID:
        clr, _ = sol_lowrank(Msq, cn, Dt, Ds, alpha, r, 0.05)
        add("lowrank_r%d_gex" % r, lambda c=clr: (decode_gex(c, M), None))
    # ---- hierarchical ----
    add("hier_gex", lambda: (sol_hier(Rf, Qf, Rn, Qn, alpha, 0.05, M)[0], None))
    # ---- pure graph (alpha=1) & pure node (alpha=0) ----
    cg, _ = sol_cg(Msq, cn, Dt, Ds, 1.0, 0.05)
    add("gw_only_gex", lambda c=cg: (decode_gex(c, M), None))
    c0, _ = sol_cg(Msq, cn, Dt, Ds, 0.0, 0.05)
    add("node_only_gex", lambda c=c0: (decode_gex(c, M), None))
    # ---- projection / decode strategies on the baseline cost ----
    cb, _ = sol_cg(Msq, cn, Dt, Ds, alpha, 0.05)
    add("proj_hung", lambda c=cb: (decode_flat(c), None))
    add("proj_gex", lambda c=cb: (decode_gex(c, M), None))
    add("proj_sinkhung_e0.05", lambda c=cb: (decode_sinkhorn_hung(c, 0.05), None))
    add("proj_sinkhung_e0.5", lambda c=cb: (decode_sinkhorn_hung(c, 0.5), None))
    add("proj_annealed", lambda c=cb: (decode_annealed(c, 0.5, 0.005), None))
    # ---- G_exact imposition ----
    for lam in LAM_GRID:
        add("gex_penalty_lam%g" % lam,
            lambda c=cb, lam=lam: (decode_flat(gex_penalty_cost(c, M, lam)), None))
    # ---- partial (dust-bin, subset-missing on the SAME cell) ----
    for tau in TAU_GRID:
        add("partial_tau%g" % tau, lambda c=cb, tau=tau: (sol_partial(c, M, tau), None))

    # ---- EM family on the SAME node cost ----
    M0 = A2.node_cost(Qn, Rn, "dim")
    for k in (1, 2, 3, 4, 5, 6, 8, 10):
        add("em_naive_k%d" % k, lambda k=k: (em_naive(M0, Dt, Ds, k)[0], None))
    for e in (0.05, 0.1, 0.25):
        add("em_sink_eps%.2f" % e, lambda e=e: (em_sinkhorn(M0, Dt, Ds, 12, e)[0], None))
    add("em_anneal", lambda: (em_anneal(M0, Dt, Ds, 12, 0.5, 0.005)[0], None))
    add("em_fw", lambda: (em_fw(M0, Dt, Ds, 12)[0], None))
    add("em_damped_eta0.5", lambda: (em_damped(M0, Dt, Ds, 12, 0.5)[0], None))
    add("em_momentum_b0.5", lambda: (em_momentum(M0, Dt, Ds, 12, 0.5)[0], None))
    add("em_warm_fgw", lambda: (em_coldwarm(M0, Dt, Ds, 6, cb)[0], None))
    # EM + G_exact
    add("em_naive_k6_gex",
        lambda: (decode_gex(_em_cost_final(M0, Dt, Ds, 6), M), None))

    return res


def _em_cost_final(M0, Dt, Ds, k):
    p, _ = em_naive(M0, Dt, Ds, k)
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    return M0n + em_struct_cost(M0n, Dt, Ds, perm_mat(p, Ct, Cs))


# ---- BLOCK-LEVEL CONFUSION (D2) ------------------------------------------- #
def block_confusion(pred, P, M):
    cm = np.zeros((M, M), np.int64)
    P = np.asarray(P, np.int64)
    pred = np.asarray(pred, np.int64)
    for j in range(len(P)):
        cm[P[j] // 3, pred[j] // 3] += 1
    return cm


def label_free_guard_check():
    try:
        A2.assert_no_labels({"y": np.arange(3)})
        return False
    except AssertionError:
        pass
    try:
        A2.assert_no_labels({"msig": np.zeros((3, 4))})
    except AssertionError:
        return False
    return True
