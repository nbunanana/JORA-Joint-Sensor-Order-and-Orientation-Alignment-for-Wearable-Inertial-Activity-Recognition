"""crosslag.py -- E2: CROSS-BLOCK lag covariance as a second information source
for the block-order half of the label-free G_exact decode (bmap).

WHY
---
Baseline `m11` (per-block marginal moments) -> full48 0.741(T0)/0.658(T5).
`TCA` = m11 + within-block lag-1 autocovariance R1^mm         -> 0.801/0.728.
`Order-TCA` (self-lag fingerprint as an extra block-order term) failed (T0 no
gain; T5 +3.55pp, CI crossing 0).  The remaining block-order error is still the
dominant residual (order 0.850/0.750 on DSADS).  E2 asks whether the
**cross-block** lag covariance

    R_l^{mn} = E[ x_t^m (x_{t+l}^n)^T ] / (sd^m_a sd^n_b)   (l = 1, optionally 2)

carries block-identity information the zero-lag FGW block cost does not.

GROUP ACTION (the decisive point)
---------------------------------
A corruption is y^t = P_t x^{pi(t)} with an INDEPENDENT signed axis permutation
P_t in SP48 per block (see r_dai.corrupt).  Hence

    R_l^{mn}  ->  P_m R_l^{mn} P_n^T          (independent left / right action)

The only invariants of a 3x3 matrix under independent left/right O(3) are its
SINGULAR VALUES (max_{P,Q} <A,P B Q^T> = <sv(A),sv(B)>, so
min ||A - P B Q^T||_F^2 = ||sv(A)-sv(B)||^2).  Therefore, for m != n,
  * trace(R^{mn}), ||R - R^T||, cos(R^{mn}, R^{mm}) are NOT invariants -- they
    are invariants only when m == n (the two actions coincide).  They are kept
    ONLY as an explicitly NON-invariant control arm (`naive`).
  * the primary descriptor is the 3 singular values of R_1^{mn}
    (`sv1`), plus lag-2 (`sv12`) and a zero-lag control (`sv0`).

Note sv(R) = sv(R^T), so an sv descriptor is blind to the *direction* of the
lead-lag coupling (it measures the coupling-strength spectrum only).  `naive`
is the direction-sensitive (but non-invariant) sensitivity arm.

BLOCK-ORDER COST
----------------
  hung  : B[t,s] = mean_n || d_tgt[t,n] - d_src[s,n] ||^2      (spec: Hungarian)
  icm   : as hung but the neighbour index n uses the deployed FGW map q0, 2 sweeps
  qap   : exact global optimum over S_M of  sum_t mean_n ||d_tgt[t,n] -
          d_src[q(t),q(n)]||^2  (M<=7 -> M!<=5040 exact enumeration).  Relational
          cost => Hungarian can only approximate it.

Fusion (spec):  B = z(B_FGW) + lam * z(B_cross),   lam in {0,0.1,0.3,1,3}.
For qap the same fusion is applied to the z-scored QAP objective.

WITHIN-BLOCK LAYER (step 3)
---------------------------
After the order is fixed the within-block decoder stays TCA (m11 + lag1).
Optional extra: the block's cross-lag "row summary"

    W^m = sum_{n != m} R1^{mn} (R1^{nm})^T        (9 dim)

transforms as  W^m -> P_m W^m P_m^T -- i.e. it depends on the block's OWN group
element only, so it plugs into the same inverse transform as C / R1^mm.
Feature `cl` = m11 + lag1 + W^m (29-dim single Gaussian).

OUTPUT
------
  _crosslag_T0.jsonl / _crosslag_T5.jsonl  (36 cells each)
  one row per (ds, fold, order-arm, solver, desc, lam, within-arm) with
  bmap / true_bmap / kvec / true_k / f48 / order / f1.

SELF-CHECK
----------
`lambda=0` reduces to the deployed FGW block order + TCA within, which must
reproduce Order-TCA's `lam=0` line exactly (DSADS: f48 0.750 / order 0.850
as the library mean; f0 alone 0.800 / 1.000).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in ("par", "fair", "review", "xdom", "deep5", "deep6", "deep7",
           "align7", "align"):
    sys.path.insert(0, os.path.join(HAR, _p))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import fair_lib as FL                        # noqa: E402
import deep3_lib as D3                       # noqa: E402
import deep5_lib as D5                       # noqa: E402
import deep7_lib as D7                       # noqa: E402
import align7_lib as A7                      # noqa: E402
import par_lib as PAR                        # noqa: E402
import xdom_lib as XL                        # noqa: E402
import cmttta_probe2 as P2                   # noqa: E402
import cmttta_full as CF                     # noqa: E402
from cmttta_v2 import split_idx, pred_from   # noqa: E402
from lag_anchor import lag_features, fit_cost  # noqa: E402
from order_tca import fgw_block_cost          # noqa: E402

N48 = 48
LIB5 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
        "xd_RealWorld_multi", "xd_Opportunity_multi")
LAMS = (0.0, 0.1, 0.3, 1.0, 3.0)
DESC_NAMES = ("sv1", "sv12", "sv0", "sv1n", "naive")
# (order-arm name, descriptor, solver)
ORDER_ARMS = (("sv1_qap", "sv1", "qap"),
              ("sv1_hung", "sv1", "hung"),
              ("sv1_icm", "sv1", "icm"),
              ("sv12_qap", "sv12", "qap"),
              ("sv0_qap", "sv0", "qap"),
              ("naive_qap", "naive", "qap"))


def _sub(a, n):
    if len(a) <= n:
        return a
    idx = np.unique(np.linspace(0, len(a) - 1, n).astype(int))
    return a[idx]


def zs(X):
    X = np.asarray(X, np.float64)
    return (X - X.mean()) / (X.std() + 1e-12)


# ======================================================================== #
# 0.  cross-block lag covariance matrices
# ======================================================================== #
def cross_mats(Xraw, M, lag):
    """(n,C,T) -> (n,M,M,3,3):  R[m,n] = E[x^m_t (x^n_{t+lag})^T] / (sd^m sd^n).

    Per-window DC removal; per-window per-channel sd normalisation (matches
    lag_anchor.lag_features).  lag=0 -> normalised zero-lag cross-covariance.
    """
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    assert C == 3 * M, (C, M)
    Y = X - X.mean(axis=2, keepdims=True)
    sd = np.sqrt(np.maximum((Y ** 2).mean(axis=2), 1e-12))           # (n,C)
    Tl = max(T - lag, 1)
    A = Y[:, :, :Tl] if lag > 0 else Y
    B = Y[:, :, lag:] if lag > 0 else Y
    Rall = np.matmul(A, B.transpose(0, 2, 1)) / Tl                   # (n,C,C)
    den = sd[:, :, None] * sd[:, None, :]
    Rn = Rall / np.maximum(den, 1e-12)
    R = Rn.reshape(n, M, 3, M, 3).transpose(0, 1, 3, 2, 4)           # (n,M,M,3,3)
    return np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)


def w1_mats(R1, R2, M):
    """Per-window within-block cross-lag summary

        W^m = sum_{n != m} R1^{mn} (R2^{mn})^T              (9 dim)

    Group law: both factors share the same (left m, right n) action, so the
    right actions cancel and  W^m -> P_m W^m P_m^T  -- i.e. it depends on the
    block's OWN group element only and plugs into the same inverse transform as
    C / R1^{mm}.  (A pair R1^{mn} (R1^{nm})^T would NOT be covariant: the two
    factors carry different left indices, verified in `selftest`.)
    Asymmetric (lag1 vs lag2) so it retains some orientation information.
    Returns (M, n_win, 9).
    """
    n = R1.shape[0]
    out = np.zeros((M, n, 9), np.float64)
    for m in range(M):
        acc = np.zeros((n, 3, 3), np.float64)
        for q in range(M):
            if q == m:
                continue
            acc += np.einsum("nac,nbc->nab", R1[:, m, q], R2[:, m, q])
        out[m] = acc.reshape(n, 9)
    return out


# ======================================================================== #
# 1.  pair descriptors (group invariants)  -> (M,M,d)
# ======================================================================== #
def _sv(R):
    return np.linalg.svd(R, compute_uv=False)


def desc_set(P0, P1, P2, M, name):
    fm = {k: np.array([[float(np.linalg.norm(P1[m, n])) for n in range(M)]
                       for m in range(M)]) for k in (0,)}
    D = np.zeros((M, M, {"sv1": 3, "sv12": 6, "sv0": 3, "sv1n": 4,
                         "naive": 7}[name]), np.float64)
    for m in range(M):
        for n in range(M):
            sv1 = _sv(P1[m, n])
            if name == "sv1":
                v = sv1
            elif name == "sv12":
                v = np.concatenate([sv1, _sv(P2[m, n])])
            elif name == "sv0":
                v = _sv(P0[m, n])
            elif name == "sv1n":
                diag = np.sqrt(max(fm[0][m, m] * fm[0][n, n], 1e-12))
                v = np.concatenate([sv1, [fm[0][m, n] / diag]])
            else:                                     # naive: NOT an invariant
                a, b = P1[m, n], P1[n, m].T
                asym = (np.linalg.norm(a - a.T)
                        / max(np.linalg.norm(a) + np.linalg.norm(a.T), 1e-12))
                tr = float(np.trace(a))
                dn = max(np.linalg.norm(a) * fm[0][m, m], 1e-12)
                cosmm = float(np.sum(a * P1[m, m]) / dn)
                dn2 = max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
                corrnm = float(np.sum(a * b) / dn2)
                v = np.concatenate([sv1, [asym, tr, cosmm, corrnm]])
            D[m, n] = v
    return np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)


def desc_all(P0, P1, P2, M):
    return {k: desc_set(P0, P1, P2, M, k) for k in DESC_NAMES}


# ======================================================================== #
# 2.  block order  (Hungarian / ICM / exact QAP)
# ======================================================================== #
def cross_cost(dsrc, dtgt, M, q=None):
    """B[t,s] = mean_n ||d_tgt[t,n] - d_src[s, q(n)]||^2  (q maps neighbour
    target-index -> source-index; q=None -> identity neighbour)."""
    ar = np.arange(M)
    B = np.empty((M, M), np.float64)
    for t in range(M):
        for s in range(M):
            b = dsrc[s, ar] if q is None else dsrc[s, q]
            B[t, s] = float(((dtgt[t] - b) ** 2).sum(1).mean())
    return B


def solve_order(B):
    return CF.solve_order(np.asarray(B, np.float64))[0]


def dist_tensor(dsrc, dtgt, M):
    d = dtgt[:, :, None, None, :] - dsrc[None, None, :, :, :]
    return (d ** 2).sum(-1)                       # [t,n,s,m]


_PERM_CACHE = {}


def all_perms(M):
    if M not in _PERM_CACHE:
        _PERM_CACHE[M] = np.array(list(itertools.permutations(range(M))), np.int64)
    return _PERM_CACHE[M]


def qap_J(Dlt, qs, M):
    """J[q] = sum_t mean_n Dlt[t,n,q(t),q(n)]  for every q in qs."""
    idxT = np.arange(M)[:, None]
    idxN = np.arange(M)[None, :]
    J = np.empty(len(qs), np.float64)
    for i, q in enumerate(qs):
        J[i] = Dlt[idxT, idxN, q[:, None], q[None, :]].mean(1).sum()
    return J


def bmap_qap(dsrc, dtgt, M, zf=None, lam=1.0):
    Dlt = dist_tensor(dsrc, dtgt, M)
    qs = all_perms(M)
    J = qap_J(Dlt, qs, M)
    Jz = (J - J.mean()) / (J.std() + 1e-12)
    if zf is None:
        return qs[int(np.argmin(Jz))]
    ar = np.arange(M)
    F = zf[ar[None, :], qs].sum(1)
    Fz = (F - F.mean()) / (F.std() + 1e-12)
    return qs[int(np.argmin(Jz + lam * Fz))]


def bmap_hung(dsrc, dtgt, M, zf=None, lam=1.0, q=None):
    B = cross_cost(dsrc, dtgt, M, q=q)
    S = zs(B) if zf is None else zf + lam * zs(B)
    return solve_order(S)


def bmap_icm(dsrc, dtgt, M, q0, zf=None, lam=1.0, sweeps=2):
    q = np.asarray(q0, np.int64)
    for _ in range(sweeps):
        q = bmap_hung(dsrc, dtgt, M, zf=zf, lam=lam, q=q)
    return q


def bmap_arm(desc, solver, Ds, Dt, M, zf, lam, q0):
    """lam=None -> cross-lag only (no FGW term)."""
    z = None if lam is None else zf
    l = 1.0 if lam is None else lam
    if solver == "qap":
        return bmap_qap(Ds[desc], Dt[desc], M, zf=z, lam=l)
    if solver == "hung":
        return bmap_hung(Ds[desc], Dt[desc], M, zf=z, lam=l)
    if solver == "icm":
        return bmap_icm(Ds[desc], Dt[desc], M, q0=q0, zf=z, lam=l, sweeps=2)
    raise ValueError(solver)


# ======================================================================== #
# 3.  within-block features (TCA and TCA + cross-lag summary)
# ======================================================================== #
def feats_cl(g, C, L, W):
    return np.concatenate([P2.feat_m11(g, C), L, W], axis=1)


def transform_cl(F, P):
    d = P2.T_m11(F[:, :11], P)
    R = np.asarray(F[:, 11:20]).reshape(-1, 3, 3)
    Rt = np.einsum("ji,njk,kl->nil", P, R, P)
    Q = np.asarray(F[:, 20:29]).reshape(-1, 3, 3)
    Qt = np.einsum("ji,njk,kl->nil", P, Q, P)
    return np.concatenate([d, Rt.reshape(-1, 9), Qt.reshape(-1, 9)], axis=1)


def fit_cost_cl(Fs, Ft, M, cap=1200):
    """Single Gaussian per source block on feats_cl, Mahalanobis cost tensor."""
    dd = Fs[0].shape[1]
    E = np.empty((M, M, N48), np.float64)
    mods = []
    for s in range(M):
        F = _sub(Fs[s], cap)
        mu = F.mean(0)
        Sg = np.cov(F.T)
        jit = 1e-6 * max(float(np.trace(Sg)) / dd, 1e-12)
        Sg = Sg + jit * np.eye(dd)
        sgn, ld = np.linalg.slogdet(Sg)
        if not np.isfinite(ld) or sgn <= 0:
            raise ValueError("singular source covariance (constant block?)")
        mods.append((mu, np.linalg.inv(Sg), 0.5 * float(ld)))
    for t in range(M):
        F0 = Ft[t]
        Fcat = np.concatenate([transform_cl(F0, P) for P in D3.SP48], 0)
        n = F0.shape[0]
        for s in range(M):
            mu, Pi, ld = mods[s]
            d = Fcat - mu
            q = np.einsum("ij,jk,ik->i", d, Pi, d)
            E[t, s] = 0.5 * q.reshape(N48, n).mean(1) + ld
    return E


# ======================================================================== #
# 4.  one cell
# ======================================================================== #
def run_cell(ds, fold, sds, arch="T0", lams=LAMS):
    t0 = time.perf_counter()
    import r_dai as R
    cell = FL.make_cell(ds, int(fold), perm_seed=1, level="signed")
    M = int(cell["M"])
    mu, sd = cell["mu"], cell["sd"]
    clean0 = (np.asarray(cell["Z_O"]) * sd[None, :, None]
              + mu[None, :, None]).astype(np.float32)
    P, kinj = R.make_arch(arch, M, fold)
    clean = R.corrupt(clean0, P, kinj, M) if arch != "T0" else clean0
    tb = np.array([int(P[3 * t]) // 3 for t in range(M)], np.int64)
    tk = np.array([int(kinj[t]) for t in range(M)], np.int64)
    cell["X_obs_raw"] = clean
    cell["Z_L"] = FL._std(clean, mu, sd)
    D, Ex, how = split_idx(cell, ds, sds["y"][cell["ite"]])
    sub_ = dict(cell)
    sub_["X_obs_raw"] = clean[D]
    sub_["Z_L"] = cell["Z_L"][D]
    yE = sds["y"][cell["ite"]][Ex]
    dec = FL.decode_cell(sub_, with_full=False)
    bmap_fgw = np.asarray(dec["bmap_saug"], np.int64)

    # ---- FGW block cost (identical recipe to order_tca.py) ----------------
    Xref_std = FL._std(cell["Xref_raw"], mu, sd)
    Rf = D5.feats(Xref_std)
    Qf = D5.feats(cell["Z_L"][D])
    Blk = fgw_block_cost(D7.base_costs_saug(Qf, Rf)[0], M)
    del Rf, Qf
    zf = zs(Blk)

    # ---- cross-block lag descriptors --------------------------------------
    Xs = np.asarray(cell["Xref_raw"])
    Xt = clean[D]
    Ps = (cross_mats(Xs, M, 0), cross_mats(Xs, M, 1), cross_mats(Xs, M, 2))
    Pt = (cross_mats(Xt, M, 0), cross_mats(Xt, M, 1), cross_mats(Xt, M, 2))
    Ds = desc_all(Ps[0].mean(0), Ps[1].mean(0), Ps[2].mean(0), M)
    Dt = desc_all(Pt[0].mean(0), Pt[1].mean(0), Pt[2].mean(0), M)

    # ---- within-block TCA (m11 + lag1), pre-registered --------------------
    gs, Cs = P2.block_window_feats(Xs, M)
    gt, Ct = P2.block_window_feats(Xt, M)
    Ls = lag_features(Xs, M)
    Lt = lag_features(Xt, M)
    Fs = [np.concatenate([P2.feat_m11(gs[:, m], Cs[:, m]), Ls[:, m]], 1)
          for m in range(M)]
    Ft = [np.concatenate([P2.feat_m11(gt[:, m], Ct[:, m]), Lt[:, m]], 1)
          for m in range(M)]
    E_tca = fit_cost(Fs, Ft, M, "m11+lag")

    # ---- within-block TCA + cross-lag summary W^m -------------------------
    Ws = w1_mats(Ps[1], Ps[2], M)
    Wt = w1_mats(Pt[1], Pt[2], M)
    Fs2 = [np.concatenate([Fs[m], Ws[m]], 1) for m in range(M)]
    Ft2 = [np.concatenate([Ft[m], Wt[m]], 1) for m in range(M)]
    E_cl = fit_cost_cl(Fs2, Ft2, M)

    def score(E, bmap):
        bmap = np.asarray(bmap, np.int64)
        ks = np.array([int(np.argmin(E[t, int(bmap[t])])) for t in range(M)])
        ok = [(int(bmap[t]) == int(tb[t])) and (int(ks[t]) == int(tk[t]))
              for t in range(M)]
        ordok = [int(bmap[t]) == int(tb[t]) for t in range(M)]
        pred, sign, _ = pred_from(E, bmap)
        X = FL.aligned_from_observed(cell, "recover", "A",
                                     CF.dec_with(dec, pred, sign, bmap))[Ex]
        return dict(f48=float(np.mean(ok)), order=float(np.mean(ordok)),
                    f1=float(FL._f1(sds["model"], X, yE, int(sds["K"]))),
                    bmap=[int(x) for x in bmap], kvec=[int(x) for x in ks])

    rows = []

    def emit(within, E, order_arm, solver, desc, lam, bmap):
        r = dict(ds=ds, fold=int(fold), arch=arch, M=M, split=how,
                 within=within, order_arm=order_arm, solver=solver, desc=desc,
                 lam=(float(lam) if lam is not None else None),
                 true_bmap=[int(x) for x in tb], true_k=[int(x) for x in tk])
        r.update(score(E, bmap))
        rows.append(r)

    # references
    bm_fgw = solve_order(Blk)                       # == order_tca lam=0
    emit("tca", E_tca, "fgw", "farm", None, 0.0, bm_fgw)
    emit("tca", E_tca, "oracle_bmap", None, None, None, tb)
    for desc in ("sv1", "sv0", "naive"):
        emit("tca", E_tca, "%s|ONLY" % desc, "qap", desc, None,
             bmap_arm(desc, "qap", Ds, Dt, M, zf, None, bm_fgw))
    emit("tca", E_tca, "ordertca|ONLY", "hung", None, None,
         _ordertca_only(cell["Xref_raw"], Xt, M))

    # main sweep, within = TCA
    for arm, desc, solver in ORDER_ARMS:
        for lam in lams:
            if lam == 0.0:
                bm = bm_fgw
            else:
                bm = bmap_arm(desc, solver, Ds, Dt, M, zf, lam, bm_fgw)
            emit("tca", E_tca, arm, solver, desc, lam, bm)

    # within-arm with the cross-lag summary feature
    emit("cl", E_cl, "fgw", "farm", None, 0.0, bm_fgw)
    for lam in lams:
        bm = (bm_fgw if lam == 0.0
              else bmap_arm("sv1", "qap", Ds, Dt, M, zf, lam, bm_fgw))
        emit("cl", E_cl, "sv1_qap", "qap", "sv1", lam, bm)

    print("[xl] %-18s f%d %s M=%d | fgw %.3f | sv1_qap l1 %.3f | sv0 l1 %.3f "
          "| ordertca %.3f | cl %.3f (%.1fs)"
          % (ds, fold, arch, M, rows[0]["f48"],
             _get(rows, "tca", "sv1_qap", 1.0),
             _get(rows, "tca", "sv0_qap", 1.0),
             _get(rows, "tca", "ordertca|ONLY", None),
             _get(rows, "cl", "sv1_qap", 1.0),
             time.perf_counter() - t0), flush=True)
    return rows


def _get(rows, within, arm, lam):
    for r in rows:
        if r["within"] == within and r["order_arm"] == arm:
            if lam is None or r["lam"] == lam:
                return r["f48"]
    return float("nan")


def _ordertca_only(Xsrc, Xtgt, M):
    from order_tca import block_desc as ot_desc
    ds_s = ot_desc(Xsrc, M)
    ds_t = ot_desc(Xtgt, M)
    sc = ds_s.std(0) + 1e-8
    B = ((((ds_t[:, None, :] - ds_s[None, :, :]) / sc) ** 2)).sum(-1)
    return solve_order(B)


# ======================================================================== #
# 5.  group-invariance self test (bug audit, synthetic)
# ======================================================================== #
def selftest():
    out = {}
    rng = np.random.default_rng(0)
    M, T, n = 3, 200, 600
    ar = (0.15, 0.55, 0.85)
    e = rng.normal(0, 1, (n, 3 * M, T))
    base = np.empty_like(e)
    for m in range(M):
        x = np.zeros((n, 3, T))
        for t in range(1, T):
            x[:, :, t] = ar[m] * x[:, :, t - 1] + e[:, 3 * m:3 * m + 3, t]
        base[:, 3 * m:3 * m + 3, :] = x
    base[:, 3:6, 1:] += 0.6 * base[:, 0:3, :-1]
    base[:, 6:9, 2:] += 0.9 * base[:, 3:6, :-2]
    P0 = tuple(cross_mats(base, M, l).mean(0) for l in (0, 1, 2))
    D0 = desc_all(P0[0], P0[1], P0[2], M)
    W0 = w1_mats(cross_mats(base, M, 1), cross_mats(base, M, 2), M).mean(1)
    worst = {k: 0.0 for k in DESC_NAMES}
    wworst = 0.0
    for _ in range(8):
        X = np.array(base)
        Pb = []
        for m in range(M):
            Pm = D3.SP48[rng.integers(N48)]
            Pb.append(Pm)
            X[:, 3 * m:3 * m + 3, :] = np.einsum(
                "ij,njt->nit", Pm, X[:, 3 * m:3 * m + 3, :])
        P1 = tuple(cross_mats(X, M, l).mean(0) for l in (0, 1, 2))
        D1 = desc_all(P1[0], P1[1], P1[2], M)
        for k in DESC_NAMES:
            sc = max(np.abs(D0[k]).max(), 1e-9)
            worst[k] = max(worst[k], float(np.abs(D1[k] - D0[k]).max() / sc))
        # W^m must be GROUP-COVARIANT: W1_m == P_m W0_m P_m^T
        W1 = w1_mats(cross_mats(X, M, 1), cross_mats(X, M, 2), M).mean(1)
        for m in range(M):
            exp = Pb[m] @ W0[m].reshape(3, 3) @ Pb[m].T
            sc = max(np.abs(W0[m]).max(), 1e-9)
            wworst = max(wworst,
                         float(np.abs(W1[m] - exp.reshape(9)).max() / sc))
    out["desc_invariance_rel_err"] = worst
    out["w1_covariance_rel_err"] = wworst
    # direction: block permutation must be recovered by each desc (qap)
    import r_dai as R
    pi = np.array([1, 2, 0])
    Pp = np.empty(3 * M, np.int64)
    for t in range(M):
        Pp[3 * t:3 * t + 3] = 3 * int(pi[t]) + np.arange(3)
    Xp = R.corrupt(base, Pp, np.full(M, R.K_ID, np.int64), M)
    P1 = tuple(cross_mats(Xp, M, l).mean(0) for l in (0, 1, 2))
    D1 = desc_all(P1[0], P1[1], P1[2], M)
    out["truth_pi"] = [int(x) for x in pi]
    out["recovered"] = {k: [int(x) for x in bmap_qap(D0[k], D1[k], M)]
                        for k in DESC_NAMES}
    return out


# ======================================================================== #
# 6.  CLI
# ======================================================================== #
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run",
                    choices=["selftest", "check", "run"])
    ap.add_argument("--libs", default=",".join(LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--arch", default="T0")
    ap.add_argument("--lams", default=",".join(str(x) for x in LAMS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    if a.cmd == "selftest":
        print(json.dumps(selftest(), indent=1))
        return

    import torch
    torch.set_num_threads(1)
    dss = tuple(x for x in a.libs.split(",") if x)

    if a.cmd == "check":
        ds = dss[0]
        fold = int(a.folds.split(",")[0])
        nf = int(D5.n_folds_for(ds))
        model, K, st = A7.get_model7(ds, "concat", fold, 0, nf)[:3]
        rows = run_cell(ds, fold, dict(model=model, K=int(K), y=PAR.y_of(st)),
                        arch=a.arch, lams=tuple(float(x) for x in a.lams.split(",")))
        ref = []
        p = os.path.join(HAR, "review", "_ordertca_%s.jsonl" % a.arch)
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    if r["ds"] == ds and r["fold"] == fold:
                        ref.append(r)
        ref = {r["lam"]: r for r in ref}
        print("\n=== self-check %s f%d %s ===" % (ds, fold, a.arch))
        for r in rows:
            if r["within"] == "tca" and r["order_arm"] == "fgw":
                rr = ref.get(0.0)
                print("crosslag fgw lam0 : f48 %.3f order %.3f f1 %.4f bmap %s "
                      "kvec %s" % (r["f48"], r["order"], r["f1"], r["bmap"],
                                   r["kvec"]))
                if rr:
                    print("order_tca lam0    : f48 %.3f order %.3f f1 %.4f "
                          "bmap %s kvec %s"
                          % (rr["f48"], rr["order"], rr["f1"], rr["bmap"],
                             rr["kvec"]))
                    print("MATCH f48/order/f1/bmap/kvec: %s"
                          % (np.isclose(r["f48"], rr["f48"])
                             and np.isclose(r["order"], rr["order"])
                             and np.isclose(r["f1"], rr["f1"])
                             and r["bmap"] == rr["bmap"]
                             and r["kvec"] == rr["kvec"]))
        return

    lams = tuple(float(x) for x in a.lams.split(","))
    out = a.out or os.path.join(HAR, "review", "_crosslag_%s.jsonl" % a.arch)
    if os.path.exists(out) and a.out is None:
        os.remove(out)
    with open(out, "w", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            folds = (range(nf) if a.folds == "all"
                     else [int(x) for x in a.folds.split(",")])
            for fo in folds:
                if fo >= nf:
                    continue
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                for r in run_cell(ds, fo, dict(model=model, K=int(K),
                                               y=PAR.y_of(st)),
                                  arch=a.arch, lams=lams):
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
