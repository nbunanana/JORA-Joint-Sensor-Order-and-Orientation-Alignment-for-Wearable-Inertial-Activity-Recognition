"""deep2_lib -- dig the EM mechanism to the bone + break the AXIS-LEVEL rotational
ambiguity with a "gravity key".

Builds strictly on top of the align / align2 ... align6 / deep stack (NOTHING
shared is modified).  This module ADDS

  (0) GRAVITY / DC features
      The pipeline standardises every store per channel, which DELETES the DC
      (gravity projection).  Here we re-materialise the un-standardised windows
      and keep the per-channel mean `dc` (the gravity projection).  The per-block
      3-vector  g_s = (dc[3s], dc[3s+1], dc[3s+2])  is the *physical orientation
      anchor* of sensor block s.

  (1) FIVE genuinely iterative / probabilistic estimation frameworks (task 1)
      all with a likelihood / convergence meaning -- no more no-op EM:
        em_noop      : the CURRENT pipeline EM  (hard Hungarian + re-price)
                       -> shown to be a NO-OP here (rounds_that_changed == 0)
        em_hung      : one-shot Hungarian  (reference baseline)
        em_sinkhorn  : Sinkhorn-EM / entropic EM  (E: entropic coupling, M:
                       soft profile re-price, epsilon schedule)
        em_daem      : Deterministic-Annealing EM (Ueda & Nakano 1998): geometric
                       temperature schedule high -> low, several E/M steps / temp
        em_ga        : Graduated Assignment (Gold & Rangarajan 1996): DOUBLE
                       annealing (assignment sharpness beta + QAP penalty lambda)
                       with softassign + Sinkhorn bi-stochastic projection
        em_cpd       : CPD-style joint EM (Myronenko & Song, TPAMI 2010): a GMM
                       whose *continuous transform* is a per-block ORTHOGONAL
                       matrix R_t in O(3).  E: soft responsibilities
                       P ~ exp(-cost/eps); M: weighted Kabsch/Procrustes for R_t
                       + closed-form sigma^2.  The geometric coordinates are
                       gamma_c = dc_c * e_{axis(c)} so that an axis permutation is
                       exactly an orthogonal transform and a genuine mounting
                       rotation is recovered too.

  (2) the GRAVITY KEY  (task 2) -- two-layer decoding:
        block level  : rotation-INVARIANT block-affinity graph (stable)
        axis level   : gravity / sign-sensitive within-block matching of g_t vs g_s
      plus honest applicability boundaries (cross-domain, rotated mounting,
      low gravity contrast, noise).

  (3) PRIOR-AWARE DECODING ROUTE (task 3): choose `blockonly` (axis-identity
      prior) vs the full S_3 wr S_M search from *observable* evidence, with the
      SAFETY property that a "axes are permuted" deployment must not be routed to
      `blockonly` (which collapses to 0 there).

LABEL-FREE DISCIPLINE: every identity estimand uses only target-side windows /
feature bundles; `A2.assert_no_labels` is asserted at every entry point, and the
gravity key uses only UNLABELLED target windows.  All randomness is explicit.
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
           os.path.join(HAR, "align5"), os.path.join(HAR, "align6"),
           os.path.join(HAR, "xdom"), os.path.join(HAR, "xdom2"),
           os.path.join(HAR, "sym"), os.path.join(HAR, "deep")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align3_lib as A3          # noqa: E402
import align4_lib as A4          # noqa: E402
import align5_lib as A5          # noqa: E402
import align6_lib as A6          # noqa: E402
import xdom_lib as L             # noqa: E402
import deep_lib as DD            # noqa: E402  (baseline no-op EM + helpers)

ALL_DS = ["xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
          "xd_Opportunity_multi", "xd_RealWorld_multi", "xd_UCI_HAR_multi",
          "xd_WISDM_multi", "xd_DSADS_3pos", "xd_Opportunity_3pos",
          "xd_RealWorld_5pos"]
PROTO = dict(A5.PROTO)
SEEDS = (0, 1)
NF_MAX = int(A5.NF_MAX)
ALPHA = float(PROTO["alpha"])

feats = A5.feats
n_folds_for = A5.n_folds_for
window_idx = A5.window_idx

# which libraries actually RETAIN gravity (DC) -- measured, see _probe.py
GRAVITY_LIBS = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
                "xd_Opportunity_multi", "xd_RealWorld_multi",
                "xd_DSADS_3pos", "xd_Opportunity_3pos", "xd_RealWorld_5pos")
NOGRAVITY_LIBS = ("xd_UCI_HAR_multi", "xd_WISDM_multi")

FAM_SENSOR = "perm_sensor"
FAM_AXIS_G = "perm_axis_global"
FAM_AXIS_W = "perm_axis_within"
FAM_FULL = "perm_full"
FAMILIES = (FAM_SENSOR, FAM_AXIS_G, FAM_AXIS_W, FAM_FULL)


# =========================================================================== #
# label-free guard
# =========================================================================== #
def assert_bundle(F):
    A2.assert_no_labels(F)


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


# =========================================================================== #
# (0) gravity / DC extraction  (un-standardised materialisation)
# =========================================================================== #
def materialize_raw_dc(ds, idx, chunk=2048):
    """(X_std, dc, mu, sd): standardised windows (identical to
    L.materialize(std=True)) PLUS the per-channel RAW DC = gravity projection."""
    st = L.load(ds)
    C, T = int(st["C"]), int(st["T"])
    mu, sd = L.store_stats(ds)
    idx = np.asarray(idx, np.int64)
    X = np.empty((len(idx), C, T), dtype=np.float32)
    acc = np.zeros(C, np.float64)
    for i in range(0, len(idx), chunk):
        b = np.asarray(st["X"][idx[i:i + chunk]], dtype=np.float32)
        X[i:i + chunk] = b
        acc += b.sum(axis=(0, 2), dtype=np.float64)
    dc = acc / max(len(idx) * T, 1)
    X -= mu.reshape(1, -1, 1)
    X /= sd.reshape(1, -1, 1)
    np.nan_to_num(X, copy=False)
    return X, dc.astype(np.float64), np.asarray(mu, np.float64), np.asarray(sd, np.float64)


def geom_coords(dc, C):
    """gamma_c = dc_c * e_{axis(c)} in R^3.  Under an axis permutation pi the
    coordinate vector is permuted by the corresponding permutation MATRIX (an
    orthogonal transform) => a CPD M-step can recover it by Kabsch."""
    axis = np.arange(C) % 3
    G = np.zeros((C, 3), np.float64)
    G[np.arange(C), axis] = np.asarray(dc, np.float64)
    return G


def block_gravity(dc, M):
    return np.asarray(dc, np.float64).reshape(int(M), 3)


def gravity_contrast(dc):
    """How well the gravity vector separates the 3 axes of its block: the minimum
    relative gap of the sorted |components| across blocks (0 => axes
    indistinguishable by gravity alone).  A label-free applicability statistic."""
    dc = np.asarray(dc, np.float64)
    M = len(dc) // 3
    gaps = []
    for s in range(M):
        v = np.sort(np.abs(dc[3 * s:3 * s + 3]))[::-1]
        denom = max(v.sum(), 1e-12)
        gaps.append(min(v[0] - v[1], v[1] - v[2]) / denom)
    return float(np.min(gaps)) if gaps else float("nan")


# =========================================================================== #
# low-level: sinkhorn / hungarian / procrustes
# =========================================================================== #
def _sinkhorn(cost, eps, n_iter=120):
    Ct, Cs = cost.shape
    a = np.full(Ct, 1.0 / Ct)
    b = np.full(Cs, 1.0 / Cs)
    return A2.sinkhorn_log(np.asarray(cost, np.float64), a, b, float(eps), int(n_iter))


def _softmax_rows(L):
    L = np.asarray(L, np.float64)
    L = L - L.max(1, keepdims=True)
    E = np.exp(L)
    return E / np.maximum(E.sum(1, keepdims=True), 1e-300)


def _sinkhorn_bistoch(S, n_iter=30):
    S = np.asarray(S, np.float64)
    for _ in range(int(n_iter)):
        S = S / np.maximum(S.sum(1, keepdims=True), 1e-300)
        S = S / np.maximum(S.sum(0, keepdims=True), 1e-300)
    return S


def _hung(cost):
    return A.hungarian_assign(np.asarray(cost, np.float64))


def _orth_procrustes(A, B, W):
    """Weighted Kabsch: arg min_{R^T R = I} sum_{j,i} W[j,i] || a_j - R b_i ||^2.
    A (Ka,3), B (Kb,3), W (Ka,Kb) non-negative weights.  Returns R (3x3)."""
    H = np.asarray(A, float).T @ (np.asarray(W, float) @ np.asarray(B, float))
    try:
        U, _, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return np.eye(3)
    return U @ Vt


# =========================================================================== #
# (1) EM / iterative estimation frameworks
# =========================================================================== #
def em_hung(cost, M):
    """One-shot Hungarian (reference baseline).  Returns (pred, info)."""
    pred = _hung(cost)
    return pred, dict(rounds_that_changed=0, obj_hist=[float(np.sum(cost[np.arange(len(pred)), pred]))],
                      changes=[])


def em_noop(M0, Dt, Ds, M, n_iter=6):
    """The CURRENT pipeline EM: hard Hungarian + profile re-price.  Kept to be
    *disproved* (must report rounds_that_changed == 0 on these data)."""
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    pred = _hung(M0n)
    changes, hist = [], [float(np.sum(M0n[np.arange(Ct), pred]))]
    n_ch = 0
    for _ in range(int(n_iter)):
        T = DD.perm_mat(pred, Ct, Cs)
        sc = DD.em_struct_cost(M0n, Dt, Ds, T)
        cost = M0n + sc
        new = _hung(cost)
        ch = int(np.sum(new != pred))
        if ch:
            n_ch += 1
        changes.append(ch)
        hist.append(float(np.sum(cost[np.arange(Ct), new])))
        pred = new
    return pred, dict(rounds_that_changed=int(n_ch), changes=changes, obj_hist=hist)


def em_sinkhorn(base, Dt, Ds, M, n_iter=12, eps0=0.5, eps1=0.02,
                w_node=1.0, w_struct=1.0):
    """Sinkhorn-EM / entropic-regularised EM.  E-step = entropic coupling
    (log-domain Sinkhorn, likelihood = GMM with entropic prior); M-step = the
    structural profile re-price from the SOFT coupling; epsilon is annealed.
    Returns (pred, info)."""
    Ct, Cs = base.shape
    bn = base / max(base.max(), 1e-12)
    T = np.outer(np.full(Ct, 1.0 / Ct), np.full(Cs, 1.0 / Cs))
    eps_sched = np.geomspace(eps0, eps1, int(n_iter))
    hist, changes, prev = [], [], None
    n_ch = 0
    for it, e in enumerate(eps_sched):
        sc = DD.em_struct_cost(bn, Dt, Ds, T)
        cost = w_node * bn + w_struct * (sc / max(sc.max(), 1e-12))
        T = _sinkhorn(cost, e)
        pred = _hung(-T)
        if prev is not None and int(np.sum(pred != prev)):
            n_ch += 1
        prev = pred
        hist.append(float(np.sum(cost * T)))
    pred = _hung(-T)
    return pred, dict(rounds_that_changed=int(n_ch), obj_hist=hist,
                      T=T, n_iter=int(n_iter))


def em_daem(base, Dt, Ds, M, n_temp=8, inner=3, T0=1.0, T1=0.01,
            w_node=1.0, w_struct=1.0):
    """Deterministic-Annealing EM (Ueda & Nakano 1998): at each temperature do
    `inner` E/M steps with the soft assignment P ~ exp(-cost/T); temperature is
    lowered geometrically (continuation / homotopy on the free energy)."""
    Ct, Cs = base.shape
    bn = base / max(base.max(), 1e-12)
    T = np.outer(np.full(Ct, 1.0 / Ct), np.full(Cs, 1.0 / Cs))
    temps = np.geomspace(T0, T1, int(n_temp))
    hist, n_ch, prev, rounds = [], 0, None, []
    for temp in temps:
        for _ in range(int(inner)):
            sc = DD.em_struct_cost(bn, Dt, Ds, T)
            cost = w_node * bn + w_struct * (sc / max(sc.max(), 1e-12))
            P = _softmax_rows(-cost / max(temp, 1e-6))
            P = _sinkhorn_bistoch(P, 5)
            T = P
        pred = _hung(-T)
        if prev is not None:
            ch = int(np.sum(pred != prev))
            if ch:
                n_ch += 1
            rounds.append(ch)
        prev = pred
        hist.append(float(np.sum(cost * P)))
    pred = _hung(-T)
    return pred, dict(rounds_that_changed=int(n_ch), obj_hist=hist,
                      changes=rounds, T=T)


def em_ga(base, Ds, Dt, M, n_iter=30, beta0=1.0, beta1=25.0,
          lam0=0.1, lam1=1.0, s=0.3):
    """Graduated Assignment (Gold & Rangarajan 1996) on the QAP
    max vec(X)^T L vec(X) with L = node similarity + structural compatibility.
    DOUBLE annealing: assignment sharpness beta and structural weight lambda;
    softassign + Sinkhorn bi-stochastic projection.  Returns (pred, info)."""
    C = base.shape[0]
    Q = np.exp(-base / max(base.std(), 1e-6))                 # (Ct,Cs) node sim
    sim_t = np.exp(-(Dt ** 2) / (2 * s ** 2))
    sim_s = np.exp(-(Ds ** 2) / (2 * s ** 2))
    E = np.exp(-((sim_t[:, None, :, None] - sim_s[None, :, None, :]) ** 2)
               / (2 * s ** 2))                               # (Ct,Cs,Ct,Cs)
    it = np.repeat(np.arange(C), C)
    is_ = np.tile(np.arange(C), C)
    keep = (it[:, None] == it[None, :]) == (is_[:, None] == is_[None, :])
    E = E * keep.reshape(C, C, C, C)
    S = np.ones((C, C)) / C
    betas = np.geomspace(beta0, beta1, int(n_iter))
    lams = np.geomspace(lam0, lam1, int(n_iter))
    hist, n_ch, prev, changes = [], 0, None, []
    for b, lam in zip(betas, lams):
        V = np.einsum("iakb,kb->ia", E, S)
        L_ = Q + lam * V
        S = _softmax_rows(b * (L_ - L_.max()))
        S = _sinkhorn_bistoch(S, 10)
        pred = _hung(-S)
        if prev is not None:
            ch = int(np.sum(pred != prev))
            if ch:
                n_ch += 1
            changes.append(ch)
        prev = pred
        hist.append(float(np.sum(L_ * S)))
    pred = _hung(-S)
    return pred, dict(rounds_that_changed=int(n_ch), obj_hist=hist,
                      changes=changes, T=S)


def em_cpd(base, gamma_s, gamma_t, M, n_iter=15, eps0=0.2, eps1=0.02,
           lam=2.0, w_node=1.0, use_geo=True, geo_tol=1e-6, warm_base=True):
    """CPD-style joint EM (Myronenko & Song, TPAMI 2010) for channel identity.

    GMM : target channel j is a noisy observation of source channel i after a
    per-block orthogonal transform R_{b(j)} in O(3) acting on the 3-D geometric
    coordinate gamma = dc * e_axis :

        gamma_t[j]  ~  N( R_{b(j)} gamma_s[i] , sigma^2 I )

    E-step : P[j,i] ~ Sinkhorn( exp( -( bn + lam*||gamma_t[j] - R_{b(j)}
             gamma_s[i]||^2 / sigma^2 ) / eps ) )
    M-step : R_t  <- weighted Kabsch( {(gamma_t[j], gamma_s[i])}_{j in blk t} ; P )
             sigma^2 <- weighted mean residual (closed form)
    eps annealed 0.2 -> 0.02.  Returns (pred, info).

    `use_geo=False` disables the geometric term (a pure Sinkhorn-EM control that
    shows how much of the gain comes from *gravity* rather than from the EM)."""
    Ct, Cs = base.shape
    bn = base / max(base.max(), 1e-12)
    if not use_geo or np.abs(gamma_s).max() < geo_tol:
        use_geo = False
    R = [np.eye(3) for _ in range(int(M))]

    def _gcost():
        g = np.empty((Ct, Cs), np.float64)
        for j in range(Ct):
            t = j // 3
            d = gamma_t[j][None, :] - gamma_s @ R[t].T
            g[j] = (d ** 2).sum(1)
        return g

    sigma2 = float(np.median(_gcost())) if use_geo else 1.0
    sigma2 = float(np.clip(sigma2, 0.05, 100.0))
    # warm start the coupling from the (block-informative) base cost
    T = _sinkhorn(bn, eps0) if warm_base else \
        np.outer(np.full(Ct, 1.0 / Ct), np.full(Cs, 1.0 / Cs))
    eps_sched = np.geomspace(eps0, eps1, int(n_iter))
    hist, n_ch, prev, changes, rot_dev = [], 0, None, [], []
    for e in eps_sched:
        # ---- E-step ----
        if use_geo:
            gcost = _gcost()
            cost = bn + lam * gcost / sigma2
        else:
            cost = bn.copy()
        T = _sinkhorn(cost, e)
        # ---- M-step ---- (restricted to the source block matched by the soft T)
        if use_geo:
            for t in range(int(M)):
                rows = np.arange(3 * t, 3 * t + 3)
                mass = np.array([T[rows, 3 * s:3 * s + 3].sum() for s in range(int(M))])
                s_star = int(np.argmax(mass))
                cs_ = np.arange(3 * s_star, 3 * s_star + 3)
                R[t] = _orth_procrustes(gamma_t[rows], gamma_s[cs_],
                                        T[np.ix_(rows, cs_)])
            gcost = _gcost()
            num = float((T * gcost).sum())
            den = float(T.sum())
            sigma2 = float(np.clip(num / max(den, 1e-12), 0.05, 100.0))
        # ---- rounding / convergence ----
        pred = _hung(-T)
        if prev is not None:
            ch = int(np.sum(pred != prev))
            if ch:
                n_ch += 1
            changes.append(ch)
        prev = pred
        hist.append(float(np.sum(cost * T)))
        dev = float(max(np.abs(np.round(np.abs(R[t])) - np.abs(R[t])).max()
                        for t in range(int(M))))
        rot_dev.append(dev)
    pred = _hung(-T)
    return pred, dict(rounds_that_changed=int(n_ch), obj_hist=hist,
                      changes=changes, T=T, rot_dev=rot_dev,
                      sigma2=float(sigma2), used_geo=bool(use_geo),
                      R=[np.asarray(r).tolist() for r in R])


# =========================================================================== #
# (2) the GRAVITY KEY
# =========================================================================== #
def grav_block_axis(dc_t_blk, dc_s_blk, signed=False):
    """Best axis permutation pi (slot axis b <- source axis pi[b]) matching the
    target block gravity vector to the source one.  Returns (pi, residual)."""
    best = None
    signs = [(1, 1, 1)]
    if signed:
        signs = list(itertools.product((1, -1), repeat=3))
    for pi in itertools.permutations(range(3)):
        v = np.asarray(dc_s_blk, float)[list(pi)]
        for sg in signs:
            w = v * np.asarray(sg, float)
            d = float(np.sum((np.asarray(dc_t_blk, float) - w) ** 2))
            if best is None or d < best[0] - 1e-15:
                best = (d, pi, sg)
    return best[1], best[0]


def grav_axis_map(dc_t_blk, dc_s_blk, signed=False):
    """pi with pi[b] = source axis placed at target slot axis b."""
    return grav_block_axis(dc_t_blk, dc_s_blk, signed=signed)[0]


def grav_twolevel(base, dc_tgt, dc_src, M, block_src=None):
    """Two-layer gravity decode:
      block level : Hungarian on the block-aggregated base cost (rotation
                    invariant -> stable);
      axis level  : per matched block, gravity-vector matching (sign sensitive).
    `dc_tgt[j]` is the DC of the channel currently in target slot j.
    Returns (pred, info)."""
    C = 3 * int(M)
    cost = np.asarray(base, float)
    Blk = np.empty((int(M), int(M)))
    for t in range(int(M)):
        for s in range(int(M)):
            Blk[t, s] = cost[t * 3:t * 3 + 3, s * 3:s * 3 + 3].mean()
    sig = _hung(Blk)                                 # target block t -> src block
    pred = np.empty(C, np.int64)
    axis_res = []
    for t in range(int(M)):
        s = int(sig[t])
        pi, res = grav_block_axis(dc_tgt[t * 3:t * 3 + 3], dc_src[s * 3:s * 3 + 3])
        axis_res.append(float(res))
        for b in range(3):
            pred[t * 3 + b] = s * 3 + int(pi[b])
    return pred, dict(block_map=sig.tolist(), axis_resid=axis_res,
                      dc_tgt=list(map(float, dc_tgt)), dc_src=list(map(float, dc_src)))


def grav_only(bd_blocks, dc_tgt, dc_src, M):
    """Gravity key using the TRUE block correspondence (upper reference for the
    axis level alone).  `bd_blocks` = truth block map (t -> source block)."""
    C = 3 * int(M)
    pred = np.empty(C, np.int64)
    for t in range(int(M)):
        s = int(bd_blocks[t])
        pi = grav_axis_map(dc_tgt[t * 3:t * 3 + 3], dc_src[s * 3:s * 3 + 3])
        for b in range(3):
            pred[t * 3 + b] = s * 3 + int(pi[b])
    return pred


def block_map_of(P, M):
    """source block carried by each target block under permutation P."""
    P = np.asarray(P, np.int64)
    return [int(P[3 * t] // 3) for t in range(int(M))]


# =========================================================================== #
# (3) PRIOR-AWARE DECODING ROUTE
# =========================================================================== #
def decode_blockonly(cost, M):
    return DD.decode_blockonly(cost, M)


def decode_gex(cost, M):
    return DD.decode_gex(cost, M)


def decode_flat(cost):
    return DD.decode_flat(cost)


def grav_block_conf(dc_t_blk, dc_s_blk, signed=False):
    """Decision statistics of the gravity key for one block:
      r1, r2      : best / second-best signed-permutation residuals
      margin      : (r2 - r1) / (r1 + r2)          in [0,1]  (0 => degenerate)
      explained   : r1 / (|dc_t|^2 + |dc_s|^2)     (small => gravity really
                    explains a signed permutation -> consistent mounting)
      pi          : the best permutation
    All label-free (uses only the target/source DC vectors)."""
    dt = np.asarray(dc_t_blk, float)
    ds = np.asarray(dc_s_blk, float)
    signs = [(1, 1, 1)] if not signed else list(itertools.product((1, -1), repeat=3))
    res = []
    for pi in itertools.permutations(range(3)):
        for sg in signs:
            w = ds[list(pi)] * np.asarray(sg, float)
            res.append((float(np.sum((dt - w) ** 2)), pi))
    res.sort(key=lambda x: x[0])
    r1, pi1 = res[0]
    r2 = res[1][0] if len(res) > 1 else r1
    energy = float(np.sum(dt ** 2) + np.sum(ds ** 2)) + 1e-9
    margin = (r2 - r1) / max(r1 + r2, 1e-12)
    explained = r1 / energy
    return dict(r1=float(r1), r2=float(r2), margin=float(margin),
                explained=float(explained), pi=pi1)


def gravity_confidence(dc_tgt, dc_src, M, block_map=None, signed=False):
    """Per-block + global confidence of the gravity key.  `block_map[t]` = source
    block matched to target block t (defaults to identity)."""
    if block_map is None:
        block_map = list(range(int(M)))
    per = []
    for t in range(int(M)):
        s = int(block_map[t])
        per.append(grav_block_conf(dc_tgt[3 * t:3 * t + 3], dc_src[3 * s:3 * s + 3],
                                   signed=signed))
    return dict(per=per,
                min_margin=float(min(p["margin"] for p in per)),
                max_explained=float(max(p["explained"] for p in per)),
                n_nonidentity=int(sum(1 for p in per if tuple(p["pi"]) != (0, 1, 2))))


def gravity_usable(dc_tgt, dc_src, M, block_map=None, tau=0.40, rho=0.20):
    """Label-free applicability test: gravity is usable iff it is alive AND its
    per-block decision margins are all > tau AND it explains the DC (mounting
    consistent, explained < rho)."""
    alive = (np.abs(dc_src).max() > 1e-3) and (np.abs(dc_tgt).max() > 1e-3)
    if not alive:
        return False, dict(alive=False)
    conf = gravity_confidence(dc_tgt, dc_src, M, block_map)
    ok = (conf["min_margin"] > tau) and (conf["max_explained"] < rho)
    return bool(ok), conf


def grav_fused(base, dc_tgt, dc_src, M, lam=1.0):
    """Gravity key as an ADDITIVE node-cost dimension (robust fusion):
        cost = base_norm + lam * |dc_tgt[j] - dc_src[i]|_norm ,  decode G_exact.
    Does not hard-commit to a block map (the base cost keeps the block order)."""
    bn = np.asarray(base, float) / max(np.asarray(base, float).max(), 1e-12)
    dcc = np.abs(np.asarray(dc_tgt, float)[:, None] - np.asarray(dc_src, float)[None, :])
    dcc = dcc / max(dcc.max(), 1e-12)
    return decode_gex(bn + lam * dcc, M)


def grav_fused_conf(base, dc_tgt, dc_src, M, lam=1.0, tau=0.40, rho=0.20):
    """Fused gravity key gated by the (label-free) gravity usability test:
    uses `grav_fused` when gravity is usable, else the full S_3 wr S_M search."""
    sig = _hung(np.array([[np.asarray(base, float)[t * 3:t * 3 + 3,
                                                    s * 3:s * 3 + 3].mean()
                            for s in range(int(M))] for t in range(int(M))]))
    usable, conf = gravity_usable(dc_tgt, dc_src, M, list(map(int, sig)), tau, rho)
    if usable:
        return grav_fused(base, dc_tgt, dc_src, M, lam=lam), dict(mode="gravity", conf=conf)
    return decode_gex(base, M), dict(mode="full", gravity_usable=False, conf=conf)


def route_pred(base, dc_tgt, dc_src, M, contrast_thr=0.15, grav_tol=1e-3,
               tau=0.40, rho=0.20):
    """LITERAL task-3 router between `blockonly` (axis-identity prior) and the
    full S_3 wr S_M search, from OBSERVABLE evidence only.

    Safety rule (verified as a core property later): an axis permutation is only
    ruled OUT when gravity is ALIVE, its decision margins are all > tau (it can
    tell the axes apart) AND it explains the DC (mounting consistent), AND its
    best per-block axis map is the identity for every matched block.  In every
    other case we MUST use the full search (never risk the `blockonly` collapse).

    Returns (pred, info) with info['mode'] in {'blockonly','full'}."""
    C = 3 * int(M)
    cost = np.asarray(base, float)
    Blk = np.empty((int(M), int(M)))
    for t in range(int(M)):
        for s in range(int(M)):
            Blk[t, s] = cost[t * 3:t * 3 + 3, s * 3:s * 3 + 3].mean()
    sig = _hung(Blk)
    usable, conf = gravity_usable(dc_tgt, dc_src, M, list(map(int, sig)), tau, rho)
    nonid = int(conf.get("n_nonidentity", 0)) if usable else -1
    mode = "blockonly" if (usable and nonid == 0) else "full"
    pred = decode_blockonly(cost, M) if mode == "blockonly" else decode_gex(cost, M)
    return pred, dict(mode=mode, gravity_usable=bool(usable), block_map=sig.tolist(),
                      conf=conf, n_nonidentity_blocks=int(nonid))


def route_grav(base, dc_tgt, dc_src, M, tau=0.40, rho=0.20):
    """IMPROVED router: use the gravity key (block from the graph, axis from
    gravity) whenever gravity is usable; otherwise fall back to the full
    S_3 wr S_M search.  Subsumes `blockonly` (gravity returns the identity map on
    axis-identity deployments)."""
    sig = _hung(np.array([[np.asarray(base, float)[t * 3:t * 3 + 3,
                                                    s * 3:s * 3 + 3].mean()
                            for s in range(int(M))] for t in range(int(M))]))
    usable, conf = gravity_usable(dc_tgt, dc_src, M, list(map(int, sig)), tau, rho)
    if usable:
        pred, info = grav_twolevel(base, dc_tgt, dc_src, M, block_src=list(map(int, sig)))
        info["mode"] = "gravity"
        info["conf"] = conf
        return pred, info
    pred = decode_gex(base, M)
    return pred, dict(mode="full", gravity_usable=False, conf=conf)


def route_cons(base, dc_tgt, dc_src, M):
    """alias kept for backward-compat in the runner."""
    return route_grav(base, dc_tgt, dc_src, M)


# =========================================================================== #
# evaluation cell
# =========================================================================== #
def _rec(pred, P):
    r = A.recovery_stats(np.asarray(pred, np.int64), np.asarray(P, np.int64))
    return dict(exact=bool(r["exact"]), top1=float(r["top1"]),
                block_top1=float(r["block_top1"]), pred=[int(x) for x in np.asarray(pred, np.int64)])


def base_costs(Qf, Rf, alpha=ALPHA, eps=0.05, n_outer=60):
    """(base, cn, gw, Ds, Dt): the pipeline coupling cost + its parts."""
    assert_bundle(Qf)
    assert_bundle(Rf)
    Rn = A2.node_features(Rf).astype(np.float64)
    Qn = A2.node_features(Qf).astype(np.float64)
    Ds = A2.graph_dissim(Rf["pearson"])
    Dt = A2.graph_dissim(Qf["pearson"])
    Tj, _ = A2.fgw_matching(Rn, Qn, Ds, Dt, alpha=alpha, eps=eps, n_outer=n_outer)
    gw = A2._gw_grad(Dt, Ds, Tj)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    cn = A2.node_cost(Qn, Rn, "dim")
    cn = cn / max(cn.max(), 1e-12)
    base = (1.0 - alpha) * cn + alpha * gw
    return base, cn, gw, Ds, Dt


def methods_on_cell(base, cn, Ds, Dt, dc_tgt, dc_src, M, P, block_truth,
                    em_iters=12, em_noop_iters=6):
    """Run every framework on one cell.  Returns {name: (rec, extra)}."""
    C = 3 * int(M)
    gamma_s = geom_coords(dc_src, C)
    gamma_t = geom_coords(dc_tgt, C)
    out = {}

    def add(name, pred, extra=None):
        out[name] = (_rec(pred, P), extra or {})

    # --- baselines -------------------------------------------------------- #
    p, info = em_hung(base, M)
    add("em_hung", p, info)
    add("em_hung_gex", decode_gex(base, M), {})
    p, info = em_noop(cn, Dt, Ds, M, em_noop_iters)
    add("em_noop", p, info)                       # must be a no-op in S1-ish cells
    add("em_noop_gex", decode_gex(cn, M), {})

    # --- 4 genuine EM frameworks ----------------------------------------- #
    p, info = em_sinkhorn(base, Dt, Ds, M, n_iter=em_iters)
    add("em_sinkhorn", p, info)
    add("em_sinkhorn_gex",
        decode_gex(_struct_reprice(base, Dt, Ds, np.asarray(info["T"])), M),
        {"rounds_that_changed": info["rounds_that_changed"]})

    p, info = em_daem(base, Dt, Ds, M, n_temp=8, inner=3)
    add("em_daem", p, info)
    add("em_daem_gex",
        decode_gex(_struct_reprice(base, Dt, Ds, np.asarray(info["T"])), M), {})

    p, info = em_ga(base, Ds, Dt, M)
    add("em_ga", p, info)
    add("em_ga_gex", decode_gex(base, M), {})

    p, info = em_cpd(base, gamma_s, gamma_t, M, n_iter=em_iters, use_geo=True)
    add("em_cpd", p, info)
    add("em_cpd_gex", decode_gex(_geo_cost(base, gamma_s, gamma_t, M,
                                           [np.asarray(r) for r in info["R"]],
                                           info["sigma2"]), M),
        {k: info[k] for k in ("rounds_that_changed", "used_geo", "sigma2")})
    p, info_nogeo = em_cpd(base, gamma_s, gamma_t, M, n_iter=em_iters, use_geo=False)
    add("em_cpd_nogeo", p, info_nogeo)
    add("em_cpd_nogeo_gex", decode_gex(base, M), {})

    # --- gravity key ------------------------------------------------------ #
    p, info = grav_twolevel(base, dc_tgt, dc_src, M)
    add("grav_twolevel", p, info)
    add("grav_only_trueblk", grav_only(block_truth, dc_tgt, dc_src, M), {})
    add("blockonly", decode_blockonly(base, M), {})
    add("full_gex", decode_gex(base, M), {})
    add("grav_fused", grav_fused(base, dc_tgt, dc_src, M, lam=1.0), {})
    p, info = grav_fused_conf(base, dc_tgt, dc_src, M, lam=1.0)
    add("grav_fused_conf", p, info)

    # --- prior-aware routes ----------------------------------------------- #
    p, info = route_pred(base, dc_tgt, dc_src, M)
    add("route_bo", p, info)                      # literal blockonly-vs-full
    p, info = route_grav(base, dc_tgt, dc_src, M)
    add("route_grav", p, info)                    # improved (gravity) router

    return out


def _struct_reprice(base, Dt, Ds, T):
    """base + structural profile re-price from a soft coupling (a COST)."""
    bn = np.asarray(base, float) / max(np.asarray(base, float).max(), 1e-12)
    sc = DD.em_struct_cost(bn, Dt, Ds, np.asarray(T, float))
    return np.asarray(base, float) + sc / max(sc.max(), 1e-12)


def _geo_cost(base, gamma_s, gamma_t, M, R, sigma2):
    C = base.shape[0]
    g = np.empty_like(np.asarray(base, float))
    for j in range(C):
        t = j // 3
        d = gamma_t[j][None, :] - gamma_s @ R[t].T
        g[j] = (d ** 2).sum(1)
    return np.asarray(base, float) + g / max(sigma2, 1e-9)


def cell(ds, fold, seed, family=FAM_SENSOR, perm_seed=1, cap_ref=None,
         cap_test=None, n_folds=None, toffset=0.0, sigma=0.0, subset=None):
    """One evaluation cell: materialise ref/query, build features, run all
    frameworks.  Returns a JSON-able dict.

    toffset : a scalar rotation ANGLE (radius) applied to the target block frames
              (simulates a different mounting orientation: R(t) rotation about a
              fixed axis inside each 3-axis block).
    sigma   : additive white noise on the target windows.
    subset  : keep only the first `subset` target blocks (subset-missing)."""
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    n_folds = int(n_folds if n_folds is not None else n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])
    Xref, dc_src, _, _ = materialize_raw_dc(ds, itr)
    Xq0, dc_tgt0, _, _ = materialize_raw_dc(ds, ite)
    if sigma > 0:
        rngn = np.random.default_rng(700 + int(1000 * sigma) + C + int(fold))
        Xq0 = Xq0 + sigma * rngn.standard_normal(Xq0.shape).astype(np.float32)
    if abs(toffset) > 1e-9:
        # rotate each 3-axis block frame by angle `toffset` about the block's
        # "x" axis (a fixed world-frame rotation -> different mounting).
        ca, sa = math.cos(toffset), math.sin(toffset)
        Rw = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        Cm = C
        tmp = Xq0.reshape(Xq0.shape[0], M, 3, Xq0.shape[2])
        Xq0 = np.einsum("ab,nmbt->nmat", Rw, tmp).reshape(Xq0.shape[0], Cm, Xq0.shape[2])
        Xq0 = np.ascontiguousarray(Xq0, dtype=np.float32)
        dc_tgt0 = (Rw @ dc_tgt0.reshape(M, 3).T).T.reshape(C)
    P = A.gen_perm(C, family, A.perm_rng(family, perm_seed, C))
    Xq = A.apply_perm(Xq0, P)
    dc_tgt = np.asarray(dc_tgt0, float)[np.asarray(P, np.int64)]
    block_truth = block_map_of(P, M)
    if subset is not None and int(subset) < M:
        keep_blocks = list(range(int(subset)))
        keep = np.concatenate([3 * b + np.arange(3) for b in keep_blocks])
        Msrc = sorted({int(P[j] // 3) for j in keep})
        keep_s = np.concatenate([3 * s + np.arange(3) for s in Msrc])
        pos = {int(c): i for i, c in enumerate(keep_s)}
        P_sub = np.array([pos[int(P[j])] for j in keep], np.int64)
        src_block_pos = {int(s): i for i, s in enumerate(Msrc)}
        block_truth = [src_block_pos[int(P[3 * b] // 3)] for b in range(int(subset))]
        Xq = np.ascontiguousarray(Xq[:, keep, :])
        Xref = np.ascontiguousarray(Xref[:, keep_s, :])
        dc_tgt = dc_tgt[keep]
        dc_src = np.asarray(dc_src, float)[keep_s]
        C = len(keep); M = C // 3
        P = P_sub
    Rf = feats(Xref)
    Qf = feats(Xq)
    base, cn, gw, Ds, Dt = base_costs(Qf, Rf)
    res = methods_on_cell(base, cn, Ds, Dt, dc_tgt, dc_src, M, P, block_truth)
    recs = {k: v[0] for k, v in res.items()}
    extras = {k: {kk: vv for kk, vv in v[1].items() if kk not in ("R", "T")}
              for k, v in res.items()}
    dc_info = dict(
        dc_src=list(map(float, dc_src)), dc_tgt=list(map(float, dc_tgt)),
        grav_contrast_src=gravity_contrast(dc_src),
        grav_norm_src=list(map(float, np.linalg.norm(block_gravity(dc_src, M), axis=1))),
        grav_norm_tgt=list(map(float, np.linalg.norm(block_gravity(dc_tgt, M), axis=1))),
        gravity_retained=bool(ds in GRAVITY_LIBS))
    return dict(ds=ds, fold=int(fold), seed=int(seed), family=family,
                perm_seed=int(perm_seed), C=int(C), M=int(M), n_folds=int(n_folds),
                alpha=ALPHA, toffset=float(toffset), sigma=float(sigma),
                subset=(int(subset) if subset is not None else None),
                P=[int(x) for x in P],
                n_ref=int(len(itr)), n_test=int(len(ite)),
                rec=recs, extra=extras, dc=dc_info,
                seconds=float(time.perf_counter() - t0))


# =========================================================================== #
# gravity-key applicability boundary helpers (task 2 robustness)
# =========================================================================== #
def gravity_axis_accuracy(dc_tgt, dc_src, M, truth_axis_perms):
    """Axis-level accuracy of the gravity key given the TRUE block correspondence.
    truth_axis_perms[t] = tuple pi with stack axis b <- source axis pi[b]."""
    ok, tot = 0, 0
    infos = []
    for t in range(int(M)):
        pi = grav_axis_map(dc_tgt[t * 3:t * 3 + 3], dc_src[t * 3:t * 3 + 3])
        tp = tuple(int(x) for x in truth_axis_perms[t])
        ok += int(tuple(pi) == tp); tot += 1
        infos.append(dict(pi=list(pi), truth=list(tp), ok=bool(tuple(pi) == tp)))
    return (ok / max(tot, 1), infos)


def axis_perm_truth(P, M):
    """for perm_axis_* (block-identity) families: pi_t[b] = axis of the source
    channel placed in stack t's slot axis b."""
    P = np.asarray(P, np.int64)
    return [tuple(int(P[3 * t + b] - 3 * t) for b in range(3)) for t in range(int(M))]
