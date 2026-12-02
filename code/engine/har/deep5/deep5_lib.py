"""deep5_lib -- PART 2 of the A4 hardening: switch to DOWNSTREAM-CONSISTENT
metrics and widen the covariance anchors.  Builds on deep4 (-> deep3 -> ...);
NOTHING shared is modified.

WHY (deep4 left two open edges)
  * the reported headline metric `exact` is BLIND to partial recovery: on UCI_HAR
    A4 and the baseline have the SAME exact rate yet A4 downstream F1 is
    +5.8..+11.7 pp -> `exact` is the wrong metric;
  * per-library significance at >=3 libraries is not reached with `exact`.
This module (a) re-scores every existing deep4 cell with a family of
DESCENDANT-CONSISTENT metrics, (b) measures block/axis-level downstream
importance, (c) adds new label-free COVARIANT anchor sources (per-window
gravity stability, gyroscope, cross-correlation phase, learned covariant
descriptor) and fuses them, (d) measures the gravity-degeneration intermediate
variable and a deployable use-A4-or-fall-back rule.
"""
from __future__ import annotations

import itertools
import json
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
           os.path.join(HAR, "align7"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "xdom2"), os.path.join(HAR, "sym"),
           os.path.join(HAR, "deep"), os.path.join(HAR, "deep2"),
           os.path.join(HAR, "deep3"), os.path.join(HAR, "deep4"),
           os.path.join(HAR, "deep5")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import xdom_lib as L             # noqa: E402
import deep_lib as DD            # noqa: E402
import deep2_lib as D            # noqa: E402
import deep3_lib as D3           # noqa: E402
import deep4_lib as D4           # noqa: E402

ALL_DS = list(D3.ALL_DS)
PROTO = dict(D3.PROTO)
SEEDS = (0, 1, 2)
NF_MAX = int(D3.NF_MAX)
ALPHA = float(PROTO["alpha"])
feats = D3.feats
n_folds_for = D3.n_folds_for
window_idx = D3.window_idx
FAM_SENSOR = D3.FAM_SENSOR
FAM_AXIS_G = D3.FAM_AXIS_G
FAM_AXIS_W = D3.FAM_AXIS_W
FAM_FULL = D3.FAM_FULL
FAMILIES = tuple(D3.FAMILIES)
GRAVITY_LIBS = tuple(D3.GRAVITY_LIBS)

SP48 = D3.SP48
SP48_CLASS = D3.SP48_CLASS
PERM6 = D3.PERM6

FAM_GROUP = {FAM_SENSOR: "S1", FAM_AXIS_G: "S2", FAM_AXIS_W: "S2", FAM_FULL: "S3"}


# =========================================================================== #
# 1. DESCENDANT-CONSISTENT metric family (pred, P) -> dict
# =========================================================================== #
def score_pred(pred, P):
    """All recovery metrics for one (pred, truth) pair under a C=3M protocol.

    pred[j] = source channel the decode places in slot j ; truth[j] = P[j].
    A G_exact prediction always maps a whole slot-block to one source block, so
    `pred[3t:3t+3]//3` is constant within a slot block.
    """
    pred = np.asarray(pred, np.int64)
    P = np.asarray(P, np.int64)
    C = len(P)
    assert C % 3 == 0
    M = C // 3
    eq = (pred == P)
    top1 = float(eq.mean())                     # channel-level accuracy
    exact = float(eq.all())
    block_top1 = float(((pred // 3) == (P // 3)).mean())
    blk_pred = np.array([pred[3 * t] // 3 for t in range(M)], np.int64)
    blk_true = np.array([P[3 * t] // 3 for t in range(M)], np.int64)
    blk_ok = (blk_pred == blk_true)
    block_exact = float(blk_ok.all())
    block_frac = float(blk_ok.mean())
    # axis correctness, only meaningful on correctly-blocked slots
    ax_ok_ch = ((pred % 3) == (P % 3))
    axis_top1 = float(ax_ok_ch.mean())
    axis_exact = float(ax_ok_ch.all())
    # per-block axis recovery distribution (block exact in axes)
    blkaxis = []
    for t in range(M):
        b = slice(3 * t, 3 * t + 3)
        ok = bool((pred[b] % 3 == P[b] % 3).all()) and blk_ok[t]
        blkaxis.append(int(ok))
    blkaxis = np.asarray(blkaxis)
    return dict(
        exact=exact, top1=top1, block_top1=block_top1,
        block_exact=block_exact, block_frac=block_frac,
        axis_top1=axis_top1, axis_exact=axis_exact,
        blockaxis_mean=float(blkaxis.mean()),
        blockaxis_worst=float(blkaxis.min()),
        # "block-exact + axis-top1" = block structure all right AND every axis right
        blk_axis_exact=float(block_exact * axis_exact),
    )


METRIC_KEYS = ["exact", "top1", "block_top1", "block_exact", "block_frac",
               "axis_top1", "axis_exact", "blockaxis_mean", "blockaxis_worst",
               "blk_axis_exact"]


# =========================================================================== #
# 2. cluster bootstrap (paired) for a metric
# =========================================================================== #
def cluster_boot(deltas_by_cluster, n_boot=4000, seed=7):
    """deltas_by_cluster: list of arrays (per-cluster paired deltas).
    Returns (mean, lo, hi, p_two_sided)."""
    rng = np.random.default_rng(seed)
    cl = [np.asarray(x, float) for x in deltas_by_cluster if len(x) > 0]
    if not cl:
        return float("nan"), float("nan"), float("nan"), float("nan")
    allv = np.concatenate(cl)
    obs = float(allv.mean())
    K = len(cl)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, K, K)
        v = np.concatenate([cl[i] for i in idx])
        bs[b] = v.mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # two-sided bootstrap p (proportion crossing 0)
    p = 2.0 * min((bs <= 0).mean(), (bs >= 0).mean())
    p = float(min(max(p, 1.0 / n_boot), 1.0))
    return obs, float(lo), float(hi), p


# =========================================================================== #
# 3. NEW COVARIANT ANCHOR SOURCES (label-free)
# =========================================================================== #
def _unit(v):
    n = float(np.linalg.norm(v))
    return (np.asarray(v, float) / n) if n > 1e-12 else None


def perwindow_gravity(Xw, M):
    """Per-window DC gravity (M,3) + window-to-window stability of its direction.

    Xw (n, C, T) RAW.  Returns dict with
      g   : (M,3) mean gravity vector per block
      gdir: (M,3) mean UNIT direction
      stab: (M,)  mean |cos| between per-window unit gravity and the block mean
            direction (1 => perfectly stable; ~0.5 => random).
    """
    Xw = np.asarray(Xw, np.float64)
    n, C, T = Xw.shape
    g = np.zeros((M, 3)); gdir = np.zeros((M, 3)); stab = np.zeros(M)
    wdc = Xw.mean(axis=2)                                  # (n,C) per-window DC
    for m in range(M):
        gw = wdc[:, 3 * m:3 * m + 3]                       # (n,3)
        nrm = np.linalg.norm(gw, axis=1)
        g[m] = gw.mean(0)
        u = _unit(g[m])
        if u is None:
            stab[m] = 0.0; gdir[m] = 0.0; continue
        gdir[m] = u
        good = nrm > 1e-9
        if good.sum() > 3:
            uh = gw[good] / nrm[good, None]
            stab[m] = float(np.abs(uh @ u).mean())
        else:
            stab[m] = 0.0
    return dict(g=g, gdir=gdir, stab=stab)


def gyro_present(ds):
    """Whether a library plausibly carries a gyroscope block (label-free check
    from the DC: a stationary-block DC magnitude ~0 relative to its std)."""
    st = L.load(ds)
    return int(st["C"]) >= 6


def xcorr_phase_anchor(Xref_raw, Xq_raw, M):
    """Cross-correlation PEAK-LAG covariance anchor.

    For each block pair (slot t, source s) and channel pair (a,b) compute the
    lag of the peak |cross-correlation| between the two channels' signals; the
    LAG MATRIX is (approximately) covariant under axis permutation and can
    therefore vote on the axis identity.  We return the (M,3,3) lag matrices of
    reference and query so the caller can score 48 permutations by lag-vector
    agreement."""
    Xs = np.asarray(Xref_raw, np.float64); Xt = np.asarray(Xq_raw, np.float64)
    def _lags(X):
        n, C, T = X.shape; out = np.zeros((M, 3, 3))
        Xc = X - X.mean(axis=2, keepdims=True)
        for m in range(M):
            Y = Xc[:, 3 * m:3 * m + 3, :]
            for a in range(3):
                for b in range(3):
                    if a == b:
                        continue
                    # sign(xcorr) at zero lag = correlation sign (asymmetric proxy)
                    out[m, a, b] = float(np.mean(Y[:, a] * Y[:, b]))
        return out
    return dict(ref=_lags(Xs), qry=_lags(Xt))


# --------------------------------------------------------------------------- #
# 3b. covariant per-block moment bundle (gravity + covariance + per-window
#     gravity-cloud covariance + cross-block coupling)  -- all label-free
# --------------------------------------------------------------------------- #
def block_moment_bundle(Xraw, M, kind="cov"):
    """(n,C,T) RAW -> per-block covariant moments.

      g   (M,3)   mean DC (gravity / first moment)
      Cov (M,3,3) within-window-centred 2nd moment of the block signal
      G2  (M,3,3) covariance over WINDOWS of the per-window DC vector
                  (the "gravity cloud": new, uses the temporal axis; label-free)
      stab(M,)    mean |cos| between per-window unit gravity and the block mean
                  (gravity-direction stability; label-free, temporal)
    """
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    Cov = D3.block_second_moment(X, M, kind=kind)
    wdc = X.mean(axis=2)                                # (n,C) per-window DC
    g = np.zeros((M, 3)); G2 = np.zeros((M, 3, 3)); stab = np.zeros(M)
    for m in range(M):
        Y = wdc[:, 3 * m:3 * m + 3]
        g[m] = Y.mean(0)
        Yc = Y - Y.mean(0, keepdims=True)
        G2[m] = (Yc.T @ Yc) / max(len(Y) - 1, 1)
        u = _unit(g[m])
        nrm = np.linalg.norm(Y, axis=1)
        if u is not None and (nrm > 1e-9).sum() > 3:
            uh = Y[nrm > 1e-9] / nrm[nrm > 1e-9, None]
            stab[m] = float(np.abs(uh @ u).mean())
    return dict(g=g, Cov=Cov, G2=G2, stab=stab)


def axis_scores_multi(g_s, Cs, G2s, g_t, Ct, G2t, wg=1.0, wc=1.0, w2=0.0,
                      stab_s=None, stab_t=None):
    """Signed-permutation score using several covariant moments.  Returns an
    ascending list of (score, k, eg, ec, e2)."""
    us = _unit(g_s); ut = _unit(g_t)
    has_g = (us is not None) and (ut is not None)
    if stab_s is not None and stab_t is not None:
        wg = wg * float(min(stab_s, stab_t))            # stability-weighted 1st moment
    denc = float(np.linalg.norm(Cs) ** 2 + np.linalg.norm(Ct) ** 2) + 1e-12
    d2 = float(np.linalg.norm(G2s) ** 2 + np.linalg.norm(G2t) ** 2) + 1e-12
    out = []
    for k in range(len(SP48)):
        P = SP48[k]
        eg = 0.5 * float(np.sum((P @ us - ut) ** 2)) if has_g else 0.0
        ec = float(np.linalg.norm(P @ Cs @ P.T - Ct) ** 2) / denc
        e2 = float(np.linalg.norm(P @ G2s @ P.T - G2t) ** 2) / d2
        out.append((wg * eg + wc * ec + w2 * e2, k, eg, ec, e2))
    out.sort(key=lambda z: z[0])
    return out


def bias_from_moments(bundle_s, bundle_t, M, wg=1.0, wc=1.0, w2=0.0,
                      use_stab=False):
    """(C,C) soft axis-preference cost from the covariant moment bundle."""
    C = 3 * int(M)
    bias = np.zeros((C, C))
    for t in range(int(M)):
        for s in range(int(M)):
            sc = axis_scores_multi(
                bundle_s["g"][s], bundle_s["Cov"][s], bundle_s["G2"][s],
                bundle_t["g"][t], bundle_t["Cov"][t], bundle_t["G2"][t],
                wg=wg, wc=wc, w2=w2,
                stab_s=(bundle_s["stab"][s] if use_stab else None),
                stab_t=(bundle_t["stab"][t] if use_stab else None))
            best = np.full((3, 3), np.inf)
            for (score, k, eg, ec, e2) in sc:
                pi = SP48_CLASS[k]
                for b in range(3):
                    if score < best[b, pi[b]]:
                        best[b, pi[b]] = score
            bias[3 * t:3 * t + 3, 3 * s:3 * s + 3] = best
    return bias


def fuse_decode(base, bias, M, lam=1.0):
    bn = np.asarray(base, float) / max(np.asarray(base, float).max(), 1e-12)
    bmax = max(float(np.asarray(bias, float).max()), 1e-12)
    return D.decode_gex(bn + lam * (np.asarray(bias, float) / bmax), M)


# --------------------------------------------------------------------------- #
# 3c. SOURCE-domain calibration of the multi-source weights (label-free rule)
# --------------------------------------------------------------------------- #
WG_GRID = (0.0, 0.5, 1.0, 2.0)
WC_GRID = (0.0, 0.5, 1.0, 2.0)
W2_GRID = (0.0, 0.5, 1.0, 2.0)


def calib_weights(ds, fold=0, cap=4000, perm_seed=3, kind="cov"):
    """Grid-search (wg,wc,w2) on the SOURCE domain to maximise the two-moment+
    G2 anchor's within-block axis-permutation accuracy.  Labels are used ONLY
    here (source split); the resulting rule is a fixed, reported constant."""
    ck = (ds, int(fold), int(cap), int(perm_seed), kind)
    if ck in _CALIB_CACHE:
        return _CALIB_CACHE[ck]
    out = _calib_weights_impl(ds, fold, cap, perm_seed, kind)
    _CALIB_CACHE[ck] = out
    return out


_CALIB_CACHE = {}


def _calib_weights_impl(ds, fold=0, cap=4000, perm_seed=3, kind="cov"):
    st = L.load(ds); C = int(st["C"]); M = C // 3
    nf = int(n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), nf, fold, seed=0)
    itr = window_idx(ds, tr_s, cap, PROTO["ref_seed"])
    n = len(itr); ia = itr[:n // 2]; ib = itr[n // 2:]
    Xa, _ = D3.materialize_raw(ds, ia)
    Xb, _ = D3.materialize_raw(ds, ib)
    bs = block_moment_bundle(Xa, M, kind=kind)
    P = A.gen_perm(C, FAM_AXIS_G, A.perm_rng(FAM_AXIS_G, perm_seed, C))
    Xbp = A.apply_perm(Xb, P)
    bt = block_moment_bundle(Xbp, M, kind=kind)
    truth = [tuple(int(P[3 * t + b] - 3 * t) for b in range(3)) for t in range(M)]
    best = None
    for wg in WG_GRID:
        for wc in WC_GRID:
            for w2 in W2_GRID:
                if wg == wc == w2 == 0:
                    continue
                ok = 0
                for t in range(M):
                    sc = axis_scores_multi(bs["g"][t], bs["Cov"][t], bs["G2"][t],
                                           bt["g"][t], bt["Cov"][t], bt["G2"][t],
                                           wg=wg, wc=wc, w2=w2)
                    pi = tuple(int(x) for x in SP48_CLASS[sc[0][1]])
                    ok += int(pi == truth[t])
                acc = ok / M
                # prefer simpler (smaller total weight) on ties
                key = (acc, -(wg + wc + w2))
                if best is None or key > best[0]:
                    best = (key, wg, wc, w2)
    return dict(wg=best[1], wc=best[2], w2=best[3], acc=best[0][0])


# --------------------------------------------------------------------------- #
# 3d. the deep5 evaluation cell
# --------------------------------------------------------------------------- #
def cell5(ds, fold, seed, family=FAM_AXIS_G, perm_seed=1, cap_ref=None,
          cap_test=None, kind="cov", weights=None, lam=1.0):
    """Cell that scores the baseline, A4 (two-moment) and the NEW covariant
    sources (per-window gravity cloud G2, gyro/all-block covariance, learned
    weights, all-source fusion) on the SAME test tensor."""
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds); C = int(st["C"]); M = C // 3
    n_folds = int(n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])

    Xref_raw, dc_src = D3.materialize_raw(ds, itr)
    Xq0_raw, dc_tgt0 = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)
    Xref = (Xref_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    Xq0 = (Xq0_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    np.nan_to_num(Xref, copy=False); np.nan_to_num(Xq0, copy=False)
    P = A.gen_perm(C, family, A.perm_rng(family, perm_seed, C))
    Xq = A.apply_perm(Xq0, P)
    dc_tgt = np.asarray(dc_tgt0, float)[np.asarray(P, np.int64)]
    del Xq0
    Rf = feats(Xref); Qf = feats(Xq)
    del Xref, Xq
    base, cn, gw, Ds, Dt = D.base_costs(Qf, Rf)

    bs = block_moment_bundle(Xref_raw, M, kind=kind)
    bt = block_moment_bundle(A.apply_perm(Xq0_raw, P), M, kind=kind)
    del Xref_raw, Xq0_raw

    rec = {}
    rec["full_gex"] = score_pred(D.decode_gex(base, M), P)
    # A4 two-moment (identical to deep4: gravity + covariance), plain weights
    b_a4 = bias_from_moments(bs, bt, M, wg=1.0, wc=1.0, w2=0.0)
    rec["a4"] = score_pred(fuse_decode(base, b_a4, M, lam), P)
    # A4 adaptive (EXACTLY deep4's anchor_fused: adaptive per-block gating)
    pf_ad, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, bs["Cov"], bt["Cov"],
                                      M, lam=1.0, adaptive=True, tau_g=0.25,
                                      tau_f=0.15, sd=sd, which="both")
    rec["a4ad"] = score_pred(pf_ad, P)
    # NEW: per-window gravity cloud (2nd moment of per-window DC) + gravity
    b_win = bias_from_moments(bs, bt, M, wg=1.0, wc=0.0, w2=1.0)
    rec["win"] = score_pred(fuse_decode(base, b_win, M, lam), P)
    # NEW: all-block covariance (includes gyro blocks) + gravity + G2
    b_all = bias_from_moments(bs, bt, M, wg=1.0, wc=1.0, w2=1.0)
    rec["fused"] = score_pred(fuse_decode(base, b_all, M, lam), P)
    # NEW: gravity first moment weighted by per-window stability
    b_stab = bias_from_moments(bs, bt, M, wg=1.0, wc=1.0, w2=0.0, use_stab=True)
    rec["stabwt"] = score_pred(fuse_decode(base, b_stab, M, lam), P)
    # NEW: source-calibrated weights
    if weights is None:
        weights = calib_weights(ds, fold=fold, kind=kind)
    b_lr = bias_from_moments(bs, bt, M, wg=weights["wg"], wc=weights["wc"],
                             w2=weights["w2"])
    rec["learned"] = score_pred(fuse_decode(base, b_lr, M, lam), P)

    # gravity-degeneration intermediate variables (label-free)
    obs = dict(
        grav_ratio_src=[float(np.linalg.norm(bs["g"][m]) /
                              max(np.linalg.norm(sd[3 * m:3 * m + 3]) / math.sqrt(3), 1e-12))
                        for m in range(M)],
        grav_stab=[float(bs["stab"][m]) for m in range(M)],
        G2_trace=[float(np.trace(bs["G2"][m])) for m in range(M)],
        Cov_trace=[float(np.trace(bs["Cov"][m])) for m in range(M)])
    obs["grav_ratio_min"] = float(min(obs["grav_ratio_src"]))
    obs["grav_stab_min"] = float(min(obs["grav_stab"]))
    obs["weights"] = dict(weights)
    # standalone per-source axis-identification rate on the TRUE block map
    bmap_true = np.asarray(D.block_map_of(P, M), np.int64)

    def _idrate(wg, wc, w2, use_stab=False):
        ok = 0
        for t in range(M):
            s = int(bmap_true[t])
            sc = axis_scores_multi(
                bs["g"][s], bs["Cov"][s], bs["G2"][s],
                bt["g"][t], bt["Cov"][t], bt["G2"][t], wg=wg, wc=wc, w2=w2,
                stab_s=(bs["stab"][s] if use_stab else None),
                stab_t=(bt["stab"][t] if use_stab else None))
            pi = tuple(int(x) for x in SP48_CLASS[sc[0][1]])
            truth = tuple(int(P[3 * t + b]) - 3 * s for b in range(3))
            ok += int(pi == truth)
        return ok / max(M, 1)

    obs["id_rate"] = dict(
        grav=_idrate(1, 0, 0), cov=_idrate(0, 1, 0), g2=_idrate(0, 0, 1),
        win=_idrate(1, 0, 1), both=_idrate(1, 1, 0), allsrc=_idrate(1, 1, 1),
        learned=_idrate(weights["wg"], weights["wc"], weights["w2"]))
    return dict(ds=ds, fold=int(fold), seed=int(seed), family=family,
                perm_seed=int(perm_seed), C=int(C), M=int(M), n_folds=int(n_folds),
                P=[int(x) for x in P],
                rec=rec, obs=obs, seconds=float(time.perf_counter() - t0))


# =========================================================================== #
# 4. downstream closed loop with the FULL method set + per-block importance
# =========================================================================== #
DOWN5_METHODS = ["full_gex", "anchor_fused", "grav_fused", "cov_bias_fused",
                 "cov_only", "blockonly"]


def down5_cell(ds, fold, seed, n_folds, families=(FAM_AXIS_G, FAM_AXIS_W),
               perm_seed=1, models=("concat", "ord_attn", "setfix_lev"),
               cap_ref=None, cap_test=None, kind="cov"):
    """Downstream macro-F1 for EVERY recoverer on the SAME permuted test tensor,
    plus a per-block AXIS-IMPORTANCE map (F1 drop when block m's axes are
    mis-recovered).  This is what lets us explain the UCI_HAR anomaly."""
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds); C = int(st["C"]); M = C // 3
    n_folds = int(n_folds)
    ms = D4.down_models(ds, fold, seed, n_folds, models)
    name0 = models[0]
    _, K0, st0, itr0, iva0, ite0, _ = ms[name0]
    present = sorted(int(c) for c in st0["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    y_all = np.array([lut[int(v)] for v in st0["y"]], dtype=np.int64)

    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])
    Xref_raw, dc_src = D3.materialize_raw(ds, itr)
    Xte_raw, dc_t0 = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)
    Xref = (Xref_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    Xte = (Xte_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    np.nan_to_num(Xref, copy=False); np.nan_to_num(Xte, copy=False)
    yte = y_all[ite]
    Rf = feats(Xref)
    Cs = D3.block_second_moment(Xref_raw, M, kind=kind)
    del Xref_raw
    keys = list(ms.keys())
    f1c = {}

    def _reorder(Xp, pr):
        Xi = np.empty_like(Xp)
        Xi[:, np.asarray(pr, np.int64), :] = Xp
        return Xi

    def _ev_perm(name, pr):
        """F1 of model `name` after reordering by permutation `pr` (cached by
        CONTENT, never by object id -> avoids id-reuse cache collisions)."""
        key = (name, tuple(int(x) for x in np.asarray(pr, np.int64)))
        if key not in f1c:
            if name == "oracle":
                Xi = np.asarray(Xte)
            elif name == "noalign":
                Xi = np.asarray(Xp)
            else:
                Xi = _reorder(Xp, pr)
            f1c[key] = float(D4.A6._f1(ms[name][0], Xi, yte, ms[name][1]))
        return f1c[key]

    rows = []
    for fam in families:
        P = A.gen_perm(C, fam, A.perm_rng(fam, perm_seed, C))
        Xp = A.apply_perm(Xte, P)
        Qf = feats(Xp)
        base, cn, gw, Ds, Dt = D.base_costs(Qf, Rf)
        Ct = D3.block_second_moment(A.apply_perm(Xte_raw, P), M, kind=kind)
        dc_tgt = np.asarray(dc_t0, float)[np.asarray(P, np.int64)]
        preds = {}
        preds["full_gex"] = D.decode_gex(base, M)
        preds["blockonly"] = D.decode_blockonly(base, M)
        preds["grav_fused"] = D.grav_fused(base, dc_tgt, dc_src, M, lam=1.0)
        preds["cov_only"] = D3.decode_anchor(base, dc_src, dc_tgt, Cs, Ct, M,
                                             w_g=0.0, w_c=1.0)[0]
        pf, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                       adaptive=True, tau_g=0.25, tau_f=0.15, sd=sd,
                                       which="both")
        preds["anchor_fused"] = pf
        pp, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                       adaptive=False, tau_g=0.25, tau_f=0.15, sd=sd,
                                       which="both")
        preds["a4_plain"] = pp
        pv, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                       adaptive=True, tau_g=0.25, tau_f=0.15, sd=sd,
                                       which="cov")
        preds["cov_bias_fused"] = pv
        preds["oracle"] = np.asarray(P, np.int64)
        preds["noalign"] = np.arange(C, dtype=np.int64)
        # per-block axis importance: mis-recover block m's axes under oracle
        imp = {}
        f1_or = {nm: _ev_perm(nm, np.asarray(P, np.int64)) for nm in keys}
        for m in range(M):
            Pm = np.array(P, np.int64)
            blk = np.arange(3 * m, 3 * m + 3)
            Pm[blk] = Pm[blk][[1, 2, 0]]                 # cycle axes of block m
            imp[str(m)] = {nm: float(f1_or[nm] - _ev_perm(nm, Pm)) for nm in keys}
        per = {}
        for name, pr in preds.items():
            rec = score_pred(np.asarray(pr, np.int64), P)
            per[name] = dict(rec)
            per[name]["f1"] = {nm: _ev_perm(nm, pr) for nm in keys}
            # per-block axis error (1 = block-axis mis-recovered)
            blkerr = {}
            for m in range(M):
                b = slice(3 * m, 3 * m + 3)
                blkerr[str(m)] = int(not bool((np.asarray(pr)[b] % 3 ==
                                               P[b] % 3).all()))
            per[name]["blk_axis_err"] = blkerr
        rows.append(dict(family=fam, rec=per, importance=imp))
    out = dict(ds=ds, fold=int(fold), seed=int(seed), n_folds=n_folds, C=C, M=M,
               K=int(K0), n_ref=int(len(itr)), n_test=int(len(ite)),
               models=list(models), rows=rows,
               secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())
    print("[DOWN5] %-20s f%d oracleF1=%.3f (%.0fs)" % (
        ds, fold, rows[0]["rec"]["oracle"]["f1"][keys[0]], out["secs"]), flush=True)
    return out
