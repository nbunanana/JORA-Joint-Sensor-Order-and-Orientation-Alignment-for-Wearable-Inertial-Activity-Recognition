"""deep7_lib -- TWO decisive closing experiments on top of deep6.

(1) TASK 1  self-threat ablation: "symbol augmentation" baseline.
    Threat under test: the signed-orientation advantage of A4 could be an
    ARTEFACT of a sign-ASYMMETRY between the methods:
      * A4's covariance/gravity anchor is sign-COVARIANT (it can tell x from -x),
      * but the BASELINE 24-dim handcrafted signature is sign-SENSITIVE in a
        *destructive* way (mean/skew flip, corr-to-global flips, signed corr graph),
        so the baseline is extra-crippled exactly when per-sensor sign flips occur.
    => a "sign-augmented" baseline (all per-channel stats made sign-INVARIANT)
       might close the gap.  If it does, our gain is an engineering detail; if it
       does not, the anchor carries real information.  We build
         base_saug   : sign-invariant baseline (abs on the sign-sensitive dims +
                       unsigned correlation graph), decoded by G_exact;
         saug_a4     : base_saug + the SAME A4 anchor  (isolates anchor info);
       and report  a4 - base , a4 - base_saug , saug_a4 - base_saug  on the
       SIGNED orientation block.

    Also a SIGN-SENSITIVE anchor probe: contrast the full 48-element signed
    search (sign-aware) against a 6-element unsigned search (sign-blind), and a
    third-moment (skew-tensor) anchor term, to test whether the SIGN DIRECTION
    carries usable information at all.

(2) TASK 2  downstream power: wider closed loop (10 libraries, all folds,
    perm_seed>=3, backbones concat/ord_attn/setenc/setfix_lev, signed+rot30),
    honest (ds,fold) clustering, oracle realisation rate, per-library sig count.

(3) TASK 3  main family fill-in: perm_sensor and perm_axis_global under the
    orientation-unknown combinations (signed/rot30), since in deployment the
    "shuffled block order" and the "unknown per-block orientation" co-occur.

LABEL-FREE DISCIPLINE : identity inference consumes only target-side feature
bundles (A2.assert_no_labels); labels are used ONLY offline (repair accounting /
downstream F1).  NOTHING shared is modified.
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
           os.path.join(HAR, "deep5"), os.path.join(HAR, "deep6"),
           os.path.join(HAR, "deep7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align5_lib as A5          # noqa: E402
import xdom_lib as L             # noqa: E402
import deep_lib as DD            # noqa: E402
import deep2_lib as D            # noqa: E402
import deep3_lib as D3           # noqa: E402
import deep4_lib as D4           # noqa: E402
import deep5_lib as D5           # noqa: E402
import deep6_lib as D6           # noqa: E402

ALL_DS = list(D5.ALL_DS)
PROTO = dict(D5.PROTO)
FAM_SENSOR = D5.FAM_SENSOR
FAM_AXIS_G = D5.FAM_AXIS_G
FAM_AXIS_W = D5.FAM_AXIS_W
FAMILIES = tuple(D5.FAMILIES)
feats = D5.feats
n_folds_for = D5.n_folds_for
window_idx = D5.window_idx
score_pred = D5.score_pred
block_moment_bundle = D5.block_moment_bundle
fuse_decode = D5.fuse_decode
cluster_boot = D5.cluster_boot
METRIC_KEYS = D5.METRIC_KEYS
SP48 = D3.SP48
SP48_CLASS = D3.SP48_CLASS
SP6 = D3.PERM6

# orientation helpers (reused from deep6, unchanged)
ori_rng = D6.ori_rng
apply_orientation = D6.apply_orientation
truth_ident = D6.truth_ident
label_free_guard_check = D4.label_free_guard_check

# indices of the PURE (unsigned) permutations inside SP48: entries all in {0,1}
UNSIGNED_IDX = [k for k in range(len(SP48))
                if np.all(SP48[k] >= -1e-12) and
                np.allclose(SP48[k], np.round(SP48[k]))]


# =========================================================================== #
# 1. SIGN-INVARIANT baseline features + cost  (self-threat ablation)
# =========================================================================== #
_SIGN_MU_DIMS = A5.SIGN_MU_DIMS      # (0,4,5,6): mean / iqr / p90p10 / skew
_NR_CG = A5.NR_CG                    # corr-to-global is the 1st node_rel column


def invariant_node_features(F):
    """node features with every sign-SENSITIVE dimension made sign-INVARIANT
    (|.| on mean/skew + corr-to-global; deg & |corr|-quantiles are already
    |corr|-based).  Identical recipe to align5.invariant_node_features."""
    Qn = A2.node_features(F).astype(np.float64).copy()
    msig = np.asarray(F["msig"], np.float64)
    d = msig.shape[1]
    for d0 in _SIGN_MU_DIMS:
        Qn[:, d0] = np.abs(Qn[:, d0])
    Qn[:, d + _NR_CG] = np.abs(Qn[:, d + _NR_CG])
    return Qn


def base_costs_saug(Qf, Rf, alpha=None, eps=0.05, n_outer=60):
    """The SIGN-INVARIANT baseline coupling cost.  SAME recipe as D.base_costs
    but with sign-invariant node features and an UNSIGNED (|corr|) graph, and
    WITHOUT any anchor (so it stays a BASELINE)."""
    alpha = float(D5.ALPHA if alpha is None else alpha)
    A2.assert_no_labels(Qf)
    A2.assert_no_labels(Rf)
    Rn = invariant_node_features(Rf)
    Qn = invariant_node_features(Qf)
    Ds = A2.graph_dissim(Rf["pearson"], signed=False)
    Dt = A2.graph_dissim(Qf["pearson"], signed=False)
    Tj, _ = A2.fgw_matching(Rn, Qn, Ds, Dt, alpha=alpha, eps=eps, n_outer=n_outer)
    gw = A2._gw_grad(Dt, Ds, Tj)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    cn = A2.node_cost(Qn, Rn, "dim")
    cn = cn / max(cn.max(), 1e-12)
    base = (1.0 - alpha) * cn + alpha * gw
    return base, cn, gw, Ds, Dt


# =========================================================================== #
# 2. generalized moment anchor  (sign-aware 48 / sign-blind 6 / +3rd moment)
# =========================================================================== #
def _unit(v):
    n = float(np.linalg.norm(v))
    return (np.asarray(v, float) / n) if n > 1e-12 else None


def block_third_moment(X, M, chunk=4096):
    """(M,3,3,3) per-block THIRD moment (skew tensor) of the within-window
    centred block signal, normalised by the per-axis std^3 (scale-free).

    Under a signed permutation S the tensor transforms covariantly:
        T_t[a,b,c] = sum_{i,j,k} S[a,i] S[b,j] S[c,k] T_s[i,j,k]
    => sign-SENSITIVE and usable as an anchor term."""
    X = np.asarray(X, np.float64)
    n, C, T = X.shape
    acc = np.zeros((M, 3, 3, 3), np.float64)
    var = np.zeros((M, 3), np.float64)
    for i in range(0, n, chunk):
        b = X[i:i + chunk]
        b = b - b.mean(axis=2, keepdims=True)
        for m in range(M):
            Y = b[:, 3 * m:3 * m + 3, :]                    # (b,3,T)
            acc[m] += np.einsum("nat,nbt,nct->abc", Y, Y, Y)
            var[m] += (Y ** 2).sum(axis=(0, 2))
    acc /= max(n * T, 1)
    var /= max(n * T, 1)
    out = np.empty_like(acc)
    for m in range(M):
        sd = np.sqrt(np.maximum(var[m], 1e-18))
        den = (sd[:, None, None] * sd[None, :, None] * sd[None, None, :]) + 1e-18
        out[m] = acc[m] / den
    return out


def bias_from_moments_gen(bundle_s, bundle_t, M, wg=1.0, wc=1.0, w2=0.0,
                          T3s=None, T3t=None, w3=0.0, idx=None):
    """(C,C) soft axis-preference cost from covariant moments.

    idx : restrict the signed-permutation search to `idx` (default all 48);
          pass UNSIGNED_IDX for the SIGN-BLIND anchor, T3s/T3t+w3 for the
          sign-SENSITIVE third-moment extension."""
    C = 3 * int(M)
    bias = np.zeros((C, C))
    krange = range(len(SP48)) if idx is None else list(idx)
    use3 = (T3s is not None and T3t is not None and w3 > 0)
    if use3:
        den3 = float(np.linalg.norm(T3s) ** 2 + np.linalg.norm(T3t) ** 2) + 1e-18
    for t in range(int(M)):
        for s in range(int(M)):
            g_s, Cs, G2s = bundle_s["g"][s], bundle_s["Cov"][s], bundle_s["G2"][s]
            g_t, Ct, G2t = bundle_t["g"][t], bundle_t["Cov"][t], bundle_t["G2"][t]
            us = _unit(g_s); ut = _unit(g_t)
            has_g = (us is not None) and (ut is not None)
            denc = float(np.linalg.norm(Cs) ** 2 + np.linalg.norm(Ct) ** 2) + 1e-12
            d2 = float(np.linalg.norm(G2s) ** 2 + np.linalg.norm(G2t) ** 2) + 1e-12
            best = np.full((3, 3), np.inf)
            for k in krange:
                P = SP48[k]
                eg = 0.5 * float(np.sum((P @ us - ut) ** 2)) if has_g else 0.0
                ec = float(np.linalg.norm(P @ Cs @ P.T - Ct) ** 2) / denc
                e2 = float(np.linalg.norm(P @ G2s @ P.T - G2t) ** 2) / d2
                e3 = 0.0
                if use3:
                    Tp = np.einsum("ai,bj,ck,ijk->abc", P, P, P, T3s[s])
                    e3 = float(np.linalg.norm(Tp - T3t[t]) ** 2) / den3
                score = wg * eg + wc * ec + w2 * e2 + w3 * e3
                pi = SP48_CLASS[k]
                for b in range(3):
                    if score < best[b, pi[b]]:
                        best[b, pi[b]] = score
            bias[3 * t:3 * t + 3, 3 * s:3 * s + 3] = best
    return bias


def bias_a4(bs, bt, M):
    """the EXACT deep5/deep6 A4 anchor (gravity+covariance, 48 signed perms)."""
    return bias_from_moments_gen(bs, bt, M, wg=1.0, wc=1.0, w2=0.0)


# =========================================================================== #
# 3. the symbol-ablation evaluation cell
# =========================================================================== #
METHODS7 = ["full_gex", "saug", "a4", "saug_a4", "signblind", "saug_signblind",
            "saug_sign3", "oracle"]


def cell7(ds, fold, seed=0, family=FAM_AXIS_W, perm_seed=1, ori_kind=None,
          ori_level=0, cap_ref=None, cap_test=None, kind="cov"):
    """One cell: baseline vs sign-invariant baseline, each +/- the A4 anchor,
    plus sign-blind / sign-sensitive anchor controls, on the SAME
    oriented+permuted target tensor."""
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds); C = int(st["C"]); M = C // 3
    n_folds = int(n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])

    Xref_raw, dc_src = D3.materialize_raw(ds, itr)
    Xq0_raw0, _ = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)

    rng = ori_rng(ori_kind, ori_level, ds, fold, perm_seed, C)
    Xq0_raw, pmap, flips = apply_orientation(Xq0_raw0, M, C, ori_kind, ori_level, rng)
    del Xq0_raw0
    dc_tgt0 = np.asarray(Xq0_raw, np.float64).sum(axis=(0, 2)) / max(len(ite) * int(st["T"]), 1)

    Xref = (Xref_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    Xq0 = (Xq0_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    np.nan_to_num(Xref, copy=False); np.nan_to_num(Xq0, copy=False)

    P = A.gen_perm(C, family, A.perm_rng(family, perm_seed, C))
    Xq = A.apply_perm(Xq0, P)
    dc_tgt = np.asarray(dc_tgt0, float)[np.asarray(P, np.int64)]
    Xq_raw = A.apply_perm(Xq0_raw, P)
    del Xq0, Xq0_raw
    truth = truth_ident(C, M, P, pmap)

    Cs = D3.block_second_moment(Xref_raw, M, kind=kind)
    Ct = D3.block_second_moment(Xq_raw, M, kind=kind)

    Rf = feats(Xref); Qf = feats(Xq)
    del Xref, Xq
    base, cn, gw, Ds, Dt = D.base_costs(Qf, Rf)
    base_saug, cn2, gw2, Ds2, Dt2 = base_costs_saug(Qf, Rf)
    del Qf, Rf

    bs = block_moment_bundle(Xref_raw, M, kind=kind)
    bt = block_moment_bundle(Xq_raw, M, kind=kind)
    T3s = block_third_moment(Xref_raw, M)
    T3t = block_third_moment(Xq_raw, M)
    del Xq_raw, Xref_raw

    bias = bias_a4(bs, bt, M)
    bias_sb = bias_from_moments_gen(bs, bt, M, wg=1.0, wc=1.0, idx=UNSIGNED_IDX)
    bias_3 = bias_from_moments_gen(bs, bt, M, wg=1.0, wc=1.0, T3s=T3s, T3t=T3t, w3=1.0)

    preds = {}
    preds["full_gex"] = D.decode_gex(base, M)
    preds["saug"] = D.decode_gex(base_saug, M)
    preds["a4"] = fuse_decode(base, bias, M, 1.0)
    preds["saug_a4"] = fuse_decode(base_saug, bias, M, 1.0)
    preds["signblind"] = fuse_decode(base, bias_sb, M, 1.0)
    preds["saug_signblind"] = fuse_decode(base_saug, bias_sb, M, 1.0)
    preds["saug_sign3"] = fuse_decode(base_saug, bias_3, M, 1.0)
    preds["oracle"] = np.asarray(truth, np.int64)

    rec = {k: score_pred(np.asarray(v, np.int64), truth) for k, v in preds.items()}
    preds_out = {k: [int(x) for x in np.asarray(v, np.int64)] for k, v in preds.items()}

    obs = dict(ori_kind=(ori_kind or "none"),
               ori_level=(ori_level if not isinstance(ori_level, str) else ori_level))
    if pmap is not None:
        obs["n_ori_nonid"] = int(np.sum([tuple(pmap[m]) != (0, 1, 2) for m in range(M)]))
        obs["n_ori_flip"] = int(np.sum(np.asarray(flips) > 0))
    else:
        obs["n_ori_nonid"] = 0
        obs["n_ori_flip"] = 0
    return dict(ds=ds, fold=int(fold), seed=int(seed), family=family,
                perm_seed=int(perm_seed), ori_kind=(ori_kind or "none"),
                ori_level=obs["ori_level"], C=int(C), M=int(M), n_folds=int(n_folds),
                P=[int(x) for x in P], truth=[int(x) for x in truth],
                rec=rec, preds=preds_out, obs=obs,
                secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())
