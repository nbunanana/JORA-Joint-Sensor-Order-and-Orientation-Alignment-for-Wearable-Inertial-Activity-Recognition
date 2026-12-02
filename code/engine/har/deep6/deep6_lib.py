"""deep6_lib -- re-evaluate A4 under the CORRECT framing: a "repair" objective on
a *deployment* scenario where the target sensors are worn in an UNKNOWN per-sensor
orientation (each sensor independently tilted/flipped), not merely under a global
axis permutation.

WHY deep6
  deep5 closed the metric/statistics errors of deep4 but still failed the two hard
  edges (per-library universality, downstream conversion) because the standard
  scenario families (S1/S2/S3) are *discrete axis permutations of an ALREADY
  canonical mounting* -> most folds have NO headroom for A4.  The physically real
  "orientation unknown" deployment is different: every sensor is mounted with its
  own unknown orientation.  We materialise it as a per-block orientation transform
  applied to the target tensor on top of the discrete slot permutation, with a
  gradient 0/15/30/45/90 deg + arbitrary SO(3), plus the signed-axis-permutation
  (the 90-deg special case, most realistic).

NOTHING shared is modified.  Everything reuses deep5/deep4/deep3/... and stores.

LABEL-FREE DISCIPLINE : identity inference consumes only target-side feature
bundles; labels are used ONLY offline (repair accounting / downstream F1).

TRUTH DEFINITION (unambiguous, operational)
  Build an identity array ident=arange(C).  Applying a target-block orientation
  first relabels identities within that block (a rotation does NOT relabel a
  physical channel identity; a signed axis permutation DOES), then the discrete
  slot permutation P maps slot j <- channel P[j].  truth = ident[P].
  * rotation kind  -> truth == P  (rotation is a pure nuisance)
  * signed  kind   -> truth == P composed with the per-block signed permutation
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
           os.path.join(HAR, "deep5"), os.path.join(HAR, "deep6")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import xdom_lib as L             # noqa: E402
import deep_lib as DD            # noqa: E402
import deep2_lib as D            # noqa: E402
import deep3_lib as D3           # noqa: E402
import deep4_lib as D4           # noqa: E402
import deep5_lib as D5           # noqa: E402

ALL_DS = list(D5.ALL_DS)
PROTO = dict(D5.PROTO)
FAM_SENSOR = D5.FAM_SENSOR
FAM_AXIS_G = D5.FAM_AXIS_G
FAM_AXIS_W = D5.FAM_AXIS_W
FAM_FULL = D5.FAM_FULL
FAMILIES = tuple(D5.FAMILIES)
feats = D5.feats
n_folds_for = D5.n_folds_for
window_idx = D5.window_idx
score_pred = D5.score_pred
block_moment_bundle = D5.block_moment_bundle
bias_from_moments = D5.bias_from_moments
fuse_decode = D5.fuse_decode
cluster_boot = D5.cluster_boot
METRIC_KEYS = D5.METRIC_KEYS
SP48 = D3.SP48
SP48_CLASS = D3.SP48_CLASS


# =========================================================================== #
# 1. orientation transform (label-free, target side)
# =========================================================================== #
def _haar_rot(rng):
    """uniform (Haar) random rotation in SO(3)."""
    A = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    Q = Q * np.sign(np.linalg.det(Q))
    return Q


import zlib  # noqa: E402


def _stable_code(s):
    return int(zlib.crc32(str(s).encode("utf-8")) & 0xffff)


def ori_rng(kind, level, ds, fold, perm_seed, C):
    """deterministic, process-independent RNG for the orientation draw."""
    lvk = (0 if level in (None, 0, "0")
           else (999 if str(level).lower() in ("so3", "s3", "any") else int(round(float(level)))))
    kk = {"rot": 0, "signed": 1, "axis": 2, None: 3}.get(kind, 4)
    return np.random.default_rng(5000 + 131 * int(perm_seed) + 17 * int(C)
                                 + 41 * int(fold) + 7 * _stable_code(ds)
                                 + 613 * kk + lvk)


def apply_orientation(X0_raw, M, C, kind, level, rng):
    """Apply a per-block unknown orientation to the target RAW tensor.

    kind="rot"    : per-block rotation about a random axis, angle = level deg
                    (level "so3"/"any" -> Haar-uniform SO(3)).
    kind="signed" : per-block uniform random signed axis permutation S4 in S_3^{+-}
                    (the 90-deg special case; most realistic "some sensor flipped").
    Returns (X_ori_raw float32 (n,C,T), pmap (M,3) int or None).
        pmap[m][b] = source axis index that lands in target axis b (identity relabel).
        None for rotations (rotation does not relabel a physical channel identity).
    """
    if kind is None or (kind == "rot" and (level in (0, None, "0"))):
        return np.asarray(X0_raw, np.float32), None, None
    X = np.asarray(X0_raw, np.float64)
    n = X.shape[0]
    Y = np.array(X.reshape(n, M, 3, -1))
    if kind == "rot":
        s = str(level).lower()
        so3 = s in ("so3", "any", "rand", "random")
        ang = None if so3 else math.radians(float(level))
        for m in range(M):
            if so3:
                R = _haar_rot(rng)
            else:
                ax = rng.standard_normal(3)
                R = D4._rot(ax, ang * float(rng.uniform(0.7, 1.0)))
            Y[:, m] = np.einsum("ab,nbt->nat", R, Y[:, m])
        return np.ascontiguousarray(Y.reshape(n, C, -1), dtype=np.float32), None, None
    if kind == "signed":
        pmap = np.zeros((M, 3), np.int64)
        flips = np.zeros(M, np.int64)
        for m in range(M):
            k = int(rng.integers(0, len(SP48)))
            S = SP48[k]
            pi = SP48_CLASS[k]                       # pi[b] = a  (target b <- source a)
            Y[:, m] = np.einsum("ab,nbt->nat", S, Y[:, m])
            pmap[m] = np.asarray(pi, np.int64)
            flips[m] = int(np.sum(np.diag(S) < 0))
        return np.ascontiguousarray(Y.reshape(n, C, -1), dtype=np.float32), pmap, flips
    if kind == "axis":
        # unsigned per-block axis permutation (control; == 90-deg rotations with det>0 & no flip)
        pmap = np.zeros((M, 3), np.int64)
        for m in range(M):
            pi = rng.permutation(3)
            Y[:, m] = Y[:, m][:, pi, :]
            pmap[m] = np.asarray(pi, np.int64)
        return (np.ascontiguousarray(Y.reshape(n, C, -1), dtype=np.float32),
                pmap, np.zeros(M, np.int64))
    raise KeyError(kind)


def truth_ident(C, M, P, pmap):
    """operational ground-truth permutation (slot j -> source channel identity)."""
    ident = np.arange(C, dtype=np.int64)
    if pmap is not None:
        for m in range(M):
            ident[3 * m:3 * m + 3] = 3 * m + pmap[m]
    return ident[np.asarray(P, np.int64)]


def bmap_true_of(P, M):
    return np.asarray(D.block_map_of(P, M), np.int64)


# =========================================================================== #
# 2. evaluation cell for the orientation scenario
# =========================================================================== #
METHODS6 = ["full_gex", "a4", "a4ad", "grav", "cov", "kabsch", "blockonly"]


def cell6(ds, fold, seed=0, family=FAM_AXIS_W, perm_seed=1, ori_kind=None,
          ori_level=0, cap_ref=None, cap_test=None, kind="cov"):
    """One cell of the orientation-unknown deployment scenario.

    Runs, on the SAME oriented+permuted target tensor:
      baseline `full_gex`, `a4` (plain two-moment, no gate; deep5's best),
      `a4ad` (deep4 adaptive A4), `grav` (1st moment only), `cov` (2nd only),
      `blockonly`, and the oracle (truth).
    """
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
    # DC recomputed from the oriented target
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
    del Qf, Rf

    bs = block_moment_bundle(Xref_raw, M, kind=kind)
    bt = block_moment_bundle(Xq_raw, M, kind=kind)

    rec = {}
    rec["full_gex"] = score_pred(D.decode_gex(base, M), truth)
    b_a4 = bias_from_moments(bs, bt, M, wg=1.0, wc=1.0, w2=0.0)
    rec["a4"] = score_pred(fuse_decode(base, b_a4, M, 1.0), truth)
    pa_ad, ia_ad = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                          adaptive=True, tau_g=0.25, tau_f=0.15, sd=sd,
                                          which="both")
    rec["a4ad"] = score_pred(pa_ad, truth)
    pg, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                   adaptive=True, tau_g=0.25, tau_f=0.15, sd=sd,
                                   which="grav")
    rec["grav"] = score_pred(pg, truth)
    pv, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                   adaptive=True, tau_g=0.25, tau_f=0.15, sd=sd,
                                   which="cov")
    rec["cov"] = score_pred(pv, truth)
    pk, _ = D3.decode_anchor_kabsch(base, dc_src, dc_tgt, Cs, Ct, M)
    rec["kabsch"] = score_pred(pk, truth)
    rec["blockonly"] = score_pred(D.decode_blockonly(base, M), truth)
    rec["oracle"] = score_pred(truth, truth)
    preds = dict(full_gex=[int(x) for x in D.decode_gex(base, M)],
                 a4=[int(x) for x in fuse_decode(base, b_a4, M, 1.0)],
                 a4ad=[int(x) for x in np.asarray(pa_ad, np.int64)],
                 grav=[int(x) for x in np.asarray(pg, np.int64)],
                 cov=[int(x) for x in np.asarray(pv, np.int64)],
                 kabsch=[int(x) for x in np.asarray(pk, np.int64)],
                 blockonly=[int(x) for x in D.decode_blockonly(base, M)],
                 oracle=[int(x) for x in truth])

    # ---- label-free observables (trigger candidates) ----------------------- #
    bmap_est = np.asarray(D3.block_map(base, M), np.int64)
    bmap_true = bmap_true_of(P, M)
    obs = D4.cell_observables(base, bmap_est, dc_src, dc_tgt, Cs, Ct, M, sd, sd,
                              tau_g=0.25, tau_f=0.15)
    stab = D4.split_half_stab(Xref_raw, Xq_raw, M, bmap_est, kind=kind)
    obs["stab"] = float(stab["stab"])
    # block-map accuracy (label-free estimate vs truth) -- diagnostic only
    obs["blockmap_correct"] = int(np.array_equal(bmap_est, bmap_true))
    # baseline decision confidence: block-level + within-block base-cost margins
    Blk = np.empty((M, M))
    for t in range(M):
        for s in range(M):
            sub = np.asarray(base, float)[t * 3:t * 3 + 3, s * 3:s * 3 + 3]
            r, c = A._hung3(sub)
            Blk[t, s] = float(sub[r, c].sum())
    if M >= 2:
        srt = np.sort(Blk, axis=1)
        obs["base_block_gap"] = float(np.min(srt[:, 1] - srt[:, 0]) / max(np.abs(Blk).max(), 1e-12))
    else:
        obs["base_block_gap"] = float("nan")
    bw = []
    for t in range(M):
        sub = np.asarray(base, float)[t * 3:t * 3 + 3, int(bmap_est[t]) * 3:int(bmap_est[t]) * 3 + 3]
        costs = sorted(float(sum(sub[b, pi[b]] for b in range(3))) for pi in D3.PERM6)
        bw.append((costs[1] - costs[0]) / max(costs[0] + costs[1], 1e-12) if len(costs) > 1 else 0.0)
    obs["base_within_gap"] = float(np.min(bw))
    obs["grav_ratio_min"] = float(min(
        float(np.linalg.norm(bt["g"][m]) / max(np.linalg.norm(sd[3 * m:3 * m + 3]) / math.sqrt(3), 1e-12))
        for m in range(M)))
    obs["frame_sep_min"] = float(np.min(D3.frame_separation(Ct)))
    obs["ori_kind"] = (ori_kind or "none")
    obs["ori_level"] = (ori_level if not isinstance(ori_level, str) else ori_level)
    if pmap is not None:
        obs["n_ori_nonid"] = int(np.sum([tuple(pmap[m]) != (0, 1, 2) for m in range(M)]))
        obs["n_ori_flip"] = int(np.sum(np.asarray(flips) > 0)) if flips is not None else 0
    else:
        obs["n_ori_nonid"] = 0
        obs["n_ori_flip"] = 0
    del Xq_raw, Xref_raw
    return dict(ds=ds, fold=int(fold), seed=int(seed), family=family,
                perm_seed=int(perm_seed), ori_kind=(ori_kind or "none"),
                ori_level=obs["ori_level"], C=int(C), M=int(M), n_folds=int(n_folds),
                P=[int(x) for x in P], truth=[int(x) for x in truth],
                rec=rec, preds=preds, obs=obs,
                secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# 3. downstream closed loop under the orientation scenario
# =========================================================================== #
def down6_cell(ds, fold, seed=0, n_folds=None, family=FAM_AXIS_W, perm_seed=1,
               ori_kind=None, ori_level=0, models=("concat", "ord_attn", "setfix_lev"),
               cap_ref=None, cap_test=None, kind="cov"):
    """Downstream macro-F1 for baseline / A4(plain) / A4(adaptive) / oracle on the
    SAME oriented+permuted test tensor."""
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds); C = int(st["C"]); M = C // 3
    n_folds = int(n_folds if n_folds is not None else n_folds_for(ds))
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
    Xte_raw0, _ = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)

    rng = ori_rng(ori_kind, ori_level, ds, fold, perm_seed, C)
    Xte_raw, pmap, _flips = apply_orientation(Xte_raw0, M, C, ori_kind, ori_level, rng)
    del Xte_raw0
    dc_t0 = np.asarray(Xte_raw, np.float64).sum(axis=(0, 2)) / max(len(ite) * int(st["T"]), 1)

    Xref = (Xref_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    Xte = (Xte_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    np.nan_to_num(Xref, copy=False); np.nan_to_num(Xte, copy=False)
    yte = y_all[ite]
    Rf = feats(Xref)
    Cs = D3.block_second_moment(Xref_raw, M, kind=kind)

    P = A.gen_perm(C, family, A.perm_rng(family, perm_seed, C))
    truth = truth_ident(C, M, P, pmap)
    Xp = A.apply_perm(Xte, P)
    Qf = feats(Xp)
    base, cn, gw, Ds, Dt = D.base_costs(Qf, Rf)
    Ct = D3.block_second_moment(A.apply_perm(Xte_raw, P), M, kind=kind)
    dc_tgt = np.asarray(dc_t0, float)[np.asarray(P, np.int64)]
    bs = block_moment_bundle(Xref_raw, M, kind=kind)
    bt = block_moment_bundle(A.apply_perm(Xte_raw, P), M, kind=kind)
    del Xte_raw

    keys = list(ms.keys())
    f1c = {}

    def _reorder(Xp_, pr):
        Xi = np.empty_like(Xp_)
        Xi[:, np.asarray(pr, np.int64), :] = Xp_
        return Xi

    def _ev(name, pr):
        key = (name, tuple(int(x) for x in np.asarray(pr, np.int64)))
        if key not in f1c:
            Xi = _reorder(Xp, pr)
            f1c[key] = float(D4.A6._f1(ms[name][0], Xi, yte, ms[name][1]))
        return f1c[key]

    preds = {}
    preds["full_gex"] = D.decode_gex(base, M)
    bias_a4 = bias_from_moments(bs, bt, M, wg=1.0, wc=1.0, w2=0.0)
    preds["a4"] = fuse_decode(base, bias_a4, M, 1.0)
    pf, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                   adaptive=True, tau_g=0.25, tau_f=0.15, sd=sd,
                                   which="both")
    preds["a4ad"] = pf
    preds["oracle"] = np.asarray(truth, np.int64)
    preds["noalign"] = np.arange(C, dtype=np.int64)

    per = {}
    for name, pr in preds.items():
        pr = np.asarray(pr, np.int64)
        per[name] = dict(score_pred(pr, truth))
        per[name]["f1"] = {nm: _ev(nm, pr) for nm in keys}
    out = dict(ds=ds, fold=int(fold), seed=int(seed), n_folds=n_folds, C=C, M=M,
               K=int(K0), n_ref=int(len(itr)), n_test=int(len(ite)), family=family,
               perm_seed=int(perm_seed), ori_kind=(ori_kind or "none"),
               ori_level=(ori_level if not isinstance(ori_level, str) else ori_level),
               models=list(models), per=per,
               secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())
    print("[DOWN6] %-20s f%d ps%d %s/%s oracleF1=%.3f (%.0fs)" % (
        ds, fold, perm_seed, ori_kind or "none", ori_level,
        per["oracle"]["f1"][keys[0]], out["secs"]), flush=True)
    return out
