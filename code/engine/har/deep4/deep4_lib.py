"""deep4_lib -- HARDEN algorithm A4 ("two-moment anchored within-block signed
axis frame decoding") so it can carry a *method-type* contribution.

Builds strictly on top of  D:\\HU_PAPER\\har\\deep3\\deep3_lib.py  (-> deep2 ->
deep -> align*) ; NOTHING shared is modified.

WHAT THIS MODULE ADDS (deep4)
  TASK 1  a *correct* label-free observability certificate
          - rich per-block / per-cell observables (all label-free):
              grav_ratio, frame_sep, var_ratio (3-axis variance ratio),
              gc_ang (gravity<->cov principal-axis angle), anchor_condition,
              anchor residual + relative margin, base-cost axis margin,
              anchor<->base agreement
          - a calibrated threshold rule + confusion matrix (TPR/FPR)
  TASK 2  fusion upgrades: fixed-lambda sweep, per-block adaptive, source-domain
          LEARNED rule, gated fusion; plus a difficulty gradient
          (gravity loss / 2nd-moment isotropisation / worn rotation / native C)
  TASK 3  downstream macro-F1 closed loop on the SAME protocol
          (order-preserving concat / ord_attn + invariant setenc / setfix_lev)
  TASK 4  a tighter statement/bound of the necessity proposition

LABEL-FREE DISCIPLINE : every identity estimand touches only target-side feature
bundles (A2.assert_no_labels).  Sources with labels are used ONLY on the SOURCE
domain to *calibrate* thresholds/rules; at test time only label-free observables
are consumed.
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
           os.path.join(HAR, "deep3"), os.path.join(HAR, "deep4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align5_lib as A5          # noqa: E402
import align6_lib as A6          # noqa: E402
import xdom_lib as L             # noqa: E402
import deep_lib as DD            # noqa: E402
import deep2_lib as D            # noqa: E402
import deep3_lib as D3           # noqa: E402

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

assert_bundle = D3.assert_bundle
label_free_guard_check = D3.label_free_guard_check


# =========================================================================== #
# small helpers
# =========================================================================== #
def _rot(axis, ang):
    a = np.asarray(axis, float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def _cond(B):
    try:
        return float(np.linalg.cond(np.asarray(B, float)))
    except Exception:                                  # noqa: BLE001
        return float("inf")


def _anchor_basis_signed(g, Cm):
    """right-handed basis from gravity + cov principal axis (for conditioning)."""
    u = D3._unit(g)
    w, V = np.linalg.eigh(np.asarray(Cm, float))
    V = V[:, ::-1]
    if u is None:
        return np.stack([V[:, 0], V[:, 1], V[:, 2]], axis=1)
    v1 = V[:, 0]
    p = v1 - float(v1 @ u) * u
    if np.linalg.norm(p) < 1e-6:
        p = V[:, 1] - float(V[:, 1] @ u) * u
    nn = float(np.linalg.norm(p))
    if nn < 1e-9:
        e2 = V[:, 2]
    else:
        e2 = p / nn
    e3 = np.cross(u, e2)
    return np.stack([u, e2, e3], axis=1)


# =========================================================================== #
# TASK 1 : rich label-free observables (per block, then aggregated)
# =========================================================================== #
def _base_axis_perm(sub):
    """best within-block 3x3 assignment of a base sub-cost (6 perms)."""
    sub = np.asarray(sub, float)
    best, bp = None, None
    for pi in PERM6:
        c = float(sum(sub[b, pi[b]] for b in range(3)))
        if best is None or c < best - 1e-15:
            best, bp = c, pi
    return bp, best


def block_observables(dc_s, Cs, dc_t, Ct, sd_s, sd_t, base_sub=None,
                      tau_g=0.25, tau_f=0.15):
    """Per-block (slot block t, source block s) label-free observables."""
    gs = np.asarray(dc_s, float); gt = np.asarray(dc_t, float)
    ns = float(np.linalg.norm(gs)); nt = float(np.linalg.norm(gt))
    rms_s = float(np.linalg.norm(sd_s)) / math.sqrt(3)
    rms_t = float(np.linalg.norm(sd_t)) / math.sqrt(3)
    gr = min(ns / max(rms_s, 1e-12), nt / max(rms_t, 1e-12))

    ws, Vs = np.linalg.eigh(np.asarray(Cs, float)); Vs = Vs[:, ::-1]; ws = ws[::-1]
    wt, Vt = np.linalg.eigh(np.asarray(Ct, float)); Vt = Vt[:, ::-1]; wt = wt[::-1]
    fs_s = float((ws[0] - ws[1]) / max(ws[0], 1e-12))
    fs_t = float((wt[0] - wt[1]) / max(wt[0], 1e-12))
    fs = min(fs_s, fs_t)
    vr_s = float(ws[-1] / max(ws[0], 1e-12))
    vr_t = float(wt[-1] / max(wt[0], 1e-12))
    vr = min(vr_s, vr_t)

    def _ang(g, V0):
        n = float(np.linalg.norm(g))
        if n < 1e-9:
            return 90.0
        c = abs(float(np.asarray(g) @ V0)) / n
        return float(math.degrees(math.acos(min(max(c, 0.0), 1.0))))

    ag_s = _ang(gs, Vs[:, 0]); ag_t = _ang(gt, Vt[:, 0])
    ac = max(ag_s, ag_t)

    oc = max(_cond(_anchor_basis_signed(gs, Cs)),
             _cond(_anchor_basis_signed(gt, Ct)))

    order = D3.axis_class_scores(gs, Cs, gt, Ct, 1.0, 1.0)
    pi_best = tuple(int(x) for x in order[0][0])
    s1 = float(order[0][1][0]); s2 = float(order[1][1][0]) if len(order) > 1 else s1
    marg = s2 - s1
    marg_rel = marg / max(s1 + s2, 1e-12)
    e_grav = float(order[0][1][2]); e_cov = float(order[0][1][3])

    # independent single-moment opinions (gravity-only vs cov-only)
    og = D3.axis_class_scores(gs, Cs, gt, Ct, 1.0, 0.0)
    ocv = D3.axis_class_scores(gs, Cs, gt, Ct, 0.0, 1.0)
    pg = tuple(int(x) for x in og[0][0])
    pc = tuple(int(x) for x in ocv[0][0])
    mg = float(og[1][1][0] - og[0][1][0]) if len(og) > 1 else 0.0
    mc = float(ocv[1][1][0] - ocv[0][1][0]) if len(ocv) > 1 else 0.0

    ob = dict(grav_ratio=gr, frame_sep=fs, var_ratio=vr,
              gc_ang=max(ag_s, ag_t), anchor_cond=oc,
              anchor_score=s1, anchor_margin=marg, anchor_margin_rel=marg_rel,
              e_grav=e_grav, e_cov=e_cov, perm_anchor=pi_best,
              perm_grav=pg, perm_cov=pc, gc_agree=int(pg == pc),
              margin_grav=mg, margin_cov=mc,
              margin_min=min(mg, mc))

    if base_sub is not None:
        bpi, b1 = _base_axis_perm(base_sub)
        sub = np.asarray(base_sub, float)
        costs = sorted(float(sum(sub[b, pi[b]] for b in range(3))) for pi in PERM6)
        b2 = costs[1] if len(costs) > 1 else costs[0]
        ob["base_margin"] = float((b2 - b1) / max(b1 + b2, 1e-12))
        ob["base_margin_abs"] = float(b2 - b1)
        ob["perm_base"] = tuple(int(x) for x in bpi)
        ob["agree"] = int(tuple(bpi) == pi_best)
    return ob


def cell_observables(base, block_map, dc_src, dc_tgt, Cs, Ct, M, sd_src, sd_tgt,
                     tau_g=0.25, tau_f=0.15, tau_m=1e-4):
    """Aggregate observables over the matched blocks + a conservative rule."""
    blocks = []
    for t in range(int(M)):
        s = int(block_map[t])
        sub = np.asarray(base, float)[t * 3:t * 3 + 3, s * 3:s * 3 + 3]
        blocks.append(block_observables(dc_src[3 * s:3 * s + 3], Cs[s],
                                        dc_tgt[3 * t:3 * t + 3], Ct[t],
                                        sd_src[3 * s:3 * s + 3],
                                        sd_tgt[3 * t:3 * t + 3], base_sub=sub,
                                        tau_g=tau_g, tau_f=tau_f))

    def _mn(k):
        return float(min(b[k] for b in blocks))

    def _mx(k):
        return float(max(b[k] for b in blocks))

    agg = dict(
        n_blocks=int(M),
        grav_ratio_min=_mn("grav_ratio"), frame_sep_min=_mn("frame_sep"),
        var_ratio_min=_mn("var_ratio"), var_ratio_max=_mx("var_ratio"),
        gc_ang_max=_mx("gc_ang"), gc_ang_min=_mn("gc_ang"),
        anchor_cond_max=_mx("anchor_cond"),
        anchor_score_max=_mx("anchor_score"),
        anchor_margin_min=_mn("anchor_margin"),
        anchor_margin_rel_min=_mn("anchor_margin_rel"),
        e_grav_max=_mx("e_grav"), e_cov_max=_mx("e_cov"),
        base_margin_min=_mn("base_margin") if "base_margin" in blocks[0] else None,
        agree_frac=(float(np.mean([b["agree"] for b in blocks]))
                    if "agree" in blocks[0] else None),
        per=blocks)
    # conservative (v1, deep3-style) decision
    agg["observable_v1"] = bool(((agg["grav_ratio_min"] > tau_g)
                                 or (agg["frame_sep_min"] > tau_f))
                                and (agg["anchor_margin_min"] > tau_m))
    return agg


# =========================================================================== #
# split-half stability of the anchor decision (label-free)
# =========================================================================== #
def split_half_stab(Xref_raw, Xq_raw, M, bmap_true, kind="cov"):
    """Recompute the per-block anchor decision on two DISJOINT halves of the
    windows (source half a + target half a) vs (source half b + target half b);
    an estimator that is stable across halves is far more trustworthy."""
    Xs = np.asarray(Xref_raw, np.float64)
    Xt = np.asarray(Xq_raw, np.float64)
    na = Xs.shape[0] // 2
    nb2 = Xt.shape[0] // 2
    if na < 8 or nb2 < 8:
        return dict(stab=0.0, per=None)
    Cs_a = D3.block_second_moment(Xs[:na], M, kind=kind)
    Cs_b = D3.block_second_moment(Xs[na:], M, kind=kind)
    Ct_a = D3.block_second_moment(Xt[:nb2], M, kind=kind)
    Ct_b = D3.block_second_moment(Xt[nb2:], M, kind=kind)
    dcs_a = Xs[:na].sum(axis=(0, 2)) / max(na * Xs.shape[2], 1)
    dcs_b = Xs[na:].sum(axis=(0, 2)) / max((Xs.shape[0] - na) * Xs.shape[2], 1)
    dct_a = Xt[:nb2].sum(axis=(0, 2)) / max(nb2 * Xt.shape[2], 1)
    dct_b = Xt[nb2:].sum(axis=(0, 2)) / max((Xt.shape[0] - nb2) * Xt.shape[2], 1)

    def _perms(Cs, dcs, Ct, dct):
        out = []
        for t in range(int(M)):
            s = int(bmap_true[t])
            o = D3.axis_class_scores(dcs[3 * s:3 * s + 3], Cs[s],
                                     dct[3 * t:3 * t + 3], Ct[t], 1.0, 1.0)
            out.append(tuple(int(x) for x in o[0][0]))
        return out

    pa = _perms(Cs_a, dcs_a, Ct_a, dct_a)
    pb = _perms(Cs_b, dcs_b, Ct_b, dct_b)
    agree = [int(pa[t] == pb[t]) for t in range(int(M))]
    return dict(stab=float(np.mean(agree)), per=agree)


# =========================================================================== #
# SOURCE-domain calibration corpus (labels ARE available on the source split)
# =========================================================================== #
def src_cert_corpus(ds, fold=0, seed=0, cap=4000, perm_seed=1, kind="cov",
                    fams=(FAM_AXIS_G, FAM_AXIS_W)):
    """Construct 'known observable / unobservable' samples on the SOURCE domain:
    split the source windows into two halves, apply a KNOWN axis permutation to
    half B, and record the label-free observables together with the ground-truth
    anchor correctness (the label).  Cheap: needs only raw windows."""
    st = L.load(ds); C = int(st["C"]); M = C // 3
    nf = int(n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), nf, fold, seed=0)
    itr = window_idx(ds, tr_s, cap, PROTO["ref_seed"])
    n = len(itr); ia = itr[:n // 2]; ib = itr[n // 2:]
    Xa, dca = D3.materialize_raw(ds, ia)
    Xb, dcb = D3.materialize_raw(ds, ib)
    mu, sd = L.store_stats(ds)
    Cs = D3.block_second_moment(Xa, M, kind=kind)
    rows = []
    for fam in fams:
        P = A.gen_perm(C, fam, A.perm_rng(fam, perm_seed, C))
        Xbp = A.apply_perm(Xb, P)
        dct = np.asarray(dcb, float)[np.asarray(P, np.int64)]
        Ct = D3.block_second_moment(Xbp, M, kind=kind)
        stab = split_half_stab(Xa, Xbp, M, np.arange(M), kind=kind)
        for t in range(M):
            ob = block_observables(dca[3 * t:3 * t + 3], Cs[t],
                                   dct[3 * t:3 * t + 3], Ct[t],
                                   sd[3 * t:3 * t + 3], sd[3 * t:3 * t + 3],
                                   base_sub=None)
            truth = tuple(int(P[3 * t + b] - 3 * t) for b in range(3))
            ob["truth"] = truth
            ob["truth_nonid"] = int(truth != (0, 1, 2))
            ob["anchor_ok"] = int(tuple(ob["perm_anchor"]) == truth)
            ob["stab_blk"] = (int(stab["per"][t]) if stab["per"] is not None else -1)
            rows.append(dict(ds=ds, fold=int(fold), seed=int(seed), family=fam,
                             block=int(t), **ob))
    return rows


# =========================================================================== #
# TASK 1 : calibrated certificate v2 (thresholds learned on the SOURCE domain)
# =========================================================================== #
DEFAULT_CERT = dict(tau_g=0.25, tau_f=0.15, tau_res=0.55, tau_gc=80.0,
                    tau_var=0.10, mode="res")


def cert_decision(agg, th):
    """New label-free observability decision.

    mode 'res'  : anchor is usable iff it actually EXPLAINS the data
                  (anchor_score_max <= tau_res) and is not blocked by a fully
                  degenerate 2nd moment (frame_sep_min > tau_var) ...
    mode 'any'  : v1-style OR rule with calibrated thresholds.
    """
    if agg is None:
        return False
    if th["mode"] == "any":
        return bool(((agg["grav_ratio_min"] > th["tau_g"])
                     or (agg["frame_sep_min"] > th["tau_f"]))
                    and (agg["anchor_margin_min"] > 1e-4))
    # 'res' : the anchor explains the data AND at least one moment is alive
    alive = ((agg["grav_ratio_min"] > th["tau_g"])
             or (agg["frame_sep_min"] > th["tau_f"])
             or (agg["var_ratio_max"] > th["tau_var"]))
    explains = agg["anchor_score_max"] <= th["tau_res"]
    return bool(alive and explains)


# =========================================================================== #
# TASK 2 : fusion variants
# =========================================================================== #
def _bias_norm(base, bias):
    bn = np.asarray(base, float) / max(np.asarray(base, float).max(), 1e-12)
    bmax = max(float(np.asarray(bias, float).max()), 1e-12)
    return bn, np.asarray(bias, float) / bmax


def fused_pred(base, dc_src, dc_tgt, Cs, Ct, M, lam, adaptive=True, sd=None,
               tau_g=0.25, tau_f=0.15, which="both"):
    return D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=lam,
                                  adaptive=adaptive, tau_g=tau_g, tau_f=tau_f,
                                  sd=sd, which=which)


def fused_pred_lam(base, bias, M, lam):
    bn, bnn = _bias_norm(base, bias)
    return D.decode_gex(bn + lam * bnn, M)


def adaptive_block_weights(base, block_map, dc_src, dc_tgt, Cs, Ct, M, sd_src,
                           sd_tgt, obs, tau_g=0.25, tau_f=0.15):
    """per-block (w_g, w_c, lam) driven by per-block observables AND the anchor's
    residual (a block whose anchor does not explain the data gets lam=0)."""
    wl = []
    for t in range(int(M)):
        s = int(block_map[t])
        b = obs["per"][t]
        wg = 1.0 if b["grav_ratio"] > tau_g else 0.0
        wc = 1.0 if b["frame_sep"] > tau_f else 0.0
        if wg == 0.0 and wc == 0.0:
            wc = 1.0
        lam = 1.0 if (b["anchor_score"] <= 0.55 and b["agree"] == 1
                      or b["anchor_margin_rel"] > 0.05) else 0.4
        wl.append((wg, wc, lam))
    return wl


def bias_blockwise(base, dc_src, dc_tgt, Cs, Ct, M, weights):
    """(C,C) bias where block (t,s) uses its own (w_g,w_c)."""
    C = 3 * int(M)
    bias = np.zeros((C, C))
    for t in range(int(M)):
        for s in range(int(M)):
            wg, wc, _ = weights[t]
            sc = D3.axis_scores(dc_src[3 * s:3 * s + 3], Cs[s],
                                dc_tgt[3 * t:3 * t + 3], Ct[t], wg, wc)
            best = np.full((3, 3), np.inf)
            for (score, k, eg, ec) in sc:
                pi = SP48_CLASS[k]
                for b in range(3):
                    if score < best[b, pi[b]]:
                        best[b, pi[b]] = score
            bias[3 * t:3 * t + 3, 3 * s:3 * s + 3] = best
    return bias


def gated_bias(bias, obs, M, th, base):
    """gate: only keep the anchor bias on blocks whose anchor is 'usable'
    (per-block residual/margin), else set that block row/col to 0 (=> fall back
    to the rotation-invariant base cost on those blocks)."""
    b = np.array(bias, float)
    for t in range(int(M)):
        p = obs["per"][t]
        ok = bool((p["anchor_score"] <= th["tau_res"]) and (p["agree"] == 1
                  or p["anchor_margin_rel"] > 0.05))
        if not ok:
            b[3 * t:3 * t + 3, :] = 0.0
    return b


# =========================================================================== #
# TASK 2 : difficulty gradient cell (gravity loss / isotropisation / rotation)
# =========================================================================== #
def _corrupt_target(Xq0_raw, mu, sd, M, C, fold, seed, rot_scramble=0.0,
                    iso_beta=0.0):
    n, _, T = Xq0_raw.shape
    if rot_scramble <= 0 and iso_beta <= 0:
        return Xq0_raw
    rng = np.random.default_rng(9100 + int(1000 * rot_scramble)
                                + int(1000 * iso_beta) + 17 * C + 5 * int(fold)
                                + 3 * int(seed))
    Y = np.array(Xq0_raw, float).reshape(n, M, 3, T)
    if rot_scramble > 0:
        for m in range(M):
            ax = rng.standard_normal(3)
            ang = rot_scramble * float(rng.uniform(0.6, 1.0))
            R = _rot(ax, ang)
            Y[:, m] = np.einsum("ab,nbt->nat", R, Y[:, m])
    if iso_beta > 0:
        for m in range(M):
            Yb = Y[:, m]
            mmean = Yb.mean(2, keepdims=True)
            Z = (Yb - mmean).transpose(0, 2, 1).reshape(-1, 3)
            Cov = (Z.T @ Z) / max(len(Z), 1)
            w, V = np.linalg.eigh(Cov + 1e-12 * np.eye(3))
            W = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-12))) @ V.T
            Yw = np.einsum("ab,nbt->nat", W, Yb - mmean)
            Yb2 = (1.0 - iso_beta) * (Yb - mmean) + iso_beta * Yw
            Y[:, m] = Yb2 + mmean
    return np.ascontiguousarray(Y.reshape(n, C, T), dtype=np.float32)


# =========================================================================== #
# TASK 3 : downstream closed loop
# =========================================================================== #
_DOWN_CACHE = {}


def down_models(ds, fold, seed, n_folds, models):
    key = (ds, int(fold), int(seed), int(n_folds), tuple(models))
    if key in _DOWN_CACHE:
        return _DOWN_CACHE[key]
    import align7_lib as A7
    out = {}
    for name in models:
        m = A7.get_model7(ds, name, fold, seed, n_folds)
        out[name] = m
    _DOWN_CACHE[key] = out
    return out


def down_cell(ds, fold, seed, n_folds, families=(FAM_AXIS_G, FAM_AXIS_W),
              perm_seed=1, models=("concat", "ord_attn", "setenc", "setfix_lev"),
              cap_ref=None, cap_test=None, kind="cov"):
    """Downstream macro-F1 for A4 vs baseline recoveries on the SAME test tensor.

    For each family: build Xp = apply_perm(Xte, P); decode with `full_gex`
    (baseline) and `anchor_fused` (A4); evaluate F1 after reordering the test
    tensor by each prediction, plus the no-align (B) and oracle (C) anchors.
    """
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    n_folds = int(n_folds)
    ms = down_models(ds, fold, seed, n_folds, models)
    # K / y from the first model's metadata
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
    f1_cache = {}

    def _ev(name, X):
        kk = ms[name][1]
        k2 = id(X)
        key = (name, k2)
        if key not in f1_cache:
            f1_cache[key] = float(A6._f1(ms[name][0], X, yte, kk))
        return f1_cache[key]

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
        pf, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                       adaptive=True, tau_g=0.25, tau_f=0.15, sd=sd,
                                       which="both")
        preds["anchor_fused"] = pf
        preds["oracle"] = np.asarray(P, np.int64)
        preds["noalign"] = np.arange(C, dtype=np.int64)
        preds["blockonly"] = D.decode_blockonly(base, M)
        per = {}
        for name, pr in preds.items():
            rec = A.recovery_stats(np.asarray(pr, np.int64), P)
            per[name] = dict(exact=float(rec["exact"]), top1=float(rec["top1"]))
            if name == "oracle":
                Xi = np.asarray(Xte)
            elif name == "noalign":
                Xi = np.asarray(Xp)
            else:
                Xi = np.empty_like(Xp)
                Xi[:, np.asarray(pr, np.int64), :] = Xp
            per[name]["f1"] = {nm: _ev(nm, Xi) for nm in keys}
        rows.append(dict(family=fam, rec=per,
                         agree_axis=float(np.mean(np.asarray(pf) == np.asarray(P)))))
    out = dict(ds=ds, fold=int(fold), seed=int(seed), n_folds=n_folds, C=C, M=M,
               K=int(K0), n_ref=int(len(itr)), n_test=int(len(ite)),
               models=list(models), rows=rows,
               secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())
    print("[DOWN] %-22s f%d s%d A(concat)=%.3f | " % (
        ds, fold, seed, rows[0]["rec"]["oracle"]["f1"].get("concat", float("nan"))),
        flush=True)
    return out


# =========================================================================== #
# the extended evaluation cell
# =========================================================================== #
def _rec(pred, P):
    return D3._rec(pred, P)


def cell4(ds, fold, seed, family=FAM_SENSOR, perm_seed=1, cap_ref=None,
          cap_test=None, toffset=0.0, sigma=0.0, rot_scramble=0.0, iso_beta=0.0,
          subset=None, kind="cov", heavy=False, lam_list=(0.0, 0.5, 1.0, 2.0, 5.0),
          tau_g=0.25, tau_f=0.15, tau_m=1e-4):
    """One A4 cell with rich label-free observables (+ optional fusion variants)."""
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    n_folds = int(n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])

    Xref_raw, dc_src = D3.materialize_raw(ds, itr)
    Xq0_raw, dc_tgt0 = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)

    if sigma > 0:
        rngn = np.random.default_rng(700 + int(1000 * sigma) + C + int(fold))
        Xq0_raw = Xq0_raw + (sigma * sd.reshape(1, -1, 1)
                             * rngn.standard_normal(Xq0_raw.shape)).astype(np.float32)
    if rot_scramble > 0 or iso_beta > 0:
        Xq0_raw = _corrupt_target(Xq0_raw, mu, sd, M, C, fold, seed,
                                  rot_scramble, iso_beta)
    if abs(toffset) > 1e-9:
        ca, sa = math.cos(toffset), math.sin(toffset)
        Rw = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        tmp = Xq0_raw.reshape(Xq0_raw.shape[0], M, 3, Xq0_raw.shape[2])
        Xq0_raw = np.einsum("ab,nmbt->nmat", Rw, tmp).reshape(Xq0_raw.shape[0], C, Xq0_raw.shape[2])
        Xq0_raw = np.ascontiguousarray(Xq0_raw, dtype=np.float32)
    # gravity DC is (re)computed from the (possibly corrupted) raw target
    dc_tgt0 = np.asarray(Xq0_raw, np.float64).sum(axis=(0, 2)) / max(len(ite) * st["T"], 1)

    Xref = (Xref_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    Xq0 = (Xq0_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    np.nan_to_num(Xref, copy=False); np.nan_to_num(Xq0, copy=False)

    P = A.gen_perm(C, family, A.perm_rng(family, perm_seed, C))
    Xq = A.apply_perm(Xq0, P)
    dc_tgt = np.asarray(dc_tgt0, float)[np.asarray(P, np.int64)]
    Xq_raw = A.apply_perm(Xq0_raw, P)
    del Xq0, Xq0_raw

    if subset is not None and int(subset) < M:
        keep = np.concatenate([3 * b + np.arange(3) for b in range(int(subset))])
        Msrc = sorted({int(P[j] // 3) for j in keep})
        keep_s = np.concatenate([3 * s + np.arange(3) for s in Msrc])
        pos = {int(c): i for i, c in enumerate(keep_s)}
        P_sub = np.array([pos[int(P[j])] for j in keep], np.int64)
        Xq = np.ascontiguousarray(Xq[:, keep, :])
        Xref = np.ascontiguousarray(Xref[:, keep_s, :])
        Xq_raw = np.ascontiguousarray(Xq_raw[:, keep, :])
        Xref_raw = np.ascontiguousarray(Xref_raw[:, keep_s, :])
        dc_tgt = dc_tgt[keep]
        dc_src = np.asarray(dc_src, float)[keep_s]
        sd = np.asarray(sd, float)[keep_s]
        C = len(keep); M = C // 3; P = P_sub

    Cs = D3.block_second_moment(Xref_raw, M, kind=kind)
    Ct = D3.block_second_moment(Xq_raw, M, kind=kind)
    bmap_true = np.asarray(D.block_map_of(P, M), np.int64)
    stab = split_half_stab(Xref_raw, Xq_raw, M, bmap_true, kind=kind)
    del Xq_raw, Xref_raw

    Rf = feats(Xref); Qf = feats(Xq)
    del Xref, Xq
    base, cn, gw, Ds, Dt = D.base_costs(Qf, Rf)

    recs = {}
    recs["full_gex"] = _rec(D.decode_gex(base, M), P)
    recs["blockonly"] = _rec(D.decode_blockonly(base, M), P)
    recs["grav_fused"] = _rec(D.grav_fused(base, dc_tgt, dc_src, M, lam=1.0), P)
    recs["cov_only"] = _rec(D3.decode_anchor(base, dc_src, dc_tgt, Cs, Ct, M,
                                             w_g=0.0, w_c=1.0)[0], P)
    pa, ia = D3.decode_anchor(base, dc_src, dc_tgt, Cs, Ct, M, adaptive=True,
                              tau_g=tau_g, tau_f=tau_f, sd=sd)
    recs["anchor_hard"] = _rec(pa, P)
    pf, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                   adaptive=True, tau_g=tau_g, tau_f=tau_f, sd=sd,
                                   which="both")
    recs["anchor_fused"] = _rec(pf, P)
    pg, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                   adaptive=True, tau_g=tau_g, tau_f=tau_f, sd=sd,
                                   which="grav")
    recs["grav_bias_fused"] = _rec(pg, P)
    pv, _ = D3.decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0,
                                   adaptive=True, tau_g=tau_g, tau_f=tau_f, sd=sd,
                                   which="cov")
    recs["cov_bias_fused"] = _rec(pv, P)

    # ---- rich observables + ground-truth labels (labels used for CALIBRATION) --
    bmap_est = np.asarray(ia["block_map"], np.int64)
    obs = cell_observables(base, bmap_est, dc_src, dc_tgt, Cs, Ct, M, sd, sd,
                           tau_g=tau_g, tau_f=tau_f, tau_m=tau_m)
    obs["stab"] = float(stab["stab"])
    obs["stab_per"] = stab["per"]
    truth_pi = [tuple(int(P[3 * int(bmap_true[t]) + b]) - 3 * int(bmap_true[t])
                      for b in range(3)) for t in range(M)]
    blk = []
    for t in range(M):
        s = int(bmap_true[t])
        sub = np.asarray(base, float)[t * 3:t * 3 + 3, s * 3:s * 3 + 3]
        ob = block_observables(dc_src[3 * s:3 * s + 3], Cs[s],
                               dc_tgt[3 * t:3 * t + 3], Ct[t],
                               sd[3 * s:3 * s + 3], sd[3 * t:3 * t + 3],
                               base_sub=sub, tau_g=tau_g, tau_f=tau_f)
        bpi, _ = _base_axis_perm(sub)
        ob["truth_perm"] = tuple(int(x) for x in truth_pi[t])
        ob["anchor_ok"] = int(tuple(ob["perm_anchor"]) == tuple(truth_pi[t]))
        ob["base_ok"] = int(tuple(int(x) for x in bpi) == tuple(truth_pi[t]))
        ob["truth_nonid"] = int(tuple(truth_pi[t]) != (0, 1, 2))
        blk.append(ob)
    obs["per_true"] = blk
    obs["anchor_ok_all"] = int(all(b["anchor_ok"] for b in blk))
    obs["base_ok_all"] = int(all(b["base_ok"] for b in blk))
    obs["n_truth_nonid"] = int(sum(b["truth_nonid"] for b in blk))
    obs["gc_agree_frac"] = float(np.mean([b["gc_agree"] for b in blk]))
    obs["margin_min_min"] = float(min(b["margin_min"] for b in blk))
    obs["anchor_ok_frac"] = float(np.mean([b["anchor_ok"] for b in blk]))

    extras = dict(obs=obs, cert=dict(
        observable=bool(D3.certificate(dc_src, dc_tgt, Cs, Ct, M, sd, sd,
                                       block_map_est=bmap_est, tau_g=0.25,
                                       tau_f=0.15, tau_m=tau_m)["observable"]),
        agg=obs))
    extras["anchor_nogate"] = dict(min_margin=float(ia["min_margin"]))

    # ---- heavy: fusion variants -------------------------------------------------
    if heavy:
        bias = D3.anchor_bias_matrix(dc_src, dc_tgt, Cs, Ct, M, adaptive=True,
                                     sd=sd, tau_g=tau_g, tau_f=tau_f, which="both")
        lam_rec = {}
        for lam in lam_list:
            lam_rec["%.1f" % float(lam)] = _rec(fused_pred_lam(base, bias, M, lam), P)
        fv = dict(lam=lam_rec)
        # per-block adaptive
        wts = adaptive_block_weights(base, bmap_est, dc_src, dc_tgt, Cs, Ct, M,
                                     sd, sd, obs, tau_g=tau_g, tau_f=tau_f)
        bias_ad = bias_blockwise(base, dc_src, dc_tgt, Cs, Ct, M, wts)
        fv["adaptive"] = _rec(D.decode_gex(
            _bias_norm(base, bias_ad)[0] + 1.0 * _bias_norm(base, bias_ad)[1], M), P)
        # gated (per-block residual + agreement gate)
        bg = gated_bias(bias, obs, M, DEFAULT_CERT, base)
        fv["gated"] = _rec(D.decode_gex(
            _bias_norm(base, bg)[0] + 1.0 * _bias_norm(base, bg)[1], M), P)
        # cert-gated (cell level)
        ok = cert_decision(obs, DEFAULT_CERT)
        fv["cert_gated"] = (_rec(fused_pred_lam(base, bias, M, 1.0), P) if ok
                            else _rec(D.decode_gex(base, M), P))
        fv["cert_observable"] = int(ok)
        extras["fusion"] = fv

    gc = D.gravity_contrast(dc_src)
    return dict(ds=ds, fold=int(fold), seed=int(seed), family=family,
                perm_seed=int(perm_seed), C=int(C), M=int(M), n_folds=int(n_folds),
                alpha=ALPHA, toffset=float(toffset), sigma=float(sigma),
                rot_scramble=float(rot_scramble), iso_beta=float(iso_beta),
                subset=(int(subset) if subset is not None else None),
                kind=kind, lam=1.0, P=[int(x) for x in P],
                n_ref=int(len(itr)), n_test=int(len(ite)),
                rec=recs, extra=extras,
                dc=dict(dc_src=[float(x) for x in np.asarray(dc_src).ravel()],
                        dc_tgt=[float(x) for x in np.asarray(dc_tgt).ravel()],
                        grav_contrast_src=gc,
                        gravity_retained=bool(ds in GRAVITY_LIBS)),
                seconds=float(time.perf_counter() - t0))


# =========================================================================== #
# TASK 4 : necessity proposition -- exact statement + tighter bound
# =========================================================================== #
def necessity_bound(Y, dc, n_perm=6):
    """For one block: (a) rotation-invariant descriptor displacement under axis
    permutation (must be ~0), (b) rotation-covariant displacement (must be large
    => the covariant anchor can tell the axes apart), and (c) the 'covariant
    information' gamma = the normalised separation the two moments achieve
    between the true (identity) signed permutation and the best WRONG one."""
    Y = np.asarray(Y, np.float64)
    d0_inv = D3.invariant_descriptors(Y)
    d0_cov = D3.covariant_descriptors(Y, dc)
    inv, cov = [], []
    for pi in itertools.permutations(range(3)):
        Yp = Y[:, list(pi), :]
        di = D3.invariant_descriptors(Yp)
        dcx = D3.covariant_descriptors(Yp, np.asarray(dc)[list(pi)])
        inv.append(float(np.max(np.abs(di - d0_inv)) / max(np.max(np.abs(d0_inv)), 1e-12)))
        cov.append(float(np.max(np.abs(dcx - d0_cov)) / max(np.max(np.abs(d0_cov)), 1e-12)))
    # covariant information gamma (scale-free): unit gravity + normalised 2nd moment
    Cs = D3._pool_cov(Y)
    gt = np.asarray(dc, float)
    ng = float(np.linalg.norm(gt))
    u = (gt / ng) if ng > 1e-12 else np.zeros(3)
    cnorm = float(np.linalg.norm(Cs)) + 1e-12
    scores = {}
    for k in range(len(SP48)):
        P = SP48[k]
        pi = SP48_CLASS[k]
        eg = 0.5 * float(np.sum((P @ u - u) ** 2))
        ec = float(np.linalg.norm(P @ Cs @ P.T - Cs) ** 2) / (2 * cnorm ** 2)
        sc = eg + ec
        scores[pi] = min(scores.get(pi, np.inf), sc)
    ident = scores[(0, 1, 2)]
    wrong = min(v for k, v in scores.items() if k != (0, 1, 2))
    gamma = float(wrong - ident)
    return dict(inv_max=float(np.max(inv)), cov_min=float(np.min(cov)),
                cov_max=float(np.max(cov)), cov_mean=float(np.mean(cov)),
                gamma=gamma)
