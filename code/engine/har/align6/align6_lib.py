"""align6_lib -- make the ALIGNMENT DECISION RULE quantitative.

Builds strictly on top of  D:\\HU_PAPER\\har\\align5\\align5_lib.py  (which builds
on align4/align3/align2/align); nothing shared is modified.

WHAT THIS MODULE ADDS
---------------------
TASK 1  controlled PARTIAL RECOVERY  ->  downstream benefit curve
    * `partial_pred`  : build a permutation with an EXACT fraction r of channels
      correctly placed (the rest mis-placed, either uniformly or only within the
      block => stays inside G_exact).
    * `tax_cell`      : for one (dataset,fold,seed) train the order-sensitive
      model (concat) + the two invariant baselines (setenc / setfix_lev) ONCE,
      then sweep r and record downstream macro-F1 + label-free observables.
      Crossing point  r* = min{ r : F1(r) >= A_setenc }.

TASK 3  small-C diagnosis : `ccross_cell` decomposes the recovery into
    marginal-signature / relational-node / pure-graph-GW / joint / learned-canon
    components and records an alpha sweep, so the *graph lift* can be measured as
    a function of C and M.

LABEL-FREE DISCIPLINE: every identity estimand touches only target-side inputs;
`A2.assert_no_labels` is called on the feature bundles in the estimation entry
points.  All randomness is explicit numpy `default_rng(seed)`.
"""
from __future__ import annotations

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
import xdom2_lib as X2           # noqa: E402

ALL_DS = list(A5.ALL_DS)
PROTO = dict(A5.PROTO)
SEEDS = tuple(A5.SEEDS)
NF_MAX = int(A5.NF_MAX)

DEFAULT_R = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# --------------------------------------------------------------------------- #
# thin delegates (so the whole module shares A5's frozen protocol)
# --------------------------------------------------------------------------- #
feats = A5.feats
materialize = A5.materialize
window_idx = A5.window_idx
n_folds_for = A5.n_folds_for


_MODEL_CACHE6 = {}


def get_model6(ds, model_name, fold, seed, n_folds):
    """Like `A5.get_model`, but with a CLEAN (call-order independent) init for
    `setfix_lev`.

    `align3_lib.build_generic` evaluates `fix_lib.match_all_fix(...)` LAZILY as the
    argument of `Fx.build_fix(...)`; on a cold parameter-match cache this builds
    candidate nets and ADVANCES the global torch RNG, so the model init depends on
    the call order (the align3 poisoning).  Here the match dict is computed BEFORE
    `L._seed_all(seed)`, exactly like `A5.get_model` does for concat/setenc, so the
    init is fresh.  concat / setenc are delegated to `A5.get_model` (already clean)."""
    if model_name != "setfix_lev":
        return A5.get_model(ds, model_name, fold, seed, n_folds)
    key = (ds, model_name, int(fold), int(seed), int(n_folds))
    if key in _MODEL_CACHE6:
        return _MODEL_CACHE6[key]
    import fix_lib as Fx                                    # noqa: E402
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds)
    Xtr, ytr = materialize(ds, itr), y[itr]
    Xva, yva = materialize(ds, iva), y[iva]
    C = Xtr.shape[1]
    m = dict(Fx.match_all_fix(C, K, st["T"]))               # BEFORE seeding
    L._seed_all(seed)
    model, _ = Fx.build_fix(model_name, C, K, st["T"], m)
    L._seed_all(seed)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, dict(A3.CFG))
    _MODEL_CACHE6[key] = (model, K, st, itr, iva, ite, hist)
    return _MODEL_CACHE6[key]


get_model = A5.get_model
_f1 = A5._f1


# =========================================================================== #
# TASK 1 : controlled partial recovery
# =========================================================================== #
def partial_pred(P, C, M, r, mode, rng, slots=None):
    """A permutation `pred` (slot j -> predicted identity) that is CORRECT on
    exactly k = round(r*C) slots and wrong on the rest.

    mode == "channel" : the wrong identities are drawn as a global random
                        bijection of the unused identities (may cross blocks).
    mode == "axis"    : the wrong identities are re-drawn only WITHIN the source
                        block of each slot  =>  pred stays inside G_exact
                        (block preserving, arbitrary axis relabelling).
    `slots` (optional) lets the CALLER drive a nested curve: as r grows, the
    correct set only grows (slots[:k] with a fixed order).
    """
    P = np.asarray(P, np.int64)
    k = int(round(float(r) * C))
    k = max(0, min(C, k))
    if slots is None:
        slots = rng.permutation(C)
    slots = np.asarray(slots, np.int64)[:k]
    pred = np.full(C, -1, np.int64)
    pred[slots] = P[slots]
    used = np.zeros(C, bool)
    used[P[slots]] = True
    rest = np.flatnonzero(pred < 0)
    if mode == "channel" or M <= 1:
        rem = np.flatnonzero(~used)
        rng.shuffle(rem)
        pred[rest] = rem
    elif mode == "axis":
        for b in range(M):
            gb = int(P[3 * b]) // 3                 # source block that slot-block b holds
            rslots = [int(j) for j in rest if j // 3 == b]
            rids = [i for i in range(3 * gb, 3 * gb + 3) if not used[i]]
            rng.shuffle(rids)
            for j, i in zip(rslots, rids):
                pred[j] = i
    else:
        raise KeyError(mode)
    assert len(set(pred.tolist())) == C, "partial_pred did not yield a permutation"
    return pred


def graph_resid(Ds, Dt, pred):
    """|| Dt[reordered by pred^{-1}] - Ds ||_F / ||Ds||_F  (label-free residual).

    `Dt` is the query graph built from the PERMUTED tensor (slot j holds channel
    P[j]); to compare it with the canonical source graph `Ds` the query graph
    must be reordered by the INVERSE of the predicted permutation (align4
    convention)."""
    pred = np.asarray(pred, np.int64)
    inv = np.empty_like(pred)
    inv[pred] = np.arange(len(pred))
    Da = np.asarray(Dt, float)[np.ix_(inv, inv)]
    Ds = np.asarray(Ds, float)
    return float(np.linalg.norm(Da - Ds) / max(np.linalg.norm(Ds), 1e-12))


def observables(Ds, Dt, pred, rng, n_rand=5):
    """Operational (label-free, deployment-computable) alignment-quality cues."""
    res = graph_resid(Ds, Dt, pred)
    rr = [graph_resid(Ds, Dt, rng.permutation(len(pred))) for _ in range(int(n_rand))]
    res_rand = float(np.mean(rr))
    return dict(resid_obs=res, resid_rand=res_rand,
                recover_ratio_obs=float(res_rand / max(res, 1e-12)))


def signature_separability(Rn):
    """min off-diagonal distance between source channel descriptors, after the
    SAME per-dimension normalisation the cost uses (higher = more separable)."""
    Rn = A._norm_cols(np.asarray(Rn, np.float64))
    d = np.sqrt(np.maximum(((Rn[:, None, :] - Rn[None, :, :]) ** 2).sum(-1), 0.0))
    off = d[~np.eye(len(Rn), dtype=bool)]
    return float(off.min()) if off.size else float("nan")


# ---- cell bundle : models trained ONCE per fold/seed (lightweight cache) ---- #
_TEST = {}


def cell_models(ds, fold, seed, n_folds):
    """Cache ONLY the three trained heads + indices (no window tensors)."""
    key = (ds, int(fold), int(seed), int(n_folds))
    if key in _TEST:
        return _TEST[key]
    cmodel, Kk, st2, itr3, iva3, ite3, _ = get_model(ds, "concat", fold, seed, n_folds)
    emodel, K, stt, itr2, iva2, ite2, _ = get_model(ds, "setenc", fold, seed, n_folds)
    fmodel, Kf, stf, itrf, ivaf, itef, _ = get_model6(ds, "setfix_lev", fold, seed, n_folds)
    present = sorted(int(c) for c in st2["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    y_all = np.array([lut[int(v)] for v in st2["y"]], dtype=np.int64)
    C = int(st2["C"])
    out = dict(ds=ds, fold=int(fold), seed=int(seed), n_folds=int(n_folds),
               C=C, M=C // 3, cmodel=cmodel, emodel=emodel, fmodel=fmodel,
               K=int(K), Kk=int(Kk), Kf=int(Kf), ite=ite3, y_all=y_all)
    _TEST[key] = out
    return out


def cell_test(ds, fold, seed, n_folds, perm_seed=1):
    """Models + the test tensors (materialised fresh; NOT cached -> bounded RAM)."""
    b = cell_models(ds, fold, seed, n_folds)
    C = b["C"]
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", perm_seed, C))
    Xte = materialize(ds, b["ite"])
    yte = b["y_all"][b["ite"]]
    Xp = A.apply_perm(Xte, P)
    out = dict(b)
    out.update(P=P, Xte=Xte, yte=yte, Xp=Xp, n_test=int(len(yte)))
    return out


def tax_cell(ds, fold, seed, n_folds, r_grid=DEFAULT_R, modes=("channel", "axis"),
             inj_seeds=(0, 1, 2, 3, 4, 5), perm_seed=1, cap_ref=None):
    """One cell of the recovery->benefit curve (trains 3 models, sweeps r).

    For every injection seed a FIXED slot order is drawn; as r grows the
    correctly placed set only grows (nested), so the curve is smooth and the
    end points coincide with B (no alignment) and C (oracle)."""
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    b = cell_test(ds, fold, seed, n_folds, perm_seed)
    C, M, P = b["C"], b["M"], b["P"]
    Xte, Xp, yte = b["Xte"], b["Xp"], b["yte"]
    # ---- anchors ----
    clean = _f1(b["cmodel"], Xte, yte, b["Kk"])
    A_setenc = _f1(b["emodel"], Xte, yte, b["K"])
    A_setfix = _f1(b["fmodel"], Xte, yte, b["Kf"])
    B = _f1(b["cmodel"], Xp, yte, b["Kk"])
    C_oracle = _f1(b["cmodel"], A.restore(Xp, P), yte, b["Kk"])
    # ---- reference graph (label-free, source-train, canonical) ----
    st = L.load(ds)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    Xref = materialize(ds, window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"]))
    Rf = feats(Xref)
    Rn = A2.node_features(Rf)
    Ds = A2.graph_dissim(Rf["pearson"])
    Qf = feats(Xp)
    Dt = A2.graph_dissim(Qf["pearson"])
    sep = signature_separability(Rn)

    rows = []
    for mode in modes:
        acc = {float(r): dict(f1=[], rr=[], res=[]) for r in r_grid}
        for isd in inj_seeds:
            rng = np.random.default_rng(9000 + 101 * int(isd)
                                        + (0 if mode == "channel" else 50000) + C)
            order = rng.permutation(C)                 # nested slot order
            obs_rng = np.random.default_rng(31337 + 13 * int(isd) + C)
            for r in r_grid:
                pred = partial_pred(P, C, M, r, mode, rng, slots=order)
                Xi = np.empty_like(Xp)
                Xi[:, pred, :] = Xp
                acc[float(r)]["f1"].append(_f1(b["cmodel"], Xi, yte, b["Kk"]))
                ob = observables(Ds, Dt, pred, obs_rng)
                acc[float(r)]["rr"].append(ob["recover_ratio_obs"])
                acc[float(r)]["res"].append(ob["resid_obs"])
        for r in r_grid:
            a = acc[float(r)]
            rows.append(dict(dataset=ds, fold=int(fold), seed=int(seed),
                             C=int(C), M=int(M), mode=mode, r=float(r),
                             f1=float(np.mean(a["f1"])), f1_sd=float(np.std(a["f1"])),
                             recover_ratio_obs=float(np.mean(a["rr"])),
                             resid_obs=float(np.mean(a["res"]))))
    tag = "%s f%d s%d" % (ds, fold, seed)
    print("[TAX] %-26s C=%d M=%d clean=%.3f Asetenc=%.3f Asetfix=%.3f B=%.3f C=%.3f"
          % (tag, C, M, clean, A_setenc, A_setfix, B, C_oracle), flush=True)
    return dict(dataset=ds, fold=int(fold), seed=int(seed), n_folds=int(n_folds),
                C=int(C), M=int(M), n_test=int(len(yte)),
                clean=float(clean), A_setenc=float(A_setenc),
                A_setfix_lev=float(A_setfix), B_noalign=float(B),
                C_oracle=float(C_oracle), signature_sep=float(sep),
                rows=rows, peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# recovery battery (TASK 2 / 3) -- label-free feature bundle + all methods
# =========================================================================== #
_REC = {}


def source_train_idx(ds, fold, n_folds, cap_ref=None):
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    st = L.load(ds)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    return window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])


def recovery_features(ds, fold, seed, n_folds, cap_ref=None, cap_test=None,
                      perm_seed=1, alpha=None):
    """Feature bundles only (NO raw windows are cached -> bounded RAM)."""
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    alpha = float(alpha if alpha is not None else PROTO["alpha"])
    key = (ds, int(fold), int(seed), int(n_folds), cap_ref, cap_test, int(perm_seed), alpha)
    if key in _REC:
        return _REC[key]
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])
    Xref = materialize(ds, itr)
    Xq0 = materialize(ds, ite)
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", perm_seed, C))
    Xq = A.apply_perm(Xq0, P)
    Rf = feats(Xref); Qf = feats(Xq)
    A2.assert_no_labels(Rf); A2.assert_no_labels(Qf)
    out = dict(dataset=ds, fold=int(fold), seed=int(seed), n_folds=int(n_folds),
               C=C, M=M, alpha=alpha, P=P, Rf=Rf, Qf=Qf,
               n_ref=int(len(itr)), n_test=int(len(ite)),
               Ds=A2.graph_dissim(Rf["pearson"]), Dt=A2.graph_dissim(Qf["pearson"]))
    _REC[key] = out
    del Xref, Xq0, Xq          # raw windows are NOT retained
    return out


def _robust_norm(Z):
    Z = np.asarray(Z, np.float64)
    med = np.median(Z, 0, keepdims=True)
    q75 = np.percentile(Z, 75, 0, keepdims=True)
    q25 = np.percentile(Z, 25, 0, keepdims=True)
    iqr = np.where((q75 - q25) > 1e-9, q75 - q25, 1.0)
    return (Z - med) / iqr


def _robust_node_cost(Qn, Rn):
    Q, R = _robust_norm(Qn), _robust_norm(Rn)
    d = ((Q[:, None, :] - R[None, :, :]) ** 2).sum(-1)
    return np.sqrt(np.maximum(d, 0.0))


def twolevel_pred(Qf, Rf, M, axis_identity=True):
    """Small-M fix: recover the BLOCK order from block-aggregated node features,
    then (the protocol only permutes blocks) keep the axis order.
    Returns (pred, block_cost)."""
    Qn = A2.node_features(Qf).astype(np.float64)
    Rn = A2.node_features(Rf).astype(np.float64)
    C = Qn.shape[0]
    NBq = Qn.reshape(M, 3, -1).mean(1)
    NBr = Rn.reshape(M, 3, -1).mean(1)
    cb = A.distance_matrix(NBq, NBr, norm="dim")
    pi = A.hungarian_assign(cb)                     # target block t -> source pi[t]
    pred = np.empty(C, np.int64)
    for t in range(M):
        if axis_identity:
            pred[t * 3:t * 3 + 3] = pi[t] * 3 + np.arange(3)
        else:
            sub = A.distance_matrix(Qn[t * 3:t * 3 + 3], Rn[pi[t] * 3:pi[t] * 3 + 3], "dim")
            ax = A.hungarian_assign(sub)
            pred[t * 3:t * 3 + 3] = pi[t] * 3 + ax
    return pred, cb


def _block_aff(G, M):
    """(M x M) block affinity: mean |corr| of the 3x3 block pairs of `G`."""
    G = np.abs(np.asarray(G, float))
    AFF = np.zeros((M, M))
    for u in range(M):
        for v in range(M):
            AFF[u, v] = G[u * 3:u * 3 + 3, v * 3:v * 3 + 3].mean()
    return AFF


def blockaff_pred(Qf, Rf, M):
    """Two-level fix (block order from the BLOCK AFFINITY GRAPH, then identity
    axes -- the protocol only permutes blocks).  Exhaustive over S_M."""
    import itertools as _it
    AFFs = _block_aff(Rf["pearson"], M)
    AFFt = _block_aff(Qf["pearson"], M)
    best = None
    for pi in _it.permutations(range(M)):
        pi = np.asarray(pi)
        d = float(np.abs(AFFt[np.ix_(pi, pi)] - AFFs).mean())
        if best is None or d < best[0] - 1e-12:
            best = (d, pi)
    pi = best[1]
    pred = np.empty(3 * M, np.int64)
    for t in range(M):
        pred[t * 3:t * 3 + 3] = pi[t] * 3 + np.arange(3)
    return pred, best[0]


def recovery_methods(rec, alpha=None, with_canon=True, with_public=True, Xref=None):
    """All recovery methods on one feature bundle.  Returns (preds, times)."""
    alpha = float(alpha if alpha is not None else rec["alpha"])
    Rf, Qf, P, M, C = rec["Rf"], rec["Qf"], rec["P"], rec["M"], rec["C"]
    Ds, Dt = rec["Ds"], rec["Dt"]
    Rn = A2.node_features(Rf); Qn = A2.node_features(Qf)
    preds, times = {}, {}

    t0 = time.perf_counter(); c = A4.our_cost(Qf, Rf, alpha=alpha)
    times["ours"] = time.perf_counter() - t0
    preds["ours_gex"] = A4.decode(c, M, True)
    preds["ours_flat"] = A4.decode(c, M, False)

    cms = A2.node_cost(np.asarray(Qf["msig"], np.float32),
                       np.asarray(Rf["msig"], np.float32), "dim")
    preds["msig_flat"] = A4.decode(cms, M, False)
    preds["msig_gex"] = A4.decode(cms, M, True)

    cn = A2.node_cost(Qn, Rn, "dim"); cn = cn / max(cn.max(), 1e-12)
    preds["node_flat"] = A4.decode(cn, M, False)
    preds["node_gex"] = A4.decode(cn, M, True)

    T, _ = A2.fgw_matching(Rn, Qn, Ds, Dt, alpha=1.0, eps=0.05, n_outer=60)
    cg = A2._gw_grad(Dt, Ds, T); cg = cg / max(np.abs(cg).max(), 1e-12)
    preds["gw_flat"] = A4.decode(cg, M, False)
    preds["gw_gex"] = A4.decode(cg, M, True)

    t0 = time.perf_counter(); csm, _ = A4.sm_cost(Ds, Dt); times["sm"] = time.perf_counter() - t0
    preds["sm_gex"] = A4.decode(csm, M, True)
    preds["sm_flat"] = A4.decode(csm, M, False)
    t0 = time.perf_counter(); cum, _ = A4.umeyama_cost(Ds, Dt); times["umeyama"] = time.perf_counter() - t0
    preds["umeyama_gex"] = A4.decode(cum, M, True)

    # small-M fixes (recovery-only, no training) -----------------------------
    p2, _ = twolevel_pred(Qf, Rf, M, axis_identity=True)
    preds["twolevel_gex"] = p2
    p3, _ = blockaff_pred(Qf, Rf, M)
    preds["blockaff_gex"] = p3
    cr = _robust_node_cost(Qn, Rn)
    preds["robust_node_flat"] = A4.decode(cr, M, False)
    preds["robust_node_gex"] = A4.decode(cr, M, True)

    if with_canon:
        t0 = time.perf_counter()
        if Xref is None:
            Xref = materialize(rec["dataset"], source_train_idx(rec["dataset"], rec["fold"],
                                                                rec["n_folds"]))
        net = A4.train_canon(Xref, C, seed=1000 + rec["seed"], n_chunk=16)
        clc = A4.canon_cost(net, Qf)
        times["canon"] = time.perf_counter() - t0
        preds["canon_gex"] = A4.decode(clc, M, True)
        preds["canon_flat"] = A4.decode(clc, M, False)
        del Xref
    if with_public and A5.PYG:
        for sv in A5.PUBLIC_SOLVERS:
            try:
                cp, dt = A5.public_solver_cost(Ds, Dt, sv)
                times[sv] = dt
                preds[sv + "_gex"] = A4.decode(cp, M, True)
                preds[sv + "_flat"] = A4.decode(cp, M, False)
            except Exception:                       # noqa: BLE001
                times[sv] = float("nan")
    return preds, times


def ccross_cell(ds, fold, seed, n_folds, cap_ref=None, cap_test=None,
                perm_seed=1, alpha=None, with_public=True):
    """Small-C diagnosis cell: component-wise recovery + alpha sweep + fixes."""
    alpha = float(alpha if alpha is not None else PROTO["alpha"])
    rec = recovery_features(ds, fold, seed, n_folds, cap_ref, cap_test, perm_seed, alpha)
    Rf, Qf, P, M, C = rec["Rf"], rec["Qf"], rec["P"], rec["M"], rec["C"]
    Ds, Dt = rec["Ds"], rec["Dt"]
    preds, times = recovery_methods(rec, alpha=alpha, with_canon=True,
                                    with_public=with_public)
    rec_stats = {k: A.recovery_stats(v, P) for k, v in preds.items()}
    out_rec = {k: dict(exact=float(v["exact"]), top1=float(v["top1"]),
                       block_top1=float(v["block_top1"])) for k, v in rec_stats.items()}

    # ---- alpha sweep (node -> graph continuum) ----
    Rn = A2.node_features(Rf); Qn = A2.node_features(Qf)
    cn = A2.node_cost(Qn, Rn, "dim"); cn = cn / max(cn.max(), 1e-12)
    alpha_sweep = {}
    for a in (0.0, 0.25, 0.5, 0.6, 0.75, 0.9, 1.0):
        T, _ = A2.fgw_matching(Rn, Qn, Ds, Dt, alpha=a, eps=0.05, n_outer=60)
        gw = A2._gw_grad(Dt, Ds, T); gw = gw / max(np.abs(gw).max(), 1e-12)
        cc = (1 - a) * cn + a * gw
        alpha_sweep["%.2f" % a] = float(
            A.recovery_stats(A4.decode(cc, M, True), P)["exact"])

    # ---- graph-only-lift ingredient: block-affinity-graph discriminability ----
    # distance between the 1st and 2nd best block permutation of the QUERY block
    # affinity graph against the source one (0 = degenerate).
    AFFs = _block_aff(Rf["pearson"], M); AFFt = _block_aff(Qf["pearson"], M)
    import itertools as _it
    best = []
    for pi in _it.permutations(range(M)):
        pi = np.asarray(pi)
        best.append(float(np.abs(AFFt[np.ix_(pi, pi)] - AFFs).mean()))
    best.sort()
    block_gap = float(best[1] - best[0]) if len(best) > 1 else float("nan")
    block_info = float(best[1] / max(best[0], 1e-12)) if len(best) > 1 else float("nan")

    # ---- label-free operational observables on the REAL prediction ----
    rng = np.random.default_rng(31337 + C)
    obs = observables(Ds, Dt, preds["ours_gex"], rng)
    obs["signature_sep"] = signature_separability(Rn)

    out = dict(dataset=ds, fold=int(fold), seed=int(seed), n_folds=int(n_folds),
               C=int(C), M=int(M), alpha=float(alpha),
               n_ref=int(rec["n_ref"]), n_test=int(rec["n_test"]),
               rec=out_rec, times_s=times, alpha_sweep=alpha_sweep,
               block_gap=block_gap, block_info=block_info, obs=obs,
               peak_rss_mb=L.peak_rss_mb())
    tag = "%s f%d s%d" % (ds, fold, seed)
    print("[CC] %-26s C=%d M=%d ours=%.2f node=%.2f gw=%.2f canon=%.2f "
          "twolevel=%.2f blockaff=%.2f robust=%.2f block_gap=%.3g"
          % (tag, C, M, out_rec["ours_gex"]["exact"], out_rec["node_gex"]["exact"],
             out_rec["gw_gex"]["exact"], out_rec.get("canon_gex", {}).get("exact", -1),
             out_rec["twolevel_gex"]["exact"], out_rec["blockaff_gex"]["exact"],
             out_rec["robust_node_gex"]["exact"], block_gap), flush=True)
    return out


def down_methods_cell(ds, fold, seed, n_folds, perm_seed=1, cap_ref=None,
                      cap_test=None, with_canon=True):
    """Downstream macro-F1 for the actual predictions of every recovery method
    (same test tensor as `cell_test` / `recovery_features`)."""
    b = cell_test(ds, fold, seed, n_folds, perm_seed)
    rec = recovery_features(ds, fold, seed, n_folds, cap_ref, cap_test, perm_seed)
    assert np.array_equal(np.asarray(b["P"]), np.asarray(rec["P"])), "P mismatch"
    preds, times = recovery_methods(rec, with_canon=with_canon, with_public=False)
    f1 = {"clean_concat": _f1(b["cmodel"], b["Xte"], b["yte"], b["Kk"]),
          "A_setenc": _f1(b["emodel"], b["Xte"], b["yte"], b["K"]),
          "A_setfix_lev": _f1(b["fmodel"], b["Xte"], b["yte"], b["Kf"]),
          "B_noalign": _f1(b["cmodel"], b["Xp"], b["yte"], b["Kk"]),
          "C_oracle": _f1(b["cmodel"], A.restore(b["Xp"], b["P"]), b["yte"], b["Kk"])}
    for name, pr in preds.items():
        Xi = np.empty_like(b["Xp"])
        Xi[:, np.asarray(pr, np.int64), :] = b["Xp"]
        f1["D_" + name] = _f1(b["cmodel"], Xi, b["yte"], b["Kk"])
    rec_exact = {k: float(A.recovery_stats(v, rec["P"])["exact"]) for k, v in preds.items()}
    print("[D2] %-22s f%d s%d A=%.3f ours=%.3f twolevel=%.3f blockaff=%.3f canon=%.3f"
          % (ds, fold, seed, f1["A_setenc"], f1.get("D_ours_gex", -1),
             f1.get("D_twolevel_gex", -1), f1.get("D_blockaff_gex", -1),
             f1.get("D_canon_gex", -1)), flush=True)
    return dict(dataset=ds, fold=int(fold), seed=int(seed), C=int(b["C"]), M=int(b["M"]),
                n_test=int(b["n_test"]), down={k: float(v) for k, v in f1.items()},
                rec_exact=rec_exact, peak_rss_mb=L.peak_rss_mb())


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
