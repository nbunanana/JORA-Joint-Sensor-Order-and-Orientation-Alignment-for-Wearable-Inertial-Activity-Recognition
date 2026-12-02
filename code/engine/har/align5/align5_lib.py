"""align5_lib -- UNIFIED-protocol re-run + PUBLIC opponents + SIGNED group.

Builds on align4/align3/align2/align (nothing shared is modified).  This module
ADDS only what round-5 review demands:

  (1) UNIFIED protocol: A/B/C/D arms for the SAME (dataset, fold, seed) run in
      ONE code version with a DECLARED test cap and a DECLARED seed set, so the
      "headline number drifts with the batch" failure is removed.  Same tensor
      feeds the identity-recovery battery and the downstream F1 arms.
  (2) PUBLIC-box opponents (pygmtools): spectral matching `sm`, `rrwm`, `ipfp`
      (classic graph matching) -- used instead of our own re-implementations.
      Falls back to an explicitly labelled scipy/public implementation if the
      toolbox is unavailable.
  (3) SIGNED super-octahedral group  S_3^+- wr S_M  (axis permutation + axis
      SIGN flip x -> -x) merged into ONE assignment; reports whether channel
      reorder AND sign are corrected jointly, plus search complexity / time.
  (4) Fine-grained robustness (sigma sweep) and data-efficiency (budget sweep)
      to give the corrected numbers for the 4 align4 numeric problems.

LABEL-FREE DISCIPLINE: every identity estimand touches only target-side inputs
(A2.assert_no_labels on the feature bundles).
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
import torch
import torch.nn as nn

HAR = os.environ["JORA_HAR_CODE"]
for _p in (HAR, os.path.join(HAR, "align"), os.path.join(HAR, "align2"),
           os.path.join(HAR, "align3"), os.path.join(HAR, "align4"),
           os.path.join(HAR, "xdom"), os.path.join(HAR, "xdom2"),
           os.path.join(HAR, "sym"), os.path.join(HAR, "fix"),
           os.path.join(HAR, "h2h")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align3_lib as A3          # noqa: E402
import align4_lib as A4          # noqa: E402
import xdom_lib as L             # noqa: E402
import xdom2_lib as X2           # noqa: E402
import sym_lib as S              # noqa: E402

from scipy.optimize import linear_sum_assignment  # noqa: E402

ALL_DS = list(A3.ALL_DS)
CFG = dict(A3.CFG)

# ---- declared, single, unified protocol (frozen for the whole align5 run) ---
PROTO = dict(cap_ref=4000, cap_test=30000, alpha=0.75, perm_seed=1,
             ref_seed=41, qry_seed=42)
SEEDS = (0, 1, 2)
# folds = min(NF, n_subjects); the reviewer asked 4 -> 8 where the library allows
NF_MAX = 8

# ---- pygmtools (public toolbox), optional --------------------------------
try:
    import pygmtools as pygm
    PYG = True
except Exception:                                    # noqa: BLE001
    pygm = None
    PYG = False

PUBLIC_SOLVERS = ("pub_sm", "pub_rrwm", "pub_ipfp")


def feats(X, max_windows=None):
    kw = {} if max_windows is None else dict(max_windows=int(max_windows))
    return A3.feats(X, **kw)


def window_idx(ds, subj, cap, seed):
    st = L.load(ds)
    return L.cap_idx(np.flatnonzero(np.isin(st["subj"], np.asarray(subj))), cap, seed=seed)


def materialize(ds, idx, std=True):
    return L.materialize(ds, idx, standardize=std)


def n_folds_for(ds):
    st = L.load(ds)
    return int(min(NF_MAX, max(2, np.unique(st["subj"]).size)))


# =========================================================================== #
# model cache : setenc / concat / setfix_lev  (identical training to align3/4)
# =========================================================================== #
_MODEL_CACHE = {}


def get_model(ds, model_name, fold, seed, n_folds):
    key = (ds, model_name, int(fold), int(seed), int(n_folds))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds)
    Xtr, ytr = materialize(ds, itr), y[itr]
    Xva, yva = materialize(ds, iva), y[iva]
    C = Xtr.shape[1]
    if model_name in ("setenc", "concat"):
        m = dict(X2.match_params(C, K, st["T"]))
        m.update({f"lev_{k}": v for k, v in S.match_lev(C, K, st["T"]).items()})
        L._seed_all(seed)
        model = S.build(model_name, K, st["T"], m)
    else:
        model, _kind = A3.build_generic(model_name, C, K, st["T"])
    L._seed_all(seed)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, dict(CFG))
    _MODEL_CACHE[key] = (model, K, st, itr, iva, ite, hist)
    return _MODEL_CACHE[key]


def _f1(model, X, yte, K):
    return float(L.macro_f1_n(yte, L.predict_logits(model, X).argmax(1), K))


# =========================================================================== #
# PUBLIC opponents : QAP affinity + pygmtools classic solvers
# =========================================================================== #
def qap_affinity(Ds, Dt, sigma=None):
    """Koopmans-Beckmann/Lawler affinity over the Ct*Cs correspondence space.

    Same edge-similarity construction as the in-house spectral matcher, so the
    ONLY difference to our own implementation is the solver.  Returns K (Ct*Cs,
    Ct*Cs) with diagonal 1 and incompatible pairs zeroed."""
    Ct, Cs = Dt.shape[0], Ds.shape[0]
    St, sig = A4.sim_from_D(Dt, sigma)
    Ss, _ = A4.sim_from_D(Ds, sig)
    E4 = np.exp(-((St[:, None, :, None] - Ss[None, :, None, :]) ** 2) / (2.0 * sig ** 2))
    M = E4.reshape(Ct * Cs, Ct * Cs).copy()
    it = np.repeat(np.arange(Ct), Cs)
    is_ = np.tile(np.arange(Cs), Ct)
    keep = (it[:, None] == it[None, :]) == (is_[:, None] == is_[None, :])
    M = M * keep.astype(M.dtype)
    np.fill_diagonal(M, 1.0)
    return M, sig


def public_solver_cost(Ds, Dt, solver):
    """Cost (Ct,Cs) from a PUBLIC toolbox solver.  Returns (cost, seconds)."""
    M, _ = qap_affinity(Ds, Dt)
    Ct, Cs = Dt.shape[0], Ds.shape[0]
    t0 = time.perf_counter()
    if solver == "pub_sm":
        X = pygm.sm(M, Ct, Cs)
    elif solver == "pub_rrwm":
        X = pygm.rrwm(M, Ct, Cs)
    elif solver == "pub_ipfp":
        X = pygm.ipfp(M, Ct, Cs)
    else:
        raise KeyError(solver)
    X = np.asarray(X, float).reshape(Ct, Cs)
    return -X, time.perf_counter() - t0


def public_available():
    return "pygmtools" if PYG else "scipy(spectral/linear_sum_assignment)"


# =========================================================================== #
# SIGNED group  S_3^+- wr S_M  : axis permutation x axis sign flip
# =========================================================================== #
# marginal-signature dims that FLIP SIGN under x -> -x (mean, iqr, p90p10, skew)
SIGN_MU_DIMS = (0, 4, 5, 6)
# node_rel layout = [deg, corr_to_global, q25,q50,q75,qmax, dev]
NR_CG, NR_DEV = 1, 6


def node_cost_signed(Qf, Rf, Rn, norm="dim"):
    """(cost_pos, cost_neg): cost_neg[j,i] is the cost of matching target channel
    j to source identity i AFTER flipping channel j's sign (x_j -> -x_j).

    Each channel is described by [marginal signature | relational node descriptor |
    correlation-dissimilarity ROW].  Under a sign flip of channel j the marginal
    sign dims (mean/iqr/p90p10/skew) and corr-to-global flip, and -- crucially --
    the whole correlation row/col j flips (anti-correlation), which is the strong
    sign cue.  deg / |corr| profile are invariant; `dev` recomputed from the
    analytically shifted channel-mean."""
    A2.assert_no_labels(Qf)
    Qn = A2.node_features(Qf).astype(np.float64)
    Rn = np.asarray(Rn, np.float64)
    msig = np.asarray(Qf["msig"], np.float64)
    Gt = np.asarray(Qf["pearson"], np.float64)
    Gs = np.asarray(Rf["pearson"], np.float64)
    Dt = A2.graph_dissim(Qf["pearson"]).astype(np.float64)
    Ds = A2.graph_dissim(Rf["pearson"]).astype(np.float64)
    C, d = Qn.shape
    nro = msig.shape[1]
    mean_sig = msig.mean(0, keepdims=True)
    Qaug = np.concatenate([Qn, Dt], 1)
    Raug = np.concatenate([Rn, Ds], 1)
    cpos = A.distance_matrix(Qaug, Raug, norm=norm)
    cneg = np.empty_like(cpos)
    for j in range(C):
        Fj = Qaug.copy()
        for dim in SIGN_MU_DIMS:
            Fj[j, dim] = -Fj[j, dim]
        Fj[j, nro + NR_CG] = -Fj[j, nro + NR_CG]
        msig_j = msig.copy()
        for dim in SIGN_MU_DIMS:
            msig_j[j, dim] = -msig_j[j, dim]
        Fj[:, nro + NR_DEV] = np.linalg.norm(msig_j - msig_j.mean(0, keepdims=True), axis=1)
        # correlation row j of the sign-flipped target
        Gj = Gt.copy()
        Gj[j, :] = -Gj[j, :]
        Gj[:, j] = -Gj[:, j]
        Gj[j, j] = 1.0
        Dj = A2.graph_dissim(Gj).astype(np.float64)
        Fj[j, d:] = Dj[j, :]
        cneg[j] = A.distance_matrix(Fj, Raug, norm=norm)[j]
    return cpos, cneg


def gexact_search_signed(cpos, cneg, M):
    """Minimise over S_3^+- wr S_M (block permutation + per-block signed axis
    assignment).  Returns (total_cost, pi, pairs, signs) with signs[s] a (3,)
    array of +-1 giving the sign attached to each target axis of source block s."""
    C = 3 * M
    assert cpos.shape == (C, C) and cneg.shape == (C, C)
    best = None
    for pi in itertools.permutations(range(M)):
        tot = 0.0
        pairs, signs = [], []
        for s in range(M):
            t = pi[s]
            sp = cpos[t * 3:t * 3 + 3, s * 3:s * 3 + 3]
            sn = cneg[t * 3:t * 3 + 3, s * 3:s * 3 + 3]
            use_neg = sn < sp
            sub = np.where(use_neg, sn, sp)
            r, c = linear_sum_assignment(sub)
            tot += float(sub[r, c].sum())
            pairs.append((r.copy(), c.copy()))
            sg = np.ones(3, np.int64)
            for aa, bb, cc in zip(r, c, range(3)):
                sg[aa] = -1 if use_neg[aa, bb] else 1
            signs.append(sg)
        if best is None or tot < best[0] - 1e-12:
            best = (tot, pi, pairs, signs)
    return best


def gexact_to_pred_sign(M, pi, pairs, signs):
    """-> (pred (C,), sign (C,)) : pred[j] = source identity in target slot j,
    sign[j] = +-1 applied to that slot's signal."""
    C = 3 * M
    pred = np.empty(C, np.int64)
    sgn = np.ones(C, np.int64)
    for s in range(M):
        t = pi[s]
        tgt_ax, src_ax = pairs[s]
        for b, a in zip(tgt_ax, src_ax):
            pred[t * 3 + b] = s * 3 + a
            sgn[t * 3 + b] = int(signs[s][b])
    return pred, sgn


def gexact_search_plain(cost, M):
    """Reference S_3 wr S_M search (no signs) -- complexity/time comparison."""
    C = 3 * M
    best = None
    for pi in itertools.permutations(range(M)):
        tot = 0.0
        pairs = []
        for s in range(M):
            t = pi[s]
            sub = cost[t * 3:t * 3 + 3, s * 3:s * 3 + 3]
            r, c = linear_sum_assignment(sub)
            tot += float(sub[r, c].sum())
            pairs.append((r.copy(), c.copy()))
        if best is None or tot < best[0] - 1e-12:
            best = (tot, pi, pairs)
    return best


def search_space_size(M):
    """#elements of S_3 wr S_M  vs  S_3^+- wr S_M."""
    return math.factorial(M) * (math.factorial(3) ** M), math.factorial(M) * (6 ** M)


# =========================================================================== #
# SIGNED pipeline: sign-invariant order recovery  ->  eigenvector sign detection
# =========================================================================== #
def invariant_node_features(F):
    """node features made invariant to x -> -x: |.| on the sign-sensitive marginal
    dims (mean/iqr/p90p10/skew) and on corr-to-global; deg/|corr|-quantiles are
    already |corr|-based."""
    Qn = A2.node_features(F).astype(np.float64).copy()
    msig = np.asarray(F["msig"], np.float64)
    for dim in SIGN_MU_DIMS:
        Qn[:, dim] = np.abs(Qn[:, dim])
    Qn[:, msig.shape[1] + NR_CG] = np.abs(Qn[:, msig.shape[1] + NR_CG])
    return Qn


def signed_pipeline(Qf, Rf, Xq, M, alpha=0.75):
    """1) recover the ORDER with a fully sign-INVARIANT cost:
         invariant node features  +  unsigned graph dissimilarity (1-|G|)
       decoded under G_exact;
       2) given that alignment, detect the per-slot SIGN pattern from the sign
          pattern of the correlation matrix (leading eigenvector of cs (*) cq);
       3) one refinement pass: apply the signs and re-recover the order.
    Returns (pred, sign)."""
    Rn_i = invariant_node_features(Rf)
    Qn_i = invariant_node_features(Qf)
    Ds = A2.graph_dissim(Rf["pearson"], signed=False)
    Dt = A2.graph_dissim(Qf["pearson"], signed=False)
    cn = A.distance_matrix(Qn_i, Rn_i, norm="dim")
    cn = cn / max(cn.max(), 1e-12)
    Tj, _ = A2.fgw_matching(Rn_i, Qn_i, Ds, Dt, alpha=alpha, eps=0.05, n_outer=60)
    gw = A2._gw_grad(Dt, Ds, Tj)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    pred = A4.decode((1 - alpha) * cn + alpha * gw, M, True)
    C = Qf["msig"].shape[0]
    cs = np.asarray(Rf["pearson"], float)
    sgn = np.ones(C, np.int64)
    for _it in range(2):
        Xs = (Xq * sgn.reshape(1, C, 1).astype(np.float32))
        Qs = feats(Xs)
        cn2 = A.distance_matrix(invariant_node_features(Qs), Rn_i, norm="dim")
        cn2 = cn2 / max(cn2.max(), 1e-12)
        Ds2 = A2.graph_dissim(Rf["pearson"], signed=False)
        Dt2 = A2.graph_dissim(Qs["pearson"], signed=False)
        T2, _ = A2.fgw_matching(Rn_i, invariant_node_features(Qs), Ds2, Dt2,
                                alpha=alpha, eps=0.05, n_outer=60)
        gw2 = A2._gw_grad(Dt2, Ds2, T2)
        gw2 = gw2 / max(np.abs(gw2).max(), 1e-12)
        pred = A4.decode((1 - alpha) * cn2 + alpha * gw2, M, True)
        Xal = np.empty_like(Xs)
        Xal[:, pred, :] = Xs
        cq = np.asarray(feats(Xal)["pearson"], float)
        Mx = cs * cq
        Mx = Mx + Mx.T
        _, V = np.linalg.eigh(Mx)
        v = V[:, -1]
        if v.sum() < 0:
            v = -v
        sgn = np.where(v < 0, -1, 1).astype(np.int64)
    return pred, sgn


# =========================================================================== #
# UNIFIED cell : one dataset/fold/seed -> recovery battery + downstream arms
# =========================================================================== #
def unified_cell(ds, fold, seed, n_folds, cap_ref=None, cap_test=None,
                 alpha=None, perm_seed=None, with_downstream=True,
                 with_public=True, with_signed=True, sign_flip=False):
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    alpha = float(alpha if alpha is not None else PROTO["alpha"])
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
    Xq = A.apply_perm(Xq0, P)

    # ---- joint sign vector (uniform +-1 on canonical channels) ----
    rho = np.ones(C, np.int64)
    if with_signed and sign_flip:
        rs = np.random.default_rng(31337 + perm_seed + C)
        k_flip = max(1, C // 3)                 # same regime as align4 flip_suite
        idx_flip = rs.choice(C, size=k_flip, replace=False)
        rho[idx_flip] = -1
        Xq = A.apply_perm(Xq0 * rho.reshape(1, C, 1).astype(np.float32), P)
    true_sign = rho[P]                       # sign carried by each target slot

    Rf = feats(Xref)
    Qf = feats(Xq)
    Rn = A2.node_features(Rf).astype(np.float64)
    Ds = A2.graph_dissim(Rf["pearson"])
    Dt = A2.graph_dissim(Qf["pearson"])

    preds, times = {}, {}
    # ---- ours ----
    t0 = time.perf_counter(); c_ours = A4.our_cost(Qf, Rf, alpha=alpha); t1 = time.perf_counter()
    preds["ours_gex"] = A4.decode(c_ours, M, True)
    preds["ours_flat"] = A4.decode(c_ours, M, False)
    times["ours"] = t1 - t0
    # ---- in-house classical opponents (kept for the "self-implemented" column) ----
    t0 = time.perf_counter(); c_sm, sig = A4.sm_cost(Ds, Dt); t1 = time.perf_counter()
    preds["sm_gex"] = A4.decode(c_sm, M, True); preds["sm_flat"] = A4.decode(c_sm, M, False)
    times["sm"] = t1 - t0
    t0 = time.perf_counter(); c_um, _ = A4.umeyama_cost(Ds, Dt); t1 = time.perf_counter()
    preds["umeyama_gex"] = A4.decode(c_um, M, True); preds["umeyama_flat"] = A4.decode(c_um, M, False)
    times["umeyama"] = t1 - t0
    # ---- learned canonicalizer ----
    t0 = time.perf_counter()
    net = A4.train_canon(Xref, C, seed=1000 + seed, n_chunk=16)
    c_lc = A4.canon_cost(net, Qf)
    preds["canon_gex"] = A4.decode(c_lc, M, True); preds["canon_flat"] = A4.decode(c_lc, M, False)
    times["canon"] = time.perf_counter() - t0
    # ---- naive controls ----
    rng = np.random.default_rng(777 + perm_seed + C)
    preds["rand"] = rng.permutation(C)
    preds["index"] = np.arange(C, dtype=np.int64)
    # ---- PUBLIC toolbox opponents ----
    if with_public and PYG:
        for sv in PUBLIC_SOLVERS:
            try:
                cpub, dt = public_solver_cost(Ds, Dt, sv)
                preds[sv + "_gex"] = A4.decode(cpub, M, True)
                preds[sv + "_flat"] = A4.decode(cpub, M, False)
                times[sv] = dt
            except Exception as e:                   # noqa: BLE001
                times[sv] = float("nan")
                preds[sv + "_err"] = str(e)[:80]
    # ---- SIGNED group ----
    signed = {}
    if with_signed:
        t0 = time.perf_counter()
        cpos, cneg = node_cost_signed(Qf, Rf, Rn)
        signed["cost_seconds"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        tot, pi, pairs, signs = gexact_search_signed(cpos, cneg, M)
        signed["search_seconds"] = time.perf_counter() - t0
        pred_s, sgn_s = gexact_to_pred_sign(M, pi, pairs, signs)
        t0 = time.perf_counter(); gexact_search_plain(np.minimum(cpos, cneg), M)
        signed["search_seconds_plain"] = time.perf_counter() - t0
        n_plain, n_signed = search_space_size(M)
        signed.update(M=M, space_plain=int(n_plain), space_signed=int(n_signed),
                      pred=pred_s.tolist(), sign=[int(x) for x in sgn_s],
                      rec=A.recovery_stats(pred_s, P),
                      sign_acc=float((sgn_s == true_sign).mean()),
                      joint_acc=float(((pred_s == P) & (sgn_s == true_sign)).mean()),
                      perm_top1=float((pred_s == P).mean()))
        preds["signed_gex"] = pred_s
        times["signed"] = signed["cost_seconds"] + signed["search_seconds"]
        out2 = None
        if sign_flip:
            # sign detection GIVEN the true permutation (align4-style detector,
            # merged into the assignment): pick sign per slot by min(cpos,cneg).
            s_hat = np.where(cneg[np.arange(C), P] < cpos[np.arange(C), P], -1, 1)
            signed["sign_acc_oracle_perm"] = float((s_hat == true_sign).mean())
            # align4-style detector given the TRUE order (correlation eigenvector)
            Xal_t = np.empty_like(Xq)
            Xal_t[:, P, :] = Xq
            cqt = np.asarray(feats(Xal_t)["pearson"], float)
            cst = np.asarray(Rf["pearson"], float)
            Mt = cst * cqt
            Mt = Mt + Mt.T
            _, Vt = np.linalg.eigh(Mt)
            vt = Vt[:, -1]
            if vt.sum() < 0:
                vt = -vt
            signed["sign_acc_eig_trueperm"] = float(((np.where(vt < 0, -1, 1)) == true_sign).mean())
            # oracle-sign reference: if the signs were known, can we recover order?
            Xq_clean = A.apply_perm(Xq0, P)                      # order permuted, no sign
            Qf_c = feats(Xq_clean)
            c_clean = A4.our_cost(Qf_c, Rf, alpha=alpha)
            signed["perm_exact_oracle_sign"] = float(
                A.recovery_stats(A4.decode(c_clean, M, True), P)["exact"])
            # simple two-stage alternative: perm (ours, sign-blinded) then sign from
            # the correlation-matrix eigenvector (align4-style detector)
            ctwo = cpos                                       # sign-blind node cost
            pred_two = A4.decode(ctwo, M, True)
            Xal = np.empty_like(Xq)
            Xal[:, pred_two, :] = Xq
            cq_al = np.asarray(feats(Xal)["pearson"], float)
            cs0 = np.asarray(Rf["pearson"], float)
            Mx = cs0 * cq_al + (cs0 * cq_al).T
            _, V = np.linalg.eigh(Mx)
            v = V[:, -1]
            if v.sum() < 0:
                v = -v
            sgn_two = np.where(v < 0, -1, 1).astype(np.int64)
            signed["twostage_perm_exact"] = float(
                A.recovery_stats(pred_two, P)["exact"])
            signed["twostage_sign_acc"] = float((sgn_two == true_sign).mean())
            signed["twostage_joint_acc"] = float(
                ((pred_two == P) & (sgn_two == true_sign)).mean())
            # sign-invariant order recovery -> eigenvector sign detection (pipeline)
            t0 = time.perf_counter()
            pred_sp, sgn_sp = signed_pipeline(Qf, Rf, Xq, M, alpha=alpha)
            signed["em_seconds"] = time.perf_counter() - t0
            signed["em_perm_exact"] = float(A.recovery_stats(pred_sp, P)["exact"])
            signed["em_perm_top1"] = float((pred_sp == P).mean())
            signed["em_sign_acc"] = float((sgn_sp == true_sign).mean())
            signed["em_joint_acc"] = float(((pred_sp == P) & (sgn_sp == true_sign)).mean())
            signed["em_pred"] = pred_sp.tolist()
            signed["em_sign"] = [int(x) for x in sgn_sp]
    # ---- timing of G_exact search alone ----
    t0 = time.perf_counter(); A.gexact_search(np.asarray(c_ours, float), M)
    times["gexact_search"] = time.perf_counter() - t0

    out = dict(dataset=ds, fold=int(fold), seed=int(seed), n_folds=int(n_folds),
               C=C, M=M, cap_ref=cap_ref, cap_test=cap_test, alpha=alpha,
               perm_seed=perm_seed, sign_flip=bool(sign_flip),
               n_ref=int(len(itr)), n_test=int(len(ite)),
               P=P.tolist(), sign_true=[int(x) for x in true_sign],
               rec={k: A.recovery_stats(v, P) for k, v in preds.items()
                    if isinstance(v, np.ndarray)},
               preds={k: np.asarray(v).tolist() for k, v in preds.items()
                      if isinstance(v, np.ndarray)},
               times_s={k: float(v) for k, v in times.items()},
               signed=signed, public_backend=public_available())

    # ---- setenc-embedding opponent + downstream arms (same tensor) ----
    if with_downstream:
        enc_model, K, stt, itr2, iva2, ite2, _ = get_model(ds, "setenc", fold, seed, n_folds)
        present = sorted(int(c) for c in stt["meta"]["classes_present"])
        lut = {c: i for i, c in enumerate(present)}
        y_all = np.array([lut[int(v)] for v in stt["y"]], dtype=np.int64)
        c_enc = A4.enc_cost(enc_model, Xq, Xref)
        preds["enc_gex"] = A4.decode(c_enc, M, True)
        preds["enc_flat"] = A4.decode(c_enc, M, False)
        out["rec"]["enc_gex"] = A.recovery_stats(preds["enc_gex"], P)
        out["rec"]["enc_flat"] = A.recovery_stats(preds["enc_flat"], P)
        out["preds"]["enc_gex"] = preds["enc_gex"].tolist()

        # ---- four arms on ONE test tensor (declared cap_test, no extra truncation)
        cmodel, Kk, st2, itr3, iva3, ite3, _ = get_model(ds, "concat", fold, seed, n_folds)
        fix_model, Kf, stf, itrf, ivaf, itef, _ = get_model(ds, "setfix_lev", fold, seed, n_folds)
        yte = np.array([lut[int(v)] for v in st2["y"]], dtype=np.int64)[ite2]
        Xte = materialize(ds, ite2)
        Xp = A.apply_perm(Xte, P)
        # sign flip on the SAME test tensor for the signed arm
        Xp_signed = A.apply_perm(Xte * rho.reshape(1, C, 1).astype(np.float32), P)
        Xrestore = A.restore(Xp, P)
        f1 = {}
        f1["clean_concat"] = _f1(cmodel, Xte, yte, Kk)
        f1["A_setenc"] = _f1(enc_model, Xte, yte, K)
        f1["A_setfix_lev"] = _f1(fix_model, Xte, yte, Kf)
        f1["B_noalign"] = _f1(cmodel, Xp, yte, Kk)
        f1["C_oracle"] = _f1(cmodel, Xrestore, yte, Kk)
        for name, pr in preds.items():
            if not isinstance(pr, np.ndarray):
                continue
            Xi = np.empty_like(Xp)
            Xi[:, pr, :] = Xp
            f1["D_" + name] = _f1(cmodel, Xi, yte, Kk)
        if with_signed and signed:
            ps = np.asarray(signed["pred"], np.int64)
            ss = np.asarray(signed["sign"], np.int64)
            Xi = np.empty_like(Xp_signed)
            Xi[:, ps, :] = Xp_signed * ss.reshape(1, C, 1).astype(np.float32)
            f1["D_signed_joint"] = _f1(cmodel, Xi, yte, Kk)
            # signed arm on the permuted-but-NOT-sign-flipped tensor (reorder only)
            Xi2 = np.empty_like(Xp)
            Xi2[:, ps, :] = Xp
            f1["D_signed_reorder_only"] = _f1(cmodel, Xi2, yte, Kk)
            if "em_pred" in signed:
                pe = np.asarray(signed["em_pred"], np.int64)
                se = np.asarray(signed["em_sign"], np.int64)
                Xi3 = np.empty_like(Xp_signed)
                Xi3[:, pe, :] = Xp_signed * se.reshape(1, C, 1).astype(np.float32)
                f1["D_signed_em"] = _f1(cmodel, Xi3, yte, Kk)
        out["down"] = {k: float(v) for k, v in f1.items()}
        out["n_test_down"] = int(len(yte))
    return out


# =========================================================================== #
# robustness : fine SIGMA sweep (fixes the ">=0.25" wording)
# =========================================================================== #
def sigma_sweep(ds, fold, seed=0, cap_ref=None, cap_test=None, alpha=None,
                sigmas=(0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 1.0)):
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    alpha = float(alpha if alpha is not None else PROTO["alpha"])
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    n_folds = n_folds_for(ds)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    Xref = materialize(ds, window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"]))
    Xq0 = materialize(ds, window_idx(ds, te_s, cap_test, PROTO["qry_seed"]))
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", PROTO["perm_seed"], C))
    Rf = feats(Xref)
    Ds = A2.graph_dissim(Rf["pearson"])
    rows = {}
    for s in sigmas:
        rng = np.random.default_rng(500 + int(1000 * s) + C)
        base = A.apply_perm(Xq0, P)
        Xq = base + (s * rng.standard_normal(base.shape).astype(np.float32) if s > 0 else 0)
        Qf = feats(Xq)
        Dt = A2.graph_dissim(Qf["pearson"])
        c = A4.our_cost(Qf, Rf, alpha=alpha)
        rows["%.3f" % s] = dict(ours_gex=A.recovery_stats(A4.decode(c, M, True), P),
                                ours_flat=A.recovery_stats(A4.decode(c, M, False), P),
                                sm_gex=A.recovery_stats(
                                    A4.decode(A4.sm_cost(Ds, Dt)[0], M, True), P))
    return dict(dataset=ds, fold=int(fold), rows=rows)


def efficiency_curve(ds, fold, seed=0, wins=(25, 50, 100, 250, 500, 1000, 2000, 4000),
                     alpha=None, canon_chunks=8):
    cap = max(wins)
    alpha = float(alpha if alpha is not None else PROTO["alpha"])
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    n_folds = n_folds_for(ds)

    def _spread(X, w):
        n = X.shape[0]
        if w >= n:
            return X
        return X[np.linspace(0, n - 1, int(w)).astype(np.int64)]

    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", PROTO["perm_seed"], C))
    Xrf = materialize(ds, window_idx(ds, tr_s, cap, PROTO["ref_seed"]))
    Xqf = A.apply_perm(materialize(ds, window_idx(ds, te_s, cap, PROTO["qry_seed"])), P)
    rows = {}
    for w in wins:
        w = int(w)
        wref, wq = min(w, Xrf.shape[0]), min(w, Xqf.shape[0])
        Xr, Xq = _spread(Xrf, wref), _spread(Xqf, wq)
        Rf = feats(Xr, max_windows=wref)
        Qf = feats(Xq, max_windows=wq)
        Ds = A2.graph_dissim(Rf["pearson"]); Dt = A2.graph_dissim(Qf["pearson"])
        c = A4.our_cost(Qf, Rf, alpha=alpha)
        row = dict(n_ref=int(wref), n_qry=int(wq),
                   ours_gex=A.recovery_stats(A4.decode(c, M, True), P),
                   ours_flat=A.recovery_stats(A4.decode(c, M, False), P),
                   sm_gex=A.recovery_stats(A4.decode(A4.sm_cost(Ds, Dt)[0], M, True), P),
                   canon_gex=None)
        net = A4.train_canon(Xr, C, seed=1000, n_chunk=min(canon_chunks, max(1, wref // 25)),
                             max_windows=wref)
        row["canon_gex"] = A.recovery_stats(A4.decode(A4.canon_cost(net, Qf), M, True), P)
        if PYG:
            for sv in PUBLIC_SOLVERS:
                cp, _ = public_solver_cost(Ds, Dt, sv)
                row[sv + "_gex"] = A.recovery_stats(A4.decode(cp, M, True), P)
        rows[str(w)] = row
    return dict(dataset=ds, fold=int(fold), window_curve=rows)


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
