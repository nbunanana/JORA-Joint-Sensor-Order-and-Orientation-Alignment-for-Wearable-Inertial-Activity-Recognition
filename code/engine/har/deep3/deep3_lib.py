"""deep3_lib -- ALGORITHM A4 : "two-moment anchored within-block signed axis
frame decoding".

The claim under test (see review/ALGO_A.md, deep2/DEEP2_REPORT.md):
    any cost that is INVARIANT to a block-internal rotation cannot resolve a
    within-block signed axis permutation; the residual 1 DOF is the yaw about
    gravity.  A4 pins it with a SECOND, rotation-COVARIANT anchor: the block's
    signal covariance / correlation principal frame (2nd moment), combined with
    the gravity direction (1st moment, 2 DOF) and discretised onto the signed
    permutation group S_3^{+-}, gated by a label-free observability certificate.

Everything is built on top of the align/deep/deep2 stack; NOTHING shared is
modified.  LABEL-FREE DISCIPLINE : identity inference touches only target-side
feature bundles (A2.assert_no_labels).

Pieces
  (1) first moment  : per-block raw DC  g = (dc[3s], dc[3s+1], dc[3s+2])
  (2) second moment : per-block 3x3 correlation of the within-window-centred
                     3-axis signal (scale-invariant => equals the physical
                     correlation of the linear acceleration)
  (3) anchor decode : enumerate the 48 signed permutations, score each by the
                      two-moment residual, pick the best => axis map
  (4) certificate   : label-free observability statistics + conservative
                      fall-back to the full S_3 wr S_M search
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
           os.path.join(HAR, "xdom"), os.path.join(HAR, "xdom2"),
           os.path.join(HAR, "sym"), os.path.join(HAR, "deep"),
           os.path.join(HAR, "deep2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align3_lib as A3          # noqa: E402
import align5_lib as A5          # noqa: E402
import xdom_lib as L             # noqa: E402
import deep_lib as DD            # noqa: E402
import deep2_lib as D            # noqa: E402

# ---- declared protocol (identical to deep / deep2) -------------------------
ALL_DS = list(D.ALL_DS)
PROTO = dict(D.PROTO)
SEEDS = (0, 1)
NF_MAX = int(D.NF_MAX)
ALPHA = float(PROTO["alpha"])

feats = A5.feats
n_folds_for = A5.n_folds_for
window_idx = A5.window_idx
recovery_stats = A.recovery_stats

FAM_SENSOR = D.FAM_SENSOR
FAM_AXIS_G = D.FAM_AXIS_G
FAM_AXIS_W = D.FAM_AXIS_W
FAM_FULL = D.FAM_FULL
FAMILIES = tuple(D.FAMILIES)

GRAVITY_LIBS = tuple(D.GRAVITY_LIBS)
NOGRAVITY_LIBS = tuple(D.NOGRAVITY_LIBS)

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
# signed permutation group S_3^{+-}  (48 elements) and the 6 permutations
# =========================================================================== #
def _build_group():
    perms = list(itertools.permutations(range(3)))
    signs = list(itertools.product((1, -1), repeat=3))
    mats, classes = [], []
    for pi in perms:
        for sg in signs:
            P = np.zeros((3, 3))
            for b in range(3):
                P[b, pi[b]] = sg[b]
            mats.append(P)
            classes.append(pi)
    return np.asarray(mats), tuple(classes)


SP48, SP48_CLASS = _build_group()
PERM6 = list(itertools.permutations(range(3)))


def perm_part(P):
    """which source axis lands in each slot axis: (a0,a1,a2)."""
    return tuple(int(x) for x in np.argmax(np.abs(P), axis=1))


def signed_perm_to_pred(perm, block_src, block_slot, M=1, base=0):
    """pred[j] = source channel carried by slot j."""
    return tuple(block_src + perm[b] for b in range(3))


# =========================================================================== #
# (0) raw materialisation : per-channel DC (gravity) + per-block 2nd moment
# =========================================================================== #
def materialize_raw(ds, idx, chunk=2048):
    """(X_raw (n,C,T) float32, dc (C,))."""
    st = L.load(ds)
    C, T = int(st["C"]), int(st["T"])
    idx = np.asarray(idx, np.int64)
    X = np.empty((len(idx), C, T), dtype=np.float32)
    acc = np.zeros(C, np.float64)
    for i in range(0, len(idx), chunk):
        b = np.asarray(st["X"][idx[i:i + chunk]], dtype=np.float32)
        X[i:i + chunk] = b
        acc += b.sum(axis=(0, 2), dtype=np.float64)
    dc = acc / max(len(idx) * T, 1)
    return X, dc


def block_second_moment(X, M, kind="corr", chunk=None):
    """(M,3,3) per-block second-moment matrix of the within-window-centred
    3-axis signal.

    kind='corr'  : correlation (per-channel scale invariant => equals the
                   physical correlation of the linear acceleration, and is
                   invariant to the store's per-channel standardisation);
    kind='cov'   : raw covariance.
    """
    X = np.asarray(X, np.float64)
    n, C, T = X.shape
    acc = np.zeros((M, 3, 3), np.float64)
    for i in range(0, n, 2048):
        b = X[i:i + 2048]
        b = b - b.mean(axis=2, keepdims=True)
        for m in range(M):
            Y = b[:, 3 * m:3 * m + 3, :]
            acc[m] += np.einsum("nct,ndt->cd", Y, Y)
    acc /= max(n * T, 1)
    if kind == "cov":
        return acc
    out = np.empty_like(acc)
    for m in range(M):
        d = np.sqrt(np.maximum(np.diag(acc[m]), 1e-18))
        out[m] = acc[m] / np.outer(d, d)
    return out


def gravity_ratio(dc, M, sd):
    """label-free |gravity| / per-block channel std (how ALIVE the 1st moment is)."""
    dc = np.asarray(dc, float).reshape(M, 3)
    sd = np.asarray(sd, float).reshape(M, 3)
    r = np.linalg.norm(dc, axis=1) / np.maximum(np.linalg.norm(sd, axis=1) / math.sqrt(3), 1e-12)
    return r


def frame_separation(Cm):
    """(M,) spectral gap (l1-l2)/l1 of the per-block correlation eigenvalues."""
    out = np.empty(len(Cm))
    for m in range(len(Cm)):
        w = np.linalg.eigvalsh(Cm[m])[::-1]
        out[m] = (w[0] - w[1]) / max(w[0], 1e-12)
    return out


# =========================================================================== #
# (1-3) the two-moment anchored axis decode
# =========================================================================== #
def _unit(v):
    n = float(np.linalg.norm(v))
    return (np.asarray(v, float) / n) if n > 1e-12 else None


def axis_scores(g_s, Cs, g_t, Ct, w_g=1.0, w_c=1.0):
    """score(P) = w_g * 0.5*||P u_s - u_t||^2 + w_c * ||P Cs P^T - Ct||_F^2 / den.

    P ranges over the 48 signed permutations.  Returns a list sorted ascending
    of (score, P, e_grav, e_cov)."""
    us = _unit(g_s)
    ut = _unit(g_t)
    den = float(np.linalg.norm(Cs) ** 2 + np.linalg.norm(Ct) ** 2) + 1e-12
    has_g = (us is not None) and (ut is not None)
    out = []
    for k in range(len(SP48)):
        P = SP48[k]
        eg = 0.5 * float(np.sum((P @ us - ut) ** 2)) if has_g else 0.0
        ec = float(np.linalg.norm(P @ Cs @ P.T - Ct) ** 2) / den
        out.append((w_g * eg + w_c * ec, k, eg, ec))
    out.sort(key=lambda z: z[0])
    return out


def axis_class_scores(g_s, Cs, g_t, Ct, w_g=1.0, w_c=1.0):
    """per-permutation-class minimum score (6 values) -> (best_perm, class_list)."""
    sc = axis_scores(g_s, Cs, g_t, Ct, w_g, w_c)
    classes = {}
    for s, k, eg, ec in sc:
        pi = SP48_CLASS[k]
        if pi not in classes or s < classes[pi][0]:
            classes[pi] = (s, SP48[k], eg, ec)
    order = sorted(classes.items(), key=lambda kv: kv[1][0])
    return order


def anchor_bias_matrix(dc_src, dc_tgt, Cs, Ct, M, adaptive=False, sd=None,
                       tau_g=0.25, tau_f=0.15, which="both"):
    """Full (C,C) SOFT axis-preference cost derived from the two-moment anchor.

    bias[3t+b, 3s+a] = min over signed permutations pi with pi[b]=a of the anchor
    score of the (slot block t, source block s) pair.  Adding this to the
    rotation-invariant base cost and re-running G_exact FUSES the physical anchor
    with the existing (weakly axis-informative) channel cost instead of
    overriding it.

    which in {both, grav, cov} : which moment(s) drive the anchor score
    (the ablation that isolates the 2nd-moment contribution)."""
    C = 3 * int(M)
    bias = np.zeros((C, C))
    for t in range(int(M)):
        for s in range(int(M)):
            wg, wc = 1.0, 1.0
            if adaptive:
                fs = min(_frame_sep_one(Cs[s]), _frame_sep_one(Ct[t]))
                if sd is not None:
                    ga, _ = _grav_alive_one(dc_src[3 * s:3 * s + 3],
                                            np.asarray(sd, float)[3 * s:3 * s + 3], tau_g)
                else:
                    ga = bool(np.linalg.norm(dc_src[3 * s:3 * s + 3]) > 1e-6
                              and np.linalg.norm(dc_tgt[3 * t:3 * t + 3]) > 1e-6)
                wg = 1.0 if ga else 0.0
                wc = 1.0 if fs >= tau_f else 0.0
                if wg == 0.0 and wc == 0.0:
                    wc = 1.0
            if which == "grav":
                wc = 0.0
            elif which == "cov":
                wg = 0.0
            sc = axis_scores(dc_src[3 * s:3 * s + 3], Cs[s],
                             dc_tgt[3 * t:3 * t + 3], Ct[t], wg, wc)
            best = np.full((3, 3), np.inf)
            for (score, k, eg, ec) in sc:
                pi = SP48_CLASS[k]
                for b in range(3):
                    if score < best[b, pi[b]]:
                        best[b, pi[b]] = score
            bias[3 * t:3 * t + 3, 3 * s:3 * s + 3] = best
    return bias


def decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=1.0, adaptive=True,
                        tau_g=0.25, tau_f=0.15, sd=None, which="both"):
    """SOFT fusion: base_norm + lam * bias_norm, decoded under G_exact."""
    bn = np.asarray(base, float) / max(np.asarray(base, float).max(), 1e-12)
    bias = anchor_bias_matrix(dc_src, dc_tgt, Cs, Ct, M, adaptive=adaptive,
                              sd=sd, tau_g=tau_g, tau_f=tau_f, which=which)
    bmax = max(float(bias.max()), 1e-12)
    return D.decode_gex(bn + lam * (bias / bmax), M), dict(lam=lam, which=which)


def block_map(base, M):
    """Rotation-INVARIANT block correspondence: the block-level cost between slot
    block t and source block s is the OPTIMAL within-block 3x3 assignment cost
    (axis permutation is minimised out), NOT the trace (which is confounded by an
    axis permutation).  This is the "block level stays rotation-invariant" layer."""
    cost = np.asarray(base, float)
    Blk = np.empty((int(M), int(M)))
    for t in range(int(M)):
        for s in range(int(M)):
            sub = cost[t * 3:t * 3 + 3, s * 3:s * 3 + 3]
            r, c = A._hung3(sub)
            Blk[t, s] = float(sub[r, c].sum())
    return A.hungarian_assign(Blk)


def _frame_sep_one(Cm):
    w = np.linalg.eigvalsh(np.asarray(Cm, float))[::-1]
    return float((w[0] - w[1]) / max(w[0], 1e-12))


def _grav_alive_one(g, sd_blk, tau_g):
    gr = float(np.linalg.norm(g)) / max(float(np.linalg.norm(sd_blk)) / math.sqrt(3), 1e-12)
    return gr > tau_g, gr


def decode_anchor(base, dc_src, dc_tgt, Cs, Ct, M, w_g=1.0, w_c=1.0,
                  tau_g=0.25, tau_f=0.15, adaptive=False, sd=None):
    """Two-layer decode: block order from the rotation-INVARIANT base cost,
    within-block signed axis permutation from the two-moment anchor.

    adaptive=True : per-block weights -- the gravity term is switched OFF for
    blocks whose 1st moment is not alive (|g| below tau_g x channel std) and the
    covariance term is switched off for blocks whose 2nd moment is near-isotropic
    (eigen-gap below tau_f); if both are off we keep the covariance term.

    Returns (pred, info)."""
    C = 3 * int(M)
    bmap = block_map(base, M)
    pred = np.empty(C, np.int64)
    per = []
    for t in range(int(M)):
        s = int(bmap[t])
        wg, wc = float(w_g), float(w_c)
        ga = True
        fs = 1.0
        if adaptive:
            fs = min(_frame_sep_one(Cs[s]), _frame_sep_one(Ct[t]))
            if sd is not None:
                ga, _ = _grav_alive_one(dc_src[3 * s:3 * s + 3],
                                        np.asarray(sd, float)[3 * s:3 * s + 3], tau_g)
            else:
                ga = bool(np.linalg.norm(dc_src[3 * s:3 * s + 3]) > 1e-6
                          and np.linalg.norm(dc_tgt[3 * t:3 * t + 3]) > 1e-6)
            wg = 1.0 if ga else 0.0
            wc = 1.0 if fs >= tau_f else 0.0
            if wg == 0.0 and wc == 0.0:
                wc = 1.0
        order = axis_class_scores(dc_src[3 * s:3 * s + 3], Cs[s],
                                  dc_tgt[3 * t:3 * t + 3], Ct[t], wg, wc)
        pi_best = order[0][0]
        margin = float(order[1][1][0] - order[0][1][0]) if len(order) > 1 else 0.0
        for b in range(3):
            pred[3 * t + b] = 3 * s + pi_best[b]
        per.append(dict(block=s, perm=tuple(int(x) for x in pi_best),
                        margin=margin, e_grav=float(order[0][1][2]),
                        e_cov=float(order[0][1][3]), w_g=wg, w_c=wc,
                        grav_alive=bool(ga), frame_sep=float(fs),
                        second=tuple(int(x) for x in order[1][0])))
    return pred, dict(block_map=[int(x) for x in bmap], per=per,
                      min_margin=float(min(p["margin"] for p in per)))


def decode_anchor_kabsch(base, dc_src, dc_tgt, Cs, Ct, M, w_g=1.0, w_c=1.0):
    """Literal Wahba/Kabsch variant: build a right-handed anchor basis per block
    (e1 = gravity, e2 = principal-covariance axis orthogonalised against e1,
    e3 = e1 x e2), estimate R = B_t B_s^T, then discretise R to the nearest
    signed permutation over all 48 (Frobenius)."""
    C = 3 * int(M)
    bmap = block_map(base, M)
    pred = np.empty(C, np.int64)
    per = []
    for t in range(int(M)):
        s = int(bmap[t])
        Bs = _anchor_basis(dc_src[3 * s:3 * s + 3], Cs[s])
        Bt = _anchor_basis(dc_tgt[3 * t:3 * t + 3], Ct[t])
        if Bs is None or Bt is None:
            pi_best = (0, 1, 2)
        else:
            R = Bt @ Bs.T
            d = [float(np.linalg.norm(R - SP48[k])) for k in range(len(SP48))]
            k = int(np.argmin(d))
            pi_best = SP48_CLASS[k]
        for b in range(3):
            pred[3 * t + b] = 3 * s + pi_best[b]
        per.append(dict(block=s, perm=tuple(int(x) for x in pi_best)))
    return pred, dict(block_map=[int(x) for x in bmap], per=per)


def _anchor_basis(g, Cm):
    u = _unit(g)
    if u is None:
        # no gravity: use the covariance principal frame directly
        w, V = np.linalg.eigh(np.asarray(Cm, float))
        V = V[:, ::-1]
        e1 = V[:, 0]
        e2 = V[:, 1]
    else:
        w, V = np.linalg.eigh(np.asarray(Cm, float))
        v1 = V[:, -1]
        p = v1 - float(v1 @ u) * u
        if np.linalg.norm(p) < 1e-6:
            v2 = V[:, -2]
            p = v2 - float(v2 @ u) * u
        e1 = u
        np_ = np.linalg.norm(p)
        e2 = p / np_ if np_ > 1e-9 else None
        if e2 is None:
            return None
    e3 = np.cross(e1, e2)
    B = np.stack([e1, e2, e3], axis=1)
    if np.linalg.det(B) < 0:
        B[:, 2] = -B[:, 2]
    return B


# =========================================================================== #
# (4) observability certificate
# =========================================================================== #
def certificate(dc_src, dc_tgt, Cs, Ct, M, sd_src, sd_tgt, block_map_est=None,
                tau_g=0.25, tau_f=0.15, tau_m=1e-4):
    """Label-free observability certificate for the anchor decode.

      grav_ratio : min over blocks of |g| / rms(channel std)  (1st moment alive)
      frame_sep  : min over blocks of the 2nd-moment eigenvalue gap (usable)
      margin     : min over matched blocks of the discrete decision margin
    observable = (grav_ratio > tau_g or frame_sep > tau_f) and margin > tau_m
    """
    gr_s = gravity_ratio(dc_src, M, sd_src) if dc_src is not None else np.zeros(M)
    gr_t = gravity_ratio(dc_tgt, M, sd_tgt) if dc_tgt is not None else np.zeros(M)
    gr = float(np.min(np.minimum(gr_s, gr_t)))
    fs = float(np.min(frame_separation(Cs))) if Cs is not None else 0.0
    fs = min(fs, float(np.min(frame_separation(Ct)))) if Ct is not None else fs
    if block_map_est is None:
        block_map_est = list(range(int(M)))
    infos = []
    for t in range(int(M)):
        s = int(block_map_est[t])
        order = axis_class_scores(dc_src[3 * s:3 * s + 3], Cs[s],
                                  dc_tgt[3 * t:3 * t + 3], Ct[t], 1.0, 1.0)
        infos.append(order[1][1][0] - order[0][1][0])
    margin = float(min(infos)) if infos else 0.0
    observable = ((gr > tau_g) or (fs > tau_f)) and (margin > tau_m)
    return dict(grav_ratio=gr, frame_sep=fs, margin=margin,
                observable=bool(observable), tau_g=tau_g, tau_f=tau_f, tau_m=tau_m)


# =========================================================================== #
# necessity / construction-level probes (task 3)
# =========================================================================== #
def _pool_cov(Y):
    """(n,3,T) -> (3,3) covariance of the within-window-centred block signal."""
    Y = np.asarray(Y, np.float64)
    Yc = Y - Y.mean(axis=2, keepdims=True)
    Z = Yc.transpose(0, 2, 1).reshape(-1, 3)          # (n*T, 3)
    return (Z.T @ Z) / max(len(Z), 1)


def invariant_descriptors(Y):
    """Y (n,3,T) block signal -> rotation/permutation-INVARIANT descriptor vec."""
    Cov = _pool_cov(Y)
    d = np.sqrt(np.maximum(np.diag(Cov), 1e-18))
    Corr = Cov / np.outer(d, d)
    ev = np.sort(np.linalg.eigvalsh(Corr))[::-1]
    # per-channel power (sorted => permutation invariant) + abs-mean (sorted)
    Yc = np.asarray(Y, np.float64) - np.asarray(Y, np.float64).mean(axis=2, keepdims=True)
    pw = np.sort((Yc ** 2).mean(axis=(0, 2)))[::-1]
    ab = np.sort(np.abs(Yc).mean(axis=(0, 2)))[::-1]
    return np.concatenate([ev, pw, ab])


def covariant_descriptors(Y, dc):
    """rotation-COVARIANT descriptors: gravity + RAW-covariance eigen-frame
    (the quantities the A4 anchor actually consumes)."""
    Cov = _pool_cov(Y)
    w, V = np.linalg.eigh(Cov)
    V = V[:, ::-1]
    g = np.asarray(dc, float)
    return np.concatenate([g, V.ravel()])


# =========================================================================== #
# evaluation cell
# =========================================================================== #
def _rec(pred, P):
    r = recovery_stats(np.asarray(pred, np.int64), np.asarray(P, np.int64))
    return dict(exact=bool(r["exact"]), top1=float(r["top1"]),
                block_top1=float(r["block_top1"]),
                pred=[int(x) for x in np.asarray(pred, np.int64)])


def cell(ds, fold, seed, family=FAM_SENSOR, perm_seed=1, cap_ref=None,
         cap_test=None, toffset=0.0, sigma=0.0, subset=None, kind="cov",
         w_g=1.0, w_c=1.0, tau_g=0.25, tau_f=0.15, tau_m=1e-4, lam=1.0):
    """One evaluation cell for A4.

    Runs : full_gex (baseline S_3 wr S_M), blockonly, grav_fused (1st moment
    only, deep2), grav_twolevel (1st moment, hard), cov_only (2nd moment only),
    anchor_nogate (2nd+1st, no certificate), anchor_axis (2nd+1st + certificate
    fall-back), anchor_kabsch (Wahba variant)."""
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    n_folds = int(n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])

    Xref_raw, dc_src = materialize_raw(ds, itr)
    Xq0_raw, dc_tgt0 = materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)

    if sigma > 0:
        rngn = np.random.default_rng(700 + int(1000 * sigma) + C + int(fold))
        # noise is defined in STANDARDISED units (as in deep2): add the matching
        # raw-scale noise so both the feature branch and the 2nd-moment branch
        # see the SAME perturbation.
        Xq0_raw = Xq0_raw + (sigma * sd.reshape(1, -1, 1)
                             * rngn.standard_normal(Xq0_raw.shape)).astype(np.float32)

    if abs(toffset) > 1e-9:
        # a genuine "worn mounting" rotation: rotate each 3-axis block of the RAW
        # signal about its own x axis (a fixed world-frame rotation).
        ca, sa = math.cos(toffset), math.sin(toffset)
        Rw = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        tmp = Xq0_raw.reshape(Xq0_raw.shape[0], M, 3, Xq0_raw.shape[2])
        Xq0_raw = np.einsum("ab,nmbt->nmat", Rw, tmp).reshape(Xq0_raw.shape[0], C, Xq0_raw.shape[2])
        Xq0_raw = np.ascontiguousarray(Xq0_raw, dtype=np.float32)
        dc_tgt0 = (Rw @ dc_tgt0.reshape(M, 3).T).T.reshape(C)

    Xref = (Xref_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    Xq0 = (Xq0_raw - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    np.nan_to_num(Xref, copy=False); np.nan_to_num(Xq0, copy=False)

    P = A.gen_perm(C, family, A.perm_rng(family, perm_seed, C))
    Xq = A.apply_perm(Xq0, P)
    dc_tgt = np.asarray(dc_tgt0, float)[np.asarray(P, np.int64)]
    Xq_raw = A.apply_perm(Xq0_raw, P)
    del Xq0, Xq0_raw

    if subset is not None and int(subset) < M:
        keep_blocks = list(range(int(subset)))
        keep = np.concatenate([3 * b + np.arange(3) for b in keep_blocks])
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
        C = len(keep); M = C // 3
        P = P_sub

    Cs = block_second_moment(Xref_raw, M, kind=kind)
    Ct = block_second_moment(Xq_raw, M, kind=kind)
    del Xq_raw, Xref_raw

    Rf = feats(Xref)
    Qf = feats(Xq)
    del Xref, Xq
    base, cn, gw, Ds, Dt = D.base_costs(Qf, Rf)

    recs, extras = {}, {}
    # --- baselines ---
    recs["full_gex"] = _rec(D.decode_gex(base, M), P)
    recs["blockonly"] = _rec(D.decode_blockonly(base, M), P)
    # --- 1st moment only (deep2) ---
    recs["grav_fused"] = _rec(D.grav_fused(base, dc_tgt, dc_src, M, lam=1.0), P)
    p2, i2 = D.grav_twolevel(base, dc_tgt, dc_src, M)
    recs["grav_twolevel"] = _rec(p2, P)
    # --- 2nd moment only (NEW control, hard) ---
    pc, ic = decode_anchor(base, dc_src, dc_tgt, Cs, Ct, M, w_g=0.0, w_c=1.0)
    recs["cov_only"] = _rec(pc, P)
    # --- two-moment anchor, HARD two-layer, adaptive per-block weights ---
    pa, ia = decode_anchor(base, dc_src, dc_tgt, Cs, Ct, M, adaptive=True,
                           tau_g=tau_g, tau_f=tau_f, sd=sd)
    recs["anchor_hard"] = _rec(pa, P)
    # --- certificate (label-free observability) ---
    cert = certificate(dc_src, dc_tgt, Cs, Ct, M, sd, sd,
                       block_map_est=ia["block_map"], tau_g=tau_g,
                       tau_f=tau_f, tau_m=tau_m)
    # --- SOFT fused two-moment anchor (base + lambda * anchor bias) ---
    pf, _ = decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=lam,
                                adaptive=True, tau_g=tau_g, tau_f=tau_f, sd=sd,
                                which="both")
    recs["anchor_fused"] = _rec(pf, P)
    # --- ablation: same fusion with ONLY the 1st / ONLY the 2nd moment ---
    pg, _ = decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=lam,
                                adaptive=True, tau_g=tau_g, tau_f=tau_f, sd=sd,
                                which="grav")
    recs["grav_bias_fused"] = _rec(pg, P)
    pv, _ = decode_anchor_fused(base, dc_src, dc_tgt, Cs, Ct, M, lam=lam,
                                adaptive=True, tau_g=tau_g, tau_f=tau_f, sd=sd,
                                which="cov")
    recs["cov_bias_fused"] = _rec(pv, P)
    # --- A4 = soft fused two-moment anchor, gated by the certificate ---
    if cert["observable"]:
        recs["anchor_axis"] = _rec(pf, P)
        extras["anchor_axis"] = dict(mode="anchor_fused")
    else:
        recs["anchor_axis"] = _rec(D.decode_gex(base, M), P)
        extras["anchor_axis"] = dict(mode="fallback_full")
    # --- HARD two-layer variant gated by the certificate ---
    recs["anchor_hard_gated"] = _rec(pa, P) if cert["observable"] else \
        _rec(D.decode_gex(base, M), P)
    # --- Wahba/Kabsch variant ---
    pk, _ = decode_anchor_kabsch(base, dc_src, dc_tgt, Cs, Ct, M, w_g=w_g, w_c=w_c)
    recs["anchor_kabsch"] = _rec(pk, P)

    extras["cert"] = cert
    extras["anchor_nogate"] = dict(min_margin=float(ia["min_margin"]),
                                   per=ia["per"])
    extras["cov_only"] = dict(min_margin=float(ic["min_margin"]))
    gc = D.gravity_contrast(dc_src)
    return dict(ds=ds, fold=int(fold), seed=int(seed), family=family,
                perm_seed=int(perm_seed), C=int(C), M=int(M), n_folds=int(n_folds),
                alpha=ALPHA, toffset=float(toffset), sigma=float(sigma),
                subset=(int(subset) if subset is not None else None),
                kind=kind, w_g=float(w_g), w_c=float(w_c), lam=float(lam),
                P=[int(x) for x in P],
                n_ref=int(len(itr)), n_test=int(len(ite)),
                rec=recs, extra=extras,
                dc=dict(dc_src=[float(x) for x in np.asarray(dc_src).ravel()],
                        dc_tgt=[float(x) for x in np.asarray(dc_tgt).ravel()],
                        grav_contrast_src=gc,
                        gravity_retained=bool(ds in GRAVITY_LIBS)),
                seconds=float(time.perf_counter() - t0))
