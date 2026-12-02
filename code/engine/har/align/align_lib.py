"""align_lib -- "alignment, not invariance" study.

Reuses D:\\HU_PAPER\\har\\xdom2\\xdom2_lib.py -> xdom\\xdom_lib.py (store IO,
per-channel global z-normalisation, subject-disjoint folds, training loop,
metrics, determinism switches) and
        D:\\HU_PAPER\\har\\sym\\sym_lib.py (setenc / concat builders + matches).
Nothing in the shared pipeline is modified; this module only adds

  * a *canonical-order* permutation scenario (train on canonical channel order,
    permute the channel order of the TEST input at evaluation time),
  * channel *signatures* (per-channel low-order / spectral statistics) and
    Hungarian-based identity recovery (permutation estimation),
  * the exact-symmetry decomposition search  G_exact = S_3 wr S_M.

PERMUTATION CONVENTION
    P is an int array of length C.  The permuted tensor is
        Xp = X[:, P, :]           (Xp[:, j, :] == X[:, P[j], :])
    i.e. slot j now carries the signal of *original canonical channel* P[j].
    The inverse element (used for "oracle alignment") is  Pinv[P[j]] = j  and
        Xrestored[:, P[j], :] = Xp[:, j, :]     (== X).

G_exact = S_3 wr S_M (channel i = s*3+a, s = sensor block, a = axis)
    perm_sensor      p[s*3+a] = gp[s]*3 + a              (gp ~ Unif(S_M))
    perm_axis_global p[s*3+a] = s*3 + pi(a)              (one pi for all blocks)
    perm_axis_within p[s*3+a] = s*3 + pi_s(a)            (per-block pi_s)
    perm_full        p ~ Unif(S_C)                       (cross-block mixing)
"""
from __future__ import annotations

import itertools
import math
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

HAR = os.environ["JORA_HAR_CODE"]
for _p in (HAR, os.path.join(HAR, "xdom2"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "sym")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xdom_lib as L            # noqa: E402
import xdom2_lib as X2          # noqa: E402
import sym_lib as S             # noqa: E402

DEVICE = L.DEVICE
CFG = dict(L.CFG)
N_FOLDS = L.N_FOLDS
FAMILIES = ["perm_sensor", "perm_axis_global", "perm_axis_within", "perm_full"]
FAM_ID = {f: i + 1 for i, f in enumerate(FAMILIES)}


def perm_rng(family, perm_seed, C, base=1000):
    """Process-independent RNG for a permutation (stable across runs)."""
    return np.random.default_rng(base + 97 * int(perm_seed) + 13 * int(C)
                                 + 331 * FAM_ID[family])


# =========================================================================== #
# permutation utilities
# =========================================================================== #
def gen_perm(C, family, rng):
    M = C // 3
    assert C % 3 == 0, "structured permutation families need C = 3M"
    if family == "perm_full":
        return rng.permutation(C).astype(np.int64)
    if family == "perm_sensor":
        gp = rng.permutation(M)
        p = np.empty(C, np.int64)
        for s in range(M):
            p[s * 3:s * 3 + 3] = gp[s] * 3 + np.arange(3)
        return p
    if family == "perm_axis_global":
        pi = rng.permutation(3)
        p = np.empty(C, np.int64)
        for s in range(M):
            p[s * 3:s * 3 + 3] = s * 3 + pi
        return p
    if family == "perm_axis_within":
        p = np.empty(C, np.int64)
        for s in range(M):
            p[s * 3:s * 3 + 3] = s * 3 + rng.permutation(3)
        return p
    raise KeyError(family)


def apply_perm(X, P):
    return np.ascontiguousarray(np.asarray(X)[:, P, :])


def invert_perm(P):
    Pinv = np.empty_like(np.asarray(P))
    Pinv[np.asarray(P)] = np.arange(len(P))
    return Pinv


def restore(Xp, P):
    """Undo `Xp = X[:, P, :]` (oracle alignment)."""
    X = np.empty_like(Xp)
    X[:, P, :] = Xp
    return X


# =========================================================================== #
# channel signatures (label-free, per channel)
# =========================================================================== #
_SIG_KEYS = ["mean", "std", "absmean", "absdiff", "iqr", "p90p10", "skew",
             "kurt", "zcr", "centroid", "domfreq", "entropy"]


def channel_signature(X, max_windows=6000, chunk=1500):
    """(n,C,T) float32 -> (C, 2*len(SIG_KEYS)) signature.

    Prefers the pipeline's per-channel global z-scored input (materialize with
    standardize=True) so the signature is unit-free -> comparable across
    datasets.  Each scalar per-window statistic is summarised across windows by
    its mean and std (level + stability)."""
    X = np.asarray(X, dtype=np.float32)
    n, C, T = X.shape
    if n > max_windows:
        sel = np.linspace(0, n - 1, max_windows).astype(np.int64)
        X = X[sel]
        n = max_windows
    freqs = np.fft.rfftfreq(T)                      # normalised (cycles/sample)
    acc_m = np.zeros((C, len(_SIG_KEYS)), np.float64)      # mean over windows
    acc_m2 = np.zeros((C, len(_SIG_KEYS)), np.float64)
    tot = 0
    for i in range(0, n, chunk):
        b = X[i:i + chunk].astype(np.float64)       # (b,C,T)
        m = b.mean(2)
        s = b.std(2)
        am = np.abs(b).mean(2)
        ad = np.abs(np.diff(b, axis=2)).mean(2)
        q10, q25, q75, q90 = np.percentile(b, [10, 25, 75, 90], axis=2)
        iqr = q75 - q25
        p90p10 = q90 - q10
        mu = m[..., None]
        sd = s[..., None] + 1e-12
        z = (b - mu) / sd
        skew = (z ** 3).mean(2)
        kurt = (z ** 4).mean(2) - 3.0
        zcr = (np.diff(np.sign(b), axis=2) != 0).mean(2)
        R = np.abs(np.fft.rfft(b, axis=2))          # (b,C,F)
        Rs = R.sum(2, keepdims=True) + 1e-12
        P = R / Rs
        centroid = (P * freqs).sum(2)
        dom = freqs[R.argmax(2)]
        ent = -(P * np.log(np.maximum(P, 1e-12))).sum(2)
        st = np.stack([m, s, am, ad, iqr, p90p10, skew, kurt, zcr,
                       centroid, dom, ent], -1)      # (b,C,K)
        st = np.nan_to_num(st)
        acc_m += st.sum(0)
        acc_m2 += (st ** 2).sum(0)
        tot += st.shape[0]
        del b, z, R, P
    mu_w = acc_m / tot
    var_w = np.maximum(acc_m2 / tot - mu_w ** 2, 0.0)
    sig = np.concatenate([mu_w, np.sqrt(var_w)], 1)      # (C, 2K)
    return sig.astype(np.float32)


def _norm_cols(Z):
    """z-score every column of a (C,d) matrix (removes domain-level offsets)."""
    mu = Z.mean(0, keepdims=True)
    sd = Z.std(0, keepdims=True)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return (Z - mu) / sd


def distance_matrix(Q, R, norm="dim"):
    """cost[j,i] = euclidean(Q_j, R_i).  `norm` in {none, dim, both}."""
    Q = np.asarray(Q, np.float64)
    R = np.asarray(R, np.float64)
    if norm in ("dim", "both"):
        Q, R = _norm_cols(Q), _norm_cols(R)
    elif norm == "both_dom":  # placeholder
        pass
    d = ((Q[:, None, :] - R[None, :, :]) ** 2).sum(-1)
    return np.sqrt(np.maximum(d, 0.0))


def hungarian_assign(cost):
    """cost[j,i] -> pred[j] = predicted identity of slot j."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(cost)
    pred = np.empty(cost.shape[0], np.int64)
    pred[r] = c
    return pred


def recover_perm(Q, R, norm="dim"):
    """Signature-based recovery of the permutation P (slot j holds P[j])."""
    D = distance_matrix(Q, R, norm=norm)
    return hungarian_assign(D), D


def recovery_stats(pred, truth):
    C = len(truth)
    top1 = float((pred == truth).mean())
    exact = bool(np.array_equal(pred, truth))
    M = C // 3
    blk = float(((pred // 3) == (truth // 3)).mean()) if C % 3 == 0 else float("nan")
    return dict(top1=top1, exact=exact, block_top1=blk,
                chance_top1=1.0 / C,
                chance_exact=1.0 / float(math.factorial(C)))


# =========================================================================== #
# G_exact = S_3 wr S_M  decomposition search
# =========================================================================== #
def gexact_search(cost, M):
    """Minimise sum_j cost[j, pred[j]] over pred restricted to G_exact.

    Group element (pi, (tau_s)) : source block s -> target block pi[s]; the
    target axis b of block pi[s] holds source axis a with b = tau_s(a).
    Returns (total_cost, pi, axis_pairs) where axis_pairs[s] = (tgt_axes,
    src_axes)."""
    C = 3 * M
    assert cost.shape == (C, C)
    best = None
    for pi in itertools.permutations(range(M)):
        tot = 0.0
        pairs = []
        for s in range(M):
            t = pi[s]
            sub = cost[t * 3:t * 3 + 3, s * 3:s * 3 + 3]   # rows=slot axis, cols=id axis
            r, c = _hung3(sub)
            tot += float(sub[r, c].sum())
            pairs.append((r.copy(), c.copy()))
        if best is None or tot < best[0] - 1e-12:
            best = (tot, pi, pairs)
    return best


def _hung3(sub):
    from scipy.optimize import linear_sum_assignment
    return linear_sum_assignment(sub)


def flat_bruteforce(cost):
    """Exhaustive search over all C! permutations (small C only)."""
    C = cost.shape[0]
    best = None
    for p in itertools.permutations(range(C)):
        p = np.asarray(p, np.int64)
        tot = float(cost[np.arange(C), p].sum())
        if best is None or tot < best[0] - 1e-12:
            best = (tot, p)
    return best


def flat_hungarian(cost):
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(cost)
    return float(cost[r, c].sum()), c


def gexact_to_pred(M, pi, pairs):
    """Build pred[j] = identity of slot j from a G_exact element."""
    C = 3 * M
    pred = np.empty(C, np.int64)
    for s in range(M):
        t = pi[s]
        tgt_ax, src_ax = pairs[s]
        for b, a in zip(tgt_ax, src_ax):
            pred[t * 3 + b] = s * 3 + a
    return pred


# =========================================================================== #
# Task-1 / Task-3 : three-arm (canonical-train, permuted-test) evaluation
# =========================================================================== #
def run_align_once(name, model_name, fold, seed, perm_seeds=(1, 2, 3),
                   families=FAMILIES, cfg=CFG, cmax=None, n_folds=N_FOLDS,
                   infer_signature=True, sig_norm="dim"):
    """Train `model_name` on canonical channel order; evaluate

        clean   : unpermuted test
        perm_*  : channel-permuted test (broken for order-sensitive models)
        oracle  : permuted test restored with the TRUE inverse (arm C)
        inferred: permuted test restored with the SIGNATURE-predicted map (T3)

    and (for the invariant baseline = setenc) the same battery."""
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, n_folds)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    match = S.all_matches(cmax, K, st["T"])
    L._seed_all(seed)                       # deterministic init
    model = S.build(model_name, K, st["T"], match)
    pcount = L.n_params(model)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg)

    def f1(X):
        return float(L.macro_f1_n(yte, L.predict_logits(model, X).argmax(1), K))

    out = dict(dataset=name, model=model_name, fold=int(fold), seed=int(seed),
               C=int(C), K=int(K), T=int(st["T"]), n_train=int(len(itr)),
               n_test=int(len(ite)), n_params=pcount,
               f1_clean=f1(Xte),
               state_hash=X2.state_hash(model),
               train_seconds=hist["train_seconds"],
               peak_rss_mb=L.peak_rss_mb(), perms={})

    # signature reference = SOURCE-TRAIN windows (canonical, unlabelled)
    sig_ref = channel_signature(Xtr, max_windows=5000) if infer_signature else None

    for fam in families:
        cells = []
        for ps in perm_seeds:
            rng = perm_rng(fam, ps, C)
            P = gen_perm(C, fam, rng)
            Xp = apply_perm(Xte, P)
            f1_perm = f1(Xp)
            Xr = restore(Xp, P)                       # oracle inverse
            assert np.array_equal(Xr, Xte), "oracle restore not exact"
            f1_oracle = f1(Xr)
            rec = None
            if infer_signature:
                Q = channel_signature(Xp, max_windows=5000)
                pred, _ = recover_perm(Q, sig_ref, norm=sig_norm)
                st_rec = recovery_stats(pred, P)
                Xi = np.empty_like(Xp)
                Xi[:, pred, :] = Xp                  # aligned input
                f1_inf = f1(Xi)
                rec = dict(f1_inferred=f1_inf, **st_rec,
                           inferred_P=pred.tolist())
            cells.append(dict(perm_seed=int(ps), P=P.tolist(),
                              f1_perm=f1_perm, f1_oracle=f1_oracle,
                              drop_pp=100.0 * (f1_perm - out["f1_clean"]),
                              oracle_gain_pp=100.0 * (f1_oracle - out["f1_clean"]),
                              recovered=rec))
        out["perms"][fam] = cells
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# =========================================================================== #
# Task-2 : signature separability (no training)
# =========================================================================== #
def signature_selfrecovery(X_ref, X_qry, P, norm="dim"):
    """Recover P from signatures: reference set X_ref canonical, query set X_qry
    already permuted by P (slot j holds channel P[j])."""
    R = channel_signature(X_ref)
    Q = channel_signature(X_qry)
    pred, D = recover_perm(Q, R, norm=norm)
    return pred, recovery_stats(pred, P), R, Q, D


def sig_discriminability(R, labels=None):
    """Per-dimension discriminating power: across-channel std of each signature
    dim (raw, i.e. in channel-std units for the amplitude dims).  A dim that is
    (near) constant across channels gets ~0 and ranks last."""
    R = np.asarray(R, np.float64)
    v = R.std(0)
    names = [f"{k}_mean" for k in _SIG_KEYS] + [f"{k}_std" for k in _SIG_KEYS]
    order = np.argsort(-v)
    return [dict(dim=names[i], name=names[i], spread=float(v[i])) for i in order]


def proto_distance(R_src, R_tgt, norm_self="dim"):
    """Distance between source and target per-channel prototype matrices
    (row i assumed to be the same physical identity).  Returns the (Cs,Ct)
    matrix after per-domain standardisation."""
    A = _norm_cols(np.asarray(R_src, np.float64)) if norm_self else np.asarray(R_src, np.float64)
    B = _norm_cols(np.asarray(R_tgt, np.float64)) if norm_self else np.asarray(R_tgt, np.float64)
    d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.sqrt(np.maximum(d, 0.0))
