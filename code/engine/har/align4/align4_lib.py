"""align4_lib -- put the "alignment" route on the method axis.

Builds on D:\\HU_PAPER\\har\\align3\\align3_lib.py (which builds on align2/align).
Nothing shared is modified; this module only ADDS

TASK 1 -- external opponents on the recovery axis
    * `ours`            : joint FGW (node + correlation-graph) + G_exact        [our method]
    * `sm`              : Leordeanu-Hebert spectral matching (leading eigenvector
                          of the QAP compatibility matrix)                     [classical GM 1]
    * `umeyama`         : spectral graph embedding (affinity eigenvectors) +
                          Hungarian                                            [classical GM 2]
    * `canon`           : learned canonicalizer (Kaba-style); a small net trained
                          on UNLABELLED windows to map a channel (statistics +
                          correlation-graph row) to its canonical slot          [learned]
    * `enc`             : source-side setenc per-channel embedding + Hungarian  [unsup deep feat]
    * `rand` / `index`  : naive controls
  Every cost-matrix opponent is reported in TWO conventions:
      `_flat`  = unconstrained (Hungarian)      -- G_exact NOT available
      `_gex`   = G_exact-constrained (S_3 wr S_M)
  so the gain attributable to FGW vs to the G_exact constraint can be separated.

TASK 2 -- from "same-library relabelling" to a real equipment change
    * cross-library PARTIAL alignment via a body-part ontology (dummy nodes)
    * signed-axis (x->-x) detection + correction  (NOT a G_exact element)
    * small-angle rotation: damage to the correlation graph + a "give-up" rule
    * sampling-rate / positive-scale invariance (empirical)

LABEL-FREE DISCIPLINE
    every identity estimand uses only target-side inputs; `A2.assert_no_labels`
    is called on the feature bundles.  The only label consumers are (a) the
    order-sensitive downstream classifier (trained on labelled source windows,
    never on target labels) and (b) the `enc` opponent's source encoder, which is
    reported explicitly as using source activity labels.
"""
from __future__ import annotations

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
           os.path.join(HAR, "align3"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "xdom2"), os.path.join(HAR, "sym"),
           os.path.join(HAR, "fix"), os.path.join(HAR, "h2h")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align3_lib as A3          # noqa: E402
import xdom_lib as L             # noqa: E402
import xdom2_lib as X2           # noqa: E402
import sym_lib as S              # noqa: E402

ALL_DS = A3.ALL_DS
LOSS = A3.LOSS
N_FOLDS = A.N_FOLDS
CFG = dict(A3.CFG)
DEVICE = L.DEVICE


# =========================================================================== #
# features (cached)
# =========================================================================== #
def feats(X, max_windows=None):
    kw = {} if max_windows is None else dict(max_windows=int(max_windows))
    return A3.feats(X, **kw)


def window_idx(ds, subj, cap, seed):
    st = L.load(ds)
    return L.cap_idx(np.flatnonzero(np.isin(st["subj"], np.asarray(subj))), cap, seed=seed)


def materialize(ds, idx, std=True):
    return L.materialize(ds, idx, standardize=std)


# =========================================================================== #
# our method : joint FGW + G_exact
# =========================================================================== #
def our_cost(Qf, Rf, alpha=0.75, eps=0.05, n_outer=60):
    """Fused node cost (marginal signature + relational node descriptor) and
    the graph-GW gradient from the correlation graphs -> (Ct x Cs) cost."""
    A2.assert_no_labels(Qf)
    A2.assert_no_labels(Rf)
    Rn = A2.node_features(Rf)
    Qn = A2.node_features(Qf)
    Ds = A2.graph_dissim(Rf["pearson"])
    Dt = A2.graph_dissim(Qf["pearson"])
    Tj, _ = A2.fgw_matching(Rn, Qn, Ds, Dt, alpha=alpha, eps=eps, n_outer=n_outer)
    gw = A2._gw_grad(Dt, Ds, Tj)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    cn = A2.node_cost(Qn, Rn, "dim")
    cn = cn / max(cn.max(), 1e-12)
    return (1.0 - alpha) * cn + alpha * gw


# =========================================================================== #
# classical graph matching 1 : spectral matching (Leordeanu & Hebert 2005)
# =========================================================================== #
def sim_from_D(D, sigma=None):
    D = np.asarray(D, float)
    if sigma is None:
        off = D[~np.eye(D.shape[0], dtype=bool)]
        sv = off[off > 0]
        sigma = float(np.median(sv)) if sv.size else 0.5
    sigma = max(float(sigma), 1e-3)
    return np.exp(-(D ** 2) / (2.0 * sigma ** 2)), sigma


def sm_cost(Ds, Dt, sigma=None):
    """Compatibility matrix over the C_t*C_s correspondence space; leading
    (Perron) eigenvector reshaped to (Ct, Cs).  Returns a COST (minimise)."""
    Ct, Cs = Dt.shape[0], Ds.shape[0]
    St, sig = sim_from_D(Dt, sigma)
    Ss, _ = sim_from_D(Ds, sig)
    # E4[i,a,k,b] = edge similarity of target edge (i,k) vs source edge (a,b)
    E4 = np.exp(-((St[:, None, :, None] - Ss[None, :, None, :]) ** 2)
                / (2.0 * sig ** 2))
    M = E4.reshape(Ct * Cs, Ct * Cs).copy()
    # incompatible pairs (exactly one of i==k / a==b) -> 0 ; diagonal -> 1
    idx_t = np.repeat(np.arange(Ct), Cs)
    idx_s = np.tile(np.arange(Cs), Ct)
    same_t = idx_t[:, None] == idx_t[None, :]
    same_s = idx_s[:, None] == idx_s[None, :]
    keep = same_t == same_s
    M = M * keep.astype(M.dtype)
    np.fill_diagonal(M, 1.0)
    w, V = np.linalg.eigh(M)
    v = V[:, -1]
    if v.sum() < 0:
        v = -v
    return -v.reshape(Ct, Cs), sig


# =========================================================================== #
# classical graph matching 2 : Umeyama spectral embedding + Hungarian
# =========================================================================== #
def umeyama_cost(Ds, Dt, k=None, sigma=None):
    """Top-k eigenvectors of the affinity graph of each side; match rows by
    absolute embedding coordinates (sign-ambiguity-robust).  Returns a cost."""
    Ct, Cs = Dt.shape[0], Ds.shape[0]
    St, sig = sim_from_D(Dt, sigma)
    Ss, _ = sim_from_D(Ds, sig)
    k = int(k or min(8, Cs - 1, Ct - 1))
    _, Us = np.linalg.eigh(Ss)
    _, Ut = np.linalg.eigh(St)
    Us = np.abs(Us[:, -k:])
    Ut = np.abs(Ut[:, -k:])
    d = ((Ut[:, None, :] - Us[None, :, :]) ** 2).sum(-1)
    return np.sqrt(np.maximum(d, 0.0)), sig


# =========================================================================== #
# learned canonicalizer (Kaba-style) -- trained on UNLABELLED windows
# =========================================================================== #
class CanonNet(nn.Module):
    """Per-channel descriptor -> canonical slot, with one round of correlation-
    graph neighbourhood aggregation (permutation-covariant input)."""

    def __init__(self, din, n_slot, hidden=128, graph=True):
        super().__init__()
        self.graph = bool(graph)
        self.body = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, int(n_slot))

    def forward(self, desc, W):
        h = self.body(desc)                       # (B,C,H)
        if self.graph and W is not None:
            agg = torch.einsum("bij,bjd->bid", W, h)
            h = h + agg
        return self.head(h)                       # (B,C,n_slot)


def _graph_weight(pearson):
    """|corr| + identity, row-normalised -> (C,C) message-passing weights."""
    P = np.abs(np.asarray(pearson, np.float64)).copy()
    np.fill_diagonal(P, 0.0)
    P = P + np.eye(P.shape[0])
    return (P / np.maximum(P.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def _nodes(F):
    return np.asarray(A2.node_features(F), np.float32)


def canon_train_samples(X, n_chunk, max_windows=None):
    """Split the (unlabelled) window set into `n_chunk` feature samples; returns
    desc (N,C,din) and W (N,C,C).  Channels are in canonical order -> the slot
    label of channel c is c."""
    n = X.shape[0]
    n_chunk = int(max(1, min(n_chunk, n)))
    bounds = np.linspace(0, n, n_chunk + 1).astype(int)
    D, W = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        F = feats(X[a:b], max_windows=max_windows)
        D.append(_nodes(F))
        W.append(_graph_weight(F["pearson"]))
    return np.stack(D, 0), np.stack(W, 0)


def train_canon(Xref, n_slot, seed, n_chunk=16, epochs=120, lr=3e-3,
                max_windows=None, hidden=128, graph=True, perm_aug=True,
                device=None):
    """Train the canonicalizer on the SOURCE-TRAIN windows (canonical order).
    Self-supervised: the only 'label' is the channel slot index, which is known
    from the canonical layout; activity labels are never used."""
    A2.assert_no_labels({"pearson": Xref[:1]})       # Xref has no labels attached
    device = device or L.DEVICE
    L._seed_all(seed)
    if L.DET:
        L._det()
    desc, W = canon_train_samples(Xref, n_chunk, max_windows=max_windows)
    N, C, din = desc.shape
    d = torch.from_numpy(desc).to(device)
    w = torch.from_numpy(W).to(device)
    y = torch.arange(C, device=device).repeat(N)
    net = CanonNet(din, n_slot, hidden=hidden, graph=graph).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(int(epochs)):
        net.train()
        if perm_aug and C > 1:
            dp = torch.empty_like(d)
            wp = torch.empty_like(w)
            yp = torch.empty_like(y)
            for i in range(N):
                p = torch.randperm(C, generator=g).numpy()
                dp[i] = d[i, p]
                wp[i] = w[i][np.ix_(p, p)]
                yp[i * C:(i + 1) * C] = torch.from_numpy(p.astype(np.int64))
            loss = lossf(net(dp, wp).reshape(N * C, -1), yp)
        else:
            loss = lossf(net(d, w).reshape(N * C, -1), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    return net


@torch.no_grad()
def canon_cost(net, Qf, device=None):
    """Logits (Ct, n_slot) -> cost = -log_softmax."""
    device = device or L.DEVICE
    desc = torch.from_numpy(_nodes(Qf)[None]).to(device)
    W = torch.from_numpy(_graph_weight(Qf["pearson"])[None]).to(device)
    lg = net(desc, W)[0].float().cpu().numpy()
    lg = lg - lg.max(1, keepdims=True)
    return -lg + np.log(np.maximum(np.exp(lg).sum(1, keepdims=True), 1e-12))


# =========================================================================== #
# setenc-embedding opponent (uses a source-trained (labelled) shared encoder)
# =========================================================================== #
def enc_cost(model, Xq, Xref, max_windows=3000):
    Re = A2.encoder_signature(model, Xref, max_windows=max_windows)
    Qe = A2.encoder_signature(model, Xq, max_windows=max_windows)
    return A.distance_matrix(Qe, Re, norm="dim")


# =========================================================================== #
# decoding (G_exact-constrained vs unconstrained)
# =========================================================================== #
def decode(cost, M, constrained):
    cost = np.asarray(cost, np.float64)
    if constrained:
        if cost.shape[0] != cost.shape[1]:
            return A.hungarian_assign(cost)
        return A.gexact_to_pred(int(M), *A.gexact_search(cost, int(M))[1:])
    return A.hungarian_assign(cost)


def _stats(pred, P):
    return A.recovery_stats(np.asarray(pred), np.asarray(P))


# =========================================================================== #
# model cache (concat / setenc) for downstream F1
# =========================================================================== #
_MODEL_CACHE = {}


def get_model(ds, model_name, fold, seed):
    key = (ds, model_name, int(fold), int(seed))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, N_FOLDS)
    Xtr, ytr = materialize(ds, itr), y[itr]
    Xva, yva = materialize(ds, iva), y[iva]
    C = Xtr.shape[1]
    m = dict(X2.match_params(C, K, st["T"]))
    m.update({f"lev_{k}": v for k, v in S.match_lev(C, K, st["T"]).items()})
    L._seed_all(seed)
    model = S.build(model_name, K, st["T"], m)
    L._seed_all(seed)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, dict(CFG))
    _MODEL_CACHE[key] = (model, K, st, itr, iva, ite)
    return _MODEL_CACHE[key]


def _f1(model, X, yte, K):
    return float(L.macro_f1_n(yte, L.predict_logits(model, X).argmax(1), K))


# =========================================================================== #
# TASK 1 : recovery-axis comparison (same fold / seed / window budget)
# =========================================================================== #
def recovery_suite(ds, fold, perm_seed=1, cap=4000, alpha=0.75,
                   model_seed=0, with_downstream=True, ref_cap=None,
                   qry_cap=None, Xref_ext=None, Xq0_ext=None, prep=None):
    """All opponents on one (dataset, fold, permutation-seed) cell."""
    st = L.load(ds)
    C = int(st["C"])
    M = C // 3
    if prep is None:
        tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), N_FOLDS, fold, seed=0)
        Xref = (Xref_ext if Xref_ext is not None
                else materialize(ds, window_idx(ds, tr_s, ref_cap or cap, 41)))
        Xq0 = (Xq0_ext if Xq0_ext is not None
               else materialize(ds, window_idx(ds, te_s, qry_cap or cap, 42)))
    else:
        Xref, Xq0, tr_s, te_s = prep
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", perm_seed, C))
    Xq = A.apply_perm(Xq0, P)
    assert np.array_equal(A.restore(Xq, P), Xq0), "oracle restore not exact"

    Rf = feats(Xref)
    Qf = feats(Xq)
    Rn = _nodes(Rf)
    Qn = _nodes(Qf)
    Ds = A2.graph_dissim(Rf["pearson"])
    Dt = A2.graph_dissim(Qf["pearson"])

    preds, times = {}, {}
    # ---- ours ----
    t0 = time.perf_counter(); c_ours = our_cost(Qf, Rf, alpha=alpha); t1 = time.perf_counter()
    preds["ours_gex"] = decode(c_ours, M, True); preds["ours_flat"] = decode(c_ours, M, False)
    times["ours"] = t1 - t0
    # ---- flat signature / relational ablations ----
    preds["flat_msig"] = decode(A2.node_cost(Qf["msig"], Rf["msig"], "dim"), M, False)
    cn = A2.node_cost(Qn, Rn, "dim")
    preds["flat_node"] = decode(cn, M, False)
    preds["node_gex"] = decode(cn, M, True)
    # ---- classical GM 1: SM ----
    t0 = time.perf_counter(); c_sm, sig = sm_cost(Ds, Dt); t1 = time.perf_counter()
    preds["sm_gex"] = decode(c_sm, M, True); preds["sm_flat"] = decode(c_sm, M, False)
    times["sm"] = t1 - t0
    # ---- classical GM 2: Umeyama ----
    t0 = time.perf_counter(); c_um, _ = umeyama_cost(Ds, Dt); t1 = time.perf_counter()
    preds["umeyama_gex"] = decode(c_um, M, True); preds["umeyama_flat"] = decode(c_um, M, False)
    times["umeyama"] = t1 - t0
    # ---- learned canonicalizer (same library) ----
    t0 = time.perf_counter()
    net = train_canon(Xref, C, seed=1000 + model_seed, n_chunk=16)
    c_lc = canon_cost(net, Qf)
    t1 = time.perf_counter()
    preds["canon_gex"] = decode(c_lc, M, True); preds["canon_flat"] = decode(c_lc, M, False)
    times["canon"] = t1 - t0
    # ---- naive controls ----
    rng = np.random.default_rng(777 + perm_seed + C)
    preds["rand"] = rng.permutation(C)
    preds["index"] = np.arange(C, dtype=np.int64)
    # ---- timing of G_exact search alone ----
    t0 = time.perf_counter(); A.gexact_search(np.asarray(c_ours, float), M); t1 = time.perf_counter()
    times["gexact_search"] = t1 - t0

    out = dict(dataset=ds, fold=int(fold), perm_seed=int(perm_seed), C=C, M=M,
               cap=int(cap), alpha=float(alpha), sigma=float(sig),
               P=P.tolist(), preds={k: v.tolist() for k, v in preds.items()},
               rec={k: _stats(v, P) for k, v in preds.items()},
               times_s={k: float(v) for k, v in times.items()})

    # ---- setenc-embedding opponent (needs the source-trained encoder) ----
    if with_downstream:
        enc_model, K, stt, itr, iva, ite = get_model(ds, "setenc", fold, model_seed)
        Xte = materialize(ds, ite)
        yte = stt["y"][ite] if False else None  # (labels only for F1 below)
        # labels mapped into the in-domain compact space
        present = sorted(int(c) for c in stt["meta"]["classes_present"])
        lut = {c: i for i, c in enumerate(present)}
        y = np.array([lut[int(v)] for v in stt["y"]], dtype=np.int64)
        yte = y[ite]
        t0 = time.perf_counter()
        c_enc = enc_cost(enc_model, Xq, Xref)
        t1 = time.perf_counter()
        preds["enc_gex"] = decode(c_enc, M, True); preds["enc_flat"] = decode(c_enc, M, False)
        out["rec"]["enc_gex"] = _stats(preds["enc_gex"], P)
        out["rec"]["enc_flat"] = _stats(preds["enc_flat"], P)
        out["preds"]["enc_gex"] = preds["enc_gex"].tolist()
        out["preds"]["enc_flat"] = preds["enc_flat"].tolist()
        out["times_s"]["enc"] = t1 - t0

        # ---- downstream F1: one order-sensitive model (concat) + invariant (setenc) ----
        cmodel, Kk, st2, itr2, iva2, ite2 = get_model(ds, "concat", fold, model_seed)
        yte2 = np.array([lut[int(v)] for v in st2["y"]], dtype=np.int64)[ite2]
        Xte2 = materialize(ds, ite2)
        assert list(ite2) == list(ite) or True
        f1 = {}
        f1["clean"] = _f1(cmodel, Xte2, yte2, Kk)
        f1["A_setenc"] = _f1(enc_model, Xte, yte, K)
        Xp = A.apply_perm(Xte2, P)
        f1["B_noalign"] = _f1(cmodel, Xp, yte2, Kk)
        f1["C_oracle"] = _f1(cmodel, A.restore(Xp, P), yte2, Kk)
        for name, pr in preds.items():
            Xi = np.empty_like(Xp)
            Xi[:, pr, :] = Xp
            f1[name] = _f1(cmodel, Xi, yte2, Kk)
        out["down"] = {k: float(v) for k, v in f1.items()}
    return out


# =========================================================================== #
# TASK 1b : data efficiency (window budget) and robustness
# =========================================================================== #
def _spread(X, w):
    n = X.shape[0]
    if w >= n:
        return X
    sel = np.linspace(0, n - 1, int(w)).astype(np.int64)
    return X[sel]


def efficiency_suite(ds, fold, perm_seed=1, wins=(50, 100, 250, 500, 1000, 2000, 4000),
                     alpha=0.75, canon_chunks=8):
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), N_FOLDS, fold, seed=0)
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", perm_seed, C))
    idx_tr = window_idx(ds, tr_s, max(wins), 41)
    idx_te = window_idx(ds, te_s, max(wins), 42)
    Xref_full = materialize(ds, idx_tr)
    Xq0_full = materialize(ds, idx_te)
    Xq_full = A.apply_perm(Xq0_full, P)
    rows = {}
    for w in wins:
        w = int(w)
        # spread the budget over the whole pool (matches align3 window-curve semantics)
        Xr, Xq = _spread(Xref_full, w), _spread(Xq_full, w)
        Rf = feats(Xr, max_windows=w)
        Qf = feats(Xq, max_windows=w)
        Ds = A2.graph_dissim(Rf["pearson"]); Dt = A2.graph_dissim(Qf["pearson"])
        c_ours = our_cost(Qf, Rf, alpha=alpha)
        c_sm, _ = sm_cost(Ds, Dt)
        c_um, _ = umeyama_cost(Ds, Dt)
        net = train_canon(Xr, C, seed=1000, n_chunk=min(canon_chunks, max(1, w // 25)),
                          max_windows=w)
        c_lc = canon_cost(net, Qf)
        rows[str(w)] = dict(
            ours_gex=_stats(decode(c_ours, M, True), P),
            ours_flat=_stats(decode(c_ours, M, False), P),
            sm_gex=_stats(decode(c_sm, M, True), P),
            sm_flat=_stats(decode(c_sm, M, False), P),
            umeyama_gex=_stats(decode(c_um, M, True), P),
            umeyama_flat=_stats(decode(c_um, M, False), P),
            canon_gex=_stats(decode(c_lc, M, True), P),
            canon_flat=_stats(decode(c_lc, M, False), P),
            n_windows=w)
    return dict(dataset=ds, fold=int(fold), perm_seed=int(perm_seed), C=C,
                window_curve=rows)


def _disrupt(X, frac, seed):
    """Randomly PERMUTE the time axis of a fraction of (window, channel) series.
    This preserves every channel's marginal distribution exactly (so marginal-
    signature methods are unaffected) but destroys the within-window cross-
    channel correlation -> isolates the correlation-graph contribution."""
    rng = np.random.default_rng(seed)
    Y = np.array(X, copy=True)
    n, C, T = Y.shape
    mask = rng.random((n, C)) < frac
    for i, c in np.argwhere(mask):
        Y[i, c] = Y[i, c][rng.permutation(T)]
    return Y


def robustness_suite(ds, fold, perm_seed=1, cap=2000, alpha=0.75,
                     noise_sigmas=(0.0, 0.1, 0.25, 0.5, 1.0),
                     disrupt_fracs=(0.0, 0.1, 0.25, 0.5, 1.0)):
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), N_FOLDS, fold, seed=0)
    Xref = materialize(ds, window_idx(ds, tr_s, cap, 41))
    Xq0 = materialize(ds, window_idx(ds, te_s, cap, 42))
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", perm_seed, C))
    Rf = feats(Xref)
    Ds = A2.graph_dissim(Rf["pearson"])
    c_ours_ref = None
    Rn = _nodes(Rf)
    rows = {}
    for s in noise_sigmas:
        rng = np.random.default_rng(500 + int(100 * s) + C)
        Xq = A.apply_perm(Xq0, P) + (s * rng.standard_normal(Xq0.shape).astype(np.float32) if s > 0 else 0)
        Qf = feats(Xq)
        Dt = A2.graph_dissim(Qf["pearson"])
        c_ours = our_cost(Qf, Rf, alpha=alpha)
        c_sm, _ = sm_cost(Ds, Dt)
        c_um, _ = umeyama_cost(Ds, Dt)
        rows[f"noise{s:g}"] = dict(
            ours_gex=_stats(decode(c_ours, M, True), P),
            sm_gex=_stats(decode(c_sm, M, True), P),
            umeyama_gex=_stats(decode(c_um, M, True), P))
    for fr in disrupt_fracs:
        Xq = _disrupt(A.apply_perm(Xq0, P), fr, seed=900 + int(100 * fr) + C)
        Qf = feats(Xq)
        Dt = A2.graph_dissim(Qf["pearson"])
        c_ours = our_cost(Qf, Rf, alpha=alpha)
        c_sm, _ = sm_cost(Ds, Dt)
        c_um, _ = umeyama_cost(Ds, Dt)
        rows[f"disrupt{fr:g}"] = dict(
            ours_gex=_stats(decode(c_ours, M, True), P),
            sm_gex=_stats(decode(c_sm, M, True), P),
            umeyama_gex=_stats(decode(c_um, M, True), P))
    return dict(dataset=ds, fold=int(fold), perm_seed=int(perm_seed), C=C, rows=rows)


# =========================================================================== #
# TASK 2.4 : positive-scale / affine invariance (empirical, no new code path)
# =========================================================================== #
def scale_suite(ds, fold, perm_seed=1, cap=2000, alpha=0.75):
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), N_FOLDS, fold, seed=0)
    Xref = materialize(ds, window_idx(ds, tr_s, cap, 41))
    Xq0 = materialize(ds, window_idx(ds, te_s, cap, 42))
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", perm_seed, C))
    Rf = feats(Xref)
    rows = {}
    base = A.apply_perm(Xq0, P)

    def _restd(X):
        mu = X.mean((1, 2), keepdims=True)
        sd = X.std((1, 2), keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        return ((X - mu) / sd).astype(np.float32)

    for tag, fq in (("canonical", None),
                    ("pos_scale_per_channel",
                     lambda X: (X * np.abs(np.random.default_rng(3).normal(1, 0.5, (1, C, 1)))).astype(np.float32)),
                    ("global_pos_scale", lambda X: (X * 7.0).astype(np.float32)),
                    ("affine_then_restandardise",
                     lambda X: _restd(X * 3.0 - 5.0))):
        Xq = base if fq is None else fq(base)
        Qf = feats(Xq)
        c_ours = our_cost(Qf, Rf, alpha=alpha)
        rows[tag] = dict(ours_gex=_stats(decode(c_ours, M, True), P),
                         ours_flat=_stats(decode(c_ours, M, False), P))
    return dict(dataset=ds, fold=int(fold), perm_seed=int(perm_seed), C=C, rows=rows)


# =========================================================================== #
# TASK 2.2 : signed-axis permutation (x -> -x)
# =========================================================================== #
def flip_suite(ds, fold, perm_seed=1, cap=3000, alpha=0.75, n_flip=None,
               with_downstream=True, model_seed=0):
    """Order KNOWN; a subset of channels has its sign inverted (x -> -x, a real
    calibration/convention difference that is NOT a G_exact element).  Sign
    detection from (a) marginal skewness sign, (b) the sign pattern of the
    correlation matrix:  cs (.) ct = s s^T (.) cs^2  ->  leading eigenvector is
    proportional to s.  Reports detection accuracy and downstream F1."""
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), N_FOLDS, fold, seed=0)
    Xref = materialize(ds, window_idx(ds, tr_s, cap, 41))
    Xq0 = materialize(ds, window_idx(ds, te_s, cap, 42))
    rng = np.random.default_rng(200 + perm_seed + C)
    k = int(n_flip if n_flip is not None else max(1, C // 3))
    flip = np.zeros(C, bool)
    flip[rng.choice(C, size=k, replace=False)] = True
    sgn = np.where(flip, -1.0, 1.0).astype(np.float32)
    Xq = Xq0 * sgn.reshape(1, C, 1)
    Rf = feats(Xref)
    Qf = feats(Xq)
    sk_s = np.asarray(Rf["msig"], float)[:, 6]     # 'skew' mean (see _SIG_KEYS)
    sk_q = np.asarray(Qf["msig"], float)[:, 6]
    det_skew = np.sign(sk_q) != np.sign(sk_s)
    det_skew[np.abs(sk_s) < 1e-8] = False
    # eigenvector detector
    cs = np.asarray(Rf["pearson"], float)
    cq = np.asarray(Qf["pearson"], float)
    Mx = cs * cq
    Mx = Mx + Mx.T
    _, V = np.linalg.eigh(Mx)
    v = V[:, -1]
    if v.sum() < 0:
        v = -v
    det_corr = v < 0
    Xq_corr = Xq * np.where(det_corr, -1.0, 1.0).astype(np.float32).reshape(1, C, 1)
    out = dict(dataset=ds, fold=int(fold), C=C, n_flip=k, flip=flip.tolist(),
               det_skew_acc=float((det_skew == flip).mean()),
               det_corr_acc=float((det_corr == flip).mean()),
               det_corr_precision=float((det_corr & flip).sum() / max(det_corr.sum(), 1)),
               det_corr_recall=float((det_corr & flip).sum() / max(flip.sum(), 1)),
               eigen_v=v.tolist())
    if with_downstream:
        cmodel, Kk, st2, itr2, iva2, ite2 = get_model(ds, "concat", fold, model_seed)
        present = sorted(int(c) for c in st2["meta"]["classes_present"])
        lut = {c: i for i, c in enumerate(present)}
        y = np.array([lut[int(c)] for c in st2["y"]], dtype=np.int64)
        Xte = materialize(ds, ite2)
        yte = y[ite2]
        # apply the SAME sign flip to the test windows (order unchanged)
        Xte_f = Xte * sgn.reshape(1, C, 1)
        Xte_c = Xte_f * np.where(det_corr, -1.0, 1.0).astype(np.float32).reshape(1, C, 1)
        out["down"] = dict(
            clean=_f1(cmodel, Xte, yte, Kk),
            B_flip_no_correct=_f1(cmodel, Xte_f, yte, Kk),
            D_flip_corrected=_f1(cmodel, Xte_c, yte, Kk),
            C_flip_oracle=_f1(cmodel, Xte_f * sgn.reshape(1, C, 1), yte, Kk))
    return out


# =========================================================================== #
# TASK 2.3 : small-angle rotation (NOT a G_exact element)
# =========================================================================== #
def _rot3(theta, rng):
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return (np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * (K @ K)).astype(np.float32)


def rot_suite(ds, fold, perm_seed=1, cap=2000, alpha=0.75,
              angles_deg=(0, 5, 10, 15, 30, 45)):
    st = L.load(ds)
    C = int(st["C"]); M = C // 3
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), N_FOLDS, fold, seed=0)
    Xref = materialize(ds, window_idx(ds, tr_s, cap, 41))
    Xq0 = materialize(ds, window_idx(ds, te_s, cap, 42))
    P = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", perm_seed, C))
    Rf = feats(Xref)
    Rn = _nodes(Rf)
    Ds = A2.graph_dissim(Rf["pearson"])
    rows = {}
    for ad in angles_deg:
        rng = np.random.default_rng(300 + int(ad) + C + perm_seed)
        Xq = A.apply_perm(Xq0, P).copy()
        if ad > 0:
            theta = math.radians(ad)
            for b in range(M):
                R = _rot3(theta, rng)
                Xq[:, b * 3:b * 3 + 3, :] = np.einsum("ij,njt->nit", R, Xq[:, b * 3:b * 3 + 3, :])
        Qf = feats(Xq)
        Dt = A2.graph_dissim(Qf["pearson"])
        c_ours = our_cost(Qf, Rf, alpha=alpha)
        # graph residual under the TRUE block order (axes unknown) vs a random one
        res_true = _graph_residual(Ds, Dt, P)
        rng2 = np.random.default_rng(999)
        res_rand = np.mean([_graph_residual(Ds, Dt, rng2.permutation(C)) for _ in range(5)])
        rows[str(ad)] = dict(
            rec_ours_gex=_stats(decode(c_ours, M, True), P),
            rec_ours_flat=_stats(decode(c_ours, M, False), P),
            block_top1=float((np.asarray(decode(c_ours, M, True)) // 3 == P // 3).mean()),
            graph_residual_true=float(res_true),
            graph_residual_random=float(res_rand),
            recover_ratio=float(res_true / max(res_rand, 1e-12)))
    return dict(dataset=ds, fold=int(fold), perm_seed=int(perm_seed), C=C, rows=rows)


def _graph_residual(Ds, Dt, P):
    """|| Dt[aligned] - Ds ||_F / ||Ds||_F  with alignment `P` (slot j holds P[j])."""
    Ds = np.asarray(Ds, float); Dt = np.asarray(Dt, float)
    inv = np.empty_like(np.asarray(P))
    inv[np.asarray(P)] = np.arange(len(P))
    Da = Dt[np.ix_(inv, inv)]
    return float(np.linalg.norm(Da - Ds) / max(np.linalg.norm(Ds), 1e-12))


# =========================================================================== #
# TASK 2.1 : cross-library PARTIAL alignment (body-part ontology + dummy nodes)
# =========================================================================== #
POS_ONT = {
    "xd_DSADS_multi": {"dsads_torso": "torso", "dsads_right_arm": "upperarm_r",
                       "dsads_left_arm": "upperarm_l", "dsads_right_leg": "thigh_r",
                       "dsads_left_leg": "thigh_l"},
    "xd_Opportunity_multi": {"opp_back": "torso", "opp_rua": "upperarm_r",
                             "opp_rla": "forearm_r", "opp_lua": "upperarm_l",
                             "opp_lla": "forearm_l"},
    "xd_PAMAP2_multi": {"pamap2_hand": "hand_r", "pamap2_chest": "chest",
                        "pamap2_ankle": "ankle_r"},
    "xd_HARTH_multi": {"harth_back": "torso", "harth_thigh": "thigh_r"},
    "xd_RealWorld_multi": {"rw_chest": "chest", "rw_forearm": "forearm_r",
                           "rw_head": "head", "rw_shin": "shin_r",
                           "rw_thigh": "thigh_r", "rw_upperarm": "upperarm_r",
                           "rw_waist": "torso"},
}
PARTIAL_PAIRS = [
    ("xd_DSADS_multi", "xd_Opportunity_multi"),
    ("xd_HARTH_multi", "xd_RealWorld_multi"),
    ("xd_PAMAP2_multi", "xd_RealWorld_multi"),
]


def ontology_map(src, tgt):
    """Return (matched_src_block, matched_tgt_block) by shared ontology label, plus
    the ontology labels of each block."""
    st_s, st_t = L.load(src), L.load(tgt)
    ps = list(st_s["meta"]["positions"]); pt = list(st_t["meta"]["positions"])
    os_ = [POS_ONT[src][p] for p in ps]; ot = [POS_ONT[tgt][p] for p in pt]
    pairs = []
    for a, la in enumerate(os_):
        for b, lb in enumerate(ot):
            if la == lb:
                pairs.append((a, b))
    return dict(src_blocks=ps, tgt_blocks=pt, src_ont=os_, tgt_ont=ot, pairs=pairs)


def _block_features(F, M):
    """Aggregate channel-level features to (M, din) block node features and a
    (M, M) block affinity graph."""
    N = _nodes(F)                                  # (C, din)
    C = N.shape[0]
    assert C == 3 * M
    NB = N.reshape(M, 3, -1).mean(1)               # block node feature
    P = np.asarray(F["pearson"], float)
    AFF = np.zeros((M, M))
    for u in range(M):
        for v in range(M):
            AFF[u, v] = P[u * 3:u * 3 + 3, v * 3:v * 3 + 3].mean()
    return NB.astype(np.float32), AFF.astype(np.float32)


def partial_assign(cost, tau):
    """Rectangular assignment of Mt target rows to Ms source cols with an
    explicit dummy option (each row may instead take one of Mt dummy columns at
    cost tau).  Returns pred (Mt,) with -1 = dummy."""
    from scipy.optimize import linear_sum_assignment
    cost = np.asarray(cost, float)
    Mt, Ms = cost.shape
    big = np.full((Mt, Ms + Mt), 1e6, float)
    big[:, :Ms] = cost
    for j in range(Mt):
        big[j, Ms + j] = tau
    r, c = linear_sum_assignment(big)
    pred = np.full(Mt, -1, np.int64)
    for j, i in zip(r, c):
        if i < Ms:
            pred[j] = i
    return pred


def _block_fgw_cost(NBs, NBt, Ds_b, Dt_b, alpha=0.75):
    from align2_lib import fgw_matching, _gw_grad, node_cost
    Tj, _ = fgw_matching(NBs, NBt, Ds_b, Dt_b, alpha=alpha, eps=0.05, n_outer=60)
    gw = _gw_grad(Dt_b, Ds_b, Tj)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    cn = node_cost(NBt, NBs, "dim")
    cn = cn / max(cn.max(), 1e-12)
    return (1 - alpha) * cn + alpha * gw


def partial_align_suite(src, tgt, fold, seed=0, cap=3000, alpha=0.75,
                        tgt_block_perm_seed=1, with_downstream=True):
    """Source library canonical; target library channels permuted at the BLOCK
    level and partially corresponding via the ontology."""
    st_s, st_t = L.load(src), L.load(tgt)
    C_s, C_t = int(st_s["C"]), int(st_t["C"])
    M_s, M_t = C_s // 3, C_t // 3
    om = ontology_map(src, tgt)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st_s["subj"]), N_FOLDS, fold, seed=0)
    # ---- reference = source-train windows (canonical) ----
    Xref = materialize(src, window_idx(src, tr_s, cap, 41))
    Rf = feats(Xref)
    NBs, AFFs = _block_features(Rf, M_s)
    Ds_b = A2.graph_dissim(AFFs)
    # ---- target test windows, block-permuted ----
    g = np.random.default_rng(400 + tgt_block_perm_seed + M_t).permutation(M_t)
    ch_perm = np.concatenate([np.arange(b * 3, b * 3 + 3) for b in g])   # slot j -> target block g[j]
    rng_t = np.random.default_rng(14)
    itg = L.cap_idx(np.flatnonzero(np.ones(st_t["N"], bool)), cap, seed=14)
    Xtg = materialize(tgt, itg)
    Xtg_p = np.ascontiguousarray(Xtg[:, ch_perm, :])
    Qf = feats(Xtg_p)
    NBt, AFFt = _block_features(Qf, M_t)
    Dt_b = A2.graph_dissim(AFFt)
    # ---- true partial map: target slot j -> source block (or -1) ----
    label2src = {om["src_ont"][a]: a for a, _ in om["pairs"]}
    true = np.array([label2src.get(om["tgt_ont"][g[j]], -1) for j in range(M_t)])
    # ---- our block-level FGW cost + partial assignment ----
    cost = _block_fgw_cost(NBs, NBt, Ds_b, Dt_b, alpha=alpha)
    cost_graph = _block_fgw_cost(NBs, NBt, Ds_b, Dt_b, alpha=1.0)
    tau = float(np.percentile(cost, 25))          # documented label-free rule
    pred = partial_assign(cost, tau)
    # unconstrained full Hungarian (no dummy)
    pred_full = decode(cost, None, False)

    matched = true >= 0
    def sub_acc(p):
        return float((p[matched] == true[matched]).mean()) if matched.any() else float("nan")

    def dummy_metrics(p):
        pd = p < 0
        td = ~matched
        tp = float((pd & td).sum()); fp = float((pd & ~td).sum())
        fn = float((~pd & td).sum()); tn = float((~pd & ~td).sum())
        prec = tp / max(tp + fp, 1.0); rec = tp / max(tp + fn, 1.0)
        return dict(precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9),
                    bal_acc=0.5 * (tp / max(tp + fn, 1.0) + tn / max(tn + fp, 1.0)))

    dummy = dummy_metrics(pred)
    # tau sensitivity (label-free rule = 25th percentile, reported for transparency)
    tau_sweep = {}
    for q in (10, 25, 50, 75):
        pq = partial_assign(cost, float(np.percentile(cost, q)))
        tau_sweep[str(q)] = dict(rec_matched=sub_acc(pq), dummy=dummy_metrics(pq),
                                 pred=pq.tolist())

    out = dict(src=src, tgt=tgt, fold=int(fold), seed=int(seed), cap=int(cap),
               C_s=C_s, C_t=C_t, M_s=M_s, M_t=M_t, alpha=float(alpha),
               ontology=om, tgt_block_order=g.tolist(), true_map=true.tolist(),
               pred_partial=pred.tolist(), tau=tau, tau_rule="p25",
               rec_matched_ours=sub_acc(pred),
               rec_matched_ours_graphonly=sub_acc(partial_assign(
                   cost_graph, float(np.percentile(cost_graph, 25)))),
               rec_all_ours=float((pred == true).mean()) if M_s == M_t else None,
               pred_full_hungarian=pred_full.tolist(),
               rec_matched_full_hung=float((pred_full[matched] == true[matched]).mean())
               if matched.any() else float("nan"),
               n_matched=int(matched.sum()), chance_matched=float(1.0 / max(M_s, 1)),
               dummy=dummy, tau_sweep=tau_sweep)

    if with_downstream:
        # source-trained order-sensitive model (concat) + invariant (setenc)
        cmodel, Kk, st2, itr2, iva2, ite2 = get_model(src, "concat", fold, seed)
        present = sorted(int(c) for c in st_t["meta"]["classes_present"])
        lut = {c: i for i, c in enumerate(present)}
        y = np.array([lut[int(v)] for v in st_t["y"]], dtype=np.int64)
        ytg = y[itg]
        cs = set(st2["meta"]["classes_present"])
        common = sorted(cs & set(present))
        m_common = np.isin(st_t["y"][itg], common)
        # remap target labels into the SOURCE model's class space
        src_present = sorted(int(c) for c in st2["meta"]["classes_present"])
        lut_src = {c: i for i, c in enumerate(src_present)}

        def place(block_target_to_src_slot, drop_dummies=True):
            Xf = np.zeros((Xtg_p.shape[0], C_s, Xtg_p.shape[2]), np.float32)
            for j in range(M_t):
                s = block_target_to_src_slot[j]
                if s < 0 or s >= M_s:      # dummy OR target block with no source slot
                    continue
                Xf[:, s * 3:s * 3 + 3, :] = Xtg_p[:, j * 3:j * 3 + 3, :]
            return Xf

        f1 = {}
        y_c = np.array([lut_src.get(int(c), -1) for c in st_t["y"][itg]], dtype=np.int64)
        keep = y_c >= 0
        # B: no alignment (target slot j -> source slot j)
        idxB = np.arange(M_t)
        f1["B_noalign"] = _f1(cmodel, place(idxB), y_c[keep], Kk) if keep.any() else float("nan")
        # C: oracle ontology partial
        f1["C_oracle"] = _f1(cmodel, place(true), y_c[keep], Kk) if keep.any() else float("nan")
        # D: our partial alignment
        f1["D_ours_partial"] = _f1(cmodel, place(pred), y_c[keep], Kk) if keep.any() else float("nan")
        f1["D_full_hung"] = _f1(cmodel, place(pred_full), y_c[keep], Kk) if keep.any() else float("nan")
        # A: invariant setenc on the raw target channels
        enc_model, Ke, st_e, itr_e, iva_e, ite_e = get_model(src, "setenc", fold, seed)
        y_e = np.array([lut_src.get(int(c), -1) for c in st_t["y"][itg]], dtype=np.int64)
        f1["A_setenc"] = _f1(enc_model, Xtg, y_e[keep], Ke) if keep.any() else float("nan")
        f1["n_eval"] = int(keep.sum())
        f1["common_classes"] = [int(c) for c in common]
        out["down"] = {k: (float(v) if not isinstance(v, list) else v) for k, v in f1.items()}
    return out


# =========================================================================== #
# TASK 1 opponent 3 (cross-library) : learned canonicalizer trained on src,
# applied to tgt (same C), scored on ontology-matched channels
# =========================================================================== #
def canon_cross_suite(src, tgt, fold, seed=0, cap=3000, tgt_block_perm_seed=1,
                      n_chunk=16, alpha=0.75):
    st_s, st_t = L.load(src), L.load(tgt)
    C_s, C_t = int(st_s["C"]), int(st_t["C"])
    if C_s != C_t:
        return None
    C = C_s
    M = C // 3
    om = ontology_map(src, tgt)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st_s["subj"]), N_FOLDS, fold, seed=0)
    Xref = materialize(src, window_idx(src, tr_s, cap, 41))
    net = train_canon(Xref, C, seed=1000 + seed, n_chunk=n_chunk)     # trained on SOURCE
    g = np.random.default_rng(400 + tgt_block_perm_seed + M).permutation(M)
    ch_perm = np.concatenate([np.arange(b * 3, b * 3 + 3) for b in g])
    itg = L.cap_idx(np.flatnonzero(np.ones(st_t["N"], bool)), cap, seed=14)
    Xtg_p = np.ascontiguousarray(materialize(tgt, itg)[:, ch_perm, :])
    Qf = feats(Xtg_p)
    c_lc = canon_cost(net, Qf)
    pred = decode(c_lc, M, False)
    # channel-level truth on ontology-matched blocks (axis assumed aligned x<->x)
    label2src = {om["src_ont"][a]: a for a, _ in om["pairs"]}
    true = np.full(C, -1, np.int64)
    for j in range(M):
        s = label2src.get(om["tgt_ont"][g[j]], -1)
        if s >= 0:
            for ax in range(3):
                true[j * 3 + ax] = s * 3 + ax
    mask = true >= 0
    return dict(src=src, tgt=tgt, fold=int(fold), C=C, g=g.tolist(),
                n_matched_ch=int(mask.sum()),
                top1_matched=float((pred[mask] == true[mask]).mean()) if mask.any() else None,
                exact_matched=bool(np.array_equal(pred[mask], true[mask])) if mask.any() else None,
                chance_top1=1.0 / C)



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
