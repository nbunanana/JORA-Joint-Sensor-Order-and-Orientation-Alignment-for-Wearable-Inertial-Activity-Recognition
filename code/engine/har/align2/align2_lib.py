"""align2_lib -- relational / topological channel-identity inference.

Goal: break the "channel identity" bottleneck of the align study (align_lib.py).
The align study matched per-channel *marginal* signatures with a flat Hungarian
assignment; it collapsed whenever two mount positions had similar marginals
(DSADS {torso, r_arm, l_arm}; Opportunity {rua,rla} / {lua,lla}).

Hypothesis under test
    The discriminative information is *between* channels: the inter-channel
    correlation / cross-correlation / coherence structure encodes the kinematic
    coupling of the body and is **permutation-covariant** (permuting channels
    permutes rows+cols of the structure matrix), hence usable for matching.

This module ONLY adds features + matching.  It reuses, unchanged,
    D:\\HU_PAPER\\har\\align\\align_lib.py   (permutation convention, G_exact search,
        marginal channel_signature, recovery_stats, distance_matrix)
    D:\\HU_PAPER\\har\\xdom\\xdom_lib.py     (store IO, per-channel z-score, folds)
    D:\\HU_PAPER\\har\\xdom2\\xdom2_lib.py   (model family + training)
    D:\\HU_PAPER\\har\\sym\\sym_lib.py       (build / all_matches)

LABEL-FREE DISCIPLINE
    Every function that estimates a permutation takes ONLY inputs X (windows) and
    never a label vector; `assert_no_labels` is called on the public entry points.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import time

import numpy as np
import torch

HAR = os.environ["JORA_HAR_CODE"]
for _p in (HAR, os.path.join(HAR, "align"), os.path.join(HAR, "xdom2"),
           os.path.join(HAR, "xdom"), os.path.join(HAR, "sym")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import xdom_lib as L             # noqa: E402
import xdom2_lib as X2           # noqa: E402
import sym_lib as S              # noqa: E402

FAMILIES = A.FAMILIES
N_FOLDS = A.N_FOLDS
CFG = dict(A.CFG)


def assert_no_labels(obj):
    """Guard: nothing resembling a label vector may enter identity inference."""
    assert not isinstance(obj, dict) or not (set(obj) & {"y", "labels", "lab",
                                                         "ytr", "yte"})


# =========================================================================== #
# window sampling (deterministic, mirrors align_lib.channel_signature)
# =========================================================================== #
def _sample(X, max_windows):
    X = np.asarray(X)
    n = X.shape[0]
    if max_windows and n > max_windows:
        sel = np.linspace(0, n - 1, int(max_windows)).astype(np.int64)
        return X[sel]
    return X


def _zwin(b):
    """b (b,C,T) float64 -> per-window per-channel z-scored."""
    b = b - b.mean(2, keepdims=True)
    sd = b.std(2, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return b / sd


# =========================================================================== #
# relational features (all permutation-covariant except the pooled node scalars)
# =========================================================================== #
def pearson_graph(X, max_windows=3000, chunk=400):
    """Mean *within-window* Pearson correlation matrix -> (C,C) float32."""
    Xs = _sample(X, max_windows)
    C = Xs.shape[1]
    T = Xs.shape[2]
    acc = np.zeros((C, C), np.float64)
    n = 0
    for i in range(0, Xs.shape[0], chunk):
        bn = _zwin(np.asarray(Xs[i:i + chunk], np.float64))
        acc += np.einsum("bct,bdt->cd", bn, bn)
        n += bn.shape[0]
        del bn
    return (acc / max(n * T, 1)).astype(np.float32)


def spearman_graph(X, max_windows=2000, chunk=200):
    """Mean within-window Spearman correlation -> (C,C) float32."""
    Xs = _sample(X, max_windows)
    C = Xs.shape[1]
    T = Xs.shape[2]
    acc = np.zeros((C, C), np.float64)
    n = 0
    for i in range(0, Xs.shape[0], chunk):
        b = np.asarray(Xs[i:i + chunk], np.float64)
        r = np.argsort(np.argsort(b, axis=2), axis=2).astype(np.float64)
        rn = r - r.mean(2, keepdims=True)
        acc += np.einsum("bct,bdt->cd", rn, rn)
        n += rn.shape[0]
        del b, r, rn
    denom = max(n, 1) * (T - 1) * T / 12.0     # var of ranks 0..T-1 = (T^2-1)/12
    return (acc / max(denom, 1e-9)).astype(np.float32)


def xcorr_graph(X, lags=8, max_windows=1500, chunk=200):
    """Within-window lagged correlation.

    Returns (corr_stack (2L+1,C,C), lag_best (C,C), peak (C,C)) where
    corr_stack[k] is the correlation at lag (k-L) (channel c leads channel d by
    `lag` samples), lag_best is the argmax lag and peak the max |corr|."""
    Xs = _sample(X, max_windows)
    C = Xs.shape[1]
    T = Xs.shape[2]
    Ls = list(range(-lags, lags + 1))
    acc = {l: np.zeros((C, C), np.float64) for l in Ls}
    n = 0
    for i in range(0, Xs.shape[0], chunk):
        bn = _zwin(np.asarray(Xs[i:i + chunk], np.float64))
        for l in Ls:
            if l >= 0:
                a, c = bn[:, :, :T - l], bn[:, :, l:]
            else:
                a, c = bn[:, :, -l:], bn[:, :, :T + l]
            acc[l] += np.einsum("bct,bdt->cd", a, c) / float(T - abs(l))
        n += bn.shape[0]
        del bn
    stack = np.stack([acc[l] / max(n, 1) for l in Ls], 0).astype(np.float32)
    ab = np.abs(stack)
    kbest = ab.argmax(0)
    lag_best = (kbest - lags).astype(np.float32)
    peak = np.take_along_axis(stack, kbest[None], 0)[0].astype(np.float32)
    return stack, lag_best, peak


def coherence_graph(X, bands=((0.0, 0.10), (0.10, 0.25), (0.25, 0.50)),
                    max_windows=1200, chunk=200):
    """Magnitude-squared coherence between channel pairs, averaged per band.

    Returns (C, C, n_bands) float32."""
    Xs = _sample(X, max_windows)
    C = Xs.shape[1]
    T = Xs.shape[2]
    F = np.fft.rfftfreq(T)
    nf = len(F)
    S = np.zeros((C, C, nf), np.complex128)
    n = 0
    for i in range(0, Xs.shape[0], chunk):
        b = np.asarray(Xs[i:i + chunk], np.float64)
        b = b - b.mean(2, keepdims=True)
        bf = np.fft.rfft(b, axis=2)                        # (b,C,nf)
        S += np.einsum("bcf,bdf->cdf", bf, np.conj(bf))
        n += bf.shape[0]
        del b, bf
    S /= max(n, 1)
    idx = np.arange(C)
    diag = np.real(S[idx, idx, :])                              # (C, nf)
    denom = np.sqrt(diag[:, None, :] * diag[None, :, :]) + 1e-12   # (C,C,nf)
    coh = np.abs(S) ** 2 / denom
    out = np.zeros((C, C, len(bands)), np.float32)
    for bi, (lo, hi) in enumerate(bands):
        m = (F >= lo) & (F < hi)
        if not m.any():
            m = np.zeros_like(F, bool)
            m[np.argmin(np.abs(F - 0.5 * (lo + hi)))] = True
        out[:, :, bi] = np.real(coh[:, :, m].mean(2))
    return out


def _corr_to_global(X, max_windows=3000, chunk=400):
    """corr(channel_j, mean-over-channels) per window, averaged -> (C,)."""
    Xs = _sample(X, max_windows)
    C = Xs.shape[1]
    acc = np.zeros(C, np.float64)
    n = 0
    for i in range(0, Xs.shape[0], chunk):
        b = np.asarray(Xs[i:i + chunk], np.float64)
        g = b.mean(1, keepdims=True)                        # (b,1,T) invariant
        bc = b - b.mean(2, keepdims=True)
        gc = g - g.mean(2, keepdims=True)
        num = np.einsum("bct,bkt->c", bc, gc)                        # (C,)
        nrm = np.sqrt((bc ** 2).sum(2)) * np.sqrt((gc ** 2).sum(2))  # (b,C)*(b,1)
        den = nrm.sum(0)                                             # (C,)
        acc += num / np.maximum(den, 1e-12)
        n += 1
        del b, g, bc, gc
    return (acc / max(n, 1)).astype(np.float32)


def node_rel_features(X, graph=None, msig=None, top_q=(0.25, 0.50, 0.75, 1.0),
                      max_windows=3000):
    """Permutation-covariant per-channel descriptors of the channel's position in
    the correlation graph.  Returns (C, 1+1+len(top_q)+1) float32:
        [degree (mean|corr|), corr-to-global-mean-signal,
         quantiles of the sorted |corr| profile (excluding self), dev-from-mean-sig]
    """
    if graph is None:
        graph = pearson_graph(X, max_windows=max_windows)
    if msig is None:
        msig = A.channel_signature(X, max_windows=min(max_windows, 5000))
    C = graph.shape[0]
    ag = np.abs(np.asarray(graph, np.float64)).copy()
    np.fill_diagonal(ag, np.nan)
    deg = np.nanmean(ag, 1)
    prof = np.sort(np.nan_to_num(ag, nan=0.0), axis=1)[:, :-1]     # drop self (now 0)
    qs = np.quantile(prof, top_q, axis=1).T                        # (C,len(top_q))
    cg = _corr_to_global(X, max_windows=max_windows)[:, None]
    mu = np.asarray(msig, np.float64).mean(0, keepdims=True)
    dev = np.linalg.norm(np.asarray(msig, np.float64) - mu, axis=1)[:, None]
    return np.concatenate([deg[:, None], cg, qs, dev], 1).astype(np.float32)


def relation_features(X, max_windows=3000, with_spearman=True, with_xcorr=True,
                      with_coh=True, lags=8):
    """Bundle of relational features for a window set (label-free)."""
    out = {}
    t0 = time.time()
    out["pearson"] = pearson_graph(X, max_windows=max_windows)
    out["msig"] = A.channel_signature(X, max_windows=min(max_windows, 5000))
    out["node_rel"] = node_rel_features(X, graph=out["pearson"],
                                        msig=out["msig"],
                                        max_windows=max_windows)
    if with_spearman:
        out["spearman"] = spearman_graph(X, max_windows=min(max_windows, 2000))
    if with_xcorr:
        st, lagb, peak = xcorr_graph(X, lags=lags,
                                     max_windows=min(max_windows, 1500))
        out["xcorr_stack"] = st
        out["xcorr_lag"] = lagb
        out["xcorr_peak"] = peak
    if with_coh:
        out["coh"] = coherence_graph(X, max_windows=min(max_windows, 1200))
    out["seconds"] = time.time() - t0
    return out


# =========================================================================== #
# cost construction
# =========================================================================== #
def node_features(F, use_node_rel=True):
    """Concatenate the marginal signature with the relational node descriptor."""
    if use_node_rel and "node_rel" in F:
        return np.concatenate([F["msig"], F["node_rel"]], 1).astype(np.float32)
    return np.asarray(F["msig"], np.float32)


def node_cost(Qnode, Rnode, norm="dim"):
    """cost[j,i] = distance(target slot j, source identity i)."""
    return A.distance_matrix(Qnode, Rnode, norm=norm)


def graph_dissim(G, signed=True, power=1.0):
    """Correlation graph -> dissimilarity matrix in [0,1]."""
    G = np.asarray(G, np.float64)
    if signed:
        D = 1.0 - G                     # anti-correlated -> 2 (then clipped)
    else:
        D = 1.0 - np.abs(G)
    D = np.clip(D, 0.0, None)
    D = D / max(D.max(), 1e-12)
    return (D ** power).astype(np.float64)


# =========================================================================== #
# Gromov-Wasserstein (entropic, Sinkhorn-based conditional gradient)
# =========================================================================== #
def _logsumexp(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def sinkhorn_log(cost, a, b, eps, n_iter=150):
    C1, C2 = cost.shape
    f = np.zeros(C1, np.float64)
    g = np.zeros(C2, np.float64)
    la = np.log(np.maximum(a, 1e-300))
    lb = np.log(np.maximum(b, 1e-300))
    for _ in range(n_iter):
        f = eps * la - eps * _logsumexp((g[None, :] - cost) / eps, 1)
        g = eps * lb - eps * _logsumexp((f[:, None] - cost) / eps, 0)
    return np.exp((f[:, None] + g[None, :] - cost) / eps)


def _gw_grad(Ds, Dt, T):
    """Gradient of the GW square-loss  L(T)=sum (Ds[i,k]-Dt[j,l])^2 T[i,j]T[k,l]
    w.r.t. T[i,j]  (Ds: (Cs,Cs) source, Dt: (Ct,Ct) target, T: (Cs,Ct))."""
    f1 = Ds ** 2
    f2 = Dt ** 2
    tw1 = T.sum(1)                                  # (Cs,)
    tw2 = T.sum(0)                                  # (Ct,)
    return 2.0 * ((f1 @ tw1)[:, None] + (f2 @ tw2)[None, :]
                  - 2.0 * (Ds @ T @ Dt.T))


def fgw_matching(Fs_node, Ft_node, Ds, Dt, alpha=0.5, eps=0.05, n_outer=60,
                 n_inner=120, normalize=True):
    """Entropic fused Gromov-Wasserstein.

    alpha=0 -> pure node matching; alpha=1 -> pure structural (GW) matching.
    Returns (T (Cs,Ct) coupling, loss history)."""
    Cs = Ds.shape[0]
    Ct = Dt.shape[0]
    a = np.full(Cs, 1.0 / Cs)
    b = np.full(Ct, 1.0 / Ct)
    if Ft_node is not None and Fs_node is not None:
        M = A.distance_matrix(Ft_node, Fs_node, norm=("dim" if normalize else "none"))
        M = (M / max(M.max(), 1e-12)) ** 2
    else:
        M = np.zeros((Ct, Cs))
    T = np.outer(b, a)                              # note T[j,i] target x source
    hist = []
    for _ in range(n_outer):
        if alpha > 0:
            # T is (Ct,Cs); GW term with Dt (target) as "first" argument
            gw = _gw_grad(Dt, Ds, T)
            gw = gw / max(np.abs(gw).max(), 1e-12)
        else:
            gw = 0.0
        cost = (1.0 - alpha) * M + alpha * gw
        T = sinkhorn_log(cost, b, a, eps, n_inner)
        hist.append(float(np.sum((cost) * T)))
    return T, hist


def hungarian(cost):
    return A.hungarian_assign(cost)


def round_coupling(T):
    """Soft coupling (target x source) -> hard permutation pred[j]."""
    return hungarian(-np.asarray(T))


# =========================================================================== #
# algorithm 6 : EM / iterative correspondence refinement
# =========================================================================== #
def em_cost(M0, Ds, Dt, pred, w_struct=1.0, w_node=1.0):
    """Re-price the node cost using the correspondence `pred`: for every target
    node, express its distance profile in source order (via pred) and compare it
    to each source node's own distance profile."""
    Ct, Cs = M0.shape
    M0n = M0 / max(M0.max(), 1e-12)
    inv = np.empty(Cs, np.int64)
    inv[pred] = np.arange(Ct)
    tp = Dt[:, inv]                                        # (Ct, Cs) source-order
    sc = np.sqrt(np.maximum((tp[:, None, :] - Ds[None, :, :]) ** 2, 0).sum(2))
    sc = sc / max(sc.max(), 1e-12)
    return w_node * M0n + w_struct * sc


def em_align(M0, Ds, Dt, n_iter=6, w_struct=1.0, w_node=1.0, verbose=False):
    """Alternate: (E) infer correspondence pi; (M) re-express each target node's
    distance profile in source order using pi and re-price the node cost.

    After a good initial correspondence, the *order-aligned* neighbourhood profile
    of a target node strongly disambiguates it from nodes with similar marginals.
    M0: (Ct,Cs) initial node cost; Ds/Dt dissimilarity graphs.  Returns pred (Ct,)."""
    Ct, Cs = M0.shape
    cost = M0 / max(M0.max(), 1e-12)
    pred = hungarian(cost)
    hist = [pred.copy()]
    for _ in range(n_iter):
        cost = em_cost(M0, Ds, Dt, pred, w_struct, w_node)
        pred = hungarian(cost)
        hist.append(pred.copy())
    return pred, hist


# =========================================================================== #
# wrapper: recover a permutation from two window sets (label-free)
# =========================================================================== #
def build_proto(feat):
    return feat


def recover_perm_relational(Qfeat, Rfeat, algo="flat_node", M=None, norm="dim",
                            alpha=0.5, eps=0.05, n_outer=60, returns="pred"):
    """Estimate P (slot j holds original channel P[j]) from relational features.

    algo in {flat_node, gexact_node, gw, joint, flat_msig, gexact_msig}
    All are label-free: they see only the two feature bundles.
    """
    assert_no_labels(Qfeat)
    assert_no_labels(Rfeat)
    Qn = node_features(Qfeat)
    Rn = node_features(Rfeat)
    if algo in ("flat_msig", "gexact_msig"):
        Qn, Rn = np.asarray(Qfeat["msig"], np.float32), np.asarray(Rfeat["msig"], np.float32)
    C = Qn.shape[0]
    M = int(M if M is not None else C // 3)

    if algo in ("flat_node", "flat_msig"):
        cost = node_cost(Qn, Rn, norm=norm)
        return hungarian(cost), cost

    if algo in ("gexact_node", "gexact_msig"):
        cost = node_cost(Qn, Rn, norm=norm)
        best = A.gexact_search(cost, M)
        pred = A.gexact_to_pred(M, best[1], best[2])
        return pred, cost

    if algo == "gw":
        Ds = graph_dissim(Rfeat["pearson"])
        Dt = graph_dissim(Qfeat["pearson"])
        T, _ = fgw_matching(None, None, Ds, Dt, alpha=1.0, eps=eps, n_outer=n_outer)
        return round_coupling(T), -T

    if algo == "joint":
        Ds = graph_dissim(Rfeat["pearson"])
        Dt = graph_dissim(Qfeat["pearson"])
        T, _ = fgw_matching(Rn, Qn, Ds, Dt, alpha=alpha, eps=eps, n_outer=n_outer)
        return round_coupling(T), -T

    if algo == "em":
        cost = node_cost(Qn, Rn, norm=norm)
        Ds = graph_dissim(Rfeat["pearson"])
        Dt = graph_dissim(Qfeat["pearson"])
        pred, _ = em_align(cost, Ds, Dt, n_iter=6)
        return pred, cost

    raise KeyError(algo)


ALGOS = ["flat_msig", "flat_node", "gexact_node", "gw", "joint", "em", "enc_flat"]


# =========================================================================== #
# algorithm 5 : model self-learned per-channel embedding as signature
# =========================================================================== #
def encoder_signature(model, X, max_windows=3000, chunk=512):
    """Per-channel embedding of a *shared* encoder applied to every channel.

    The encoder is channel-sharing, so the embedding of a channel depends only on
    that channel's signal -> it is a learned signature.  Because it uses the
    SOURCE-trained encoder on BOTH domains, it is well defined cross-domain
    (target model unavailable) and self-consistent.
    """
    import torch
    Xs = _sample(X, max_windows)
    if hasattr(model, "enc"):
        enc = model.enc
    else:
        raise ValueError("model has no `.enc` shared encoder")
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, Xs.shape[0], chunk):
            xb = torch.from_numpy(np.ascontiguousarray(Xs[i:i + chunk])).to(L.DEVICE)
            B, C, T = xb.shape
            z = enc(xb.reshape(B * C, 1, T)).reshape(B, C, -1, T)   # (B,C,h,T)
            outs.append(torch.cat([z.mean(-1), z.std(-1, unbiased=False)], -1)
                        .float().cpu().numpy())                     # (B,C,2h)
    E = np.concatenate(outs, 0)                                     # (n,C,2h)
    return np.concatenate([E.mean(0), E.std(0)], axis=1).astype(np.float32)   # (C,4h)


def recover_perm_enc(Qemb, Remb, algo="enc_flat", M=None, norm="dim"):
    assert_no_labels(Qemb) if isinstance(Qemb, dict) else None
    cost = A.distance_matrix(Qemb, Remb, norm=norm)
    if algo == "enc_flat":
        return hungarian(cost), cost
    if algo == "enc_gexact":
        M = int(M if M is not None else cost.shape[0] // 3)
        best = A.gexact_search(cost, M)
        return A.gexact_to_pred(M, best[1], best[2]), cost
    raise KeyError(algo)


# =========================================================================== #
# unified inference over the six algorithms (label-free)
# =========================================================================== #
# 1 flat Hungarian (marginal only)      2 flat Hungarian (relational node feats)
# 3 G_exact constrained (relational)    4 Gromov-Wasserstein on the corr graph
# 5 joint node+graph FGW + G_exact      6 EM / iterative correspondence
def infer_all(Qf, Rf, alpha=0.75, model=None, Rraw=None, Qraw=None, M=None,
              eps=0.05, n_outer=60):
    """Run every algorithm and return {name: pred}.  All inputs are feature
    bundles / window arrays; no labels are involved."""
    C = np.asarray(Qf["msig"]).shape[0]
    M = int(M if M is not None else C // 3)
    Rn = node_features(Rf)
    Qn = node_features(Qf)
    out = {}
    cost_m = node_cost(np.asarray(Qf["msig"]), np.asarray(Rf["msig"]), "dim")
    out["a1_flat_msig"] = hungarian(cost_m)
    cost_n = node_cost(Qn, Rn, "dim")
    out["a2_flat_node"] = hungarian(cost_n)
    out["a2_gexact_node"] = A.gexact_to_pred(M, *A.gexact_search(cost_n, M)[1:])
    Ds = graph_dissim(Rf["pearson"])
    Dt = graph_dissim(Qf["pearson"])
    T, _ = fgw_matching(Rn, Qn, Ds, Dt, alpha=1.0, eps=eps, n_outer=n_outer)
    out["a3_gw"] = round_coupling(T)
    Tj, _ = fgw_matching(Rn, Qn, Ds, Dt, alpha=alpha, eps=eps, n_outer=n_outer)
    out["a5_joint"] = round_coupling(Tj)
    gw = _gw_grad(Dt, Ds, Tj)
    gw = gw / max(np.abs(gw).max(), 1e-12)
    cost_j = ((1 - alpha) * (cost_n / max(cost_n.max(), 1e-12))
              + alpha * gw)
    out["a5_joint_gexact"] = A.gexact_to_pred(M, *A.gexact_search(cost_j, M)[1:])
    # alpha-robustness variant (structure-dominant); no extra tuning, fixed a priori
    if abs(alpha - 0.90) > 1e-9:
        T9, _ = fgw_matching(Rn, Qn, Ds, Dt, alpha=0.90, eps=eps, n_outer=n_outer)
        gw9 = _gw_grad(Dt, Ds, T9)
        gw9 = gw9 / max(np.abs(gw9).max(), 1e-12)
        cost9 = 0.10 * (cost_n / max(cost_n.max(), 1e-12)) + 0.90 * gw9
        out["a5_joint_gexact_a90"] = A.gexact_to_pred(M, *A.gexact_search(cost9, M)[1:])
    out["a6_em"] = em_align(cost_n, Ds, Dt, n_iter=6)[0]
    out["a6_em_gexact"] = A.gexact_to_pred(
        M, *A.gexact_search(em_cost(cost_n, Ds, Dt, out["a6_em"]), M)[1:])
    if model is not None and Rraw is not None and Qraw is not None:
        Re = encoder_signature(model, Rraw)
        Qe = encoder_signature(model, Qraw)
        ce = A.distance_matrix(Qe, Re, norm="dim")
        out["a4_enc_flat"] = hungarian(ce)
        out["a4_enc_gexact"] = A.gexact_to_pred(M, *A.gexact_search(ce, M)[1:])
    out["_extra"] = dict(cost_joint=cost_j, T_joint=Tj)
    return out


# =========================================================================== #
# downstream: canonical-train / permuted-test, four arms + inferred arm
# =========================================================================== #
def run_align2_once(name, model_name, fold, seed, perm_seeds=(1, 2),
                    families=None, cfg=None, cmax=None, n_folds=None,
                    alpha=0.75, algo="a5_joint_gexact", use_encoder="a4"):
    """Mirror of align_lib.run_align_once but with relational inference.

        clean (A-equivalent for concat) / perm (B) / oracle (C) / inferred (D)
    and, in addition, the F1 of every inference algorithm (for the comparison
    table) plus a partial-recovery ("alignment tax") probe."""
    families = families or FAMILIES
    cfg = dict(cfg or CFG)
    n_folds = int(n_folds or N_FOLDS)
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
    L._seed_all(seed)
    model = S.build(model_name, K, st["T"], match)
    pcount = L.n_params(model)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg)

    def f1(X):
        return float(L.macro_f1_n(yte, L.predict_logits(model, X).argmax(1), K))

    out = dict(dataset=name, model=model_name, fold=int(fold), seed=int(seed),
               C=int(C), K=int(K), T=int(st["T"]), n_train=int(len(itr)),
               n_test=int(len(ite)), n_params=pcount, alpha=float(alpha),
               f1_clean=f1(Xte), state_hash=X2.state_hash(model),
               train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
               perms={})

    Rf = relation_features(Xtr)
    Re = (encoder_signature(model, Xtr) if model_name in ("concat", "setenc")
          else None)
    for fam in families:
        cells = []
        for ps in perm_seeds:
            P = A.gen_perm(C, fam, A.perm_rng(fam, ps, C))
            Xp = A.apply_perm(Xte, P)
            f1_perm = f1(Xp)
            Xr = A.restore(Xp, P)
            assert np.array_equal(Xr, Xte), "oracle restore not exact"
            f1_oracle = f1(Xr)
            Qf = relation_features(Xp)
            preds = infer_all(Qf, Rf, alpha=alpha, M=C // 3,
                              model=(model if Re is not None else None),
                              Rraw=Xtr, Qraw=Xp)
            preds.pop("_extra", None)
            rec = {}
            for an, pred in preds.items():
                xi = np.empty_like(Xp)
                xi[:, pred, :] = Xp
                rec[an] = dict(**A.recovery_stats(pred, P),
                               f1_inferred=f1(xi), pred=pred.tolist())
            cells.append(dict(perm_seed=int(ps), P=P.tolist(), f1_perm=f1_perm,
                              f1_oracle=f1_oracle,
                              drop_pp=100.0 * (f1_perm - out["f1_clean"]),
                              oracle_gain_pp=100.0 * (f1_oracle - out["f1_clean"]),
                              algos=rec))
        out["perms"][fam] = cells
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
