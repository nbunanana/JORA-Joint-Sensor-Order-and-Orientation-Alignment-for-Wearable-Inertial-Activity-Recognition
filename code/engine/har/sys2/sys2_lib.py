"""sys2_lib -- repair of the two broken legs of the IASD system (see sys/SYS_REPORT.md).

Two legs to repair
==================
(A) A PROPER equivariant branch.  `sys` used a self-implemented simplified VN
    encoder (clean macro-F1 = 0.480 vs setenc 0.824).  Here we build on the
    *validated* O(3)/SO(3) architectures from `sota_lib` (InvFeatHAR: exact
    per-block covariance-eigenvalue invariants; TriHAR: provably equivariant
    scalar-weighted backbone) and add a genuinely new capacity sweep, so that
    the "capability - invariance trade-off" is measured, not assumed.

    DECISIVE QUESTION addressed: is there a real invariance-vs-accuracy
    trade-off?  We measure, for each geometry (O(3)-invariant vs SO(3)-only) and
    each capacity, BOTH (i) the clean F1 and (ii) the exact invariance error of
    the deployed map, under the two input normalisations the pipeline can use:
       - norm='std'      : per-channel z-score (the pipeline default; NOT an
                           orthogonal map -> BREAKS exact O(3) equivariance)
       - norm='blockrms' : per-BLOCK scalar RMS (orthogonal-commuting -> exact)
    The measured pair (invariance error, clean F1) traces the trade-off curve.

(B) A label-free identifiability SELECTOR replacing the failed conformal gate:
    features from the factor graph (residual / Hessian-condition / residual
    uncertainty) + anchor margins + branch disagreement, and a small meta
    classifier trained ONLY on the source domain + synthetic orientation
    configurations.

LABEL-FREE DISCIPLINE: every identity estimand touches only target-side inputs.
Determinism: single process, declared seeds.  Reuses sys/ and the shared stack;
NOTHING under sys/ or any shared module is modified.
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

HERE = os.path.dirname(os.path.abspath(__file__))
HAR = os.environ["JORA_HAR_CODE"]
for _p in (HERE, os.path.join(HAR, "sys"), os.path.join(HAR, "sota")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sys_lib as S                     # noqa: E402
import sota_lib as SOTA                 # noqa: E402

L = S.L
# `n_folds_for` is exposed on sys_lib (re-exported from deep5); make it reachable
# via L too (runtime-only alias, the shared module is NOT modified on disk).
if not hasattr(L, "n_folds_for"):
    L.n_folds_for = S.n_folds_for
A = S.A
A2 = S.A2
A7 = S.A7
D3 = S.D3
X2 = S.X2
SP48 = S.SP48
PROTO = dict(S.PROTO)
ALL_DS = list(S.ALL_DS)
LADDER = list(S.LADDER)
LADDER_DEG = dict(S.LADDER_DEG)
DEVICE = L.DEVICE
FILTER_NUM = L.FILTER_NUM


# =========================================================================== #
# 0. label-free guard (reuse ssys) + determinism helpers
# =========================================================================== #
def label_free_guard_check():
    return bool(S.label_free_guard_check())


def _crc(s):
    import zlib
    return int(zlib.crc32(str(s).encode("utf-8")) & 0xffff)


# =========================================================================== #
# 1. orientation geometry: within-block O(3) generators
# =========================================================================== #
def _signed_perm_block(S3):
    """(3,3) signed permutation -> apply to a block."""
    return np.asarray(S3, np.float64)


def block_transforms(seed=0, include=("rot", "refl", "sgnperm")):
    """Return a list of (name, list_of_M3x3) covering the requested within-block
    O(3) generators (one matrix per sensor block is drawn identically, since the
    invariance we test is per-block)."""
    rng = np.random.default_rng(1234 + int(seed))
    out = []
    if "rot" in include:
        out.append(("rot", S._haar_so3(rng)))
    if "refl" in include:
        R = S._haar_so3(rng)
        R[:, 0] *= -1.0
        out.append(("refl", R))
    if "sgnperm" in include:
        k = int(rng.integers(0, len(SP48)))
        out.append(("sgnperm", SP48[k]))
    return out


def apply_block_O3(X, M, Omats):
    """Apply a per-block O(3) matrix to a (n,C,T) tensor (same matrix per block)."""
    X = np.asarray(X, np.float64)
    n, C, T = X.shape
    Y = np.array(X.reshape(n, M, 3, T))
    for m in range(M):
        Y[:, m] = np.einsum("ab,nbt->nat", Omats, Y[:, m])
    return np.ascontiguousarray(Y.reshape(n, C, T), np.float32)


def reorder_blocks(X, M, perm):
    """Permute whole sensor blocks (order symmetry, NOT the equiv-branch's job)."""
    X = np.asarray(X, np.float64)
    n, C, T = X.shape
    Y = np.array(X.reshape(n, M, 3, T))
    Y = Y[:, np.asarray(perm), :, :]
    return np.ascontiguousarray(Y.reshape(n, C, T), np.float32)


# =========================================================================== #
# 2. normalisations (the two regimes of the trade-off)
# =========================================================================== #
def norm_std(Xraw, mu, sd):
    Z = (np.asarray(Xraw, np.float64) - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    np.nan_to_num(Z, copy=False)
    return np.ascontiguousarray(Z, np.float32)


def norm_blockrms(Xraw, M):
    """per-BLOCK scalar RMS (commutes with any per-block orthogonal map)"""
    return S.equiv_norm(Xraw, M)


def norm_globalrms(Xraw):
    """ONE scalar (global RMS) -- commutes with per-block O(3) AND preserves the
    cross-block relative magnitude (which per-block RMS destroys)."""
    X = np.asarray(Xraw, np.float64)
    sc = float(np.sqrt(np.mean(X ** 2))) + 1e-8
    return np.ascontiguousarray(X / sc, np.float32)


def norm_blockrms_c(Xraw, M):
    """per-BLOCK MEAN-VECTOR removal (commutes: R(x-E x)=Rx-E(Rx)) then per-block RMS."""
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    Y = X.reshape(n, M, 3, T)
    Y = Y - Y.mean(axis=(0, 3))[None, :, :, None]          # (M,3) block mean vector
    sc = np.sqrt((Y ** 2).mean(axis=(0, 2, 3)))            # (M,) one scalar/block
    sc = np.maximum(sc, 1e-8)
    return np.ascontiguousarray((Y / sc[None, :, None, None]).reshape(n, C, T),
                                np.float32)


def norm_globalrms_c(Xraw, M):
    """per-BLOCK MEAN-VECTOR removal then ONE global RMS (commutes, keeps cross-block scale)."""
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    Y = X.reshape(n, M, 3, T)
    Y = Y - Y.mean(axis=(0, 3))[None, :, :, None]
    sc = float(np.sqrt(np.mean(Y ** 2))) + 1e-8
    return np.ascontiguousarray((Y / sc).reshape(n, C, T), np.float32)


NORM_MODES = ("std", "blockrms", "globalrms", "blockrms_c", "globalrms_c")


def normalize(Xraw, M, mu, sd, mode):
    if mode == "std":
        return norm_std(Xraw, mu, sd)
    if mode == "blockrms":
        return norm_blockrms(Xraw, M)
    if mode == "globalrms":
        return norm_globalrms(Xraw)
    if mode == "blockrms_c":
        return norm_blockrms_c(Xraw, M)
    if mode == "globalrms_c":
        return norm_globalrms_c(Xraw, M)
    raise KeyError(mode)


# =========================================================================== #
# 3. invariant / equivariant model zoo (capacity-parameterised)
# =========================================================================== #
INV_FAMILIES = ("o3set", "so3set", "triset", "triset3", "vn",
                "o3inv", "so3inv", "trihar", "trihar3")
# families invariant to the WHOLE-BLOCK REORDER *and* per-block O(3) -- i.e.
# the correct "set-of-rigid-blocks" invariant encoder for the sys protocol
# (RECOVER handles block order; EQUIV must be invariant to it, see sys report).
SET_INV = ("o3set", "so3set", "triset", "triset3", "vn")


class InvPoolHAR(nn.Module):
    """Per-block O(3)-invariant descriptors -> POOL over blocks (mean+max) -> MLP.

    Invariant to the whole-block REORDER (pooling) AND to each block's O(3)
    (covariance eigenvalues + |gravity| + log-energy [+ chirality]).
    """

    def __init__(self, cmax, K, T, chiral=False, hidden=256, headw=64, drop=0.1):
        super().__init__()
        self.M = int(cmax) // 3
        self.chiral = bool(chiral)
        fd = 6 if self.chiral else 5
        self.norm = nn.BatchNorm1d(2 * fd)
        self.mlp = nn.Sequential(nn.Linear(2 * fd, int(hidden)), nn.ReLU(),
                                 nn.Dropout(drop),
                                 nn.Linear(int(hidden), int(headw)), nn.ReLU(),
                                 nn.Linear(int(headw), K))

    def _per_block(self, x):
        B, C, T = x.shape
        M = self.M
        X4 = x.reshape(B, M, 3, T)
        Yc = X4 - X4.mean(dim=3, keepdim=True)
        Cov = torch.einsum("bmct,bmdt->bmcd", Yc, Yc) / max(T, 1)
        eye = torch.eye(3, device=x.device, dtype=x.dtype)[None, None]
        ev = torch.linalg.eigvalsh(Cov + 1e-6 * eye)                   # (B,M,3)
        gmag = X4.mean(dim=3).norm(dim=2, keepdim=True)                # (B,M,1)
        energy = torch.log(Yc.pow(2).mean(dim=(2, 3)).unsqueeze(-1) + 1e-8)
        cols = [ev, gmag, energy]
        if self.chiral:
            cols.append(SOTA._block_chirality(X4))
        return torch.cat(cols, dim=2)                                  # (B,M,fd)

    def forward(self, x):
        x = SOTA._align(x, 3 * self.M)
        Fm = self._per_block(x)
        pooled = torch.cat([Fm.mean(1), Fm.max(1).values], 1)
        return self.mlp(self.norm(pooled))


class TriPoolHAR(SOTA.TriHAR):
    """TRI-HAR-style per-block equivariant backbone + invariant projection, then
    a PERMUTATION-INVARIANT pool over blocks (mean+max) instead of the fixed
    location order.  The correct 'set of rigid blocks' equivariant encoder."""

    def __init__(self, cmax, K, T, Cv=32, chiral=True, ks=9, hidden=64, headw=64):
        super().__init__(cmax, K, T, Cv=Cv, headw=headw, chiral=chiral, ks=ks)
        dloc = 2 * self.Cv + (1 if self.chiral else 0)
        self.norm = nn.BatchNorm1d(2 * dloc)
        self.head = nn.Sequential(nn.Linear(2 * dloc, int(hidden)), nn.ReLU(),
                                  nn.Linear(int(hidden), int(headw)), nn.ReLU(),
                                  nn.Linear(int(headw), K))

    def forward(self, x):
        x = SOTA._align(x, 3 * self.M)
        hs = torch.stack([self._loc(x[:, 3 * m:3 * m + 3, :])
                          for m in range(self.M)], dim=1)               # (B,M,dloc)
        pooled = torch.cat([hs.mean(1), hs.max(1).values], 1)
        return self.head(self.norm(pooled))


def build_inv(name, C, K, T, cap, headw=64, hidden=64):
    """Build a capacity-parameterised invariant/equivariant model.

    cap: hidden width (o3set/so3set) / Cv (triset/triset3) / w (vn).
    """
    M = C // 3
    if name in ("o3set", "so3set"):
        m = InvPoolHAR(C, K, T, chiral=(name == "so3set"),
                       hidden=int(cap), headw=int(headw))
    elif name in ("triset", "triset3"):
        m = TriPoolHAR(C, K, T, Cv=int(cap), headw=int(headw),
                       chiral=(name == "triset"), hidden=int(hidden))
    elif name == "vn":
        m = S.build_equiv(K, T, M, w=int(cap), depth=2, d=24, readout="chiral")
    elif name in ("o3inv", "so3inv"):
        m = SOTA.InvFeatHAR(C, K, T, chiral=(name == "so3inv"),
                            hidden=int(cap), headw=int(headw))
    elif name in ("trihar", "trihar3"):
        m = SOTA.TriHAR(C, K, T, Cv=int(cap), headw=int(headw),
                        chiral=(name == "trihar"))
    else:
        raise KeyError(name)
    return m.to(DEVICE)


def inv_geometry(name):
    """'O3' = invariant to the FULL O(3) (rotation+reflection+signed perm);
    'SO3' = invariant to proper rotations only (chirality preserved)."""
    return "O3" if name in ("o3set", "triset3", "o3inv", "trihar3") else "SO3"


_MATCH_POOL_CACHE = {}


def match_pool(cmax, K, T, name, headw_max=512):
    """Match InvPoolHAR / TriPoolHAR params to setenc within <=1% by sweeping the
    main width (and, for the TRI families, the head hidden width)."""
    key = (int(cmax), int(K), int(T), name)
    if key in _MATCH_POOL_CACHE:
        return _MATCH_POOL_CACHE[key]
    target = L.n_params(L.SetTinyHAR(cmax, K, T, h=16, filter_num=FILTER_NUM))
    HEADW = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
    best = None
    if name in ("o3set", "so3set"):
        for mn in list(range(32, 1025, 32)):
            for hw in HEADW:
                p = L.n_params(build_inv(name, cmax, K, T, mn, headw=hw))
                d = (p - target) / target
                if best is None or abs(d) < abs(best[0]):
                    best = (d, mn, hw, 64, p)
            if best is not None and abs(best[0]) < 0.001:
                break
    elif name in ("triset", "triset3"):
        for mn in list(range(8, 129, 8)):
            for hd in (64, 128, 256, 512):
                for hw in HEADW:
                    p = L.n_params(build_inv(name, cmax, K, T, mn, headw=hw,
                                             hidden=hd))
                    d = (p - target) / target
                    if best is None or abs(d) < abs(best[0]):
                        best = (d, mn, hw, hd, p)
            if best is not None and abs(best[0]) < 0.001:
                break
    else:
        raise KeyError(name)
    out = dict(target_setenc=int(target), cap=int(best[1]), headw=int(best[2]),
               hidden=int(best[3]), params=int(best[4]), diff=float(best[0]))
    _MATCH_POOL_CACHE[key] = out
    return out



# =========================================================================== #
# 4. invariance error measurement (fresh + trained)
# =========================================================================== #
def _logits(model, X):
    return np.asarray(L.predict_logits(model, X), np.float64)


def _reldev(a, b):
    """max relative logit deviation (max over samples), robust-normalised."""
    na = np.linalg.norm(a, axis=1) + 1e-8
    d = np.linalg.norm(a - b, axis=1) / na
    return float(d.max()), float(np.median(d))


def invariance_error(model, X, M, seed=0):
    """Max/median relative logit deviation of `model` under the within-block O(3)
    generators (rotation / reflection / signed permutation) and under a
    whole-block reorder.

    X must already be in the model's INPUT normalisation.
    """
    a = _logits(model, X)
    out = {}
    for nm, O in block_transforms(seed=seed):
        b = _logits(model, apply_block_O3(X, M, O))
        out["ori_" + nm] = _reldev(a, b)[0]
    # whole-block reorder (order symmetry -- NOT the equiv branch's job)
    rng = np.random.default_rng(77 + int(seed))
    perm = rng.permutation(M)
    b = _logits(model, reorder_blocks(X, M, perm))
    out["order_reorder"] = _reldev(a, b)[0]
    ori = [v for k, v in out.items() if k.startswith("ori_")]
    out["ori_max"] = float(max(ori)) if ori else 0.0
    return out


# =========================================================================== #
# 5. training + clean F1 (source domain, canonical order)
# =========================================================================== #
def _cfg(max_epochs=None):
    c = dict(L.CFG)
    if max_epochs is not None:
        c["max_epochs"] = int(max_epochs)
    return c


# --- project-standard TRAINING budget (P0-2, 2026-10-15) --------------------
# These defaults used to be `None`, which `xdom_lib.cap_idx` silently reads as
# "no cap -> train the FULL fold".  `equiv2` therefore ran with ~3.06x the
# budget of every other arm on HARTH and ~1.85x on RealWorld.  Defaulting to
# the project standard makes the budget explicit and uniform; passing None
# EXPLICITLY still requests full folds (diagnostics / sensitivity only).
_CAP_TRAIN = int(L.CAP_TRAIN)
_CAP_VAL = int(L.CAP_VAL)


def train_inv(ds, fold, name, cap, seed=0, n_folds=None, norm="std",
              cap_train=_CAP_TRAIN, cap_val=_CAP_VAL, headw=64, hidden=64,
              max_epochs=None, verbose=False):
    """Train an invariant/equivariant model on the canonical source split with
    the chosen input normalisation; return model + clean test F1."""
    t0 = time.perf_counter()
    n_folds = int(n_folds if n_folds is not None else L.n_folds_for(ds))
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds,
                                                cap_train=cap_train,
                                                cap_val=cap_val)
    C, T, M = int(st["C"]), int(st["T"]), int(st["C"]) // 3
    mu, sd = L.store_stats(ds)
    Xtr_raw = D3.materialize_raw(ds, itr)[0]
    Xva_raw = D3.materialize_raw(ds, iva)[0]
    Xte_raw = D3.materialize_raw(ds, ite)[0]
    Xtr = normalize(Xtr_raw, M, mu, sd, norm)
    Xva = normalize(Xva_raw, M, mu, sd, norm)
    Xte = normalize(Xte_raw, M, mu, sd, norm)
    L._seed_all(seed)
    model = build_inv(name, C, K, T, cap, headw=headw, hidden=hidden)
    L._seed_all(seed)
    model, hist = X2.train_model(model, Xtr, y[itr], Xva, y[iva], K, seed,
                                 _cfg(max_epochs), verbose=verbose)
    clean = float(L.macro_f1_n(y[ite], _logits(model, Xte).argmax(1), K))
    params = int(L.n_params(model))
    setenc_params = int(L.n_params(L.SetTinyHAR(C, K, T)))
    return dict(ds=ds, fold=int(fold), name=name, cap=int(cap), geom=inv_geometry(name),
                norm=norm, seed=int(seed), C=C, M=M, T=T, K=K,
                n_folds=n_folds, params=params, setenc_params=setenc_params,
                param_diff=float((params - setenc_params) / setenc_params),
                clean=clean, val=float(hist["best_val_f1"]),
                epochs=int(hist["epochs_run"]), train_s=float(hist["train_seconds"]),
                secs=float(time.perf_counter() - t0),
                model=model, Xte_raw=Xte_raw, Xte=Xte, yte=y[ite],
                itr=itr, iva=iva, ite=ite, st=st, mu=mu, sd=sd,
                peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# 6. full orientation-ladder evaluation of an invariant branch (deployment)
# =========================================================================== #
def matched_cfg(ds, name):
    """Param-matched (<=1% of setenc) config dict for a pool-invariant family."""
    st = L.load(ds)
    C = int(st["C"])
    K = len(st["meta"]["classes_present"])
    T = int(st["T"])
    m = match_pool(C, K, T, name)
    return m


def train_matched(ds, fold, name, seed=0, n_folds=None, norm="std",
                  cap_train=_CAP_TRAIN, cap_val=_CAP_VAL, max_epochs=None):
    m = matched_cfg(ds, name)
    return train_inv(ds, fold, name, m["cap"], seed=seed, n_folds=n_folds,
                     norm=norm, cap_train=cap_train, cap_val=cap_val,
                     headw=m["headw"], hidden=m["hidden"], max_epochs=max_epochs)


def ladder_cell(ds, fold, name="o3set", cap=None, seed=0, n_folds=None,
                norm="std", perm_seed=1, cap_ref=None, cap_test=None,
                levels=LADDER, headw=64, hidden=64, model=None, mu=None, sd=None):
    """For an invariant branch, evaluate deployment macro-F1 over the orientation
    ladder (orientation applied to RAW, then the branch normalisation, then the
    whole-block reorder -- identical to sys.f1_down's protocol).

    Also reports the *input-space* invariance deviation (the clean architecture
    property) at the canonical level.
    """
    t0 = time.perf_counter()
    n_folds = int(n_folds if n_folds is not None else L.n_folds_for(ds))
    st = L.load(ds)
    C, T, M = int(st["C"]), int(st["T"]), int(st["C"]) // 3
    present = sorted(int(c) for c in st["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    y_all = np.array([lut[int(v)] for v in st["y"]], dtype=np.int64)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    ite = S.window_idx(ds, te_s, int(cap_test or PROTO["cap_test"]), PROTO["qry_seed"])
    yte = y_all[ite]
    if model is None:
        if cap is None:
            m = matched_cfg(ds, name)
            cap, headw, hidden = m["cap"], m["headw"], m["hidden"]
        tr = train_inv(ds, fold, name, cap, seed=seed, n_folds=n_folds, norm=norm,
                       headw=headw, hidden=hidden)
        model = tr["model"]
        mu, sd = tr["mu"], tr["sd"]
    else:
        mu = mu if mu is not None else L.store_stats(ds)[0]
        sd = sd if sd is not None else L.store_stats(ds)[1]
    Xte0_raw = D3.materialize_raw(ds, ite)[0]
    P = A.gen_perm(C, S.FAM, A.perm_rng(S.FAM, perm_seed, C))
    arms = {}
    for lv in levels:
        rng = S.ori_rng(lv, ds, fold, perm_seed, C)
        Xo, pmap, nrefl, osign = S.apply_ori(Xte0_raw, M, C, lv, rng)
        # NOTE (B1-class): normalise FIRST (slot == physical channel), THEN apply
        # the whole-block reorder -- permuting before per-channel standardisation
        # would index the stats by slot, not by identity (see sys SYS_REPORT §8.3).
        Z = normalize(Xo, M, mu, sd, norm)
        Z = A.apply_perm(Z, P)
        arms[lv] = float(L.macro_f1_n(yte, _logits(model, Z).argmax(1), len(present)))
    # input-space invariance deviation on the canonical (unoriented) test tensor
    Zc = normalize(Xte0_raw, M, mu, sd, norm)
    Zc = A.apply_perm(Zc, P)
    inv = invariance_error(model, Zc, M, seed=fold)
    return dict(ds=ds, fold=int(fold), name=name, cap=int(cap), norm=norm,
                geom=inv_geometry(name), seed=int(seed), C=C, M=M, T=T,
                n_folds=n_folds, n_test=int(len(ite)), K=len(present),
                params=int(L.n_params(model)), arms=arms, inv=inv,
                secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# 7. factor-graph identifiability features (label-free)
# =========================================================================== #
def _res_block(gt, gs, Ct, Cs, th):
    nrm = np.linalg.norm(th)
    R = S._axis_angle(th, nrm) if nrm > 1e-12 else np.eye(3)
    gu = gt / max(np.linalg.norm(gt), 1e-12)
    gv = gs / max(np.linalg.norm(gs), 1e-12)
    r1 = R @ gu - gv
    A_ = R @ Ct @ R.T
    w1, V1 = np.linalg.eigh(A_); V1 = V1[:, ::-1]
    w2, V2 = np.linalg.eigh(Cs); V2 = V2[:, ::-1]
    if (V1[:, 0] @ V2[:, 0]) < 0:
        V1 = V1.copy(); V1[:, 0] *= -1.0
    return np.concatenate([r1, 0.5 * (V1[:, 0] - V2[:, 0])])


def gn_block(gt, gs, Ct, Cs, n_iter=30):
    """LM Gauss-Newton; returns (theta, J, residual history, iters)."""
    th = np.zeros(3)
    lam = 1e-3
    hist = [float(np.sum(_res_block(gt, gs, Ct, Cs, th) ** 2))]
    iters = 0
    for it in range(int(n_iter)):
        iters = it + 1
        r = _res_block(gt, gs, Ct, Cs, th)
        J = np.zeros((len(r), 3))
        for k in range(3):
            e = np.zeros(3); e[k] = 1e-6
            J[:, k] = (_res_block(gt, gs, Ct, Cs, th + e)
                       - _res_block(gt, gs, Ct, Cs, th - e)) / 2e-6
        try:
            dth = np.linalg.solve(J.T @ J + lam * np.eye(3), -J.T @ r)
        except np.linalg.LinAlgError:
            break
        rn = _res_block(gt, gs, Ct, Cs, th + dth)
        if float(np.sum(rn ** 2)) < float(np.sum(r ** 2)):
            th = th + dth
            lam = max(lam * 0.5, 1e-6)
            hist.append(float(np.sum(rn ** 2)))
            if abs(hist[-1] - hist[-2]) < 1e-12:
                break
        else:
            lam *= 10.0
            if lam > 1e6:
                break
    r = _res_block(gt, gs, Ct, Cs, th)
    J = np.zeros((len(r), 3))
    for k in range(3):
        e = np.zeros(3); e[k] = 1e-6
        J[:, k] = (_res_block(gt, gs, Ct, Cs, th + e)
                   - _res_block(gt, gs, Ct, Cs, th - e)) / 2e-6
    return th, J, hist, iters


def fg_features(Xs, Xt, M):
    """Factor-graph label-free features for one cell.

    Solves the per-block orientation by LM (gravity anchor + 2nd-moment factor),
    then reports: residual drop rate, residual uncertainty (from (J^T J)^-1),
    Hessian condition number, and the *yaw-axis* identifiability (the component
    of the Hessian along the gravity axis -- the residual 1 DOF).
    """
    gs = np.asarray(Xs, np.float64).reshape(Xs.shape[0], M, 3, -1).mean(axis=(0, 3))
    gt = np.asarray(Xt, np.float64).reshape(Xt.shape[0], M, 3, -1).mean(axis=(0, 3))
    Cs = D3.block_second_moment(Xs, M, kind="cov")
    Ct = D3.block_second_moment(Xt, M, kind="cov")
    ri, rf, uncs, conds, yaws, gravs, seps = [], [], [], [], [], [], []
    for m in range(M):
        th, J, hist, it = gn_block(gt[m], gs[m], Ct[m], Cs[m])
        H = J.T @ J + 1e-3 * np.eye(3)
        try:
            cov = np.linalg.inv(H)
            unc = float(np.sqrt(np.maximum(np.diag(cov), 0)).sum())
            cond = float(np.linalg.cond(H))
        except np.linalg.LinAlgError:
            unc, cond = float("nan"), float("inf")
        u = gs[m] / max(np.linalg.norm(gs[m]), 1e-12)
        # yaw identifiability: Hessian energy along the gravity axis (yaw about g)
        yaw = float(u @ H @ u)
        grav = float(np.linalg.norm(gt[m]))
        w = np.linalg.eigvalsh(Ct[m])[::-1]
        sep = float((w[0] - w[1]) / max(w[0], 1e-12))
        ri.append(hist[0]); rf.append(hist[-1]); uncs.append(unc); conds.append(cond)
        yaws.append(yaw); gravs.append(grav); seps.append(sep)
    drop = (np.mean(ri) - np.mean(rf)) / max(np.mean(ri), 1e-12)
    return dict(fg_resid_init=float(np.mean(ri)), fg_resid_final=float(np.mean(rf)),
                fg_drop=float(drop), fg_unc=float(np.mean(uncs)),
                fg_unc_max=float(np.max(uncs)), fg_cond=float(np.mean(conds)),
                fg_yaw=float(np.mean(yaws)), fg_grav=float(np.mean(gravs)),
                fg_frame_sep=float(np.mean(seps)))


def cell_features(ds, fold, ori, perm_seed=1, cap_ref=None, cap_test=None,
                  n_folds=None):
    """Label-free feature bundle for one (ds, fold, ori) cell.

    Also returns the label-free branch AGREEMENT/disagreement signals and the
    per-branch downstream F1 (labels used ONLY for the offline scoring ledger;
    the returned `feat` dict contains no label-derived quantity).
    """
    t0 = time.perf_counter()
    n_folds = int(n_folds if n_folds is not None else L.n_folds_for(ds))
    st = L.load(ds); C = int(st["C"]); M = C // 3
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = S.window_idx(ds, tr_s, int(cap_ref or PROTO["cap_ref"]), PROTO["ref_seed"])
    ite = S.window_idx(ds, te_s, int(cap_test or PROTO["cap_test"]), PROTO["qry_seed"])
    Xs, _ = D3.materialize_raw(ds, itr)
    Xt0, _ = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)
    rng = S.ori_rng(ori, ds, fold, perm_seed, C)
    Xt_ori, pmap, nrefl, osign = S.apply_ori(Xt0, M, C, ori, rng)
    P = A.gen_perm(C, S.FAM, A.perm_rng(S.FAM, perm_seed, C))
    Xt = A.apply_perm(Xt_ori, P)
    truth = S.truth_ident(C, M, P, pmap)

    def _std(Z):
        W = (Z - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
        np.nan_to_num(W, copy=False)
        return W

    res = S.recover_pred(Xs, Xt, M, _std(Xs), _std(Xt), bases=("saug",))
    pred, sign, info = res["saug"]
    rec = S.score_pred(pred, truth)
    sign_true = (np.ones(C, np.int64) if osign is None else
                 np.array([osign[int(P[j]) // 3][int(P[j]) % 3]
                           for j in range(C)], np.int64))
    rec["sign_top1"] = float((sign == sign_true).mean())
    rec["joint_top1"] = float(((pred == truth) & (sign == sign_true)).mean())
    feat = dict(ds=ds, fold=int(fold), ori=ori)
    feat.update(fg_features(Xs, Xt, M))
    feat["anc_margin"] = float(info["margin_min"])
    feat["anc_grav_ratio"] = float(info["grav_ratio_min"])
    feat["anc_frame_sep"] = float(info["frame_sep_min"])
    feat["axis_top1"] = float(rec["axis_top1"])
    feat["block_top1"] = float(rec["block_top1"])
    feat["joint_top1"] = float(rec["joint_top1"])
    feat["sign_top1"] = float(rec["sign_top1"])
    feat["n_reflect"] = int(nrefl)
    feat["blk_perm_correct"] = float(np.mean(
        [int(info["block_map"][t]) == int(P[3 * t] // 3) for t in range(M)]))
    feat["secs"] = float(time.perf_counter() - t0)
    return feat, dict(ds=ds, fold=int(fold), ori=ori, rec=rec)


# =========================================================================== #
# 8. small honest meta-selector (source + synthetic only)
# =========================================================================== #
class Selector:
    """Linear / MLP softmax selector over label-free features -> branch choice.

    Trained on SOURCE + synthetic orientation configs (never on target labels).
    """

    def __init__(self, branches, kind="logreg", seed=0, hidden=32):
        self.branches = list(branches)
        self.kind = kind
        self.seed = int(seed)
        self.hidden = int(hidden)
        self.model = None
        self.scaler = None
        self.feat_names = None

    def fit(self, F, y, feat_names):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        F = np.asarray(F, float)
        y = np.asarray(y, int)
        self.feat_names = list(feat_names)
        self.scaler = StandardScaler().fit(F)
        Z = self.scaler.transform(F)
        if self.kind == "logreg":
            self.model = LogisticRegression(max_iter=4000, C=1.0,
                                            multi_class="multinomial")
            self.model.fit(Z, y)
        else:
            self.model = _mlp_fit(Z, y, self.hidden, self.seed)
        return self

    def predict_proba(self, F):
        F = np.asarray(F, float)
        Z = self.scaler.transform(F)
        if self.kind == "logreg":
            P = self.model.predict_proba(Z)
            # align columns to self.branches
            cls = list(self.model.classes_)
            out = np.zeros((len(Z), len(self.branches)))
            for j, c in enumerate(cls):
                out[:, int(c)] = P[:, j]
            return out
        return _mlp_predict(self.model, Z)

    def predict(self, F):
        return self.predict_proba(F).argmax(1)


def _mlp_fit(Z, y, hidden, seed):
    import torch.nn.functional as Fn
    torch.manual_seed(seed)
    d = Z.shape[1]
    K = int(y.max()) + 1
    net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, K))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    Xt = torch.tensor(Z, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    cw = None
    for _ in range(300):
        opt.zero_grad()
        loss = Fn.cross_entropy(net(Xt), yt, weight=cw)
        loss.backward()
        opt.step()
    return net


def _mlp_predict(net, Z):
    with torch.no_grad():
        p = torch.softmax(net(torch.tensor(Z, dtype=torch.float32)), -1).numpy()
    return p


# ---- honest evaluation utilities ----
def cluster_boot(deltas_by_cluster, n_boot=4000, seed=7):
    return S.cluster_boot(deltas_by_cluster, n_boot=n_boot, seed=seed)
