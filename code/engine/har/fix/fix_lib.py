"""fix_lib -- repair the "over-invariance" defect of the symmetric set encoder.

Background / hypothesis (see FIX_REPORT.md)
-------------------------------------------
`sym_lib.SetLevHAR` / `xdom_lib.SetTinyHAR` encode EVERY channel independently
with a SHARED encoder and then pool SYMMETRICALLY over ALL channels.  Hence they
are invariant to *any* channel permutation.  Two of those permutations are
physically very different:

  * SENSOR-level permutation  (reorder whole 3-axis sensor blocks)
        -> an EXACT label symmetry: it is only a re-labelling of the input array,
           the physical measurement is identical.  Invariance is LOSSLESS.
  * AXIS-level permutation    (swap single axes across different sensor blocks)
        -> NOT a label symmetry: it fabricates a signal no activity produces
           (sensor B's z-axis would have to carry sensor A's x-axis signal).
           Forcing invariance here is LOSSY and is the suspected source of the
           in-domain accuracy loss of `setenc` vs `concat`.

NEW MODEL
---------
`SetFixHAR` = the *repaired* set encoder:
    shared per-axis encoder  -> WITHIN each sensor block the 3 axis tokens are
    concatenated in FIXED order and mixed by a SHARED (across blocks) ASYMMETRIC
    1-D conv ("group encoder") -> SYMMETRIC pool (mean+max) ACROSS blocks.
  * invariant to sensor-block permutation  (exact symmetry, lossless)  -> 0.00pp
  * NOT invariant to axis-level permutation (keeps axis identity)      -> drop>0
Optionally adds the permutation-invariant absolute-level bypass (`lev="z"`),
identical in construction to `setlev` -> `setfix+lev`.

Reused unchanged: xdom_lib (IO, per-channel z-score, folds, metrics, det),
xdom2_lib (chan_enc, ConcatSetHAR, train_model, perturbations),
sym_lib (SetLevHAR, match_lev), paper_lib (FlexSetHAR, CICNN, FixedCAdapter,
build_paper, match_all, official-model adapters), dep_lib (drop specs, MACs,
latency).  This module only adds the repaired model, the SENSOR/AXIS permutation
split, the dimension-unified probe wrapper and the run glue.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import time

import numpy as np
import torch
import torch.nn as nn

HAR = os.environ["JORA_HAR_CODE"]
for _p in (HAR, os.path.join(HAR, "xdom"), os.path.join(HAR, "xdom2"),
           os.path.join(HAR, "sym"), os.path.join(HAR, "paper"),
           os.path.join(HAR, "dep")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xdom_lib as L                      # noqa: E402
import xdom2_lib as X2                    # noqa: E402
import sym_lib as S                       # noqa: E402
import paper_lib as P                     # noqa: E402
import dep_lib as D                       # noqa: E402
from models.tinyhar import TinyHARBackbone  # noqa: E402

DEVICE = L.DEVICE
CFG = dict(L.CFG)
N_FOLDS = L.N_FOLDS
N_AXIS = 3
DSTAT = 4
D_UNIF = 64                                # unified probe-feature width (primary)
D_UNIF_ALT = 256                           # secondary width

# in-domain perturbation battery (the two permutations are separated)
MULTI = ["xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi"]
SET_MODELS = {"setenc", "setlev", "setfix", "setfix_lev", "setmeta"}


def is_set_model(name):
    """set-family models natively accept a reduced channel set (variable C)."""
    return name.startswith("set")


# =========================================================================== #
# the repaired set encoder
# =========================================================================== #
def group_enc(cin, g, k=5):
    """Shared, ASYMMETRIC (position-specific) 1-D encoder over the axis*feature
    dimension of one sensor block.  `k=1` -> a per-timestep linear mixing."""
    return nn.Sequential(
        nn.Conv1d(cin, g, k, padding=k // 2), nn.BatchNorm1d(g), nn.ReLU(),
        nn.Conv1d(g, g, k, padding=k // 2), nn.BatchNorm1d(g), nn.ReLU())


class SetFixHAR(nn.Module):
    """Set encoder with EXACT sensor symmetry and RETAINED axis asymmetry.

    mode="genc"   : per-block shared ASYMMETRIC conv over the concat of the 3
                    axis tokens (width g).
    mode="concat" : per-block token = the 3 axis tokens CONCATENATED in fixed
                    order (width 3h, widest possible axis identity), then an
                    optional 1x1 projection (width m) -> backbone.
    """

    def __init__(self, K, T, h=16, g=15, n_axis=N_AXIS, lev="none", lw=32,
                 dstat=DSTAT, filter_num=L.FILTER_NUM, gk=5, mode="genc", m=None):
        super().__init__()
        self.h, self.g, self.n_axis, self.lev = int(h), int(g), int(n_axis), lev
        self.gk, self.mode, self.m = int(gk), mode, (None if m is None else int(m))
        self.enc = X2.chan_enc(h)                       # shared per-axis encoder
        if mode == "genc":
            self.genc = group_enc(n_axis * h, g, k=self.gk)
            in_ch = 2 * g
        else:                                            # fixed-order axis concat
            self.genc = None
            if self.m is None:
                in_ch = 2 * n_axis * h
            else:
                self.proj = nn.Sequential(nn.Conv1d(2 * n_axis * h, self.m, 1),
                                          nn.ReLU())
                in_ch = self.m
        self.backbone = TinyHARBackbone(in_ch, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)
        if lev != "none":
            self.lev_mlp = nn.Sequential(nn.Linear(dstat, lw), nn.ReLU(),
                                         nn.Linear(lw, lw))
            self.lev_head = nn.Linear(2 * lw, K)
        self._lev_off = False

    @staticmethod
    def _stats(x):
        m = x.mean(2)
        s = x.std(2, unbiased=False)
        ma = x.abs().mean(2)
        d = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(2)
        return torch.stack([m, s, ma, d], dim=-1)

    def _blocks(self, x):
        """(B,C,T) -> (B, S, w, T): per-sensor-block representation, axis order FIXED."""
        B, C, T = x.shape
        A = self.n_axis
        if C % A:                                       # never hit by our datasets
            pad = A - (C % A)
            x = torch.cat([x, x.new_zeros(B, pad, T)], 1)
            C += pad
        Sb = C // A
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B, Sb, A, self.h, T)
        if self.mode == "genc":
            zg = self.genc(z.reshape(B * Sb, A * self.h, T)).reshape(B, Sb, self.g, T)
        else:
            zg = z.reshape(B, Sb, A * self.h, T)         # fixed-order axis concat
        return zg

    def _main(self, x):
        zg = self._blocks(x)
        agg = torch.cat([zg.mean(1), zg.max(1).values], 1)     # (B, 2w, T)
        if self.mode == "concat" and self.m is not None:
            agg = self.proj(agg)
        return self.backbone(agg)

    def _lev(self, x):
        st = self._stats(x)
        e = self.lev_mlp(st)
        return torch.cat([e.mean(1), e.max(1).values], 1)

    def feats(self, x, x_raw=None):
        return self._main(x)

    def forward(self, x, x_raw=None):
        logits = self.classifier(self._main(x))
        if self.lev == "none" or self._lev_off:
            return logits
        src = x_raw if (self.lev == "raw" and x_raw is not None) else x
        return logits + self.lev_head(self._lev(src))


# =========================================================================== #
# parameter matching (|dparams| <= 1% of the setenc / setlev budget)
# =========================================================================== #
_MC = {}

# fix variants: name -> (per-axis encoder width h, group-encoder kernel gk, mode)
FIX_VARIANTS = {
    "setfix": dict(h=16, gk=1, mode="genc"),      # THE repair: per-timestep (1x1)
    "setfix_gk5": dict(h=16, gk=5, mode="genc"),  # ablation: temporal conv within block
    "setfix_w": dict(h=8, gk=1, mode="genc"),     # narrower h, wider pooled bottleneck
    "setfix_c": dict(h=16, gk=1, mode="concat"),  # widest axis identity (48-dim block)
}


def _fix_params(K, T, v, knob, lev="none", lw=32, filter_num=L.FILTER_NUM):
    kw = dict(h=v["h"], gk=v["gk"], mode=v["mode"], lev=lev, lw=lw,
              filter_num=filter_num)
    if v["mode"] == "genc":
        kw["g"] = knob
    else:
        kw["m"] = knob
    return L.n_params(SetFixHAR(K, T, **kw))


def parse_fix(name):
    """'<variant>' (+ optional '_lev') -> (variant, lev)."""
    lev = "none"
    if name.endswith("_lev"):
        name, lev = name[:-4], "z"
    if name not in FIX_VARIANTS:
        raise KeyError(name)
    return name, lev


def match_fix(cmax, K, T, tol=0.01, filter_num=L.FILTER_NUM):
    ck = (int(cmax), int(K), int(T), float(tol))
    if ck in _MC:
        return _MC[ck]
    base = L.n_params(L.SetTinyHAR(cmax, K, T, h=16, filter_num=filter_num))
    setlev = S.match_lev(cmax, K, T, h=16, filter_num=filter_num)["setlev_params"]
    out = dict(base_setenc_params=int(base), setlev_params=int(setlev))
    for vn, v in FIX_VARIANTS.items():
        kmax = 64 if v["mode"] == "genc" else 2 * N_AXIS * v["h"]
        best = None
        for knob in range(1, kmax + 1):
            p = _fix_params(K, T, v, knob, filter_num=filter_num)
            d = (p - base) / base
            if best is None or abs(d) < abs(best[0]):
                best = (d, knob, p)
        d, knob, p = best
        best2 = None
        for lw in range(8, 65):
            pl = _fix_params(K, T, v, knob, lev="z", lw=lw, filter_num=filter_num)
            dl = (pl - setlev) / setlev
            if best2 is None or abs(dl) < abs(best2[0]):
                best2 = (dl, lw, pl)
        dl, lw, pl = best2
        out[f"{vn}_h"] = int(v["h"])
        out[f"{vn}_gk"] = int(v["gk"])
        out[f"{vn}_mode"] = v["mode"]
        out[f"{vn}_knob"] = int(knob)
        out[f"{vn}_params"] = int(p)
        out[f"{vn}_diff"] = float(d)
        out[f"{vn}_lev_lw"] = int(lw)
        out[f"{vn}_lev_params"] = int(pl)
        out[f"{vn}_lev_diff"] = float(dl)
    # back-compat aliases for the primary variant
    out.update(dict(fix_h=out["setfix_h"], fix_g=out["setfix_knob"],
                    fix_params=out["setfix_params"], fix_diff=out["setfix_diff"],
                    fix_lev_lw=out["setfix_lev_lw"],
                    fix_lev_params=out["setfix_lev_params"],
                    fix_lev_diff=out["setfix_lev_diff"]))
    _MC[ck] = out
    return out


def match_all_fix(cmax, K, T):
    m = dict(P.match_all(cmax, K, T))
    m.update(match_fix(cmax, K, T))
    return m


def build_fix(model_name, cmax, K, T, match, h=16):
    """Return (model, needs_shim).  setfix* are native (C-flexible)."""
    vn = model_name[:-4] if model_name.endswith("_lev") else model_name
    if vn in FIX_VARIANTS:
        _, lev = parse_fix(model_name)
        v = FIX_VARIANTS[vn]
        kw = dict(h=match[f"{vn}_h"], gk=match[f"{vn}_gk"], mode=match[f"{vn}_mode"])
        if v["mode"] == "genc":
            kw["g"] = match[f"{vn}_knob"]
        else:
            kw["m"] = match[f"{vn}_knob"]
        if lev != "none":
            kw["lev"] = lev
            kw["lw"] = match[f"{vn}_lev_lw"]
        return SetFixHAR(K, T, **kw), False
    return P.build_paper(model_name, cmax, K, T, match, h=h)


# =========================================================================== #
# channel permutations: SENSOR-level (exact) vs AXIS-level (not a symmetry)
# =========================================================================== #
def perm_sensor(C, seed, n_axis=N_AXIS):
    """Permute whole 3-axis sensor blocks -> EXACT label symmetry."""
    A = n_axis
    Sb = C // A
    rng = np.random.default_rng(7000 + int(seed) * 101 + int(C))
    gp = rng.permutation(Sb)
    p = np.concatenate([gp[s] * A + np.arange(A) for s in range(Sb)]).astype(np.int64)
    if Sb * A < C:
        p = np.concatenate([p, np.arange(Sb * A, C)]).astype(np.int64)
    return p


def perm_axis(C, seed):
    """Full random channel permutation -> generically cross-position AXIS swaps."""
    rng = np.random.default_rng(8000 + int(seed) * 101 + int(C))
    return rng.permutation(C).astype(np.int64)


def perm_axis_swap(C, seed, n_axis=N_AXIS, npairs=2):
    """Swap single axes between DIFFERENT sensor blocks (explicit cross-position)."""
    A = n_axis
    rng = np.random.default_rng(8500 + int(seed) * 101 + int(C))
    p = np.arange(C)
    grp = np.arange(C) // A
    pairs, tries = [], 0
    while len(pairs) < npairs and tries < 500:
        tries += 1
        i, j = int(rng.integers(0, C)), int(rng.integers(0, C))
        if i == j or grp[i] == grp[j]:
            continue
        if any(i in q or j in q for q in pairs):
            continue
        pairs.append((i, j))
    for i, j in pairs:
        p[i], p[j] = p[j], p[i]
    return p.astype(np.int64)


def fix_specs(C, n_seed=2, n_axis=N_AXIS):
    sp = [dict(kind="full")]
    if (C // n_axis) >= 2:
        for s in range(1, n_seed + 1):
            sp.append(dict(kind="gperm", seed=s))
    for s in range(1, n_seed + 1):
        sp.append(dict(kind="aperm", seed=s))
        sp.append(dict(kind="axswap", seed=s))
    return sp


def apply_fix(X, spec, C=None):
    k = spec["kind"]
    X = np.asarray(X)
    C = X.shape[1] if C is None else int(C)
    if k == "full":
        return X
    if k == "gperm":
        return np.ascontiguousarray(X[:, perm_sensor(C, spec["seed"]), :])
    if k == "aperm":
        return np.ascontiguousarray(X[:, perm_axis(C, spec["seed"]), :])
    if k == "axswap":
        return np.ascontiguousarray(X[:, perm_axis_swap(C, spec["seed"]), :])
    raise KeyError(k)


def fix_spec_name(spec):
    return spec["kind"] if spec["kind"] == "full" else f"{spec['kind']}{spec['seed']}"


# =========================================================================== #
# feature extraction (natural, architecture-specific pre-classifier layer)
# =========================================================================== #
class NeckModel(nn.Module):
    """Dimension-unified probe wrapper:  feats = Linear(d_nat -> D)(natural).

    The classification head is then Linear(D -> K); the whole thing is trained
    end-to-end, so EVERY architecture exposes exactly D probe dimensions.
    """

    def __init__(self, base, d_nat, D, K):
        super().__init__()
        self.base = base
        self.d_nat, self.D = int(d_nat), int(D)
        self.neck = nn.Linear(self.d_nat, self.D)
        self.clf = nn.Linear(self.D, K)

    def feats(self, x, x_raw=None):
        return self.neck(nat_feats(self.base, x, x_raw))

    def forward(self, x, x_raw=None):
        return self.clf(self.neck(nat_feats(self.base, x, x_raw)))


def nat_feats(model, x, x_raw=None):
    """Architecture-specific *penultimate* representation (B, d_nat)."""
    if isinstance(model, NeckModel):
        return model.feats(x, x_raw)
    if isinstance(model, SetFixHAR):
        return model._main(x)
    if isinstance(model, P.FlexSetHAR):
        return model._main(x)
    if isinstance(model, L.SetTinyHAR):
        B, C, T = x.shape
        z = model.enc(x.reshape(B * C, 1, T)).reshape(B, C, -1, T)
        if model.pool == "mean":
            agg = z.mean(1)
        elif model.pool == "max":
            agg = z.max(1).values
        else:
            agg = torch.cat([z.mean(1), z.max(1).values], 1)
        return model.backbone(agg)
    if isinstance(model, (X2.ConcatSetHAR, X2.NoShareSetHAR)):
        return model.feats(x)
    if isinstance(model, L.PadTinyHAR):
        return model.backbone(model._align(x))
    if isinstance(model, (P.FixedCAdapter, P.CICNN)):
        return model.feats(x)
    if hasattr(model, "extract"):
        return model.extract(x)
    raise TypeError(f"no natural-feature path for {type(model)}")


@torch.no_grad()
def extract_feats(model, X, X_raw=None, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(DEVICE)
        rb = None if X_raw is None else torch.from_numpy(
            np.ascontiguousarray(X_raw[i:i + bs])).to(DEVICE)
        out.append(nat_feats(model, xb, rb).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0))


def natural_dim(model, C, T):
    with torch.no_grad():
        x = torch.zeros(1, int(C), int(T))
        return int(nat_feats(model, x, None).shape[1])


# =========================================================================== #
# run: in-domain training + SENSOR/AXIS permutation split + channel-drop battery
# =========================================================================== #
def run_indomain_fix(name, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                     specs=None, cmax=None, with_drops=True, n_seed=2):
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, n_folds)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    match = match_all_fix(cmax, K, st["T"])
    L._seed_all(seed)                       # model init is seed-determined
    model, shim = build_fix(model_name, cmax, K, st["T"], match)
    pcount = L.n_params(model)
    raw = P.needs_raw(model)
    Xtr_r = L.materialize(name, itr, standardize=False) if raw else None
    Xva_r = L.materialize(name, iva, standardize=False) if raw else None
    Xte_r = L.materialize(name, ite, standardize=False) if raw else None
    model, hist = P.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg,
                                Xtr_raw=Xtr_r, Xva_raw=Xva_r)

    specs = specs if specs is not None else fix_specs(C, n_seed=n_seed)
    curve = {}
    for sp in specs:
        Xp = apply_fix(Xte, sp, C)
        Xp_r = apply_fix(Xte_r, sp, C) if Xte_r is not None else None
        curve[fix_spec_name(sp)] = float(
            L.macro_f1_n(yte, P.predict_logits(model, Xp, Xp_r).argmax(1), K))
    # max|dlogit| under the two permutation families (exactness evidence)
    maxdl = {}
    Z0 = P.predict_logits(model, Xte, Xte_r)
    for kind, fn in (("gperm", perm_sensor), ("aperm", perm_axis)):
        p = fn(C, 1)
        Xp = np.ascontiguousarray(Xte[:, p, :])
        Xp_r = np.ascontiguousarray(Xte_r[:, p, :]) if Xte_r is not None else None
        Zp = P.predict_logits(model, Xp, Xp_r)
        maxdl[kind] = float(np.abs(Z0 - Zp).max()) if Z0.size else 0.0

    # battlefield-2 channel-failure battery (native vs mask conventions)
    drops = {}
    if with_drops:
        is_set = is_set_model(model_name)
        dspecs = D.drop_specs(C, n_seed=2, structured=True)
        modes = ["native", "mask"] if is_set else ["mask"]
        for mode in modes:
            for sp in dspecs:
                Xp = D.apply_spec(Xte, sp, C, mode=mode, is_set=is_set)
                drops[f"{mode}|{D.spec_name_sp(sp)}"] = float(
                    L.macro_f1_n(yte, P.predict_logits(model, Xp).argmax(1), K))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(dataset=name, model=model_name, fold=int(fold), seed=int(seed), K=K,
                C=C, cmax=cmax, T=int(st["T"]), n_train=int(len(itr)),
                n_test=int(ite.size if hasattr(ite, "size") else len(ite)),
                needs_shim=bool(shim), n_params=pcount, match=match,
                curve=curve, drops=drops, perm_max_dlogit=maxdl,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=P.state_hash(model))


# =========================================================================== #
# run: heterogeneous cross-domain zero-shot
# =========================================================================== #
def run_xhet_fix(src, tgt, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                 info=None, cmax=None):
    L._seed_all(seed)
    if L.DET:
        L._det()
    info = info or L.common_classes(src, tgt)
    common, K = info["common"], info["K"]
    st_s, st_t = L.load(src), L.load(tgt)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st_s["subj"]), n_folds, fold, seed=0)
    rs, rt = L.remap(st_s["y"], common), L.remap(st_t["y"], common)

    def pick(store, subj, cls_idx, cap, s):
        m = (np.isin(store["subj"], np.asarray(subj)) if subj is not None
             else np.ones(store["N"], bool))
        m &= cls_idx >= 0
        return L.cap_idx(np.flatnonzero(m), cap, seed=s)

    itr = pick(st_s, tr_s, rs, L.CAP_TRAIN, 11)
    iva = pick(st_s, va_s, rs, L.CAP_VAL, 12)
    ite = pick(st_s, te_s, rs, L.CAP_TEST, 13)
    itg = pick(st_t, None, rt, L.CAP_TEST, 14)
    Xtr, ytr = L.materialize(src, itr), rs[itr]
    Xva, yva = L.materialize(src, iva), rs[iva]
    Xte, yte = L.materialize(src, ite), rs[ite]
    Xtg, ytg = L.materialize(tgt, itg), rt[itg]
    cs, ct = Xtr.shape[1], Xtg.shape[1]
    cmax = int(cmax or max(cs, ct))
    match = match_all_fix(cmax, K, st_s["T"])
    L._seed_all(seed)
    model, shim = build_fix(model_name, cmax, K, st_s["T"], match)
    raw = P.needs_raw(model)
    if raw:
        Xtr_r = L.materialize(src, itr, standardize=False)
        Xva_r = L.materialize(src, iva, standardize=False)
        Xte_r = L.materialize(src, ite, standardize=False)
        Xtg_r = L.materialize(tgt, itg, standardize=False)
    else:
        Xtr_r = Xva_r = Xte_r = Xtg_r = None
    pcount = L.n_params(model)
    model, hist = P.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg,
                                Xtr_raw=Xtr_r, Xva_raw=Xva_r)
    f1_in = L.macro_f1_n(yte, P.predict_logits(model, Xte, Xte_r).argmax(1), K)
    Z_tg = P.predict_logits(model, Xtg, Xtg_r)
    f1_cross = L.macro_f1_n(ytg, Z_tg.argmax(1), K)
    # TEST-TIME permutations on the TARGET (exact vs non-exact)
    perm = {}
    for kind, fn in (("gperm", perm_sensor), ("aperm", perm_axis), ("axswap", perm_axis_swap)):
        p = fn(ct, 1)
        Xp = np.ascontiguousarray(Xtg[:, p, :])
        Xp_r = np.ascontiguousarray(Xtg_r[:, p, :]) if Xtg_r is not None else None
        Zp = P.predict_logits(model, Xp, Xp_r)
        perm[kind] = dict(f1=float(L.macro_f1_n(ytg, Zp.argmax(1), K)),
                          max_abs_dlogit=float(np.abs(Z_tg - Zp).max()) if Z_tg.size else 0.0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(src=src, tgt=tgt, model=model_name, fold=int(fold), seed=int(seed),
                K=K, common=common, Cs=cs, Ct=ct, cmax=cmax, T=int(st_s["T"]),
                n_train=int(len(itr)), n_test_tgt=int(len(itg)), needs_shim=bool(shim),
                f1_in=float(f1_in), f1_cross=float(f1_cross), perm=perm,
                n_params=pcount, match=match,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=P.state_hash(model))


# =========================================================================== #
# run: few-shot linear probe, natural OR dimension-unified (neck) probe
# =========================================================================== #
def run_fewshot_fix(src, tgt, model_name, fold, seed, shots=(1, 5, 10),
                    n_folds=N_FOLDS, cfg=CFG, probe_seeds=(0, 1, 2),
                    unified=None, cmax=None):
    """`unified=None` -> probe the architecture's NATURAL features.
    `unified=D`    -> wrap the model with a Linear(d_nat -> D) neck (trained) so
                      that EVERY architecture exposes the same D probe dims."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    L._seed_all(seed)
    if L.DET:
        L._det()
    info = L.common_classes(src, tgt)
    common, K = info["common"], info["K"]
    st_s, st_t = L.load(src), L.load(tgt)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st_s["subj"]), n_folds, fold, seed=0)
    rs, rt = L.remap(st_s["y"], common), L.remap(st_t["y"], common)

    def pick(store, subj, cls_idx, cap, s):
        m = (np.isin(store["subj"], np.asarray(subj)) if subj is not None
             else np.ones(store["N"], bool))
        m &= cls_idx >= 0
        return L.cap_idx(np.flatnonzero(m), cap, seed=s)

    itr, iva = pick(st_s, tr_s, rs, L.CAP_TRAIN, 11), pick(st_s, va_s, rs, L.CAP_VAL, 12)
    Xtr, ytr = L.materialize(src, itr), rs[itr]
    Xva, yva = L.materialize(src, iva), rs[iva]
    cmax = int(cmax or max(Xtr.shape[1], st_t["C"]))
    match = match_all_fix(cmax, K, st_s["T"])
    L._seed_all(seed)
    base, shim = build_fix(model_name, cmax, K, st_s["T"], match)
    raw = P.needs_raw(base)
    Xtr_r = L.materialize(src, itr, standardize=False) if raw else None
    Xva_r = L.materialize(src, iva, standardize=False) if raw else None
    if unified is not None:
        d_nat = natural_dim(base, cmax, st_s["T"])
        model = NeckModel(base, d_nat, int(unified), K)
    else:
        model = base
        d_nat = None
    pcount = L.n_params(model)
    model, hist = P.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg,
                                Xtr_raw=Xtr_r, Xva_raw=Xva_r)

    groups = L.subj_folds(np.unique(st_t["subj"]), n_folds, seed=0)
    sup_subj = sorted(set(groups[fold]) | set(groups[(fold + 1) % n_folds]))
    qry_subj = sorted(set(groups[(fold + 2) % n_folds]) | set(groups[(fold + 3) % n_folds]))
    all_t = np.flatnonzero(rt >= 0)
    t_subj = st_t["subj"][all_t]
    sup_idx = L.cap_idx(all_t[np.isin(t_subj, np.asarray(sup_subj))], 8000, seed=15)
    qry_idx = L.cap_idx(all_t[np.isin(t_subj, np.asarray(qry_subj))], L.CAP_TEST, seed=14)
    Xsup, ysup = L.materialize(tgt, sup_idx), rt[sup_idx]
    Xqry, yqry = L.materialize(tgt, qry_idx), rt[qry_idx]
    Xsup_r = L.materialize(tgt, sup_idx, standardize=False) if raw else None
    Xqry_r = L.materialize(tgt, qry_idx, standardize=False) if raw else None
    Fsup = extract_feats(model, Xsup, Xsup_r)
    Fqry = extract_feats(model, Xqry, Xqry_r)
    try:
        zs = float(L.macro_f1_n(yqry, P.predict_logits(model, Xqry, Xqry_r).argmax(1), K))
    except Exception:
        zs = float("nan")

    by_seed = {}
    for ps in probe_seeds:
        rng = np.random.default_rng(seed * 131 + 17 * int(ps))
        r = {"zero_shot": zs}
        for k in shots:
            idx, ok = [], True
            for c in range(K):
                ci = np.flatnonzero(ysup == c)
                if len(ci) < k:
                    ok = False
                    break
                idx.append(rng.choice(ci, size=k, replace=False))
            if not ok:
                r[f"k{k}"] = None
                continue
            idx = np.concatenate(idx)
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=5000, C=1.0))
            clf.fit(Fsup[idx], ysup[idx])
            r[f"k{k}"] = float(L.macro_f1_n(yqry, clf.predict(Fqry), K))
        by_seed[str(int(ps))] = r
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(src=src, tgt=tgt, model=model_name, fold=int(fold), seed=int(seed),
                K=K, cmax=cmax, n_sup=int(len(Xsup)), n_qry=int(len(Xqry)),
                feat_dim=int(Fsup.shape[1]), d_nat=d_nat, unified=unified,
                needs_shim=bool(shim), n_params=pcount, shots=list(shots),
                probe_seeds=[int(q) for q in probe_seeds], probe_by_seed=by_seed,
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# determinism helper
# =========================================================================== #
def det_hash_short(name, model_name, fold=0, seed=0, n_folds=2, cfg=None, unified=None):
    cfg = dict(cfg or CFG)
    cfg["max_epochs"] = 3
    cfg["patience"] = 3
    old = (L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST)
    L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = 1500, 600, 1500
    try:
        L._seed_all(seed)
        st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, n_folds)
        Xtr, ytr = L.materialize(name, itr), y[itr]
        Xva, yva = L.materialize(name, iva), y[iva]
        cmax = Xtr.shape[1]
        match = match_all_fix(cmax, K, st["T"])
        L._seed_all(seed)
        base, _ = build_fix(model_name, cmax, K, st["T"], match)
        if unified is not None:
            base = NeckModel(base, natural_dim(base, cmax, st["T"]), int(unified), K)
        model, hist = P.train_model(base, Xtr, ytr, Xva, yva, K, seed, cfg)
        return P.state_hash(model), hist
    finally:
        L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = old
