"""hyb_lib -- "domain accuracy AND cross-config transfer" hybrid study.

Builds on the confirmed pipeline (fix / xdom2 / sym / xdom / paper / dep) and
reuses every piece unchanged: store IO, per-channel global z-score,
subject-disjoint folds, training loop, metrics, determinism switches, the
SENSOR/AXIS permutation split, the failure/drop battery and the parameter
matching helpers.  This module only adds:

  ROUTE A (augmentation-based approximation, no hard-coding)
      train `setfix` / `setfix_lev` with random channel-order augmentation at
      probability p -- `axin` (within-block AXIS permutation, block-preserving)
      or `full` (arbitrary channel permutation, the generator of the exact
      symmetry that `setenc` hard-codes).
      * `axsensor` (= within-block axis perm + sensor-block perm) is a provable
        NO-OP for the setfix family: the architecture is EXACTLY invariant to
        sensor-block permutation, so the loss/gradient is identical to `axin`.
        It is therefore only spot-checked, not swept (documented).

  ROUTE B (dual-branch fusion)
      SetHybridHAR = one shared per-axis encoder feeding TWO token streams
        * ordered branch : within-block ASYMMETRIC 1x1 mix -> pool across blocks
                           (== setfix's main path; keeps axis/position identity)
        * symmetric branch: pool across ALL channels
                           (== setenc's main path; exact permutation invariance)
      fused by  cat (concat) | sum (learnable convex weight) | gate (conv gate)
      before a SINGLE TinyHAR backbone.  Params matched to setenc/setlev <=1%.

NEW RUN GLUE mirrors fix_lib.run_indomain_fix / run_xhet_fix / run_fewshot_fix
with an `aug` hook and hybrid-model support.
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
           os.path.join(HAR, "dep"), os.path.join(HAR, "fix")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xdom_lib as L                       # noqa: E402
import xdom2_lib as X2                     # noqa: E402
import sym_lib as S                        # noqa: E402
import paper_lib as P                      # noqa: E402
import fix_lib as F                        # noqa: E402
from models.tinyhar import TinyHARBackbone  # noqa: E402

DEVICE = L.DEVICE
CFG = dict(L.CFG)
N_FOLDS = L.N_FOLDS
N_AXIS = 3
DSTAT = 4
D_UNIF = 64
MULTI = F.MULTI

# =========================================================================== #
# ROUTE A: channel-order augmentations (applied to a CPU tensor batch)
# =========================================================================== #
def _apply_perm(xb, p_idx):
    return xb[:, torch.from_numpy(np.asarray(p_idx, np.int64))].contiguous()


def aug_axin(p, n_axis=N_AXIS):
    """Within-block AXIS permutation, applied with probability p per batch.

    Each 3-axis sensor block gets its own random permutation of its 3 axes
    (block boundaries preserved).  This is the *minimal* augmentation that
    removes axis identity while keeping the sensor-block structure.
    """
    def f(xb, rng):
        if rng.random() >= p:
            return xb
        C = xb.shape[1]
        Sb = C // n_axis
        pidx = np.empty(C, np.int64)
        for s in range(Sb):
            pidx[s * n_axis:(s + 1) * n_axis] = s * n_axis + rng.permutation(n_axis)
        if Sb * n_axis < C:
            pidx[Sb * n_axis:] = np.arange(Sb * n_axis, C)
        return _apply_perm(xb, pidx)
    f.__name__ = f"axin_p{p:g}"
    return f


def aug_full(p):
    """Arbitrary channel permutation with probability p per batch.

    This generates the union of the sensor and axis permutation groups and is
    the augmentation that targets the *exact* invariance hard-coded by `setenc`.
    """
    def f(xb, rng):
        if rng.random() >= p:
            return xb
        return _apply_perm(xb, rng.permutation(xb.shape[1]))
    f.__name__ = f"full_p{p:g}"
    return f


def aug_axsensor(p, n_axis=N_AXIS):
    """Within-block axis perm + sensor-block perm (wreath product).

    Provably budget-identical to `aug_axin` for the setfix family (the model is
    EXACTLY invariant to sensor-block permutation).  Used only for confirmation.
    """
    def f(xb, rng):
        if rng.random() >= p:
            return xb
        C = xb.shape[1]
        Sb = C // n_axis
        blk = rng.permutation(Sb)
        pidx = np.empty(C, np.int64)
        for i, s in enumerate(blk):
            pidx[i * n_axis:(i + 1) * n_axis] = s * n_axis + rng.permutation(n_axis)
        if Sb * n_axis < C:
            pidx[Sb * n_axis:] = np.arange(Sb * n_axis, C)
        return _apply_perm(xb, pidx)
    f.__name__ = f"axsensor_p{p:g}"
    return f


AUG_FACTORY = dict(axin=aug_axin, full=aug_full, axsensor=aug_axsensor)


def make_aug(mode, p):
    """mode in {none, axin, full, axsensor}; p in [0,1]."""
    if mode in (None, "none"):
        return None
    return AUG_FACTORY[mode](float(p))


# =========================================================================== #
# ROUTE B: dual-branch fusion model
# =========================================================================== #
class SetHybridHAR(nn.Module):
    """Ordered branch + symmetric branch, fused before a single backbone.

    ordered   : shared per-axis enc -> within-block ASYMMETRIC 1x1 mix (width g)
                -> symmetric pool ACROSS blocks            (keeps axis identity)
    symmetric : shared per-axis enc -> symmetric pool ACROSS ALL channels
                                                            (exact perm-inv.)
    fuse      : cat  -> concat(ordered, symmetric)          (width 2g+2h)
                sum  -> a*ordered + (1-a)*symmetric, a=sigmoid(w)  (needs g==h)
                gate -> gl*ordered + (1-gl)*symmetric, gl = conv gate (g==h)

    Both branches are EXACTLY invariant to sensor-block permutation, hence so is
    the fused model -> sensor-level permutation drop is 0.00pp by construction.
    """

    def __init__(self, K, T, h=16, g=16, fuse="sum", n_axis=N_AXIS, lev="none",
                 lw=32, dstat=DSTAT, filter_num=L.FILTER_NUM):
        super().__init__()
        self.h, self.g, self.n_axis = int(h), int(g), int(n_axis)
        self.fuse, self.lev = fuse, lev
        self.enc = X2.chan_enc(self.h)
        self.genc = F.group_enc(self.n_axis * self.h, self.g, k=1)
        if fuse in ("sum", "gate"):
            assert self.g == self.h, "sum/gate fusion requires g == h"
            in_ch = 2 * self.h
        elif fuse == "cat":
            in_ch = 2 * self.g + 2 * self.h
        else:
            raise KeyError(fuse)
        self.backbone = TinyHARBackbone(in_ch, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)
        if fuse == "sum":
            self.w = nn.Parameter(torch.zeros(1))              # sigmoid(0)=0.5
        elif fuse == "gate":
            self.gate = nn.Sequential(nn.Conv1d(4 * self.h, 2 * self.h, 1),
                                      nn.Sigmoid())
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

    def _tokens(self, x):
        B, C, T = x.shape
        A = self.n_axis
        if C % A:
            pad = A - (C % A)
            x = torch.cat([x, x.new_zeros(B, pad, T)], 1)
            C += pad
        Sb = C // A
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B, Sb, A, self.h, T)
        tokP = self.genc(z.reshape(B * Sb, A * self.h, T)).reshape(B, Sb, self.g, T)
        tokP = torch.cat([tokP.mean(1), tokP.max(1).values], 1)     # (B,2g,T)
        zz = z.reshape(B, C, self.h, T)
        tokS = torch.cat([zz.mean(1), zz.max(1).values], 1)         # (B,2h,T)
        return tokP, tokS

    def _main(self, x):
        tokP, tokS = self._tokens(x)
        if self.fuse == "cat":
            tok = torch.cat([tokP, tokS], 1)
        elif self.fuse == "sum":
            a = torch.sigmoid(self.w).view(1, 1, 1)
            tok = a * tokP + (1.0 - a) * tokS
        else:                                                        # gate
            gl = self.gate(torch.cat([tokP, tokS], 1))
            tok = gl * tokP + (1.0 - gl) * tokS
        return self.backbone(tok)

    def _lev(self, x):
        st = self._stats(x)
        e = self.lev_mlp(st)
        return torch.cat([e.mean(1), e.max(1).values], 1)

    def feats(self, x, x_raw=None):
        return self._main(x)

    def extract(self, x, x_raw=None):
        return self._main(x)

    def forward(self, x, x_raw=None):
        logits = self.classifier(self._main(x))
        if self.lev == "none" or self._lev_off:
            return logits
        src = x_raw if (self.lev == "raw" and x_raw is not None) else x
        return logits + self.lev_head(self._lev(src))


HYBRID_FUSES = ["cat", "sum", "gate"]
HYBRID_NAMES = [f"hyb_{fz}" for fz in HYBRID_FUSES] + \
               [f"hyb_{fz}_lev" for fz in HYBRID_FUSES]


def is_hybrid(name):
    return name in HYBRID_NAMES


def parse_hybrid(name):
    lev = "none"
    if name.endswith("_lev"):
        name, lev = name[:-4], "z"
    return name[4:], lev          # fuse, lev


# =========================================================================== #
# parameter matching (|dparams| <= 1%)
# =========================================================================== #
def base_setenc_params(cmax, K, T, h=16, filter_num=L.FILTER_NUM):
    return L.n_params(L.SetTinyHAR(cmax, K, T, h=h, filter_num=filter_num))


def _hyb_params(K, T, h, g, fuse, lev="none", lw=32, filter_num=L.FILTER_NUM):
    return L.n_params(SetHybridHAR(K, T, h=h, g=g, fuse=fuse, lev=lev, lw=lw,
                                   filter_num=filter_num))


_HM = {}


def match_hybrid(cmax, K, T, fuse, lev="none"):
    key = (int(cmax), int(K), int(T), fuse, lev)
    if key in _HM:
        return _HM[key]
    base_target = base_setenc_params(cmax, K, T, 16)
    if fuse in ("sum", "gate"):
        hs, gs = list(range(12, 17)), None       # g == h
    else:
        hs = list(range(7, 17))
        gs = list(range(4, 17))
    best = None
    for h in hs:
        gg = [h] if gs is None else gs
        for g in gg:
            p = _hyb_params(K, T, h, g, fuse)
            d = (p - base_target) / base_target
            if best is None or abs(d) < abs(best[0]):
                best = (d, h, g, p)
    d, h, g, p = best
    out = dict(fuse=fuse, h=int(h), g=int(g), params=int(p), diff=float(d),
               target=int(base_target), lev="none", lev_lw=None,
               lev_params=None, lev_diff=None)
    if lev != "none":
        tgt = S.match_lev(cmax, K, T, h=16)["setlev_params"]
        best2 = None
        for lw in range(8, 65):
            pl = _hyb_params(K, T, h, g, fuse, lev="z", lw=lw)
            dl = (pl - tgt) / tgt
            if best2 is None or abs(dl) < abs(best2[0]):
                best2 = (dl, lw, pl)
        out.update(lev="z", lev_lw=int(best2[1]), lev_params=int(best2[2]),
                   lev_diff=float(best2[0]), lev_target=int(tgt))
    _HM[key] = out
    return out


def match_all_hyb(cmax, K, T):
    m = dict(F.match_all_fix(cmax, K, T))
    m["hybrid"] = {}
    for fz in HYBRID_FUSES:
        m["hybrid"][f"{fz}|none"] = match_hybrid(cmax, K, T, fz, "none")
        m["hybrid"][f"{fz}|z"] = match_hybrid(cmax, K, T, fz, "z")
    return m


def build_hyb(name, cmax, K, T, match, h=None):
    """Return (model, needs_shim)."""
    if is_hybrid(name):
        fuse, lev = parse_hybrid(name)
        hm = match["hybrid"][f"{fuse}|{lev}"]
        kw = dict(h=hm["h"], g=hm["g"], fuse=fuse, lev=lev)
        if lev != "none":
            kw["lw"] = hm["lev_lw"]
        return SetHybridHAR(K, T, **kw), False
    vn = name[:-4] if name.endswith("_lev") else name
    if vn in F.FIX_VARIANTS:
        if h is None or int(h) == F.FIX_VARIANTS[vn]["h"]:
            return F.build_fix(name, cmax, K, T, match, h=(h or 16))
        return _build_fix_h(name, K, T, match)
    if vn == "concat" and h is not None and "at_h" in match \
            and int(h) != 16:
        return X2.ConcatSetHAR(cmax, K, T, h=int(h),
                               w=match["at_h"]["concat_w"]), False
    return F.build_fix(name, cmax, K, T, match, h=(h or 16))


# --- explicit-width (capacity sweep, task 4) ------------------------------- #
def match_at_h(cmax, K, T, h, filter_num=L.FILTER_NUM):
    """Match setfix / setfix_lev / concat knobs to *this* width h (params still
    matched within-h to the set-encoder family) so that h16 -> h32 is a pure
    capacity change."""
    base = base_setenc_params(cmax, K, T, h, filter_num)
    out = dict(h=int(h), setenc_params=int(base))
    best = None
    for g in range(1, 129):
        p = L.n_params(F.SetFixHAR(K, T, h=h, g=g, mode="genc", gk=1,
                                   filter_num=filter_num))
        d = (p - base) / base
        if best is None or abs(d) < abs(best[0]):
            best = (d, g, p)
    d, g, p = best
    out.update(setfix_g=int(g), setfix_params=int(p), setfix_diff=float(d))
    # setlev target at this h
    lv = S.match_lev(cmax, K, T, h=h, filter_num=filter_num)
    tgt = lv["setlev_params"]
    best2 = None
    for lw in range(8, 129):
        pl = L.n_params(F.SetFixHAR(K, T, h=h, g=g, mode="genc", gk=1, lev="z",
                                    lw=lw, filter_num=filter_num))
        dl = (pl - tgt) / tgt
        if best2 is None or abs(dl) < abs(best2[0]):
            best2 = (dl, lw, pl)
    dl, lw, pl = best2
    out.update(setlev_params=int(tgt), setlev_lw=int(lv["lw"]),
               setfix_lev_lw=int(lw), setfix_lev_params=int(pl),
               setfix_lev_diff=float(dl))
    best3 = None
    for w in range(1, 160):
        pc = L.n_params(X2.ConcatSetHAR(cmax, K, T, h=h, w=w,
                                        filter_num=filter_num))
        dc = (pc - base) / base
        if best3 is None or abs(dc) < abs(best3[0]):
            best3 = (dc, w, pc)
    dc, w, pc = best3
    out.update(concat_w=int(w), concat_params=int(pc), concat_diff=float(dc))
    return out


def _build_fix_h(name, K, T, match):
    vn, lev = F.parse_fix(name)
    mm = match["at_h"]
    kw = dict(h=mm["h"], g=mm["setfix_g"], mode="genc", gk=1, lev=lev)
    if lev != "none":
        kw["lw"] = mm["setfix_lev_lw"]
    return F.SetFixHAR(K, T, **kw), False


# =========================================================================== #
# feature extraction
# =========================================================================== #
def nat_feats_hyb(model, x, x_raw=None):
    if isinstance(model, SetHybridHAR):
        return model._main(x)
    if isinstance(model, NeckHyb):
        return model.feats(x, x_raw)
    return F.nat_feats(model, x, x_raw)


class NeckHyb(nn.Module):
    """Dimension-unified probe wrapper (Linear(d_nat -> D) neck, trained e2e)."""

    def __init__(self, base, d_nat, D, K):
        super().__init__()
        self.base = base
        self.d_nat, self.D = int(d_nat), int(D)
        self.neck = nn.Linear(self.d_nat, self.D)
        self.clf = nn.Linear(self.D, K)

    def feats(self, x, x_raw=None):
        return self.neck(nat_feats_hyb(self.base, x, x_raw))

    def forward(self, x, x_raw=None):
        return self.clf(self.feats(x, x_raw))


@torch.no_grad()
def extract_feats_hyb(model, X, X_raw=None, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(DEVICE)
        rb = None if X_raw is None else torch.from_numpy(
            np.ascontiguousarray(X_raw[i:i + bs])).to(DEVICE)
        out.append(nat_feats_hyb(model, xb, rb).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0))


def natural_dim_hyb(model, C, T):
    with torch.no_grad():
        x = torch.zeros(1, int(C), int(T))
        return int(nat_feats_hyb(model, x, None).shape[1])


# =========================================================================== #
# runs (mirror fix_lib, +aug)
# =========================================================================== #
def run_indomain_hyb(name, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                     aug=None, specs=None, cmax=None, with_drops=True, n_seed=2,
                     h=None, match=None):
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, n_folds)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    if match is None:
        match = match_all_hyb(cmax, K, st["T"])
    if h is not None and "at_h" not in match:
        match = dict(match)
        match["at_h"] = match_at_h(cmax, K, st["T"], h)
    L._seed_all(seed)
    model, shim = build_hyb(model_name, cmax, K, st["T"], match, h=h)
    pcount = L.n_params(model)
    raw = P.needs_raw(model)
    Xtr_r = L.materialize(name, itr, standardize=False) if raw else None
    Xva_r = L.materialize(name, iva, standardize=False) if raw else None
    Xte_r = L.materialize(name, ite, standardize=False) if raw else None
    model, hist = P.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug,
                                Xtr_raw=Xtr_r, Xva_raw=Xva_r)

    specs = specs if specs is not None else F.fix_specs(C, n_seed=n_seed)
    curve = {}
    for sp in specs:
        Xp = F.apply_fix(Xte, sp, C)
        Xp_r = F.apply_fix(Xte_r, sp, C) if Xte_r is not None else None
        curve[F.fix_spec_name(sp)] = float(
            L.macro_f1_n(yte, P.predict_logits(model, Xp, Xp_r).argmax(1), K))
    maxdl = {}
    Z0 = P.predict_logits(model, Xte, Xte_r)
    for kind, fn in (("gperm", F.perm_sensor), ("aperm", F.perm_axis)):
        pr = fn(C, 1)
        Xp = np.ascontiguousarray(Xte[:, pr, :])
        Xp_r = np.ascontiguousarray(Xte_r[:, pr, :]) if Xte_r is not None else None
        Zp = P.predict_logits(model, Xp, Xp_r)
        maxdl[kind] = float(np.abs(Z0 - Zp).max()) if Z0.size else 0.0

    drops = {}
    if with_drops:
        is_set = F.is_set_model(model_name) or is_hybrid(model_name)
        dspecs = F.D.drop_specs(C, n_seed=2, structured=True)
        modes = ["native", "mask"] if is_set else ["mask"]
        for mode in modes:
            for sp in dspecs:
                Xp = F.D.apply_spec(Xte, sp, C, mode=mode, is_set=is_set)
                drops[f"{mode}|{F.D.spec_name_sp(sp)}"] = float(
                    L.macro_f1_n(yte, P.predict_logits(model, Xp).argmax(1), K))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(dataset=name, model=model_name, fold=int(fold), seed=int(seed), K=K,
                C=C, cmax=cmax, T=int(st["T"]), n_train=int(len(itr)),
                n_test=int(len(ite)), needs_shim=bool(shim), n_params=pcount,
                aug=(getattr(aug, "__name__", "none") or "none"),
                h=(None if h is None else int(h)), match=match, curve=curve,
                drops=drops, perm_max_dlogit=maxdl,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=P.state_hash(model))


def run_xhet_hyb(src, tgt, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                 info=None, cmax=None, aug=None, h=None, match=None):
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
    if match is None:
        match = match_all_hyb(cmax, K, st_s["T"])
    L._seed_all(seed)
    model, shim = build_hyb(model_name, cmax, K, st_s["T"], match, h=h)
    raw = P.needs_raw(model)
    if raw:
        Xtr_r = L.materialize(src, itr, standardize=False)
        Xva_r = L.materialize(src, iva, standardize=False)
        Xte_r = L.materialize(src, ite, standardize=False)
        Xtg_r = L.materialize(tgt, itg, standardize=False)
    else:
        Xtr_r = Xva_r = Xte_r = Xtg_r = None
    pcount = L.n_params(model)
    model, hist = P.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug,
                                Xtr_raw=Xtr_r, Xva_raw=Xva_r)
    f1_in = L.macro_f1_n(yte, P.predict_logits(model, Xte, Xte_r).argmax(1), K)
    Z_tg = P.predict_logits(model, Xtg, Xtg_r)
    f1_cross = L.macro_f1_n(ytg, Z_tg.argmax(1), K)
    perm = {}
    for kind, fn in (("gperm", F.perm_sensor), ("aperm", F.perm_axis),
                     ("axswap", F.perm_axis_swap)):
        pr = fn(ct, 1)
        Xp = np.ascontiguousarray(Xtg[:, pr, :])
        Xp_r = np.ascontiguousarray(Xtg_r[:, pr, :]) if Xtg_r is not None else None
        Zp = P.predict_logits(model, Xp, Xp_r)
        perm[kind] = dict(f1=float(L.macro_f1_n(ytg, Zp.argmax(1), K)),
                          max_abs_dlogit=float(np.abs(Z_tg - Zp).max()) if Z_tg.size else 0.0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(src=src, tgt=tgt, model=model_name, fold=int(fold), seed=int(seed),
                K=K, common=common, Cs=cs, Ct=ct, cmax=cmax, T=int(st_s["T"]),
                n_train=int(len(itr)), n_test_tgt=int(len(itg)), needs_shim=bool(shim),
                aug=(getattr(aug, "__name__", "none") or "none"),
                h=(None if h is None else int(h)),
                f1_in=float(f1_in), f1_cross=float(f1_cross), perm=perm,
                n_params=pcount, match=match,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=P.state_hash(model))


def run_fewshot_hyb(src, tgt, model_name, fold, seed, shots=(1, 5, 10),
                    n_folds=N_FOLDS, cfg=CFG, probe_seeds=(0, 1, 2),
                    unified=None, cmax=None, aug=None, h=None, match=None):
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
    if match is None:
        match = match_all_hyb(cmax, K, st_s["T"])
    L._seed_all(seed)
    base, shim = build_hyb(model_name, cmax, K, st_s["T"], match, h=h)
    raw = P.needs_raw(base)
    Xtr_r = L.materialize(src, itr, standardize=False) if raw else None
    Xva_r = L.materialize(src, iva, standardize=False) if raw else None
    if unified is not None:
        d_nat = natural_dim_hyb(base, cmax, st_s["T"])
        model = NeckHyb(base, d_nat, int(unified), K)
    else:
        model = base
        d_nat = None
    pcount = L.n_params(model)
    model, hist = P.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug,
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
    Fsup = extract_feats_hyb(model, Xsup, Xsup_r)
    Fqry = extract_feats_hyb(model, Xqry, Xqry_r)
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
                aug=(getattr(aug, "__name__", "none") or "none"),
                h=(None if h is None else int(h)),
                probe_seeds=[int(q) for q in probe_seeds], probe_by_seed=by_seed,
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# determinism helpers
# =========================================================================== #
def det_hash_short(name, model_name, fold=0, seed=0, n_folds=2, cfg=None,
                   unified=None, aug=None, h=None):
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
        match = match_all_hyb(cmax, K, st["T"])
        L._seed_all(seed)
        base, _ = build_hyb(model_name, cmax, K, st["T"], match, h=h)
        if unified is not None:
            base = NeckHyb(base, natural_dim_hyb(base, cmax, st["T"]), int(unified), K)
        model, hist = P.train_model(base, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)
        return P.state_hash(model), hist
    finally:
        L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = old


def exactness_probe(model_name, C=15, K=7, T=100, match=None):
    """Construction-level max|dlogit| under the two permutation families."""
    L._seed_all(0)
    mt = match or match_all_hyb(C, K, T)
    m, _ = build_hyb(model_name, C, K, T, mt)
    m.eval()
    with torch.no_grad():
        x = torch.randn(8, C, T)
        z0 = m(x)
        out = {}
        for kind, fn in (("gperm", F.perm_sensor), ("aperm", F.perm_axis),
                         ("axswap", F.perm_axis_swap)):
            ds = []
            for s in (1, 2):
                p = fn(C, s)
                ds.append(float((z0 - m(x[:, p, :])).abs().max().item()))
            out[kind] = max(ds)
    return out
