"""final_lib -- closure layer for the paper's FINAL configuration.

Reuses, unchanged, the confirmed pipeline:
    hyb_lib  (run_indomain_hyb / run_xhet_hyb / run_fewshot_hyb, aug factory,
              hybrid fusion models, build_hyb, match_all_hyb, det_hash_short)
    fix_lib  (SetFixHAR, permutation split perm_sensor/perm_axis/perm_axis_swap,
              fix_specs, group_enc, FIX_VARIANTS)
    xdom_lib / xdom2_lib / sym_lib / paper_lib / dep_lib  (IO, folds, metrics,
              training loop, determinism, drop battery, MACs)

NEW here (only what the final closure needs):
  * SetFixGen  : the SetFix-Lev family with explicit ABLATION knobs
                 within in {mix(1x1), timeconv(k=5), sym(symmetric within-block pool)}
                 pool   in {meanmax, mean, max, sum, attn(PMA)}
                 share  bool  (shared per-axis encoder vs per-POSITION encoders)
                 lev    in {none, z, raw}
                 matched to the setenc parameter budget (<=1% where reachable)
  * build_final / match_final : dispatch ablation names, else delegate to hyb_lib
  * run_indomain_final         : in-domain run glue that can build ablation models
  * det_hash_final             : bit-exact determinism helper for the above

Nothing in the confirmed pipeline is modified.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn

HAR = os.environ["JORA_HAR_CODE"]
for _p in (os.path.join(HAR, "hyb"), os.path.join(HAR, "fix"),
           os.path.join(HAR, "sym"), os.path.join(HAR, "paper"),
           os.path.join(HAR, "xdom2"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "dep")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hyb_lib as H            # noqa: E402
import fix_lib as F            # noqa: E402
import xdom_lib as L           # noqa: E402
import xdom2_lib as X2         # noqa: E402
import paper_lib as P          # noqa: E402
from models.tinyhar import TinyHARBackbone  # noqa: E402

N_AXIS = 3
DSTAT = 4
D_UNIF = 64
MULTI = list(H.MULTI)
DIRS_XHET = list(P.DIRS_XHET)
FEW_DIRS = list(P.FEW_DIRS)


# ------------------------------------------------------------------ axin probe
def perm_axis_within(C, seed, n_axis=N_AXIS):
    """Permute the n_axis axes WITHIN each sensor block (block order preserved).

    This is the canonical "over-invariance" probe: `setenc` (and any model that
    pools symmetrically within a block) is EXACTLY invariant to it, whereas a
    model that keeps a fixed axis order (`setfix`) must lose accuracy.
    """
    A = n_axis
    Sb = C // A
    rng = np.random.default_rng(8600 + int(seed) * 101 + int(C))
    p = np.empty(C, np.int64)
    for s in range(Sb):
        p[s * A:(s + 1) * A] = s * A + rng.permutation(A)
    if Sb * A < C:
        p[Sb * A:] = np.arange(Sb * A, C)
    return p


_orig_apply_fix = F.apply_fix


def _apply_fix(X, spec, C=None):
    if spec.get("kind") == "axin":
        return np.ascontiguousarray(np.asarray(X)[:, perm_axis_within(
            np.asarray(X).shape[1] if C is None else C, spec["seed"]), :])
    return _orig_apply_fix(X, spec, C)


F.apply_fix = _apply_fix

# permutation battery used by every `final` run (adds the within-block axis perm)
FINAL_SPECS = [dict(kind="full"),
               dict(kind="gperm", seed=1), dict(kind="gperm", seed=2),
               dict(kind="aperm", seed=1), dict(kind="aperm", seed=2),
               dict(kind="axin", seed=1), dict(kind="axswap", seed=1)]

# ------------------------------------------------------------------ registry
# the 6 methods carried by the final paper table (aug given as (mode, p))
METH = [
    ("setfix_lev|full|0.25", "setfix_lev", ("full", 0.25)),
    ("hyb_sum",              "hyb_sum",    None),
    ("concat",               "concat",     None),
    ("setenc",               "setenc",     None),
    ("setfix",               "setfix",     None),
    ("ci_cnn",               "ci_cnn",     None),
]
METH_CFGS = [m[0] for m in METH]


def aug_of(cfg):
    for c, m, a in METH:
        if c == cfg:
            return a
    raise KeyError(cfg)


def model_of(cfg):
    for c, m, a in METH:
        if c == cfg:
            return m
    raise KeyError(cfg)


def make(cfg):
    a = aug_of(cfg)
    return None if a is None else H.make_aug(a[0], a[1])


# =========================================================================== #
# ablation models
# =========================================================================== #
ABL_SPECS = {
    # name            within      pool       share  lev    gk
    "abl_sym":     dict(within="sym",      pool="meanmax", share=True,  lev="none", gk=1),
    "abl_mean":    dict(within="mix",      pool="mean",    share=True,  lev="none", gk=1),
    "abl_max":     dict(within="mix",      pool="max",     share=True,  lev="none", gk=1),
    "abl_attn":    dict(within="mix",      pool="attn",    share=True,  lev="none", gk=1),
    "abl_noshare": dict(within="mix",      pool="meanmax", share=False, lev="none", gk=1),
    "abl_levraw":  dict(within="mix",      pool="meanmax", share=True,  lev="raw",  gk=1),
}
ABL_NAMES = list(ABL_SPECS)


class SetFixGen(nn.Module):
    """SetFix-Lev family with ablation knobs (see ABL_SPECS).

    within = "mix"      : per-block concat of the A axis tokens -> shared
                          ASYMMETRIC 1x1 conv (per-timestep cross-axis mixing),
                          width g.  (== the paper's `setfix`)
    within = "timeconv" : same but a temporal conv (k=5).           (== setfix_gk5)
    within = "sym"      : per-block SYMMETRIC pool over the A axes (mean+max)
                          -> 1x1 projection to width g (axis order destroyed).
    pool   = symmetric aggregation ACROSS blocks (meanmax/mean/max/sum/attn).
    share  = False      : per-POSITION encoders (weights not shared across channels).
    lev    = none | z | raw   (absolute-level bypass).
    """

    def __init__(self, cmax, K, T, h=16, g=15, n_axis=N_AXIS, within="mix", gk=1,
                 pool="meanmax", share=True, lev="none", lw=32, dstat=DSTAT,
                 filter_num=L.FILTER_NUM):
        super().__init__()
        self.h, self.g, self.n_axis = int(h), int(g), int(n_axis)
        self.within, self.gk, self.pool, self.share, self.lev = \
            within, int(gk), pool, bool(share), lev
        self.cmax = int(cmax)
        if share:
            self.enc = X2.chan_enc(self.h)
        else:
            self.encs = nn.ModuleList([X2.chan_enc(self.h) for _ in range(self.cmax)])
        if within in ("mix", "timeconv"):
            k = 5 if within == "timeconv" else int(gk)
            self.genc = F.group_enc(n_axis * self.h, self.g, k=k)
            w = self.g
        elif within == "sym":
            self.proj = nn.Sequential(nn.Conv1d(2 * self.h, self.g, 1), nn.ReLU())
            w = self.g
        else:
            raise KeyError(within)
        self.w = w
        in_ch = 2 * w if pool == "meanmax" else w
        self.backbone = TinyHARBackbone(in_ch, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)
        if pool == "attn":
            self.q = nn.Parameter(torch.zeros(1, w, 1))
            nn.init.normal_(self.q, std=0.02)
        if lev != "none":
            self.lev_mlp = nn.Sequential(nn.Linear(dstat, lw), nn.ReLU(),
                                         nn.Linear(lw, lw))
            self.lev_head = nn.Linear(2 * lw, K)

    @staticmethod
    def _stats(x):
        m = x.mean(2)
        s = x.std(2, unbiased=False)
        ma = x.abs().mean(2)
        d = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(2)
        return torch.stack([m, s, ma, d], dim=-1)

    def _blocks(self, x):
        B, C, T = x.shape
        A = self.n_axis
        if C % A:
            pad = A - (C % A)
            x = torch.cat([x, x.new_zeros(B, pad, T)], 1)
            C += pad
        Sb = C // A
        if self.share:
            z = self.enc(x.reshape(B * C, 1, T))
        else:
            cc = min(C, self.cmax)
            zs = [self.encs[i](x[:, i:i + 1, :]) for i in range(cc)]
            z = torch.stack(zs, 1).reshape(B * C, self.h, T)
        z = z.reshape(B, Sb, A, self.h, T)
        if self.within in ("mix", "timeconv"):
            zg = self.genc(z.reshape(B * Sb, A * self.h, T)).reshape(B, Sb, self.g, T)
        else:                                             # sym within-block pool
            zm = torch.cat([z.mean(2), z.max(2).values], 2)     # (B,Sb,2h,T)
            zg = self.proj(zm.reshape(B * Sb, 2 * self.h, T)).reshape(B, Sb, self.g, T)
        return zg

    def _main(self, x):
        zg = self._blocks(x)
        if self.pool == "meanmax":
            agg = torch.cat([zg.mean(1), zg.max(1).values], 1)
        elif self.pool == "mean":
            agg = zg.mean(1)
        elif self.pool == "max":
            agg = zg.max(1).values
        elif self.pool == "sum":
            agg = zg.sum(1)
        elif self.pool == "attn":
            a = torch.softmax((zg * self.q).sum(2), dim=1)
            agg = (a.unsqueeze(2) * zg).sum(1)
        else:
            raise KeyError(self.pool)
        return self.backbone(agg)

    def _lev(self, x):
        e = self.lev_mlp(self._stats(x))
        return torch.cat([e.mean(1), e.max(1).values], 1)

    def feats(self, x, x_raw=None):
        return self._main(x)

    def forward(self, x, x_raw=None):
        logits = self.classifier(self._main(x))
        if self.lev == "none":
            return logits
        src = x_raw if (self.lev == "raw" and x_raw is not None) else x
        return logits + self.lev_head(self._lev(src))


_AM = {}


def match_abl(name, cmax, K, T, filter_num=L.FILTER_NUM):
    """Search the width knob so the ablation matches the setenc budget (<=1%).

    NOTE: constructing candidate modules initialises their parameters with the
    *global* torch RNG.  The whole search is therefore wrapped in a forked RNG so
    that matching is RNG-NEUTRAL and the final model build is bit-identical
    whether or not this search is memoised (otherwise the first call of each
    (name, C) key would silently use a different init than all later calls).
    """
    key = (name, int(cmax), int(K), int(T))
    if key in _AM:
        return _AM[key]
    with torch.random.fork_rng(devices=[]):
        out = _match_abl_impl(name, cmax, K, T, filter_num)
    _AM[key] = out
    return out


def _match_abl_impl(name, cmax, K, T, filter_num=L.FILTER_NUM):
    sp = ABL_SPECS[name]
    target = L.n_params(L.SetTinyHAR(cmax, K, T, h=16, filter_num=filter_num))
    if not sp["share"]:
        hh = list(range(4, 17))
    else:
        hh = [16]
    best = None
    for h in hh:
        for g in range(2, 65):
            p = L.n_params(SetFixGen(cmax, K, T, h=h, g=g, within=sp["within"],
                                     gk=sp["gk"], pool=sp["pool"], share=sp["share"],
                                     lev=sp["lev"], filter_num=filter_num))
            d = (p - target) / target
            if best is None or abs(d) < abs(best[0]):
                best = (d, h, g, p)
    d, h, g, p = best
    lw = None
    if sp["lev"] != "none":
        # target = setlev budget
        import sym_lib as S
        tgt = S.match_lev(cmax, K, T, h=16)["setlev_params"]
        best2 = None
        for lwv in range(8, 65):
            pl = L.n_params(SetFixGen(cmax, K, T, h=h, g=g, within=sp["within"],
                                      gk=sp["gk"], pool=sp["pool"], share=sp["share"],
                                      lev=sp["lev"], lw=lwv, filter_num=filter_num))
            dl = (pl - tgt) / tgt
            if best2 is None or abs(dl) < abs(best2[0]):
                best2 = (dl, lwv, pl)
        lw, p = best2[1], best2[2]
        d = (p - tgt) / tgt
    out = dict(name=name, h=int(h), g=int(g), params=int(p), diff=float(d),
               target=int(target), lw=(None if lw is None else int(lw)),
               **{k: sp[k] for k in ("within", "gk", "pool", "share", "lev")})
    return out


def build_abl(name, cmax, K, T, m=None):
    m = m or match_abl(name, cmax, K, T)
    kw = dict(h=m["h"], g=m["g"], within=m["within"], gk=m["gk"],
              pool=m["pool"], share=m["share"], lev=m["lev"])
    if m["lw"] is not None:
        kw["lw"] = m["lw"]
    return SetFixGen(cmax, K, T, **kw)


def is_abl(name):
    return name in ABL_SPECS


def is_final_set_like(name):
    """Models that natively accept a reduced channel set (native drop convention)."""
    return F.is_set_model(name) or H.is_hybrid(name) or is_abl(name)


def build_final(name, cmax, K, T, match, h=None):
    if is_abl(name):
        return build_abl(name, cmax, K, T), False
    return H.build_hyb(name, cmax, K, T, match, h=h)


def match_final(cmax, K, T):
    return H.match_all_hyb(cmax, K, T)


# =========================================================================== #
# run glue (in-domain) that can build convolution-ablation models
# =========================================================================== #
def run_indomain_final(name, model_name, fold, seed, n_folds=L.N_FOLDS, cfg=None,
                       aug=None, specs=None, cmax=None, with_drops=True, n_seed=2):
    cfg = dict(cfg or H.CFG)
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, n_folds)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    match = match_final(cmax, K, st["T"])
    L._seed_all(seed)
    model, shim = build_final(model_name, cmax, K, st["T"], match)
    pcount = L.n_params(model)
    raw = P.needs_raw(model) if not isinstance(model, SetFixGen) else (model.lev == "raw")
    if raw:
        Xtr_r = L.materialize(name, itr, standardize=False)
        Xva_r = L.materialize(name, iva, standardize=False)
        Xte_r = L.materialize(name, ite, standardize=False)
    else:
        Xtr_r = Xva_r = Xte_r = None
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
        is_set = is_final_set_like(model_name)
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
                h=(None if model_name in ABL_SPECS else None),
                match=match, curve=curve, drops=drops, perm_max_dlogit=maxdl,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=P.state_hash(model))


# =========================================================================== #
# determinism
# =========================================================================== #
def det_hash_final(name, model_name, fold=0, seed=0, n_folds=2, cfg=None,
                   unified=None, aug=None):
    cfg = dict(cfg or H.CFG)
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
        match = match_final(cmax, K, st["T"])
        L._seed_all(seed)
        base, _ = build_final(model_name, cmax, K, st["T"], match)
        if unified is not None:
            base = H.NeckHyb(base, H.natural_dim_hyb(base, cmax, st["T"]), int(unified), K)
        model, hist = P.train_model(base, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)
        return P.state_hash(model), hist
    finally:
        L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = old
