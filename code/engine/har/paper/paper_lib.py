"""paper_lib -- experiment closure for the "exact label symmetry set encoder" paper.

Reuses, unchanged, every piece of the established pipeline:
    D:\\HU_PAPER\\har\\xdom\\xdom_lib.py     (store IO, per-channel global z-score,
                                            subject-disjoint folds, training loop,
                                            metrics, determinism switches)
    D:\\HU_PAPER\\har\\xdom2\\xdom2_lib.py   (ConcatSetHAR / NoShareSetHAR,
                                            match_params, perturbations, augs)
    D:\\HU_PAPER\\har\\sym\\sym_lib.py       (SetLevHAR, match_lev, aug_perm_p)
    D:\\HU_PAPER\\har\\models\\*             (official TinyHAR / DeepConvLSTM /
                                            CNN-HAR / TinierHAR re-implementations)

NEW in this module
------------------
  CICNN        : literature-style "channel-independent CNN" competitor
                 (SHARED per-channel encoder -> per-channel temporal pool ->
                  FIXED-ORDER concat -> MLP).  Order-sensitive, fixed C.
  FlexSetHAR   : the SetLev-HAR family with explicit ablation knobs
                    agg  in {meanmax, mean, max, sum, attn(PMA)}
                    lev  in {none, z, raw}   (level branch: off / reads the
                                              globally z-scored input / reads the
                                              RAW un-normalised signal)
                    hier in {False, True}    (two-level: pool within each 3-axis
                                              sensor group, then across groups)
                    h    in {8,16,32}        (per-channel encoder width)
                 agg=meanmax, lev=none, h=16 is byte-identical to SetTinyHAR
                 (our `setenc`); agg=meanmax, lev=z with the matched lw is our
                 `setlev`.
  FixedCAdapter: 0-pad / truncate a (B,C,T) tensor to the fixed channel budget of
                 a model that can only consume C == cmax (the official models and
                 CICNN).  Marked "needs zero-fill shim" in every table.

PROTOCOL (frozen for the paper)
    folds = [0,1,2,3] (subject-disjoint), seeds = [0,1]
    AdamW lr=1e-3 wd=1e-4 bs=128 <=25 ep patience=5, class-weighted CE,
    per-epoch cosine, best-on-source-val macro-F1, T=100, 20 Hz, caps
    train<=10000 / val 3000 / test 30000.
    Determinism: cudnn deterministic, TF32 off, all RNGs seeded, re-seed before
    model construction (fixes the seed-before-build pitfall).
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
import torch.nn.functional as F

HAR = os.environ["JORA_HAR_CODE"]
XD = os.path.join(HAR, "xdom")
X2D = os.path.join(HAR, "xdom2")
SYM = os.path.join(HAR, "sym")
for _p in (HAR, XD, X2D, SYM):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xdom_lib as L                      # noqa: E402
import xdom2_lib as X2                    # noqa: E402
import sym_lib as S                       # noqa: E402
from models import build_base             # noqa: E402
from models.tinyhar import TinyHARBackbone  # noqa: E402

DEVICE = L.DEVICE
CFG = dict(L.CFG)
N_FOLDS = L.N_FOLDS
FILTER_NUM = L.FILTER_NUM
DSTAT = 4

FOLDS = [0, 1, 2, 3]
SEEDS = [0, 1]

# datasets used by the paper battlefields
MULTI = ["xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi"]   # C = 15 / 9 / 6
UCI = "xd_UCI_HAR"                                                # C = 3

# battlefield-3 / 4 directions (K=7), identical to xdom2 / sym / dep taskA
DIRS = [
    ("xd_DSADS_multi", "xd_HARTH"),
    ("xd_HARTH_multi", "xd_DSADS"),
    ("xd_PAMAP2_multi", "xd_UCI_HAR"),
    ("xd_UCI_HAR", "xd_PAMAP2_multi"),
]
# few-shot directions actually covered by xdom2 / sym (2 of the 4 above)
FEW_DIRS = [
    ("xd_DSADS_multi", "xd_HARTH"),
    ("xd_PAMAP2_multi", "xd_UCI_HAR"),
]
# heterogeneous multi<->multi directions (K=7), identical to dep section 4
DIRS_XHET = [
    ("xd_DSADS_multi", "xd_HARTH_multi"),
    ("xd_DSADS_multi", "xd_PAMAP2_multi"),
    ("xd_HARTH_multi", "xd_DSADS_multi"),
    ("xd_HARTH_multi", "xd_PAMAP2_multi"),
    ("xd_PAMAP2_multi", "xd_DSADS_multi"),
    ("xd_PAMAP2_multi", "xd_HARTH_multi"),
]

# model groups
OURS = ["setenc", "setlev", "setlev_rot", "setlev_noLev",
        "concat", "noshare", "shamperm", "pad"]
NEW = ["tinyhar", "deepconvlstm", "cnn_har", "tinierhar", "ci_cnn"]
OFFICIAL = {"tinyhar", "deepconvlstm", "cnn_har", "tinierhar"}
FIXED_C = {"tinyhar", "deepconvlstm", "cnn_har", "tinierhar", "ci_cnn"}


# =========================================================================== #
# new models
# =========================================================================== #
class FixedCAdapter(nn.Module):
    """0-pad (or truncate) the channel axis to `cmax`, then call `inner`.

    This is the *zero-fill shim* required to run any fixed-channel-budget model on
    a sensor configuration whose channel count differs from the one it was built
    for.  It is flagged as such everywhere in the paper tables.
    """

    def __init__(self, inner, cmax):
        super().__init__()
        self.inner = inner
        self.cmax = int(cmax)

    def forward(self, x, x_raw=None):
        B, C, T = x.shape
        if C < self.cmax:
            x = torch.cat([x, x.new_zeros(B, self.cmax - C, T)], 1)
        elif C > self.cmax:
            x = x[:, :self.cmax]
        return self.inner(x)

    def feats(self, x):
        x = x if x.shape[1] == self.cmax else (
            torch.cat([x, x.new_zeros(x.shape[0], self.cmax - x.shape[1], x.shape[2])], 1)
            if x.shape[1] < self.cmax else x[:, :self.cmax])
        inner = self.inner
        if hasattr(inner, "extract"):
            return inner.extract(x)
        return inner.feats(x)


class CICNN(nn.Module):
    """Channel-Independent CNN baseline (literature "channel-free" competitor).

    A SHARED per-channel 1-D encoder (byte-identical topology to the set encoder)
    -> per-channel temporal pooling (mean+max) -> FIXED-ORDER concat over channels
    -> MLP.  Channel order matters (position-specific weights in the MLP) and the
    classifier input width is C*2h, so this model can only consume a fixed channel
    count (needs the zero-fill shim when C != cmax).
    """

    def __init__(self, cmax, K, T, h=16, hidden=128, filter_num=FILTER_NUM):
        super().__init__()
        self.cmax, self.h = int(cmax), int(h)
        self.enc = X2.chan_enc(h)
        self.clf = nn.Sequential(
            nn.Linear(2 * h * self.cmax, hidden), nn.ReLU(),
            nn.Dropout(0.1), nn.Linear(hidden, K))

    def _pool(self, x):
        B, C, T = x.shape
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B, C, self.h, T)
        return torch.cat([z.mean(3), z.max(3).values], 2).reshape(B, -1)  # (B,C*2h)

    def feats(self, x):
        return self._pool(x)

    def forward(self, x, x_raw=None):
        return self.clf(self._pool(x))


class FlexSetHAR(nn.Module):
    """SetLev-HAR with ablation knobs (agg / lev / hier / h).

    main : SHARED per-channel encoder -> SYMMETRIC pool (`agg`) -> TinyHAR backbone
    lev  : per-channel low-order stats [mean, std, mean|x|, mean|dx|] of either the
           globally z-scored input (`lev="z"`) or the RAW un-normalised signal
           (`lev="raw"`) -> SHARED MLP -> symmetric pool -> linear head, ADDED to
           the main logits.
    hier : two-level pooling -- pool within each 3-axis sensor group, then pool
           across groups (instead of a flat pool over all channels).
    """

    def __init__(self, K, T, h=16, agg="meanmax", lev="none", hier=False,
                 lw=32, dstat=DSTAT, filter_num=FILTER_NUM, n_axis=3):
        super().__init__()
        self.h, self.agg, self.lev, self.hier = int(h), agg, lev, bool(hier)
        self.n_axis = int(n_axis)
        self.enc = X2.chan_enc(h)
        conv_in = 2 * h if agg == "meanmax" else h   # mean/max/sum/attn -> h
        if self.hier:
            conv_in = 2 * h                       # level-2 pool output is 2h
        self.backbone = TinyHARBackbone(conv_in, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)
        # attention (PMA) query over the channel axis
        if agg == "attn":
            self.q = nn.Parameter(torch.zeros(1, h, 1))
            nn.init.normal_(self.q, std=0.02)
        if lev != "none":
            self.lev_mlp = nn.Sequential(nn.Linear(dstat, lw), nn.ReLU(),
                                         nn.Linear(lw, lw))
            self.lev_head = nn.Linear(2 * lw, K)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _stats(x):
        m = x.mean(2)
        s = x.std(2, unbiased=False)
        ma = x.abs().mean(2)
        d = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(2)
        return torch.stack([m, s, ma, d], dim=-1)                # (B,C,dstat)

    def _pool(self, z):
        """z: (B, C, h, T) -> symmetric aggregation over the channel axis."""
        if self.agg == "meanmax":
            return torch.cat([z.mean(1), z.max(1).values], 1)
        if self.agg == "mean":
            return z.mean(1)
        if self.agg == "max":
            return z.max(1).values
        if self.agg == "sum":
            return z.sum(1)
        if self.agg == "attn":                                    # PMA, 1 seed
            a = torch.softmax((z * self.q).sum(2), dim=1)         # (B,C,T)
            return (a.unsqueeze(2) * z).sum(1)                    # (B,h,T)
        raise KeyError(self.agg)

    def _main(self, x):
        B, C, T = x.shape
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B, C, self.h, T)
        if self.hier:
            chunks = torch.split(z, self.n_axis, dim=1)           # C need not be %3
            within = torch.stack(
                [torch.cat([c.mean(1), c.max(1).values], 1) for c in chunks], 1)
            agg = within.mean(1)                                  # (B,2h,T)
        else:
            agg = self._pool(z)
        return self.backbone(agg)

    def _lev(self, x_raw_or_z):
        st = self._stats(x_raw_or_z)
        e = self.lev_mlp(st)
        return torch.cat([e.mean(1), e.max(1).values], 1)

    def lev_mode(self, mode):
        """inference-time ablation: set the level branch off (logits := main)."""
        self._lev_off = (mode == "off")

    def forward(self, x, x_raw=None):
        logits = self.classifier(self._main(x))
        if self.lev == "none" or getattr(self, "_lev_off", False):
            return logits
        src = x_raw if (self.lev == "raw" and x_raw is not None) else x
        return logits + self.lev_head(self._lev(src))


class FlexSetCtrl(nn.Module):
    """`setlev_noLev` control: same trained SetLevHAR weights, main features only."""

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x, x_raw=None):
        return self.base.classifier(self.base._main(x))

    def feats(self, x):
        return self.base._main(x)


# =========================================================================== #
# builders
# =========================================================================== #
def build_paper(name, cmax, K, T, match, **kw):
    """Build any model used by the paper run scripts.  Returns (model, needs_shim)."""
    if name == "pad":
        return L.PadTinyHAR(cmax, K, T), False
    if name == "setenc":
        return L.SetTinyHAR(cmax, K, T, h=kw.get("h", 16)), False
    if name == "setlev":
        return FlexSetHAR(K, T, h=16, agg="meanmax", lev="z",
                          lw=match["lev_lw"]), False
    if name == "setlev_rot":
        return FlexSetHAR(K, T, h=16, agg="meanmax", lev="z",
                          lw=match["lev_lw"]), False
    if name in ("setlev_noLev",):
        raise NotImplementedError("setlev_noLev is an inference control")
    if name == "concat":
        return X2.ConcatSetHAR(cmax, K, T, w=match["concat_w"]), False
    if name == "noshare":
        return X2.NoShareSetHAR(cmax, K, T, h=match["noshare_h"]), False
    if name == "shamperm":
        return X2.ConcatSetHAR(cmax, K, T, w=match["concat_w"]), False
    if name == "ci_cnn":
        return FixedCAdapter(CICNN(cmax, K, T, h=16), cmax), True
    if name in OFFICIAL:
        inner = build_base(name, cmax, K, T)
        return FixedCAdapter(inner, cmax), True
    # ablation variants -----------------------------------------------------
    if name.startswith("agg_"):
        return FlexSetHAR(K, T, h=16, agg=name[4:], lev="none"), False
    if name.startswith("lev_"):
        return FlexSetHAR(K, T, h=16, agg="meanmax", lev=name[4:],
                          lw=match["lev_lw"]), False
    if name == "hier":
        return FlexSetHAR(K, T, h=16, agg="meanmax", lev="none", hier=True), False
    if name.startswith("h"):
        return FlexSetHAR(K, T, h=int(name[1:]), agg="meanmax", lev="none"), False
    raise KeyError(name)


def match_all(cmax, K, T):
    m = dict(X2.match_params(cmax, K, T))
    m.update({f"lev_{k}": v for k, v in S.match_lev(cmax, K, T).items()})
    return m


# =========================================================================== #
# training (mirrors X2.train_model, adds the raw-signal hook)
# =========================================================================== #
def train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg=CFG, aug=None,
                Xtr_raw=None, Xva_raw=None, verbose=False):
    L._seed_all(seed)
    if L.DET:
        L._det()
    model = model.to(DEVICE)
    cw = L._class_weights(ytr, K)
    Xtr = torch.from_numpy(np.ascontiguousarray(Xtr))
    ytr = torch.from_numpy(np.asarray(ytr)).long()
    Xva = torch.from_numpy(np.ascontiguousarray(Xva))
    Xtr_raw = None if Xtr_raw is None else torch.from_numpy(np.ascontiguousarray(Xtr_raw))
    n = Xtr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["max_epochs"]))
    gen = torch.Generator().manual_seed(seed)
    lossfn = nn.CrossEntropyLoss(weight=cw)
    best_f1, best_sd, bad, ep_run = -1.0, None, 0, 0
    aug_rng = np.random.default_rng(seed * 104729 + 7)

    def fwd(m, xb, xb_raw):
        try:
            return m(xb, xb_raw)
        except TypeError:
            return m(xb)

    t0 = time.time()
    for ep in range(cfg["max_epochs"]):
        ep_run = ep + 1
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg["bs"]):
            idx = perm[i:i + cfg["bs"]]
            xb = Xtr[idx]
            rb = None if Xtr_raw is None else Xtr_raw[idx]
            if aug is not None:
                xb = aug(xb, aug_rng)
                if rb is not None:
                    rb = aug(rb, aug_rng)
            xb = xb.to(DEVICE)
            rb = None if rb is None else rb.to(DEVICE)
            yb = ytr[idx].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            lossfn(fwd(model, xb, rb), yb).backward()
            opt.step()
        sched.step()
        va = Xva.to(DEVICE)
        vr = None if Xva_raw is None else torch.from_numpy(
            np.ascontiguousarray(Xva_raw)).to(DEVICE)
        with torch.no_grad():
            model.eval()
            f1 = L.macro_f1_n(yva, fwd(model, va, vr).float().cpu().numpy().argmax(1), K)
        if verbose:
            print(f"    ep{ep:02d} val={f1:.4f}", flush=True)
        if f1 > best_f1 + 1e-6:
            best_f1, bad = f1, 0
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    train_s = time.time() - t0
    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model, dict(best_val_f1=best_f1, epochs_run=ep_run, train_seconds=train_s)


@torch.no_grad()
def predict_logits(model, X, X_raw=None, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(DEVICE)
        rb = None if X_raw is None else torch.from_numpy(
            np.ascontiguousarray(X_raw[i:i + bs])).to(DEVICE)
        try:
            o = model(xb, rb)
        except TypeError:
            o = model(xb)
        out.append(o.float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0))


def state_hash(model):
    h = hashlib.sha256()
    for k in sorted(model.state_dict()):
        h.update(k.encode())
        h.update(model.state_dict()[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def needs_raw(model):
    return isinstance(model, FlexSetHAR) and model.lev == "raw"


# =========================================================================== #
# run: in-domain training + perturbation evaluation
# =========================================================================== #
def run_indomain(name, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                 aug=None, specs=None, cmax=None, bs_override=None, h=None):
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, n_folds)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    match = match_all(cmax, K, st["T"])
    L._seed_all(seed)
    model, shim = build_paper(model_name, cmax, K, st["T"], match,
                              h=(h or 16))
    raw = needs_raw(model)
    if raw:                                   # level branch reads the RAW signal
        Xtr_r = L.materialize(name, itr, standardize=False)
        Xva_r = L.materialize(name, iva, standardize=False)
        Xte_r = L.materialize(name, ite, standardize=False)
    else:
        Xtr_r = Xva_r = Xte_r = None
    cfgx = dict(cfg)
    if bs_override:
        cfgx["bs"] = bs_override
    p = L.n_params(model)
    model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfgx, aug=aug,
                              Xtr_raw=Xtr_r, Xva_raw=Xva_r)

    specs = specs if specs is not None else X2.perturb_specs(C)
    # guard: a 2-pair swap needs 4 distinct channels -> undefined for C < 4
    specs = [sp for sp in specs
             if not (sp["kind"] == "swap" and 2 * int(sp.get("nswap", 2)) > C)]
    curve = {}
    for sp in specs:
        Xp = X2.apply_perturb(Xte, sp, C_src=C)
        Xp_r = (X2.apply_perturb(Xte_r, sp, C_src=C) if Xte_r is not None else None)
        f1 = L.macro_f1_n(yte, predict_logits(model, Xp, Xp_r).argmax(1), K)
        curve[X2.spec_name(sp)] = float(f1)
    # channel-permutation max|dlogit| (exactness evidence)
    perm = np.random.default_rng(seed * 7919 + 13).permutation(C)
    Xte_p = np.ascontiguousarray(Xte[:, perm, :])
    Z0 = predict_logits(model, Xte, Xte_r)
    Z1 = predict_logits(model, Xte_p, Xte_r)
    maxdl = float(np.abs(Z0 - Z1).max()) if Z0.size else 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(dataset=name, model=model_name, fold=int(fold), seed=int(seed), K=K,
                C=C, cmax=cmax, T=int(st["T"]), n_train=int(len(itr)),
                n_test=int(len(ite)), aug=(getattr(aug, "__name__", "none") or "none"),
                needs_shim=bool(shim), n_params=p, match=match, curve=curve,
                perm_max_dlogit=maxdl, raw=bool(raw),
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=state_hash(model))


# =========================================================================== #
# run: cross-dataset zero-shot (heterogeneous channel counts)
# =========================================================================== #
def run_xdomain(src, tgt, model_name, fold, seed, cmax=None, n_folds=N_FOLDS,
                cfg=CFG, info=None, bs_override=None, h=None):
    L._seed_all(seed)
    if L.DET:
        L._det()
    info = info or L.common_classes(src, tgt)
    common, K = info["common"], info["K"]
    st_s = L.load(src)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st_s["subj"]), n_folds, fold, seed=0)
    rs, rt = L.remap(st_s["y"], common), L.remap(L.load(tgt)["y"], common)

    def pick(store, subj, cls_idx, cap, s):
        m = (np.isin(store["subj"], np.asarray(subj)) if subj is not None
             else np.ones(store["N"], bool))
        m &= cls_idx >= 0
        return L.cap_idx(np.flatnonzero(m), cap, seed=s)

    st_t = L.load(tgt)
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
    match = match_all(cmax, K, st_s["T"])
    L._seed_all(seed)
    model, shim = build_paper(model_name, cmax, K, st_s["T"], match, h=(h or 16))
    raw = needs_raw(model)
    if raw:
        Xtr_r = L.materialize(src, itr, standardize=False)
        Xva_r = L.materialize(src, iva, standardize=False)
        Xte_r = L.materialize(src, ite, standardize=False)
        Xtg_r = L.materialize(tgt, itg, standardize=False)
    else:
        Xtr_r = Xva_r = Xte_r = Xtg_r = None
    cfgx = dict(cfg)
    if bs_override:
        cfgx["bs"] = bs_override
    p = L.n_params(model)
    model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfgx,
                              Xtr_raw=Xtr_r, Xva_raw=Xva_r)
    f1_in = L.macro_f1_n(yte, predict_logits(model, Xte, Xte_r).argmax(1), K)
    Z_tg = predict_logits(model, Xtg, Xtg_r)
    f1_cross = L.macro_f1_n(ytg, Z_tg.argmax(1), K)
    # target channel permutation
    perm = np.random.default_rng(seed * 7919 + 13).permutation(ct)
    Xtg_p = np.ascontiguousarray(Xtg[:, perm, :])
    Z_tg_p = predict_logits(model, Xtg_p, Xtg_r)
    f1_sham = L.macro_f1_n(ytg, Z_tg_p.argmax(1), K)
    maxdl = float(np.abs(Z_tg - Z_tg_p).max()) if Z_tg.size else 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(src=src, tgt=tgt, model=model_name, fold=int(fold), seed=int(seed),
                K=K, common=common, Cs=cs, Ct=ct, cmax=cmax, T=int(st_s["T"]),
                n_train=int(len(itr)), n_test_tgt=int(len(itg)), needs_shim=bool(shim),
                f1_in=f1_in, f1_cross=f1_cross, f1_cross_sham=f1_sham,
                sham_drop_pp=(f1_sham - f1_cross) * 100.0, sham_max_dlogit=maxdl,
                n_params=p, match=match, raw=bool(raw),
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=state_hash(model))


# =========================================================================== #
# run: few-shot cross-domain linear probe
# =========================================================================== #
def run_fewshot(src, tgt, model_name, fold, seed, shots=(1, 5, 10), n_folds=N_FOLDS,
                cfg=CFG, probe_seeds=(0,), bs_override=None, h=None):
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
    cmax = int(max(Xtr.shape[1], st_t["C"]))
    match = match_all(cmax, K, st_s["T"])
    L._seed_all(seed)
    model, shim = build_paper(model_name, cmax, K, st_s["T"], match, h=(h or 16))
    raw = needs_raw(model)
    Xtr_r = L.materialize(src, itr, standardize=False) if raw else None
    Xva_r = L.materialize(src, iva, standardize=False) if raw else None
    cfgx = dict(cfg)
    if bs_override:
        cfgx["bs"] = bs_override
    model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfgx,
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
    Fsup = (_feats_raw(model, Xsup, Xsup_r) if isinstance(model, FlexSetHAR)
            else X2.model_feats(model, Xsup))
    Fqry = (_feats_raw(model, Xqry, Xqry_r) if isinstance(model, FlexSetHAR)
            else X2.model_feats(model, Xqry))
    try:
        zs = float(L.macro_f1_n(yqry, predict_logits(model, Xqry, Xqry_r).argmax(1), K))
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
                feat_dim=int(Fsup.shape[1]), needs_shim=bool(shim), raw=bool(raw),
                n_params=L.n_params(model), shots=list(shots),
                probe_seeds=[int(q) for q in probe_seeds], probe_by_seed=by_seed,
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb())


def _feats_raw(model, X, X_raw):
    """Feature extraction mirroring sym.SetLevHAR.feats (main || level branch)."""
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + 1024])).to(DEVICE)
            rb = None if X_raw is None else torch.from_numpy(
                np.ascontiguousarray(X_raw[i:i + 1024])).to(DEVICE)
            main = model._main(xb)
            if model.lev != "none":
                src = rb if (model.lev == "raw" and rb is not None) else xb
                main = torch.cat([main, model._lev(src)], 1)
            out.append(main.float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0))


# =========================================================================== #
# Random Forest (reuse xdom_lib features/protocol, official hyper-params)
# =========================================================================== #
def run_rf(name, fold, seed, n_folds=N_FOLDS, cap_train=20000, cap_test=30000):
    from sklearn.ensemble import RandomForestClassifier
    st = L.load(name)
    present = sorted(int(c) for c in st["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    y = np.array([lut[int(v)] for v in st["y"]], dtype=np.int64)
    K = len(present)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)

    def pick(subj, cap, s):
        m = np.isin(st["subj"], np.asarray(subj))
        return L.cap_idx(np.flatnonzero(m), cap, seed=s)

    itr, ite = pick(tr_s, cap_train, 31), pick(te_s, cap_test, 32)
    Ftr = L.rf_features(L.materialize(name, itr))
    Fte = L.rf_features(L.materialize(name, ite))
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=10,
                                random_state=42, n_jobs=1)
    rf.fit(Ftr, y[itr])
    pred = rf.predict(Fte)
    # channel permutation of the test windows
    perm = np.random.default_rng(seed * 7919 + 13).permutation(st["C"])
    Xte = L.materialize(name, ite)
    Fte_p = L.rf_features(np.ascontiguousarray(Xte[:, perm, :]))
    f1 = L.macro_f1_n(y[ite], pred, K)
    f1_p = L.macro_f1_n(y[ite], rf.predict(Fte_p), K)
    return dict(dataset=name, model="rf", fold=int(fold), seed=int(seed), K=K,
                C=st["C"], T=int(st["T"]), n_train=int(len(itr)), n_test=int(len(ite)),
                needs_shim=False, n_params=int(sum(t.tree_.node_count for t in rf.estimators_)),
                curve={"full": float(f1), "perm1": float(f1_p), "perm2": float(f1_p)},
                perm_max_dlogit=float("nan"), train_seconds=float("nan"),
                peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# determinism
# =========================================================================== #
def det_hash_short(name, model_name, fold=0, seed=0, n_folds=2, cfg=None, h=None):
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
        match = match_all(cmax, K, st["T"])
        L._seed_all(seed)
        model, _ = build_paper(model_name, cmax, K, st["T"], match, h=(h or 16))
        raw = needs_raw(model)
        Xtr_r = L.materialize(name, itr, standardize=False) if raw else None
        Xva_r = L.materialize(name, iva, standardize=False) if raw else None
        model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg,
                                  Xtr_raw=Xtr_r, Xva_raw=Xva_r)
        return state_hash(model), hist
    finally:
        L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = old
