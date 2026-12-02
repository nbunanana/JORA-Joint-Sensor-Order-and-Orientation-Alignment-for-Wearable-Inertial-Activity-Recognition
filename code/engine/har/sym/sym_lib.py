"""sym_lib -- "exact symmetry + retained asymmetry" study.

Builds on  D:\\HU_PAPER\\har\\xdom2\\xdom2_lib.py  (which itself builds on
D:\\HU_PAPER\\har\\xdom\\xdom_lib.py).  Everything (store IO, per-channel global
z-normalisation, subject-disjoint folds, training loop, metrics, determinism
switches) is REUSED unchanged; this module only adds a new model family member
and the run glue needed for the two decisive gaps.

NEW MODEL
    SetLevHAR ("setlev") :  setenc  +  a *permutation-invariant* level branch.
        main  : shared per-channel encoder -> symmetric pool(mean+max) -> TinyHAR
                backbone -> linear head                       (== setenc)
        lev   : per-channel low-order statistics
                [mean, std, mean|x|, mean|dx|]  (window mean == DC/low-pass ->
                absolute level / gravity) -> SHARED per-channel MLP -> symmetric
                pool(mean+max) -> linear head, ADDED to the main logits.
        => permutation invariant (order of channels irrelevant, the level stats
           are pooled as a *set*), but NOT rotation/gravity invariant (the stats
           change under rotation) -- i.e. it keeps the asymmetric information the
           symmetric encoder throws away.
        inference-time ablations (free, no retrain):
            lev_mode="off"  -> lev branch zeroed  (logits := main)
            lev_mode="shuf" -> batch-order-flipped level stats (breaks the
                               window<->stat association)

TASK A (gap 1)  augmentation-strength sweep for `shamperm` (random channel
        permutation with probability p per training batch).  Question: can data
        augmentation drive the permutation drop to <=1pp, making the exact
        architecture unnecessary?

TASK B (gap 2)  matched-capacity family  {setenc, setlev, setlev+rot, concat,
        shamperm} on three battlegrounds (in-domain perturbation / cross-domain
        zero-shot / few-shot).

PARAMETER MATCHING:  concat/noshare matched to setenc (xdom2), setlev matched to
        setenc by choosing the shared-lev-MLP width lw so that |dparams| <= 1%.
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
XDOM2 = os.path.join(HAR, "xdom2")
XD = os.path.join(HAR, "xdom")
for _p in (HAR, XDOM2, XD):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from xdom_lib import TinyHARBackbone  # noqa: E402
import xdom2_lib as X2  # noqa: E402

L = X2.L
DEVICE = L.DEVICE
CFG = dict(L.CFG)
N_FOLDS = L.N_FOLDS
DSTAT = 4                      # [mean, std, mean|x|, mean|dx|]
MODELS = ["pad", "setenc", "concat", "noshare", "shamperm", "setlev"]


# =========================================================================== #
# model
# =========================================================================== #
class SetLevHAR(nn.Module):
    """setenc + permutation-invariant absolute-level (gravity) branch."""

    def __init__(self, K, T, h=16, lw=32, dstat=DSTAT, filter_num=L.FILTER_NUM):
        super().__init__()
        self.h, self.lw, self.dstat = int(h), int(lw), int(dstat)
        self.enc = X2.chan_enc(h)
        self.backbone = TinyHARBackbone(2 * h, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)
        self.lev_mlp = nn.Sequential(nn.Linear(dstat, lw), nn.ReLU(),
                                     nn.Linear(lw, lw))
        self.lev_head = nn.Linear(2 * lw, K)
        self.lev_mode = "full"          # full | off | shuf   (inference ablation)

    def _stats(self, x):
        m = x.mean(2)
        s = x.std(2, unbiased=False)
        ma = x.abs().mean(2)
        d = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(2)
        return torch.stack([m, s, ma, d], dim=-1)              # (B,C,dstat)

    def _main(self, x):
        B, C, T = x.shape
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B, C, -1, T)
        agg = torch.cat([z.mean(1), z.max(1).values], 1)       # (B,2h,T)
        return self.backbone(agg)                              # (B,2F)

    def _lev(self, x):
        st = self._stats(x)
        if self.lev_mode == "shuf":
            st = st.flip(0)                                    # deterministic break
        e = self.lev_mlp(st)                                   # (B,C,lw)
        return torch.cat([e.mean(1), e.max(1).values], 1)      # (B,2lw)

    def feats(self, x):
        main = self._main(x)
        if self.lev_mode == "off":
            return main
        return torch.cat([main, self._lev(x)], 1)              # (B,2F+2lw)

    def forward(self, x):
        logits = self.classifier(self._main(x))
        if self.lev_mode == "off":
            return logits
        return logits + self.lev_head(self._lev(x))


# =========================================================================== #
# parameter matching
# =========================================================================== #
def lev_params(lw, K, dstat=DSTAT):
    """params of the shared lev MLP + head."""
    return lw * lw + lw * (dstat + 2 + 2 * K) + K


def match_lev(cmax, K, T, h=16, tol=0.01, filter_num=L.FILTER_NUM):
    """Largest shared-lev-MLP width lw whose added params stay <= tol of setenc."""
    base = L.n_params(L.SetTinyHAR(cmax, K, T, h=h, filter_num=filter_num))
    best = None
    for lw in range(8, 65):
        p = lev_params(lw, K)
        d = p / base
        if d <= tol and (best is None or lw > best[0]):
            best = (lw, p, d)
    lw, p, d = best
    return dict(lw=int(lw), lev_params=int(p), base_setenc_params=int(base),
                setlev_params=int(base + p), diff_frac=float(d),
                dstat=int(DSTAT))


_BUILD_MATCH = {}


def all_matches(cmax, K, T):
    key = (int(cmax), int(K), int(T))
    if key not in _BUILD_MATCH:
        m = dict(X2.match_params(cmax, K, T))
        m.update({f"lev_{k}": v for k, v in match_lev(cmax, K, T).items()})
        _BUILD_MATCH[key] = m
    return _BUILD_MATCH[key]


def build(name, K, T, match, h=16, filter_num=L.FILTER_NUM):
    if name == "pad":
        return L.PadTinyHAR(match["cmax"], K, T)
    if name == "setenc":
        return L.SetTinyHAR(match["cmax"], K, T, h=h, filter_num=filter_num)
    if name in ("concat", "shamperm"):
        return X2.ConcatSetHAR(match["cmax"], K, T, h=h, w=match["concat_w"],
                               filter_num=filter_num)
    if name == "noshare":
        return X2.NoShareSetHAR(match["cmax"], K, T, h=match["noshare_h"],
                                filter_num=filter_num)
    if name == "setlev":
        return SetLevHAR(K, T, h=h, lw=match["lev_lw"], filter_num=filter_num)
    raise KeyError(name)


# =========================================================================== #
# augmentations
# =========================================================================== #
def aug_perm_p(p):
    """Random channel permutation applied with probability p per training batch."""
    def f(xb, rng):
        if rng.random() < p:
            return X2.aug_perm(xb, rng)
        return xb
    f.__name__ = f"perm_p{p:g}"
    return f


def shamperm_aug(model_name, p):
    return aug_perm_p(p) if model_name == "shamperm" else None


# =========================================================================== #
# run: in-domain training + perturbation evaluation (+ lev ablations)
# =========================================================================== #
def run_indomain_once(name, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                      aug=None, specs=None, p=None, cmax=None, lev_ablate=True):
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, n_folds)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    match = all_matches(cmax, K, st["T"])
    if model_name == "shamperm":
        aug = aug_perm_p(1.0 if p is None else float(p))
    L._seed_all(seed)
    model = build(model_name, K, st["T"], match)
    pcount = L.n_params(model)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)

    specs = specs if specs is not None else X2.perturb_specs(C)
    curve = {}
    for sp in specs:
        Xp = X2.apply_perturb(Xte, sp, C_src=C)
        f1 = L.macro_f1_n(yte, L.predict_logits(model, Xp).argmax(1), K)
        curve[X2.spec_name(sp)] = float(f1)
    ablate = {}
    if lev_ablate and isinstance(model, SetLevHAR):
        for mode in ("off", "shuf"):
            model.lev_mode = mode
            for sp in specs:
                Xp = X2.apply_perturb(Xte, sp, C_src=C)
                f1 = L.macro_f1_n(yte, L.predict_logits(model, Xp).argmax(1), K)
                ablate[f"{mode}:{X2.spec_name(sp)}"] = float(f1)
        model.lev_mode = "full"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(dataset=name, model=model_name, fold=int(fold), seed=int(seed), K=K,
                C=C, cmax=cmax, T=int(st["T"]), n_train=int(len(itr)),
                n_test=int(len(ite)), aug=(aug.__name__ if aug else "none"),
                p=(None if p is None else float(p)),
                n_params=pcount, match=match, curve=curve, ablate=ablate,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# run: cross-dataset zero-shot (matched family)
# =========================================================================== #
def run_taskA_once(src, tgt, model_name, fold, seed, cmax=None, n_folds=N_FOLDS,
                   cfg=CFG, info=None, p=None, lev_ablate=True, aug=None,):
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
    match = all_matches(cmax, K, st_s["T"])
    if model_name == "shamperm":
        aug = aug_perm_p(1.0 if p is None else float(p))
    L._seed_all(seed)
    model = build(model_name, K, st_s["T"], match)
    pcount = L.n_params(model)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)

    Z_te = L.predict_logits(model, Xte)
    Z_tg = L.predict_logits(model, Xtg)
    f1_in = L.macro_f1_n(yte, Z_te.argmax(1), K)
    f1_cross = L.macro_f1_n(ytg, Z_tg.argmax(1), K)

    perm = np.random.default_rng(seed * 7919 + 13).permutation(ct)
    Xtg_p = np.ascontiguousarray(Xtg[:, perm, :])
    Z_tg_p = L.predict_logits(model, Xtg_p)
    f1_sham = L.macro_f1_n(ytg, Z_tg_p.argmax(1), K)
    logit_diff = float(np.abs(Z_tg - Z_tg_p).max()) if Z_tg.size else 0.0

    ablate = {}
    if lev_ablate and isinstance(model, SetLevHAR):
        model.lev_mode = "off"
        Z_off = L.predict_logits(model, Xtg)
        model.lev_mode = "full"
        ablate["off:cross"] = float(L.macro_f1_n(ytg, Z_off.argmax(1), K))

    t0 = time.time()
    _ = L.predict_logits(model, Xtg)
    infer_s = time.time() - t0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(src=src, tgt=tgt, model=model_name, fold=int(fold), seed=int(seed),
                K=K, common=common, Cs=cs, Ct=ct, cmax=cmax, T=int(st_s["T"]),
                n_train=int(len(itr)), n_test_tgt=int(len(itg)),
                p=(None if p is None else float(p)),
                f1_in=f1_in, f1_cross=f1_cross, f1_cross_sham=f1_sham,
                sham_drop_pp=(f1_sham - f1_cross) * 100.0,
                sham_logit_maxdiff=logit_diff, ablate=ablate,
                n_params=pcount, match=match,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                infer_ms_per_window=1000.0 * infer_s / max(1, len(itg)),
                state_hash=X2.state_hash(model))


# =========================================================================== #
# run: few-shot cross-domain linear probe
# =========================================================================== #
def run_fewshot_once(src, tgt, model_name, fold, seed, shots=(1, 5, 10),
                     n_folds=N_FOLDS, cfg=CFG, probe_seeds=(0,), p=None, aug=None,
                     lev_off=False):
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
    match = all_matches(cmax, K, st_s["T"])
    if model_name == "shamperm":
        aug = aug_perm_p(1.0 if p is None else float(p))
    L._seed_all(seed)
    model = build(model_name, K, st_s["T"], match)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)
    if lev_off and isinstance(model, SetLevHAR):
        model.lev_mode = "off"            # probe / zero-shot use main features only

    groups = L.subj_folds(np.unique(st_t["subj"]), n_folds, seed=0)
    sup_subj = sorted(set(groups[fold]) | set(groups[(fold + 1) % n_folds]))
    qry_subj = sorted(set(groups[(fold + 2) % n_folds]) | set(groups[(fold + 3) % n_folds]))
    all_t = np.flatnonzero(rt >= 0)
    t_subj = st_t["subj"][all_t]
    sup_idx = L.cap_idx(all_t[np.isin(t_subj, np.asarray(sup_subj))], 8000, seed=15)
    qry_idx = L.cap_idx(all_t[np.isin(t_subj, np.asarray(qry_subj))], L.CAP_TEST, seed=14)
    Xsup, ysup = L.materialize(tgt, sup_idx), rt[sup_idx]
    Xqry, yqry = L.materialize(tgt, qry_idx), rt[qry_idx]
    Fsup = X2.model_feats(model, Xsup)
    Fqry = X2.model_feats(model, Xqry)
    zs = float(L.macro_f1_n(yqry, L.predict_logits(model, Xqry).argmax(1), K))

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
                feat_dim=int(Fsup.shape[1]),
                p=(None if p is None else float(p)),
                n_params=L.n_params(model), shots=list(shots),
                probe_seeds=[int(q) for q in probe_seeds], probe_by_seed=by_seed,
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# determinism helper
# =========================================================================== #
def make_hash_after_short_train(name, model_name, fold=0, seed=0, n_folds=2, cfg=None,
                                p=None):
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
        match = all_matches(cmax, K, st["T"])
        aug = aug_perm_p(0.5 if p is None else float(p)) if model_name == "shamperm" else None
        L._seed_all(seed)
        model = build(model_name, K, st["T"], match)
        model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)
        return X2.state_hash(model), hist
    finally:
        L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = old
