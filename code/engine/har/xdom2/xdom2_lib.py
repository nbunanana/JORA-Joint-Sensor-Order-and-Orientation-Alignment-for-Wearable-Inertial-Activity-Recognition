"""xdom2_lib -- matched-capacity control family for the "sensor-set equivariance"
question raised in XDOM_REPORT.md (§6.5: "setenc 参数更多 -> 对称性可能只是正则化").

Everything reuses `D:\\HU_PAPER\\har\\xdom\\xdom_lib.py` (store IO, per-channel
z-normalisation, subject-disjoint folds, training loop, metrics, determinism).

NEW MODEL FAMILY (all consume (B,C,T) with arbitrary C, emit (B,K))
------------------------------------------------------------------
  pad       : official TinyHAR + 0-pad/truncate to cmax                [reference]
  setenc    : SHARED per-channel encoder -> symmetric pool(mean+max)   [scheme 1]
  concat    : SHARED per-channel encoder -> FIXED-ORDER concat -> 1x1  [control]
              (same encoder, same training budget, params matched <1%)
  noshare   : PER-POSITION independent encoders -> symmetric pool      [control]
              (symmetric aggregation but NO weight sharing; params matched)
  shamperm  : concat + random channel-permutation augmentation at train [control]
              ("has seen shuffled order" model -- augmentation, not symmetry)

PARAMETER MATCHING
------------------
For T = 100 the TinyHAR conv stack downsamples time 100 -> 19, and
    backbone(F, in_ch) = 114*F^2 + 2*in_ch*F^2 + 33*F + 1
    enc(h)             = 5*h^2 + 11*h          (Conv1d/BN stack above)
    SetTinyHAR         = enc(h) + backbone(F, 2h) + (2F*K + K)
`concat` and `noshare` are matched to `setenc` by searching their single width
knob (w for the 1x1 projection / h' for the per-position encoders) over a small
integer grid; the achieved relative difference is reported for every cell.

PERTURBATION / SYMMETRY UTILITIES
---------------------------------
  * channel permutation  (exact label symmetry for a sensor set)
  * channel swap         (2-pair mismatch)
  * channel subset       (train on all, test on k of C)
  * per-position 3-axis rotation (orientation / gravity change; NOT a symmetry)
"""
from __future__ import annotations

import os
import sys

# torch (libiomp5) + scipy/sklearn (libomp/MKL) both ship an OpenMP runtime;
# allow the duplicate to avoid a fatal "OMP: Error #15" at runtime.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import json
import time

import numpy as np
import torch
import torch.nn as nn

HAR = os.environ["JORA_HAR_CODE"]
XD = os.path.join(HAR, "xdom")
for _p in (HAR, XD):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xdom_lib as L  # noqa: E402
from models.tinyhar import TinyHARBackbone  # noqa: E402

DEVICE = L.DEVICE
CFG = dict(L.CFG)
CAP_TRAIN, CAP_VAL, CAP_TEST = L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST
N_FOLDS = L.N_FOLDS
FILTER_NUM = L.FILTER_NUM
MODELS = ["pad", "setenc", "concat", "noshare", "shamperm"]


# =========================================================================== #
# building blocks
# =========================================================================== #
def chan_enc(h):
    """Shared per-channel 1-D encoder -- byte-identical topology to SetTinyHAR.enc."""
    return nn.Sequential(
        nn.Conv1d(1, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU(),
        nn.Conv1d(h, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU())


class ConcatSetHAR(nn.Module):
    """SHARED per-channel encoder -> fixed-order concat -> 1x1 projection -> backbone.

    NOT permutation invariant: each channel position owns a slice of the concat
    tensor and the 1x1 projection mixes positions with position-specific weights.
    """

    def __init__(self, cmax, K, T, h=16, w=29, filter_num=FILTER_NUM):
        super().__init__()
        self.cmax, self.h = int(cmax), int(h)
        self.enc = chan_enc(h)
        self.proj = nn.Sequential(nn.Conv1d(self.cmax * h, int(w), 1), nn.ReLU())
        self.backbone = TinyHARBackbone(int(w), T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)

    def _align(self, x):
        B, C, T = x.shape
        if C < self.cmax:
            x = torch.cat([x, x.new_zeros(B, self.cmax - C, T)], 1)
        elif C > self.cmax:
            x = x[:, :self.cmax]
        return x

    def _pre(self, x):
        x = self._align(x)
        B, C, T = x.shape
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B, C * self.h, T)
        return self.proj(z)

    def feats(self, x):
        return self.backbone(self._pre(x))

    def forward(self, x):
        return self.classifier(self.feats(x))


class NoShareSetHAR(nn.Module):
    """PER-POSITION independent encoders -> symmetric pool (mean+max).

    Symmetric aggregation is retained but the encoder is NOT shared, so channel
    POSITION still matters.  Exactly the same number of tokens / pool as setenc.
    """

    def __init__(self, cmax, K, T, h=13, filter_num=FILTER_NUM):
        super().__init__()
        self.cmax, self.h = int(cmax), int(h)
        self.encs = nn.ModuleList([chan_enc(h) for _ in range(self.cmax)])
        self.backbone = TinyHARBackbone(2 * h, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)

    def _pre(self, x):
        B, C, T = x.shape
        C = min(C, self.cmax)
        z = torch.stack([self.encs[i](x[:, i:i + 1, :]) for i in range(C)], 1)
        return torch.cat([z.mean(1), z.max(1).values], 1)

    def feats(self, x):
        return self.backbone(self._pre(x))

    def forward(self, x):
        return self.classifier(self.feats(x))


# =========================================================================== #
# parameter matching
# =========================================================================== #
_MATCH_CACHE = {}


def match_params(cmax, K, T, h_ref=16, filter_num=FILTER_NUM):
    """Search the single width knob of `concat` (w) and `noshare` (h') so that
    the total parameter count matches SetTinyHAR to <1% where possible."""
    ck = (int(cmax), int(K), int(T), int(h_ref), int(filter_num))
    if ck in _MATCH_CACHE:
        return _MATCH_CACHE[ck]
    target = L.n_params(L.SetTinyHAR(cmax, K, T, h=h_ref, filter_num=filter_num))
    # concat: sweep 1x1 projection width w
    best_c = None
    for w in range(1, 96):
        p = L.n_params(ConcatSetHAR(cmax, K, T, h=h_ref, w=w, filter_num=filter_num))
        d = (p - target) / target
        if best_c is None or abs(d) < abs(best_c[0]):
            best_c = (d, w, p)
    # noshare: sweep per-position encoder width h'
    best_n = None
    for hp in range(4, 33):
        p = L.n_params(NoShareSetHAR(cmax, K, T, h=hp, filter_num=filter_num))
        d = (p - target) / target
        if best_n is None or abs(d) < abs(best_n[0]):
            best_n = (d, hp, p)
    out = dict(cmax=int(cmax), K=int(K), T=int(T),
               setenc_params=int(target),
               concat_w=int(best_c[1]), concat_params=int(best_c[2]),
               concat_diff=float(best_c[0]),
               noshare_h=int(best_n[1]), noshare_params=int(best_n[2]),
               noshare_diff=float(best_n[0]))
    _MATCH_CACHE[ck] = out
    return out


def build_model(name, cmax, K, T, match):
    if name == "pad":
        return L.PadTinyHAR(cmax, K, T)
    if name == "setenc":
        return L.SetTinyHAR(cmax, K, T)
    if name == "concat":
        return ConcatSetHAR(cmax, K, T, w=match["concat_w"])
    if name == "noshare":
        return NoShareSetHAR(cmax, K, T, h=match["noshare_h"])
    if name == "shamperm":
        return ConcatSetHAR(cmax, K, T, w=match["concat_w"])
    raise KeyError(name)


# =========================================================================== #
# augmentations (applied to a CPU tensor batch)
# =========================================================================== #
def rand_rot(rng):
    """Uniform-ish random rotation in SO(3) via QR."""
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q.astype(np.float32)


def aug_perm(xb, rng):
    """Random channel permutation (same for the whole batch)."""
    C = xb.shape[1]
    p = rng.permutation(C)
    return xb[:, p, :].contiguous()


def aug_rot(xb, rng):
    """Random per-position 3-axis rotation, one R per (batch, position group)."""
    C = xb.shape[1]
    assert C % 3 == 0, "rotation requires channels grouped as (x,y,z) triples"
    xb = xb.clone()
    for g in range(0, C, 3):
        R = torch.from_numpy(rand_rot(rng))
        xb[:, g:g + 3, :] = torch.einsum("ij,bjt->bit", R, xb[:, g:g + 3, :])
    return xb


AUGS = {"perm": aug_perm, "rot": aug_rot, None: None, "none": None}


# =========================================================================== #
# training (mirrors xdom_lib.train_model + an augmentation hook)
# =========================================================================== #
def train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg=CFG, aug=None, verbose=False):
    L._seed_all(seed)
    if L.DET:
        L._det()
    model = model.to(DEVICE)
    cw = L._class_weights(ytr, K)
    Xtr = torch.from_numpy(np.ascontiguousarray(Xtr))
    ytr = torch.from_numpy(np.asarray(ytr)).long()
    Xva = torch.from_numpy(np.ascontiguousarray(Xva))
    n = Xtr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["max_epochs"]))
    gen = torch.Generator().manual_seed(seed)
    lossfn = nn.CrossEntropyLoss(weight=cw)
    best_f1, best_sd, bad, ep_run = -1.0, None, 0, 0
    aug_rng = np.random.default_rng(seed * 104729 + 7)
    t0 = time.time()
    for ep in range(cfg["max_epochs"]):
        ep_run = ep + 1
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg["bs"]):
            idx = perm[i:i + cfg["bs"]]
            xb = Xtr[idx]
            if aug is not None:
                xb = aug(xb, aug_rng)
            xb = xb.to(DEVICE)
            yb = ytr[idx].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            lossfn(model(xb), yb).backward()
            opt.step()
        sched.step()
        f1 = L.macro_f1_n(yva, L.predict_logits(model, Xva).argmax(1), K)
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


def state_hash(model):
    h = hashlib.sha256()
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].numpy().tobytes())
    return h.hexdigest()


# =========================================================================== #
# feature extraction
# =========================================================================== #
def _feat_tensor(x, model):
    if isinstance(model, L.PadTinyHAR):
        return model.backbone(model._align(x))
    if isinstance(model, L.SetTinyHAR):
        B, C, T = x.shape
        z = model.enc(x.reshape(B * C, 1, T)).reshape(B, C, -1, T)
        agg = torch.cat([z.mean(1), z.max(1).values], 1)
        return model.backbone(agg)
    return model.feats(x)


@torch.no_grad()
def model_feats(model, X, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(DEVICE)
        out.append(_feat_tensor(xb, model).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0))


# =========================================================================== #
# channel perturbations
# =========================================================================== #
def subset_sizes(C):
    """Reasonable channel-subset sizes for a C-channel store."""
    if C % 3 == 0 and C >= 6:
        cand = [int(round(C * f)) for f in (0.8, 0.6, 0.4)]
        cand += [3]
    else:
        cand = [int(round(C * f)) for f in (0.66, 0.33)]
    return sorted({c for c in cand if 1 <= c < C})


def perturb_specs(C, with_rot=True):
    sp = [dict(kind="full")]
    sp.append(dict(kind="perm", seed=1))
    sp.append(dict(kind="perm", seed=2))
    sp.append(dict(kind="swap", seed=1, nswap=2))
    for k in subset_sizes(C):
        sp.append(dict(kind="subset", k=k, seed=1))
    if with_rot and C % 3 == 0:
        sp.append(dict(kind="rot", seed=1))
        sp.append(dict(kind="rot", seed=2))
    return sp


def apply_perturb(X, spec, C_src=None):
    k = spec["kind"]
    X = np.asarray(X)
    C = X.shape[1] if C_src is None else C_src
    if k == "full":
        return X
    rng = np.random.default_rng(9000 + int(spec.get("seed", 0)) * 17 + C)
    if k == "perm":
        return np.ascontiguousarray(X[:, rng.permutation(C), :])
    if k == "swap":
        p = np.arange(C)
        n = int(spec.get("nswap", 2))
        i = rng.choice(C, size=2 * n, replace=False)
        for a, b in zip(i[:n], i[n:]):
            p[a], p[b] = p[b], p[a]
        return np.ascontiguousarray(X[:, p, :])
    if k == "subset":
        idx = np.sort(rng.choice(C, size=int(spec["k"]), replace=False))
        return np.ascontiguousarray(X[:, idx, :])
    if k == "rot":
        assert C % 3 == 0
        R = rand_rot(rng)
        Y = X.copy()
        for g in range(0, C, 3):
            Y[:, g:g + 3, :] = np.einsum("ij,njt->nit", R, X[:, g:g + 3, :])
        return np.ascontiguousarray(Y)
    raise KeyError(k)


def spec_name(spec):
    k = spec["kind"]
    if k == "subset":
        return f"subset{spec['k']}"
    if k == "perm":
        return f"perm{spec.get('seed')}"
    if k == "swap":
        return f"swap{spec.get('nswap', 2)}"
    if k == "rot":
        return f"rot{spec.get('seed')}"
    return k


# =========================================================================== #
# Task A: cross-dataset zero-shot, matched family
# =========================================================================== #
def run_taskA_once(src, tgt, model_name, fold, seed, cmax=None, n_folds=N_FOLDS,
                   cfg=CFG, info=None):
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

    itr = pick(st_s, tr_s, rs, CAP_TRAIN, 11)
    iva = pick(st_s, va_s, rs, CAP_VAL, 12)
    ite = pick(st_s, te_s, rs, CAP_TEST, 13)
    itg = pick(st_t, None, rt, CAP_TEST, 14)
    Xtr, ytr = L.materialize(src, itr), rs[itr]
    Xva, yva = L.materialize(src, iva), rs[iva]
    Xte, yte = L.materialize(src, ite), rs[ite]
    Xtg, ytg = L.materialize(tgt, itg), rt[itg]

    cs, ct = Xtr.shape[1], Xtg.shape[1]
    cmax = int(cmax or max(cs, ct))
    match = match_params(cmax, K, st_s["T"])
    L._seed_all(seed)                      # re-seed so model init is seed-determined
    model = build_model(model_name, cmax, K, st_s["T"], match)
    aug = AUGS["perm"] if model_name == "shamperm" else None
    p = L.n_params(model)
    model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)

    Z_te = L.predict_logits(model, Xte)
    Z_tg = L.predict_logits(model, Xtg)
    f1_in = L.macro_f1_n(yte, Z_te.argmax(1), K)
    f1_cross = L.macro_f1_n(ytg, Z_tg.argmax(1), K)

    # sham: fixed random permutation of the TARGET channels (test-time only)
    perm = np.random.default_rng(seed * 7919 + 13).permutation(ct)
    Xtg_p = np.ascontiguousarray(Xtg[:, perm, :])
    Z_tg_p = L.predict_logits(model, Xtg_p)
    f1_sham = L.macro_f1_n(ytg, Z_tg_p.argmax(1), K)
    logit_diff = float(np.abs(Z_tg - Z_tg_p).max()) if Z_tg.size else 0.0

    t0 = time.time()
    _ = L.predict_logits(model, Xtg)
    infer_s = time.time() - t0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(src=src, tgt=tgt, model=model_name, fold=int(fold), seed=int(seed),
                K=K, common=common, Cs=cs, Ct=ct, cmax=cmax, T=int(st_s["T"]),
                n_train=int(len(itr)), n_test_tgt=int(len(itg)),
                f1_in=f1_in, f1_cross=f1_cross, f1_cross_sham=f1_sham,
                sham_drop_pp=(f1_sham - f1_cross) * 100.0,
                sham_logit_maxdiff=logit_diff,
                n_params=p, match=match,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                infer_ms_per_window=1000.0 * infer_s / max(1, len(itg)),
                state_hash=state_hash(model))


# =========================================================================== #
# Task B1 / C: in-domain training + perturbation evaluation
# =========================================================================== #
def in_domain_data(name, fold, seed, n_folds=N_FOLDS, cap_train=CAP_TRAIN,
                   cap_val=CAP_VAL, cap_test=CAP_TEST):
    st = L.load(name)
    present = sorted(int(c) for c in st["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    y = np.array([lut[int(v)] for v in st["y"]], dtype=np.int64)
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)

    def pick(subj, cap, s):
        m = np.isin(st["subj"], np.asarray(subj))
        return L.cap_idx(np.flatnonzero(m), cap, seed=s)

    itr, iva, ite = pick(tr_s, cap_train, 21), pick(va_s, cap_val, 22), pick(te_s, cap_test, 23)
    return st, y, itr, iva, ite, len(present)


def run_indomain_once(name, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                      aug=None, specs=None, cmax=None):
    """Train in-domain (source LOSO) and evaluate on channel perturbations."""
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = in_domain_data(name, fold, seed, n_folds)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    match = match_params(cmax, K, st["T"])
    L._seed_all(seed)                      # re-seed so model init is seed-determined
    model = build_model(model_name, cmax, K, st["T"], match)
    p = L.n_params(model)
    model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)

    specs = specs if specs is not None else perturb_specs(C)
    curve = {}
    for sp in specs:
        Xp = apply_perturb(Xte, sp, C_src=C)
        f1 = L.macro_f1_n(yte, L.predict_logits(model, Xp).argmax(1), K)
        curve[spec_name(sp)] = float(f1)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(dataset=name, model=model_name, fold=int(fold), seed=int(seed), K=K,
                C=C, cmax=cmax, T=int(st["T"]), n_train=int(len(itr)),
                n_test=int(len(ite)), aug=(aug.__name__ if aug else "none"),
                n_params=p, match=match, curve=curve,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# Task B2: few-shot cross-domain linear probe
# =========================================================================== #
def run_fewshot_once(src, tgt, model_name, fold, seed, shots=(1, 5, 10),
                     n_folds=N_FOLDS, cfg=CFG, probe_seeds=(0,)):
    """Train on source (zero-shot model), then linear-probe the target features
    with k windows/class sampled from the target fold-f subjects.  The model is
    trained ONCE; every probe seed reuses the same frozen features."""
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

    itr, iva = pick(st_s, tr_s, rs, CAP_TRAIN, 11), pick(st_s, va_s, rs, CAP_VAL, 12)
    Xtr, ytr = L.materialize(src, itr), rs[itr]
    Xva, yva = L.materialize(src, iva), rs[iva]
    cmax = int(max(Xtr.shape[1], st_t["C"]))
    match = match_params(cmax, K, st_s["T"])
    L._seed_all(seed)                      # re-seed so model init is seed-determined
    model = build_model(model_name, cmax, K, st_s["T"], match)
    aug = AUGS["perm"] if model_name == "shamperm" else None
    model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)

    # target support / query split by SUBJECT (subject-disjoint, uses ALL target
    # subjects: support = folds f and f+1, query = folds f+2 and f+3) so that the
    # rare classes still have >= k support windows.
    groups = L.subj_folds(np.unique(st_t["subj"]), n_folds, seed=0)
    sup_subj = sorted(set(groups[fold]) | set(groups[(fold + 1) % n_folds]))
    qry_subj = sorted(set(groups[(fold + 2) % n_folds]) | set(groups[(fold + 3) % n_folds]))
    all_t = np.flatnonzero(rt >= 0)
    t_subj = st_t["subj"][all_t]
    sup_idx = L.cap_idx(all_t[np.isin(t_subj, np.asarray(sup_subj))], 8000, seed=15)
    qry_idx = L.cap_idx(all_t[np.isin(t_subj, np.asarray(qry_subj))], CAP_TEST, seed=14)
    Xsup, ysup = L.materialize(tgt, sup_idx), rt[sup_idx]
    Xqry, yqry = L.materialize(tgt, qry_idx), rt[qry_idx]
    Fsup = model_feats(model, Xsup)
    Fqry = model_feats(model, Xqry)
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
                n_params=L.n_params(model), shots=list(shots),
                probe_seeds=[int(p) for p in probe_seeds], probe_by_seed=by_seed,
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# determinism check
# =========================================================================== #
def make_hash_after_short_train(name, model_name, fold=0, seed=0, n_folds=2,
                                cfg=None):
    cfg = cfg or dict(CFG)
    cfg = dict(cfg); cfg["max_epochs"] = 3; cfg["patience"] = 3
    old = (L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST)
    L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = 1500, 600, 1500
    try:
        L._seed_all(seed)
        st, y, itr, iva, ite, K = in_domain_data(name, fold, seed, n_folds)
        Xtr, ytr = L.materialize(name, itr), y[itr]
        Xva, yva = L.materialize(name, iva), y[iva]
        cmax = Xtr.shape[1]
        match = match_params(cmax, K, st["T"])
        L._seed_all(seed)
        model = build_model(model_name, cmax, K, st["T"], match)
        aug = AUGS["perm"] if model_name == "shamperm" else None
        model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)
        return state_hash(model), hist
    finally:
        L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = old
