"""xdom_lib -- shared code for the cross-dataset HAR baseline + sensor-set pilot.

Design decisions (documented; see XDOM_REPORT.md for rationale / caveats):

NORMALISATION
    Every store is standardised **independently** with its own per-channel global
    mean/std (ddof=1) computed over all its windows (label-free, streaming).  This
    is the only choice that is well defined when source and target have different
    channel counts, and it is what the official `STD_GLOBALLY` effectively does.
    It is mildly transductive (unlabelled target statistics) -> flagged.

LABEL SPACE
    All stores already live in the shared 7-class space
    {walking, running, stairs_up, stairs_down, sitting, standing, lying}.
    A direction (A -> B) is evaluated on the **common class subset**
    K = sorted(set(A) & set(B)), remapped to 0..K-1; windows of other classes are
    dropped from BOTH sides.  The mapping table is written to the report.

FOLDS
    Subject-disjoint K-fold (`K = min(4, n_subjects)`), deterministic.  For fold f:
    test = group f, val = group (f+1)%K, train = the rest.  This is the LOSO
    structure; for cross-dataset runs the SAME source fold defines the model, and
    the target set is evaluated wholly (zero-shot).

DETERMINISM
    cudnn.benchmark=False / deterministic=True, TF32 off,
    torch.use_deterministic_algorithms(True, warn_only=True), all RNGs seeded.
    Bit-exact repeats are verified by `smoke.py`.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HAR = os.environ["JORA_HAR_CODE"]
STORES = os.environ["JORA_STORES"]
if HAR not in sys.path:
    sys.path.insert(0, HAR)

from models.tinyhar import TinyHARBackbone  # noqa: E402
from models.tinierhar import TinierHAR      # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DET = True

# ---------------- run budget (documented, fixed) ---------------------------
CFG = dict(lr=1e-3, wd=1e-4, bs=128, max_epochs=25, patience=5)
CAP_TRAIN = 10000
CAP_VAL = 3000
CAP_TEST = 30000
SEEDS = [0, 1, 2]
N_FOLDS = 4
FILTER_NUM = 32

COMMON = {0: "walking", 1: "running", 2: "stairs_up", 3: "stairs_down",
          4: "sitting", 5: "standing", 6: "lying"}


# =========================================================================== #
# store IO + normalisation
# =========================================================================== #
def load(name):
    d = os.path.join(STORES, name)
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    X = np.memmap(os.path.join(d, meta["X_file"]), mode="r", dtype=np.float32,
                  shape=(meta["n_windows"], meta["C"], meta["T"]))
    return dict(meta=meta, X=X, C=int(meta["C"]), T=int(meta["T"]),
                N=int(meta["n_windows"]),
                y=np.load(os.path.join(d, "y.npy")).astype(np.int64),
                subj=np.load(os.path.join(d, "subj.npy")).astype(np.int64),
                rec=np.load(os.path.join(d, "rec.npy")).astype(np.int64))


_STATS = {}


def store_stats(name, chunk=4096):
    """Per-channel global mean/std (ddof=1), streamed over the memmap."""
    if name in _STATS:
        return _STATS[name]
    st = load(name)
    C = st["C"]
    s = np.zeros(C, np.float64)
    s2 = np.zeros(C, np.float64)
    n = 0
    for i in range(0, st["N"], chunk):
        b = np.asarray(st["X"][i:i + chunk], dtype=np.float64)
        s += b.sum(axis=(0, 2))
        s2 += (b ** 2).sum(axis=(0, 2))
        n += b.shape[0] * b.shape[2]
        del b
    mu = s / max(n, 1)
    var = np.maximum(s2 / max(n - 1, 1) - n / max(n - 1, 1) * mu ** 2, 0.0)
    sd = np.sqrt(var)
    sd = np.where((sd > 1e-8) & np.isfinite(sd), sd, 1.0)
    _STATS[name] = (mu.astype(np.float32), sd.astype(np.float32))
    return _STATS[name]


def materialize(name, idx, standardize=True, chunk=4096):
    """(n, C, T) float32 for the selected window indices, standardised."""
    st = load(name)
    idx = np.asarray(idx, dtype=np.int64)
    X = np.empty((len(idx), st["C"], st["T"]), dtype=np.float32)
    for i in range(0, len(idx), chunk):
        X[i:i + chunk] = st["X"][idx[i:i + chunk]]
    if standardize:
        mu, sd = store_stats(name)
        X -= mu.reshape(1, -1, 1)
        X /= sd.reshape(1, -1, 1)
        np.nan_to_num(X, copy=False)
    return X


def cap_idx(idx, cap, seed=1234):
    idx = np.asarray(idx, np.int64)
    if cap and len(idx) > cap:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=int(cap), replace=False))
    return idx


# =========================================================================== #
# label space + folds
# =========================================================================== #
def classes_of(name):
    return set(int(c) for c in load(name)["meta"]["classes_present"])


def common_classes(src, tgt):
    """Sorted common class ids + raw per-side histograms (for the mapping table)."""
    cs, ct = classes_of(src), classes_of(tgt)
    common = sorted(cs & ct)
    ys, yt = load(src)["y"], load(tgt)["y"]
    return dict(
        common=common, K=len(common),
        src_only=sorted(cs - ct), tgt_only=sorted(ct - cs),
        names=[COMMON[c] for c in common],
        src_hist={int(c): int((ys == c).sum()) for c in common},
        tgt_hist={int(c): int((yt == c).sum()) for c in common},
    )


def remap(y, common):
    """Map raw common-class ids -> 0..K-1; -1 for windows outside the subset."""
    lut = {int(c): i for i, c in enumerate(common)}
    return np.array([lut.get(int(v), -1) for v in y], dtype=np.int64)


def subj_folds(subjects, k, seed=0):
    subs = sorted(int(s) for s in subjects)
    rng = np.random.default_rng(seed + 20260101)
    perm = list(rng.permutation(len(subs)))
    folds = [[] for _ in range(k)]
    for i, p in enumerate(perm):
        folds[i % k].append(subs[p])
    return [sorted(f) for f in folds]


def fold_subjects(subjects, k, fold, seed=0):
    """Return (train_subj, val_subj, test_subj); subject-disjoint."""
    folds = subj_folds(subjects, k, seed)
    te = folds[fold]
    va = folds[(fold + 1) % k]
    tr = sorted(s for i, f in enumerate(folds) if i not in (fold, (fold + 1) % k)
                for s in f)
    if not tr:                                    # k == 2 fallback
        tr = sorted(s for f in folds if f is not te for s in f)
    return tr, va, te


# =========================================================================== #
# models -- all consume (B, C, T) with arbitrary C, emit (B, K)
# =========================================================================== #
class PadTinyHAR(nn.Module):
    """Native TinyHAR + a fixed channel budget: 0-pad / truncate to `cmax`.

    ``perwin=True`` additionally z-normalises every channel of *every window*
    independently (kills per-window level) -> the "simple but strong" control.
    """

    def __init__(self, cmax, K, T, perwin=False, filter_num=FILTER_NUM):
        super().__init__()
        self.cmax, self.perwin = int(cmax), bool(perwin)
        self.backbone = TinyHARBackbone(self.cmax, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)

    def _align(self, x):
        if self.perwin:
            mu = x.mean(2, keepdim=True)
            sd = x.std(2, keepdim=True).clamp_min(1e-5)
            x = (x - mu) / sd
        B, C, T = x.shape
        if C < self.cmax:
            x = torch.cat([x, x.new_zeros(B, self.cmax - C, T)], 1)
        elif C > self.cmax:
            x = x[:, :self.cmax]
        return x

    def forward(self, x):
        return self.classifier(self.backbone(self._align(x)))


class SetTinyHAR(nn.Module):
    """Scheme 1 -- sensor-set equivariant encoder.

    Each channel (axis) is encoded independently by a SHARED 1-D CNN into a
    (h, T) token; tokens are aggregated by a **permutation-invariant** symmetric
    pool (mean + max); the resulting (2h, T) stream feeds the TinyHAR temporal
    backbone.  Channel count and channel order are both irrelevant by
    construction.
    """

    def __init__(self, cmax, K, T, h=16, filter_num=FILTER_NUM, pool="meanmax"):
        super().__init__()
        self.pool = pool
        self.enc = nn.Sequential(
            nn.Conv1d(1, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Conv1d(h, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU())
        in_ch = h * 2 if pool == "meanmax" else h
        self.backbone = TinyHARBackbone(in_ch, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)

    def forward(self, x):
        B, C, T = x.shape
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B, C, -1, T)
        if self.pool == "mean":
            agg = z.mean(1)
        elif self.pool == "max":
            agg = z.max(1).values
        else:
            agg = torch.cat([z.mean(1), z.max(1).values], 1)
        return self.classifier(self.backbone(agg))


class ChanAdaptiveTinyHAR(nn.Module):
    """Scheme 2 -- fixed budget + explicit channel mask + learnable per-index
    affine embedding (scale & bias).  Naturally accepts any C <= cmax; is
    index-aware (NOT permutation invariant).  """

    def __init__(self, cmax, K, T, filter_num=FILTER_NUM):
        super().__init__()
        self.cmax = int(cmax)
        self.scale = nn.Parameter(torch.ones(cmax))
        self.bias = nn.Parameter(torch.zeros(cmax))
        self.backbone = TinyHARBackbone(self.cmax, T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)

    def forward(self, x):
        B, C, T = x.shape
        c = min(C, self.cmax)
        if C < self.cmax:
            x = torch.cat([x, x.new_zeros(B, self.cmax - C, T)], 1)
        elif C > self.cmax:
            x = x[:, :self.cmax]
        mask = x.new_zeros(self.cmax)
        mask[:c] = 1.0
        x = (x * self.scale[None, :, None] + self.bias[None, :, None]) * mask[None, :, None]
        return self.classifier(self.backbone(x))


SCHEMES = ["pad", "perwin", "chanadapt", "setenc"]


def make_model(scheme, cmax, K, T):
    return {
        "pad": lambda: PadTinyHAR(cmax, K, T, perwin=False),
        "perwin": lambda: PadTinyHAR(cmax, K, T, perwin=True),
        "chanadapt": lambda: ChanAdaptiveTinyHAR(cmax, K, T),
        "setenc": lambda: SetTinyHAR(cmax, K, T),
    }[scheme]()


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# =========================================================================== #
# metrics
# =========================================================================== #
def macro_f1_n(y_true, y_pred, n_classes):
    yt = np.asarray(y_true, np.int64)
    yp = np.asarray(y_pred, np.int64)
    cm = np.bincount(yt * n_classes + yp, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0).mean())


def acc_n(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def peak_rss_mb():
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss) / 1e6
    except Exception:
        return float("nan")


# =========================================================================== #
# training / evaluation
# =========================================================================== #
def _seed_all(seed):
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _det():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _class_weights(y, K):
    c = np.bincount(np.asarray(y), minlength=K).astype(np.float64)
    present = c > 0
    w = np.zeros(K, np.float64)
    if present.any():
        w[present] = c[present].sum() / c[present]
        w[present] /= w[present].mean()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


@torch.no_grad()
def predict_logits(model, X, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(DEVICE)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0))


def train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg=CFG, verbose=False):
    _seed_all(seed)
    if DET:
        _det()
    model = model.to(DEVICE)
    cw = _class_weights(ytr, K)
    Xtr = torch.from_numpy(np.ascontiguousarray(Xtr))
    ytr = torch.from_numpy(np.asarray(ytr)).long()
    Xva = torch.from_numpy(np.ascontiguousarray(Xva))
    n = Xtr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["max_epochs"]))
    gen = torch.Generator().manual_seed(seed)
    lossfn = nn.CrossEntropyLoss(weight=cw)
    best_f1, best_sd, bad, ep_run = -1.0, None, 0, 0
    t0 = time.time()
    for ep in range(cfg["max_epochs"]):
        ep_run = ep + 1
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg["bs"]):
            idx = perm[i:i + cfg["bs"]]
            xb = Xtr[idx].to(DEVICE)
            yb = ytr[idx].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            lossfn(model(xb), yb).backward()
            opt.step()
        sched.step()
        f1 = macro_f1_n(yva, predict_logits(model, Xva).argmax(1), K)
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


def permute_channels(X, perm):
    return np.ascontiguousarray(np.asarray(X)[:, perm, :])


# =========================================================================== #
# one run: source fold -> in-domain + zero-shot cross-dataset (+ sham)
# =========================================================================== #
def run_once(src, tgt, scheme, fold, seed, cmax=None, n_folds=N_FOLDS,
             cfg=CFG, info=None, verbose=False):
    _seed_all(seed)                 # seed BEFORE materialisation / model init
    if DET:
        _det()
    info = info or common_classes(src, tgt)
    common = info["common"]
    K = info["K"]
    st_s, st_t = load(src), load(tgt)
    tr_s, va_s, te_s = fold_subjects(np.unique(st_s["subj"]), n_folds, fold, seed=0)
    ys, yt = st_s["y"], st_t["y"]
    rs = remap(ys, common)                       # -1 outside common subset
    rt = remap(yt, common)

    def pick(store, subj, cls_idx, cap, seed_):
        m = np.isin(store["subj"], np.asarray(subj)) if subj is not None \
            else np.ones(store["N"], bool)
        m &= cls_idx >= 0
        idx = np.flatnonzero(m)
        return cap_idx(idx, cap, seed=seed_)

    itr = pick(st_s, tr_s, rs, CAP_TRAIN, 11)
    iva = pick(st_s, va_s, rs, CAP_VAL, 12)
    ite = pick(st_s, te_s, rs, CAP_TEST, 13)
    itg = pick(st_t, None, rt, CAP_TEST, 14)

    Xtr = materialize(src, itr); ytr = rs[itr]
    Xva = materialize(src, iva); yva = rs[iva]
    Xte = materialize(src, ite); yte = rs[ite]
    Xtg = materialize(tgt, itg); ytg = rt[itg]

    cs, ct = Xtr.shape[1], Xtg.shape[1]
    cmax = int(cmax or max(cs, ct))
    model = make_model(scheme, cmax, K, st_s["T"])
    p = n_params(model)
    model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, verbose)

    # in-domain (source held-out fold) and zero-shot (target)
    Z_te = predict_logits(model, Xte)
    Z_tg = predict_logits(model, Xtg)
    f1_in = macro_f1_n(yte, Z_te.argmax(1), K)
    f1_cross = macro_f1_n(ytg, Z_tg.argmax(1), K)

    # sham: fixed random channel permutation of the TARGET input
    perm = np.random.default_rng(seed * 7919 + 13).permutation(ct)
    Xtg_p = permute_channels(Xtg, perm)
    Z_tg_p = predict_logits(model, Xtg_p)
    f1_cross_sham = macro_f1_n(ytg, Z_tg_p.argmax(1), K)
    sham_logit_maxdiff = float(np.abs(Z_tg - Z_tg_p).max()) if Z_tg.size else 0.0

    t_inf = time.time()
    _ = predict_logits(model, Xtg)
    infer_s = time.time() - t_inf

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(
        src=src, tgt=tgt, scheme=scheme, fold=int(fold), seed=int(seed),
        K=K, common=common, names=info["names"], Cs=cs, Ct=ct, cmax=cmax, T=int(st_s["T"]),
        n_train=int(len(itr)), n_val=int(len(iva)), n_test_src=int(len(ite)),
        n_test_tgt=int(len(itg)),
        f1_in=f1_in, f1_cross=f1_cross, f1_cross_sham=f1_cross_sham,
        acc_cross=acc_n(ytg, Z_tg.argmax(1)),
        sham_drop_pp=(f1_cross_sham - f1_cross) * 100.0,
        sham_logit_maxdiff=sham_logit_maxdiff,
        perm=perm.tolist(),
        n_params=p, best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
        train_seconds=hist["train_seconds"], peak_rss_mb=peak_rss_mb(),
        infer_ms_per_window=1000.0 * infer_s / max(1, len(itg)),
        state_hash=state_hash(model),
    )


def run_in_domain(name, fold, seed, n_folds=N_FOLDS, cfg=CFG, cap_train=CAP_TRAIN):
    """Source-domain LOSO on the dataset's FULL native class set (ceiling ref)."""
    _seed_all(seed)
    if DET:
        _det()
    st = load(name)
    y = st["y"]
    # compact remap over the classes actually present (some stores have gaps,
    # e.g. HHAR = [0,2,3,4,5], Capture24 = [0,4,5,6])
    present = sorted(int(c) for c in st["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    K = len(present)
    y = np.array([lut[int(v)] for v in y], dtype=np.int64)
    tr_s, va_s, te_s = fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)

    def pick(subj, cap, s):
        m = np.isin(st["subj"], np.asarray(subj))
        return cap_idx(np.flatnonzero(m), cap, seed=s)

    itr, iva, ite = pick(tr_s, cap_train, 21), pick(va_s, CAP_VAL, 22), pick(te_s, CAP_TEST, 23)
    Xtr, ytr = materialize(name, itr), y[itr]
    Xva, yva = materialize(name, iva), y[iva]
    Xte, yte = materialize(name, ite), y[ite]
    model = make_model("pad", st["C"], K, st["T"])
    p = n_params(model)
    model, hist = train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg)
    pred = predict_logits(model, Xte).argmax(1)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(dataset=name, fold=int(fold), seed=int(seed), K=K, C=st["C"],
                T=int(st["T"]), n_subj=int(np.unique(st["subj"]).size),
                n_train=int(len(itr)), n_test=int(len(ite)),
                f1=macro_f1_n(yte, pred, K), acc=acc_n(yte, pred),
                n_params=p, train_seconds=hist["train_seconds"],
                peak_rss_mb=peak_rss_mb(), state_hash=state_hash(model))


# =========================================================================== #
# Random-Forest baseline (hand-crafted features, no deep net)
# =========================================================================== #
def rf_features(X, chunk=2048):
    """(n,C,T) -> (n, C*13) hand-crafted per-channel features."""
    X = np.asarray(X, dtype=np.float64)
    n, C, T = X.shape
    from scipy.stats import skew, kurtosis
    out = np.empty((n, C, 13), np.float64)
    for c in range(C):
        x = X[:, c, :]
        f = [x.mean(1), x.std(1), x.min(1), x.max(1), np.median(x, 1),
             np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1),
             np.sqrt((x ** 2).mean(1)), np.abs(x).mean(1),
             skew(x, axis=1), kurtosis(x, axis=1),
             (np.diff(np.sign(x), axis=1) != 0).mean(1)]
        R = np.abs(np.fft.rfft(x, axis=1))
        P = R / np.maximum(R.sum(1, keepdims=True), 1e-12)
        ent = -(P * np.log(np.maximum(P, 1e-12))).sum(1)
        dom = np.argmax(R, axis=1).astype(np.float64)
        f += [ent, dom]
        out[:, c, :] = np.nan_to_num(np.stack(f, 1))
    return out.reshape(n, C * 13)


def run_rf(src, tgt, fold, seed, n_folds=N_FOLDS, info=None, cap_train=20000,
           cap_test=15000):
    from sklearn.ensemble import RandomForestClassifier
    info = info or common_classes(src, tgt)
    common, K = info["common"], info["K"]
    st_s, st_t = load(src), load(tgt)
    tr_s, va_s, te_s = fold_subjects(np.unique(st_s["subj"]), n_folds, fold, seed=0)
    rs, rt = remap(st_s["y"], common), remap(st_t["y"], common)
    itr = cap_idx(np.flatnonzero((np.isin(st_s["subj"], tr_s)) & (rs >= 0)), cap_train, 31)
    ite = cap_idx(np.flatnonzero((np.isin(st_s["subj"], te_s)) & (rs >= 0)), cap_test, 32)
    itg = cap_idx(np.flatnonzero(rt >= 0), cap_test, 33)
    Ftr = rf_features(materialize(src, itr))
    Fte = rf_features(materialize(src, ite))
    Ftg = rf_features(materialize(tgt, itg))
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=10,
                                random_state=42, n_jobs=1)
    rf.fit(Ftr, rs[itr])
    f1_in = macro_f1_n(rs[ite], rf.predict(Fte), K)
    f1_cross = macro_f1_n(rt[itg], rf.predict(Ftg), K)
    t0 = time.time()
    rf.predict(Ftg)
    infer = time.time() - t0
    return dict(src=src, tgt=tgt, scheme="rf", fold=int(fold), seed=int(seed), K=K,
                common=common, names=info["names"], Cs=st_s["C"], Ct=st_t["C"],
                n_train=int(len(itr)), n_test_src=int(len(ite)), n_test_tgt=int(len(itg)),
                f1_in=f1_in, f1_cross=f1_cross, f1_cross_sham=f1_cross,
                acc_cross=acc_n(rt[itg], rf.predict(Ftg)),
                infer_ms_per_window=1000.0 * infer / max(1, len(itg)),
                n_features=int(Ftr.shape[1]), peak_rss_mb=peak_rss_mb())
