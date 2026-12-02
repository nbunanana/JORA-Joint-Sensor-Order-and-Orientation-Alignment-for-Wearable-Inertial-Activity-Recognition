"""dep_lib -- deployment battlegrounds for the "exact invariance" method.

Builds on  D:\\HU_PAPER\\har\\sym\\sym_lib.py  (-> xdom2_lib -> xdom_lib).  Store IO,
per-channel global z-normalisation, subject-disjoint folds, training loop, metrics
and determinism switches are REUSED unchanged.  This module only adds:

  * NEW PERTURBATIONS (channel failure / partial input)
      drop{k}_s{s}   : test-time loss of k random channels (k of C)
      grp{g}         : structured loss of one whole sensor (3 channels)
    with TWO input conventions
      "native" : set models (setenc/setlev) receive the REDUCED channel set
                 (the sensor is simply not in the set); fixed-order models are
                 architecturally unable to drop a slot, so they receive the full
                 cmax tensor with the dead slots ZEROED  (their own best handling).
      "mask"   : EVERY model receives the full cmax tensor with dead slots zeroed
                 (identical input to all models -> representation control).
    Only set models differ between the two conventions.

  * TRAINING-TIME SENSOR DROPOUT augmentation (per-sample random channel zeroing)
    `aug_sensor_drop(p)` -> applies to ANY model (ordinary baselines included),
    answering "can augmentation make a fixed-order model catch up?".

  * HETEROGENEOUS-CHANNEL cross-dataset zero-shot (15->6, 6->9, 9->15, ...) plus a
    *usability* probe: does the architecture natively accept C != cmax, or does it
    need our zero-pad shim?

  * EXACTNESS EVIDENCE: max|dlogit| and F1 under test-time channel permutation
    (bit level), MACs, latency.

All numbers are produced by real runs; nothing is fabricated.
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn

HAR = os.environ["JORA_HAR_CODE"]
SYM = os.path.join(HAR, "sym")
XD = os.path.join(HAR, "xdom")
for _p in (HAR, SYM, XD):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sym_lib as S                       # noqa: E402
import xdom_lib as L                      # noqa: E402
import xdom2_lib as X2                    # noqa: E402
from models.tinyhar import TinyHARBackbone  # noqa: E402

DEVICE = L.DEVICE
CFG = dict(L.CFG)
N_FOLDS = L.N_FOLDS
MODELS = ["setenc", "setlev", "concat", "pad", "shamperm"]
SET_MODELS = {"setenc", "setlev"}
BASE_MODELS = ["concat", "pad"]           # "ordinary" (fixed-order) baselines

# datasets with heterogeneous sensor configurations
HET = ["xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi"]
DS_CH = {"xd_DSADS_multi": 15, "xd_PAMAP2_multi": 9, "xd_HARTH_multi": 6}


# =========================================================================== #
# channel-failure specifications
# =========================================================================== #
def drop_ks(C):
    """Feasible dropout sizes for a C-channel store (0 < k < C)."""
    base = [1, 2, 3, 5, 8]
    return [k for k in base if k < C]


def drop_specs(C, n_seed=2, structured=True, n_pos=None):
    specs = [dict(kind="full")]
    for k in drop_ks(C):
        for s in range(int(n_seed)):
            specs.append(dict(kind="drop", k=int(k), seed=int(s)))
    if structured:
        npos = int(n_pos if n_pos is not None else C // 3)
        for g in range(npos):
            specs.append(dict(kind="dropgroup", g=int(g)))
    return specs


def _dropped(C, spec):
    k = spec["kind"]
    if k == "drop":
        rng = np.random.default_rng(31000 + int(spec["seed"]) * 101 + int(C))
        return np.sort(rng.choice(C, size=int(spec["k"]), replace=False))
    if k == "dropgroup":
        g = int(spec["g"])
        return np.arange(3 * g, 3 * g + 3)
    raise KeyError(k)


def apply_spec(X, spec, C=None, mode="native", is_set=False):
    """Return the perturbed test tensor.

    mode="native": set models lose the channels (variable C); fixed-order models
                   keep the cmax layout with the dead slots zeroed.
    mode="mask"  : every model keeps the cmax layout with dead slots zeroed.
    """
    C = X.shape[1] if C is None else int(C)
    if spec["kind"] == "full":
        return np.asarray(X)
    drop = _dropped(C, spec)
    keep = np.setdiff1d(np.arange(C), drop)
    if mode == "native" and is_set:
        return np.ascontiguousarray(X[:, keep, :])
    Y = np.array(X, copy=True)
    Y[:, drop, :] = 0.0
    return np.ascontiguousarray(Y)


def spec_name_sp(spec):
    k = spec["kind"]
    if k == "drop":
        return "drop%d_s%d" % (spec["k"], spec["seed"])
    if k == "dropgroup":
        return "grp%d" % spec["g"]
    return k


# =========================================================================== #
# training-time sensor dropout augmentation
# =========================================================================== #
def aug_sensor_drop(p, kmax=None):
    """Per-sample random channel zeroing, each channel dropped w.p. p.

    kmax (optional) caps the number dropped per sample; independent masking is the
    default (stronger, gives the baseline its best shot).
    """
    def f(xb, rng):
        B, C, T = xb.shape
        keep = rng.random((B, C)) > p
        bad = np.flatnonzero(~keep.any(1))
        for i in bad:                                   # never drop everything
            keep[i, int(rng.integers(0, C))] = True
        if kmax is not None:
            for i in range(B):
                n = int((~keep[i]).sum())
                if n > kmax:
                    extra = rng.choice(np.flatnonzero(~keep[i]), size=n - kmax,
                                       replace=False)
                    keep[i, extra] = True
        m = torch.from_numpy(keep.astype(np.float32)).unsqueeze(-1)
        return (xb * m).contiguous()
    f.__name__ = "sdrop%g" % p
    return f


# =========================================================================== #
# resource accounting
# =========================================================================== #
def count_macs(model, C, T):
    """Multiply-accumulates for one window through conv1d/linear layers."""
    total = 0
    hs = []

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, nn.Conv1d):
            total += out.shape[1] * out.shape[2] * m.in_channels * m.kernel_size[0]
        elif isinstance(m, nn.Linear):
            total += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            hs.append(m.register_forward_hook(hook))
    was = model.training
    model = model.to(DEVICE)
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, int(C), int(T), device=DEVICE))
    for h in hs:
        h.remove()
    if was:
        model.train()
    return int(total)


@torch.no_grad()
def latency_ms(model, C, T, n=512, reps=3):
    model = model.to(DEVICE)
    model.eval()
    xb = torch.zeros(int(n), int(C), int(T), device=DEVICE)
    for _ in range(1):                      # warmup
        model(xb)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(int(reps)):
        model(xb)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return 1000.0 * (time.time() - t0) / (int(reps) * int(n))


def native_accept(name, Ct, cmax, K, T):
    """Does the architecture natively accept a channel count != cmax?

    setenc/setlev pool over whatever C arrives -> yes.  pad/concat own fixed-order
    position weights -> a raw (1,Ct,T) tensor hits the backbone expecting cmax
    channels and raises; they only run through our zero-pad alignment shim.
    """
    if name in SET_MODELS:
        return True
    try:
        bb = TinyHARBackbone(int(cmax), int(T)).to(DEVICE)
        bb.eval()
        with torch.no_grad():
            bb(torch.zeros(1, int(Ct), int(T), device=DEVICE))
        return True
    except Exception:
        return False


# =========================================================================== #
# one in-domain run: train once -> channel-failure battery + bit-level evidence
# =========================================================================== #
def run_dep_once(ds, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                 aug=None, aug_label="none", aug_p=None, n_drop_seeds=2,
                 structured=True, perm_seeds=(1, 2, 3, 4), cap_test=None, cmax=None):
    L._seed_all(seed)
    if L.DET:
        L._det()
    cap_test = int(cap_test or L.CAP_TEST)
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds,
                                                cap_test=cap_test)
    Xtr, ytr = L.materialize(ds, itr), y[itr]
    Xva, yva = L.materialize(ds, iva), y[iva]
    Xte, yte = L.materialize(ds, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    match = S.all_matches(cmax, K, st["T"])
    if model_name == "shamperm" and aug is None:
        aug = S.aug_perm_p(1.0)
        aug_label = "perm_p1"
    L._seed_all(seed)                        # re-seed: model init is seed-determined
    model = S.build(model_name, K, st["T"], match)
    pcount = L.n_params(model)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)

    is_set = model_name in SET_MODELS
    specs = drop_specs(C, n_seed=n_drop_seeds, structured=structured)
    modes = ["native", "mask"] if is_set else ["mask"]
    curve = {}
    for mode in modes:
        for sp in specs:
            Xp = apply_spec(Xte, sp, C, mode=mode, is_set=is_set)
            f1 = L.macro_f1_n(yte, L.predict_logits(model, Xp).argmax(1), K)
            curve["%s|%s" % (mode, spec_name_sp(sp))] = float(f1)

    # ---- bit-level exactness under test-time channel permutation ----
    Z0 = L.predict_logits(model, Xte)
    f1_0 = float(L.macro_f1_n(yte, Z0.argmax(1), K))
    perm = {}
    for ps in perm_seeds:
        sp = dict(kind="perm", seed=int(ps))
        Xp = X2.apply_perturb(Xte, sp, C_src=C)
        Zp = L.predict_logits(model, Xp)
        f1p = float(L.macro_f1_n(yte, Zp.argmax(1), K))
        perm["perm%d" % ps] = dict(
            f1=f1p, drop_pp=float((f1p - f1_0) * 100.0),
            max_abs_dlogit=float(np.abs(Z0 - Zp).max()) if Z0.size else 0.0)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(dataset=ds, model=model_name, fold=int(fold), seed=int(seed), K=K,
                C=C, cmax=cmax, T=int(st["T"]), n_train=int(len(itr)),
                n_test=int(len(ite)), aug=aug_label,
                aug_p=(None if aug_p is None else float(aug_p)),
                n_params=pcount, match=match, curve=curve, perm=perm,
                f1_full=float(curve.get("native|full", curve.get("mask|full"))),
                is_set=bool(is_set),
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=X2.state_hash(model))


# =========================================================================== #
# heterogeneous-channel cross-dataset zero-shot (+ usability probe)
# =========================================================================== #
def run_xhet_once(src, tgt, model_name, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                  info=None):
    r = S.run_taskA_once(src, tgt, model_name, fold, seed, n_folds=n_folds,
                         cfg=cfg, info=info)
    r["dir"] = "%s->%s" % (src, tgt)
    r["ch_hetero"] = bool(r["Cs"] != r["Ct"])
    r["native_accept_src"] = bool(native_accept(model_name, r["Cs"], r["cmax"],
                                                r["K"], r["T"]))
    r["native_accept_tgt"] = bool(native_accept(model_name, r["Ct"], r["cmax"],
                                                r["K"], r["T"]))
    r["native_accept"] = bool(r["native_accept_src"] and r["native_accept_tgt"])
    # does it even run on the raw (unaligned) target tensor via its own forward?
    try:
        L._seed_all(0)
        mdl = S.build(model_name, r["K"], r["T"],
                      S.all_matches(r["cmax"], r["K"], r["T"]))
        x = torch.zeros(1, r["Ct"], r["T"], device=DEVICE)
        mdl.eval()
        with torch.no_grad():
            mdl(x)
        r["forward_raw_ok"] = True
    except Exception as e:
        r["forward_raw_ok"] = False
        r["forward_raw_err"] = type(e).__name__
    return r
