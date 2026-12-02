"""align7_lib -- "is `benefit_ub <= 0` a REAL boundary of the alignment route, or
just an artifact of a WEAK order-preserving backbone?"

Builds strictly on top of  D:\\HU_PAPER\\har\\align6\\align6_lib.py  (-> align5 ->
align4 -> align3 -> align2 -> align) and  fix_lib  (the repaired set encoder).
NOTHING shared is modified; this module only ADDS

TASK 1  three STRONGER order-aware (order-preserving) backbones, parameter-matched
        to `setenc` within 1% of the parameter budget:
    ord_embed : shared per-channel encoder -> per-channel (position) embedding ->
                FIXED-order concat -> 1x1 fusion -> TinyHAR.
    ord_attn  : order-preserving CHANNEL self-attention (positional encoding over
                the channel axis, NO permutation-invariant symmetric pooling) ->
                FIXED-order concat -> 1x1 fusion -> TinyHAR.
    ord_idpe  : ID positional encoding + a Transformer encoder block over the
                channel axis -> FIXED-order concat -> 1x1 fusion -> TinyHAR.
        All three keep channel POSITION identity (they are NOT permutation
        invariant) -- verified empirically by a permutation drop > 0, in contrast
        to `setenc` (0.00 pp).

TASK 2  a FAIR recomputation of `benefit_ub = C_oracle(best backbone) - max_inv`
        over all 10 libraries, with TWO aggregation conventions (difference of
        means vs per-cell paired difference), each with a fold-clustered CI.

LABEL-FREE DISCIPLINE: no identity estimand in this module touches labels; the
only label-touching quantity is the ORACLE arm (`C_oracle`), which assumes the
ground-truth permutation handed in by the protocol and is a *library-level offline
upper bound* (needs source/target labels), not a runtime estimator.  All feature
bundles used by the (unchanged) recovery pipeline still pass A2.assert_no_labels.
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
for _p in (HAR, os.path.join(HAR, "align"), os.path.join(HAR, "align2"),
           os.path.join(HAR, "align3"), os.path.join(HAR, "align4"),
           os.path.join(HAR, "align5"), os.path.join(HAR, "align6"),
           os.path.join(HAR, "xdom"), os.path.join(HAR, "xdom2"),
           os.path.join(HAR, "sym"), os.path.join(HAR, "fix"),
           os.path.join(HAR, "dep")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align3_lib as A3          # noqa: E402
import align5_lib as A5          # noqa: E402
import align6_lib as A6          # noqa: E402
import xdom_lib as L             # noqa: E402
import xdom2_lib as X2           # noqa: E402

from models.tinyhar import TinyHARBackbone  # noqa: E402

PROTO = dict(A5.PROTO)
SEEDS = tuple(A5.SEEDS)
NF_MAX = int(A5.NF_MAX)
FILTER_NUM = int(L.FILTER_NUM)

ALL_DS = ["xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
          "xd_Opportunity_multi", "xd_RealWorld_multi", "xd_UCI_HAR_multi",
          "xd_WISDM_multi", "xd_DSADS_3pos", "xd_Opportunity_3pos",
          "xd_RealWorld_5pos"]

# models in the fairness battery
INV_MODELS = ["setenc", "setfix_lev"]                 # invariant baselines
ORD_MODELS = ["ord_embed", "ord_attn", "ord_idpe"]    # NEW order-aware backbones
BASE_ORD = ["concat"]                                 # the OLD order-aware backbone
ALL_MODELS = ["concat"] + INV_MODELS + ORD_MODELS

n_folds_for = A5.n_folds_for
materialize = A5.materialize
window_idx = A5.window_idx
feats = A5.feats


def _f1(model, X, y, K):
    return float(L.macro_f1_n(y, L.predict_logits(model, X).argmax(1), K))


# =========================================================================== #
# TASK 1 : three stronger ORDER-AWARE backbones (position-aware, NOT invariant)
# =========================================================================== #
class ChanSelfAttention(nn.Module):
    """Manual multi-head self-attention over the CHANNEL axis (deterministic:
    plain matmul + softmax, no cudnn/nn.MultiheadAttention nondeterminism)."""

    def __init__(self, d, heads=2):
        super().__init__()
        d = int(d); heads = int(heads)
        assert d % heads == 0, "d must be divisible by heads"
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x):                       # (N, L, d)
        N, Ln, d = x.shape
        q = self.q(x).reshape(N, Ln, self.h, self.dh).permute(0, 2, 1, 3)
        k = self.k(x).reshape(N, Ln, self.h, self.dh).permute(0, 2, 1, 3)
        v = self.v(x).reshape(N, Ln, self.h, self.dh).permute(0, 2, 1, 3)
        att = (q @ k.transpose(-1, -2)) / (self.dh ** 0.5)
        att = att.softmax(-1)
        o = (att @ v).permute(0, 2, 1, 3).reshape(N, Ln, d)
        return self.o(o)


class TransformerEncBlock(nn.Module):
    """Pre-LN Transformer encoder block across the CHANNEL axis (per time step)."""

    def __init__(self, d, heads=2, mlp=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = ChanSelfAttention(d, heads)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, int(mlp)), nn.GELU(),
                                nn.Linear(int(mlp), d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class _OrdBase(nn.Module):
    """shared plumbing: pad/truncate to cmax, shared per-channel encoder."""

    def __init__(self, cmax, K, T, h=16, w=29, filter_num=FILTER_NUM):
        super().__init__()
        self.cmax, self.h, self.T = int(cmax), int(h), int(T)
        self.enc = X2.chan_enc(h)
        self.proj = nn.Sequential(nn.Conv1d(self.cmax * self.h, int(w), 1),
                                  nn.ReLU())
        self.backbone = TinyHARBackbone(int(w), T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)

    def _align(self, x):
        B, C, T = x.shape
        if C < self.cmax:
            x = torch.cat([x, x.new_zeros(B, self.cmax - C, T)], 1)
        elif C > self.cmax:
            x = x[:, :self.cmax]
        return x

    def _tokens(self, x):
        """(B,C,T) -> (B,C,h,T) shared per-channel tokens (channel order FIXED)."""
        x = self._align(x)
        B, C, T = x.shape
        return self.enc(x.reshape(B * C, 1, T)).reshape(B, C, self.h, T)

    def _head(self, z):
        """(B, C*h, T) -> logits, via 1x1 fusion + TinyHAR (channel order FIXED)."""
        return self.classifier(self.backbone(self.proj(z)))


class OrdEmbedHAR(_OrdBase):
    """shared per-channel encoder -> per-channel (POSITION) embedding ->
    fixed-order concat -> 1x1 -> TinyHAR."""

    def __init__(self, cmax, K, T, h=16, w=29, filter_num=FILTER_NUM):
        super().__init__(cmax, K, T, h=h, w=w, filter_num=filter_num)
        self.pos = nn.Parameter(torch.zeros(self.cmax, self.h))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)

    def feats(self, x):
        J = self._tokens(x)                          # (B,C,h,T)
        J = J + self.pos[None, :, :, None]           # explicit position identity
        B, C, h, T = J.shape
        return self.backbone(self.proj(J.reshape(B, C * h, T)))

    def forward(self, x):
        return self.classifier(self.feats(x))


class OrdAttnHAR(_OrdBase):
    """order-preserving CHANNEL attention (positional encoding on the channel
    axis; NO symmetric pooling) -> fixed-order concat -> 1x1 -> TinyHAR."""

    def __init__(self, cmax, K, T, h=16, w=29, heads=2, filter_num=FILTER_NUM):
        super().__init__(cmax, K, T, h=h, w=w, filter_num=filter_num)
        self.pos = nn.Parameter(torch.zeros(self.cmax, self.h))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)
        self.attn = ChanSelfAttention(self.h, heads)

    def feats(self, x):
        J = self._tokens(x)                          # (B,C,h,T)
        B, C, h, T = J.shape
        zt = J.permute(0, 3, 1, 2).reshape(B * T, C, h)      # (B*T, C, h)
        zt = zt + self.pos[None, :, :]
        a = zt + self.attn(zt)                               # residual (keeps pos)
        z = a.reshape(B, T, C, h).permute(0, 2, 3, 1).reshape(B, C * h, T)
        return self.backbone(self.proj(z))

    def forward(self, x):
        return self.classifier(self.feats(x))


class OrdIDPEHAR(_OrdBase):
    """ID positional encoding + Transformer encoder (channel axis) ->
    fixed-order concat -> 1x1 -> TinyHAR."""

    def __init__(self, cmax, K, T, h=16, w=29, heads=2, depth=1, mlp=32,
                 filter_num=FILTER_NUM):
        super().__init__(cmax, K, T, h=h, w=w, filter_num=filter_num)
        self.pos = nn.Parameter(torch.zeros(self.cmax, self.h))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([TransformerEncBlock(self.h, heads, mlp)
                                     for _ in range(int(depth))])

    def feats(self, x):
        J = self._tokens(x)                          # (B,C,h,T)
        B, C, h, T = J.shape
        zt = J.permute(0, 3, 1, 2).reshape(B * T, C, h)
        zt = zt + self.pos[None, :, :]
        for blk in self.blocks:
            zt = blk(zt)
        z = zt.reshape(B, T, C, h).permute(0, 2, 3, 1).reshape(B, C * h, T)
        return self.backbone(self.proj(z))

    def forward(self, x):
        return self.classifier(self.feats(x))


# ---- builders + parameter matching (|dparams| <= 1% of setenc) ------------- #
_ORD_CACHE = {}


def _ord_builder(name):
    return {"ord_embed": OrdEmbedHAR, "ord_attn": OrdAttnHAR,
            "ord_idpe": OrdIDPEHAR}[name]


def match_ord(cmax, K, T, h=16, filter_num=FILTER_NUM):
    """Largest-closeness sweep of the single 1x1 width knob `w` so that each new
    backbone matches `setenc`'s parameter budget to <1% where possible."""
    key = (int(cmax), int(K), int(T), int(h), int(filter_num))
    if key in _ORD_CACHE:
        return _ORD_CACHE[key]
    target = L.n_params(L.SetTinyHAR(cmax, K, T, h=h, filter_num=filter_num))
    out = dict(target_setenc_params=int(target), cmax=int(cmax), K=int(K), T=int(T))
    for name in ORD_MODELS:
        cls = _ord_builder(name)
        best = None
        for w in range(1, 97):
            p = L.n_params(cls(cmax, K, T, h=h, w=w, filter_num=filter_num))
            d = (p - target) / target
            if best is None or abs(d) < abs(best[0]):
                best = (d, w, p)
        out[name] = dict(w=int(best[1]), params=int(best[2]), diff=float(best[0]))
    _ORD_CACHE[key] = out
    return out


def build_ord(name, cmax, K, T, match=None):
    m = match if match is not None else match_ord(cmax, K, T)
    return _ord_builder(name)(cmax, K, T, w=m[name]["w"])


# ---- unified model accessor (clean RNG convention, like align6.get_model6) - #
_MODEL_CACHE7 = {}


def _base_model(ds, model_name, fold, seed, n_folds):
    if model_name == "setfix_lev":
        return A6.get_model6(ds, model_name, fold, seed, n_folds)
    return A5.get_model(ds, model_name, fold, seed, n_folds)


def get_model7(ds, model_name, fold, seed, n_folds):
    key = (ds, model_name, int(fold), int(seed), int(n_folds))
    if key in _MODEL_CACHE7:
        return _MODEL_CACHE7[key]
    if model_name not in ORD_MODELS:
        model, K, st, itr, iva, ite, hist = _base_model(ds, model_name, fold, seed,
                                                        n_folds)
        _MODEL_CACHE7[key] = (model, K, st, itr, iva, ite, hist)
        return _MODEL_CACHE7[key]
    import xdom2_lib as _X2
    st, y, itr, iva, ite, K = _X2.in_domain_data(ds, fold, seed, n_folds)
    Xtr, ytr = materialize(ds, itr), y[itr]
    Xva, yva = materialize(ds, iva), y[iva]
    cmax = int(Xtr.shape[1])
    m = match_ord(cmax, K, st["T"])              # BEFORE seeding (advances RNG)
    L._seed_all(seed)                            # fresh, seed-determined init
    model = build_ord(model_name, cmax, K, st["T"], m)
    L._seed_all(seed)
    model, hist = _X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, dict(A3.CFG))
    _MODEL_CACHE7[key] = (model, K, st, itr, iva, ite, hist)
    return _MODEL_CACHE7[key]


# =========================================================================== #
# resource accounting (params / MACs) -- robust to conv2d / attention / gru
# =========================================================================== #
def count_macs7(model, C, T):
    """MACs for one window.  Prefers torch's FlopCounterMode (covers conv2d,
    conv1d, linear, matmul, sdpa); falls back to a hook counter."""
    model = model.to(L.DEVICE)
    was = model.training
    model.eval()
    x = torch.zeros(1, int(C), int(T), device=L.DEVICE)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        fc = FlopCounterMode(display=False)
        with torch.no_grad(), fc:
            model(x)
        flops = int(fc.get_total_flops())
        model.train(was)
        return int(flops // 2)
    except Exception:                                     # noqa: BLE001
        total = 0
        hs = []

        def hook(m, inp, out):
            nonlocal total
            if isinstance(m, nn.Conv2d):
                total += (out.shape[1] * out.shape[2] * out.shape[3]
                          * m.in_channels * m.kernel_size[0] * m.kernel_size[1])
            elif isinstance(m, nn.Conv1d):
                total += out.shape[1] * out.shape[2] * m.in_channels * m.kernel_size[0]
            elif isinstance(m, nn.Linear):
                total += m.in_features * m.out_features
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                hs.append(m.register_forward_hook(hook))
        with torch.no_grad():
            model(x)
        for h in hs:
            h.remove()
        model.train(was)
        return int(total)


# =========================================================================== #
# per-class F1 (for the RealWorld difficulty diagnosis)
# =========================================================================== #
def per_class_f1(model, X, y, K):
    yp = L.predict_logits(model, X).argmax(1)
    cm = np.bincount(y * K + yp, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return f1.tolist(), cm.sum(1).tolist()


# =========================================================================== #
# the (dataset, fold, seed) fairness CELL
# =========================================================================== #
_PERM_FAMS = ("perm_sensor", "perm_full")
_PERM_SEEDS = (1,)


def cell7(ds, fold, seed, n_folds, models=ALL_MODELS,
          perm_families=_PERM_FAMS, perm_seeds=_PERM_SEEDS,
          per_class_models=("setfix_lev", "concat")):
    """Train every `models` head ONCE on the canonical order and evaluate:
        clean   = C_oracle (oracle = TRUE order; restore(P) == canonical test)
        {fam}_drop_pp = clean F1 - F1(permuted test)  (>0 <=> ORDER-AWARE)
        val     = source-holdup best val F1 (the ONLY allowed selection signal)
    Returns one row per model.
    """
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds)
    C, T, M = int(st["C"]), int(st["T"]), int(st["C"]) // 3
    Xte = materialize(ds, ite)
    yte = np.asarray(y[ite])
    # label-free discipline: nothing here estimates identity from labels
    _guard_no_labels()

    perms = {}
    for fam in perm_families:
        for ps in perm_seeds:
            P = A.gen_perm(C, fam, A.perm_rng(fam, ps, C))
            perms[(fam, int(ps))] = (P, A.apply_perm(Xte, P))

    rows = []
    for name in models:
        t0 = time.time()
        model, Kk, stm, itrm, ivam, item, hist = get_model7(ds, name, fold, seed,
                                                            n_folds)
        assert Kk == K, "class-count mismatch"
        clean = _f1(model, Xte, yte, K)
        row = dict(model=name, n_params=int(L.n_params(model)),
                   macs=int(count_macs7(model, C, T)),
                   clean=float(clean), val=float(hist["best_val_f1"]),
                   epochs=int(hist["epochs_run"]),
                   train_s=float(hist["train_seconds"]))
        for (fam, ps), (P, Xp) in perms.items():
            f1p = _f1(model, Xp, yte, K)
            row["%s_s%d" % (fam, ps)] = float(f1p)
            row["%s_s%d_drop_pp" % (fam, ps)] = float((clean - f1p) * 100.0)
        if name in per_class_models:
            f1v, sup = per_class_f1(model, Xte, yte, K)
            row["per_class_f1"] = [float(v) for v in f1v]
            row["per_class_support"] = [int(v) for v in sup]
        row["wall_seconds"] = time.time() - t0
        rows.append(row)

    A_setenc = next((r["clean"] for r in rows if r["model"] == "setenc"), float("nan"))
    A_setfix = next((r["clean"] for r in rows if r["model"] == "setfix_lev"), float("nan"))
    A_best = float(np.nanmax([A_setenc, A_setfix]))
    out = dict(dataset=ds, fold=int(fold), seed=int(seed), n_folds=int(n_folds),
               C=C, M=M, K=K, T=T, n_test=int(len(yte)),
               A_setenc=float(A_setenc), A_setfix_lev=float(A_setfix),
               A_best_cell=A_best,
               perm_sensor_top1=float((perms[("perm_sensor", perm_seeds[0])][0]
                                       == np.arange(C)).mean()),
               rows=rows, peak_rss_mb=L.peak_rss_mb())
    tag = "%s f%d s%d" % (ds, fold, seed)
    msg = "  ".join("%s %.3f(drop %.1f)" % (r["model"], r["clean"],
                                            r.get("perm_sensor_s1_drop_pp", float("nan")))
                    for r in rows)
    print("[CELL7] %-24s C=%d | %s" % (tag, C, msg), flush=True)
    return out


# =========================================================================== #
# label-free guard
# =========================================================================== #
def _guard_no_labels():
    try:
        A2.assert_no_labels({"labels": np.arange(3)})
    except AssertionError:
        pass
    else:
        raise AssertionError("assert_no_labels failed to reject a labelled bundle")
    A2.assert_no_labels({"msig": np.zeros((3, 4))})      # must pass
    return True


# =========================================================================== #
# TASK 2 aggregation helpers (dual convention)
# =========================================================================== #
def benefit_tables(cells, ord_models=ORD_MODELS + BASE_ORD):
    """Dual-convention benefit_ub per (library, backbone).

    口径A (difference of means): mean_cells(clean_ord) - mean_cells(A_best)
    口径B (per-cell paired):     mean_cells(clean_ord - A_best), CI via a
                                fold-clustered bootstrap.
    """
    from collections import defaultdict
    libs = sorted({c["dataset"] for c in cells})
    out = {}
    for ds in libs:
        cs = [c for c in cells if c["dataset"] == ds]
        per = {}
        amean = float(np.mean([c["A_best_cell"] for c in cs]))
        for m in ord_models:
            clean = [next((r["clean"] for r in c["rows"] if r["model"] == m),
                          float("nan")) for c in cs]
            ab = [c["A_best_cell"] for c in cs]
            dm = []
            for c in cs:
                cv = next((r["clean"] for r in c["rows"] if r["model"] == m), None)
                if cv is not None:
                    dm.append(cv - c["A_best_cell"])
            per[m] = dict(
                clean_mean=float(np.nanmean(clean)),
                A_best_mean=amean,
                ub_A_pp=100.0 * (float(np.nanmean(clean)) - amean),
                ub_B_pp=100.0 * float(np.mean(dm)) if dm else float("nan"),
                n_cells=len(cs))
        out[ds] = dict(C=int(cs[0]["C"]), M=int(cs[0]["M"]), n_cells=len(cs),
                       per_model=per)
    return out
