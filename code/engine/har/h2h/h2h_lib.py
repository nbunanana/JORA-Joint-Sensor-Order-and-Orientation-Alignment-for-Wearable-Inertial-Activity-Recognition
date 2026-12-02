"""h2h_lib -- faithful re-implementation of **Channel-Free HAR** (Hasegawa 2026,
arXiv:2604.21369) inside our deterministic pipeline, plus the head-to-head glue.

Paper mechanism (verbatim from the public method section; see HEAD2HEAD_FEASIBILITY.md
section 3 for the extraction):
    * SHARED per-channel encoder           z_i = f_theta(X_i)      (weights tied over channels)
    * metadata embedding                   m_i = LN(MLP(cat(embed(p_i,l_i,s_i,a_i))))
    * conditional batch-norm               CBN(u;m_i) = (1+lam_g*tanh(gamma(m_i)))*BN(u)+beta(m_i)
    * permutation-invariant MEAN aggregation over the channel axis
    * combined loss                        L = lam*L_fused + (1-lam)*L_chan     (default lam=0.5)

REPRODUCTION-DEVIATION SOURCES (explicitly documented; the paper does not state them):
    backbone structure, embedding dims, MLP depth, lam_g, CBN insertion layer,
    window length / optimiser / lr / batch / epochs.  We use our frozen protocol
    (AdamW lr1e-3 wd1e-4 bs128 <=25ep patience5, class-weighted CE, source-val
    macro-F1 selection, T=100, 20 Hz) and our TinyHAR backbone for ALL methods, so
    the only free knobs are (h, d_emb, d_mlp, d_m, lam_g, lam, cbn_at); each is the
    subject of the sensitivity scan in run_h2h / H2H_REPORT.md.

FAIRNESS: every cfhar variant is parameter-matched to the `setenc` budget
(|dparams| <= 5%, searched over the encoder width h) exactly like the internal
controls, and is trained with the identical training ring.

PERMUTATION SEMANTICS (important): cfhar conditions on per-channel metadata, so a
channel permutation must relabel the (data, metadata) PAIR -- i.e. the metadata
travels with the channel, exactly as the "relabelling of the array" definition of
the four permutation families.  The primary probe therefore permutes data+f in the
channel axis together (`mode="consistent"`); the diagnostic `mode="array"` freezes
the metadata and is reported separately.

Nothing in the confirmed pipeline is modified; everything is imported unchanged.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HAR = os.environ["JORA_HAR_CODE"]
for _p in (os.path.join(HAR, "final"), os.path.join(HAR, "hyb"),
           os.path.join(HAR, "fix"), os.path.join(HAR, "sym"),
           os.path.join(HAR, "paper"), os.path.join(HAR, "xdom2"),
           os.path.join(HAR, "xdom"), os.path.join(HAR, "dep")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xdom_lib as L                      # noqa: E402
import xdom2_lib as X2                    # noqa: E402
import paper_lib as P                     # noqa: E402
import fix_lib as F                       # noqa: E402
import hyb_lib as H                       # noqa: E402
import final_lib as FL                    # noqa: E402
from models.tinyhar import TinyHARBackbone  # noqa: E402

DEVICE = L.DEVICE
CFG = dict(L.CFG)
N_FOLDS = L.N_FOLDS
N_AXIS = 3
D_UNIF = 64
MULTI = list(H.MULTI)
DIRS_XHET = list(P.DIRS_XHET)
FEW_DIRS = list(P.FEW_DIRS)
FIN_SPECS = list(FL.FINAL_SPECS)

# --------------------------------------------------------------------------- #
# baseline registry (exact paper configurations, same as final/run_final.py)
# --------------------------------------------------------------------------- #
BASELINES = [
    ("setfix_lev|full|0.25", "setfix_lev", ("full", 0.25)),
    ("concat",               "concat",     None),
    ("setenc",               "setenc",     None),
    ("ci_cnn",               "ci_cnn",     None),
]
BASE_CFGS = [b[0] for b in BASELINES]

# --------------------------------------------------------------------------- #
# cfhar hyper-parameter variants (>=3 groups; see H2H_REPORT sensitivity scan)
# --------------------------------------------------------------------------- #
CF_DEFAULT = dict(d_emb=8, d_mlp=32, d_m=16, lam=0.5, lam_g=1.0, cbn_at="last")
CF_VARIANTS = {
    "cfhar":         dict(CF_DEFAULT),                                  # pre-registered
    "cfhar_lam025":  dict(CF_DEFAULT, lam=0.25),
    "cfhar_lam075":  dict(CF_DEFAULT, lam=0.75),
    "cfhar_bigmeta": dict(CF_DEFAULT, d_emb=16, d_mlp=64, d_m=32),
    "cfhar_cbnmid":  dict(CF_DEFAULT, cbn_at="mid"),
}
CF_NAMES = list(CF_VARIANTS)
ALL_METHODS = CF_NAMES + BASE_CFGS


# =========================================================================== #
# store metadata -> channel metadata vocabulary / ids
# =========================================================================== #
_LAT = ["none", "left", "right"]
_SEN = ["acc", "gyro", "mag", "baro", "other"]
_AX = ["x", "y", "z"]


def store_channel_catalog(name):
    """(channels, positions) as declared by the store meta.json."""
    meta = L.load(name)["meta"]
    chans = list(meta.get("channels") or [])
    positions = list(meta.get("positions") or [])
    if not chans:
        n_pos = int(meta.get("n_positions", 0))
        cpp = int(meta.get("channels_per_position", 3))
        positions = [f"pos{i}" for i in range(max(n_pos, meta["C"] // max(cpp, 1)))]
        chans = [f"{positions[i // cpp]}_acc_{'xyz'[i % cpp]}"
                 for i in range(meta["C"])]
    return chans, positions


def laterality(pos):
    pl = pos.lower()
    if "left" in pl:
        return "left"
    if "right" in pl:
        return "right"
    return "none"


def parse_channel(ch, positions):
    """'dsads_left_arm_acc_x' -> ('dsads_left_arm', 'acc', 'x')."""
    p = None
    for pos in positions:
        if ch.startswith(pos + "_") and (p is None or len(pos) > len(p)):
            p = pos
    if p is None:                                     # robust fallback
        p = ch.rsplit("_", 2)[0] if ch.count("_") >= 2 else ch
    rest = ch[len(p) + 1:] if ch.startswith(p + "_") else ch
    toks = [t for t in rest.split("_") if t]
    modality = toks[0] if toks else "acc"
    axis = toks[-1] if toks else "x"
    return p, modality, axis


def make_vocab(channel_lists, position_lists):
    pos = []
    for pl in position_lists:
        for p in pl:
            if p not in pos:
                pos.append(p)
    return dict(positions=pos, lat=list(_LAT), sen=list(_SEN), ax=list(_AX))


def meta_ids(channels, positions, vocab):
    """(C,4) int64 columns = [pos_id, lat_id, sen_id, ax_id]."""
    pos_ix = {p: i for i, p in enumerate(vocab["positions"])}
    out = np.zeros((len(channels), 4), np.int64)
    for i, ch in enumerate(channels):
        p, mod, ax = parse_channel(ch, positions)
        out[i, 0] = pos_ix.get(p, 0)
        out[i, 1] = _LAT.index(laterality(p))
        out[i, 2] = _SEN.index(mod) if mod in _SEN else _SEN.index("other")
        out[i, 3] = _AX.index(ax) if ax in _AX else 0
    return out


def vocab_sizes(vocab):
    return len(vocab["positions"]), len(vocab["lat"]), len(vocab["sen"]), len(vocab["ax"])


# =========================================================================== #
# the Channel-Free HAR model
# =========================================================================== #
class CFHAR(nn.Module):
    """Shared per-channel encoder + metadata CBN + permutation-invariant mean agg."""

    def __init__(self, cmax, K, T, n_pos, n_sen, h=16, d_emb=8, d_mlp=32, d_m=16,
                 lam=0.5, lam_g=1.0, cbn_at="last", filter_num=L.FILTER_NUM):
        super().__init__()
        self.cmax, self.K, self.T, self.h = int(cmax), int(K), int(T), int(h)
        self.d_emb, self.d_mlp, self.d_m = int(d_emb), int(d_mlp), int(d_m)
        self.lam, self.cbn_at = float(lam), str(cbn_at)
        # ---- shared per-channel encoder (topology identical to xdom2.chan_enc) --
        self.conv1 = nn.Conv1d(1, self.h, 5, padding=2)
        self.bn1 = nn.BatchNorm1d(self.h)
        self.conv2 = nn.Conv1d(self.h, self.h, 5, padding=2)
        self.bn2 = nn.BatchNorm1d(self.h)
        # ---- metadata embedding (shared MLP; per-field embedding tables) --------
        self.emb_pos = nn.Embedding(int(n_pos), self.d_emb)
        self.emb_lat = nn.Embedding(len(_LAT), self.d_emb)
        self.emb_sen = nn.Embedding(int(n_sen), self.d_emb)
        self.emb_ax = nn.Embedding(len(_AX), self.d_emb)
        self.meta_mlp = nn.Sequential(
            nn.Linear(4 * self.d_emb, self.d_mlp), nn.ReLU(),
            nn.Linear(self.d_mlp, self.d_m))
        self.meta_ln = nn.LayerNorm(self.d_m)
        # ---- conditional batch norm -------------------------------------------
        self.cbn = nn.BatchNorm1d(self.h)
        self.gamma = nn.Linear(self.d_m, self.h)
        self.beta_lin = nn.Linear(self.d_m, self.h)
        self.lam_g = nn.Parameter(torch.tensor(float(lam_g)))
        # ---- permutation-invariant head ---------------------------------------
        self.backbone = TinyHARBackbone(self.h, self.T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)
        # ---- per-channel auxiliary head (combination loss) --------------------
        self.aux_head = nn.Linear(2 * self.h, K)
        # default metadata (overwritten per store/fold); keeps forward(x) usable
        self.register_buffer("meta_src", torch.zeros(self.cmax, 4, dtype=torch.long))

    # ---------------------------------------------------------------- helpers
    def set_meta(self, meta):
        """Set the default metadata used when forward()/extract() is called with
        meta=None (kept as a long buffer so state_dict stays hash-comparable)."""
        if torch.is_tensor(meta):
            m = meta.detach().clone().to(self.meta_src.device).long()
        else:
            m = torch.as_tensor(np.asarray(meta, np.int64), device=self.meta_src.device)
        self.meta_src = m

    def encode_meta(self, meta):
        dev = self.emb_pos.weight.device
        if torch.is_tensor(meta):
            m = meta.to(device=dev, dtype=torch.long)
        else:
            m = torch.as_tensor(np.asarray(meta, np.int64), device=dev)
        e = torch.cat([self.emb_pos(m[:, 0]), self.emb_lat(m[:, 1]),
                       self.emb_sen(m[:, 2]), self.emb_ax(m[:, 3])], -1)
        return self.meta_ln(self.meta_mlp(e))                        # (C, d_m)

    def _cbn_apply(self, u, sc, be, B, C):
        v = self.cbn(u).reshape(B, C, self.h, self.T)
        v = v * sc[None, :, :, None] + be[None, :, :, None]
        return v.reshape(B * C, self.h, self.T)

    def _encode(self, x, meta):
        """(B,C,T),(C,4) -> (B,C,h,T) conditioned per channel."""
        B, C, T = x.shape
        mi = self.encode_meta(meta)                                  # (C,d_m)
        sc = 1.0 + self.lam_g * torch.tanh(self.gamma(mi))           # (C,h)
        be = self.beta_lin(mi)                                       # (C,h)
        z = x.reshape(B * C, 1, T)
        z = Fn.relu(self.bn1(self.conv1(z)))
        if self.cbn_at == "mid":
            z = self._cbn_apply(z, sc, be, B, C)
        z = Fn.relu(self.bn2(self.conv2(z)))
        z = z.reshape(B, C, self.h, self.T)
        if self.cbn_at == "last":
            z = self._cbn_apply(z.reshape(B * C, self.h, self.T), sc, be, B, C)
            z = z.reshape(B, C, self.h, self.T)
        return z                                                     # (B,C,h,T)

    def _main(self, x, meta=None):
        meta = self.meta_src if meta is None else meta
        u = self._encode(x, meta)
        return self.backbone(u.mean(1))                              # (B,2F)

    # ---------------------------------------------------------------- forward
    def forward(self, x, meta=None):
        return self.classifier(self._main(x, meta))

    def forward_train(self, x, meta):
        """Return (fused_logits, channel_aux_loss)."""
        u = self._encode(x, meta)                                    # (B,C,h,T)
        logits = self.classifier(self.backbone(u.mean(1)))
        p = torch.cat([u.mean(3), u.max(3).values], 2).reshape(-1, 2 * self.h)
        chan_logits = self.aux_head(p)
        return logits, chan_logits

    # feature hooks used by the shared NeckHyb / extract machinery
    def feats(self, x, x_raw=None):
        return self._main(x, None)

    def extract(self, x, x_raw=None):
        return self._main(x, None)


# =========================================================================== #
# parameter matching to the `setenc` budget
# =========================================================================== #
_CFM = {}


def match_cfhar(cmax, K, T, n_pos, n_sen, variant="cfhar", hmax=48):
    key = (int(cmax), int(K), int(T), int(n_pos), int(n_sen), variant)
    if key in _CFM:
        return _CFM[key]
    spec = CF_VARIANTS[variant]
    with torch.random.fork_rng(devices=[]):     # RNG-neutral search (see final_lib)
        out = _match_cfhar_impl(cmax, K, T, n_pos, n_sen, variant, spec, hmax)
    _CFM[key] = out
    return out


def _match_cfhar_impl(cmax, K, T, n_pos, n_sen, variant, spec, hmax):
    target = L.n_params(L.SetTinyHAR(cmax, K, T, h=16))
    best = None
    for h in range(6, hmax + 1):
        p = L.n_params(CFHAR(cmax, K, T, n_pos, n_sen, h=h, **spec))
        d = (p - target) / target
        if best is None or abs(d) < abs(best[0]):
            best = (d, h, p)
    d, h, p = best
    return dict(variant=variant, h=int(h), params=int(p), diff=float(d),
                target=int(target), **spec)


def build_cfhar(cmax, K, T, n_pos, n_sen, variant="cfhar", m=None):
    m = m or match_cfhar(cmax, K, T, n_pos, n_sen, variant)
    return CFHAR(cmax, K, T, n_pos, n_sen, h=m["h"], d_emb=m["d_emb"],
                 d_mlp=m["d_mlp"], d_m=m["d_m"], lam=m["lam"], lam_g=m["lam_g"],
                 cbn_at=m["cbn_at"])


# =========================================================================== #
# training with the combined loss (mirrors paper_lib.train_model exactly)
# =========================================================================== #
def train_cfhar(model, Xtr, ytr, Xva, yva, K, seed, cfg=CFG, meta=None, verbose=False):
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
    lam = float(model.lam)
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
            logits, chan = model.forward_train(xb, meta)
            l_fused = lossfn(logits, yb)
            l_chan = lossfn(chan.reshape(-1, K), yb.repeat_interleave(xb.shape[1]))
            loss = lam * l_fused + (1.0 - lam) * l_chan
            loss.backward()
            opt.step()
        sched.step()
        va = Xva.to(DEVICE)
        with torch.no_grad():
            model.eval()
            f1 = L.macro_f1_n(yva, model(va, meta).float().cpu().numpy().argmax(1), K)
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
def cfhar_logits(model, X, meta, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(DEVICE)
        out.append(model(xb, meta).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0))


@torch.no_grad()
def cfhar_feats(model, X, meta, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(DEVICE)
        out.append(model._main(xb, meta).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 0))


# =========================================================================== #
# permutation probes
# =========================================================================== #
def perm_array(kind, C, seed):
    if kind == "gperm":
        return F.perm_sensor(C, seed)
    if kind == "aperm":
        return F.perm_axis(C, seed)
    if kind == "axin":
        return FL.perm_axis_within(C, seed)
    if kind == "axswap":
        return F.perm_axis_swap(C, seed)
    raise KeyError(kind)


def spec_perm(spec, C):
    return perm_array(spec["kind"], C, int(spec.get("seed", 0)))


class CFNeck(nn.Module):
    """Dimension-unified probe wrapper for cfhar (Linear(d_nat -> D) neck, trained
    end-to-end with the same combined loss).  Mirrors hyb_lib.NeckHyb."""

    def __init__(self, base, d_nat, D, K):
        super().__init__()
        self.base = base
        self.d_nat, self.D = int(d_nat), int(D)
        self.neck = nn.Linear(self.d_nat, self.D)
        self.clf = nn.Linear(self.D, K)
        self.lam = base.lam

    def forward(self, x, meta=None):
        return self.clf(self.neck(self.base._main(x, meta)))

    def forward_train(self, x, meta):
        u = self.base._encode(x, meta)
        logits = self.clf(self.neck(self.base.backbone(u.mean(1))))
        p = torch.cat([u.mean(3), u.max(3).values], 2).reshape(-1, 2 * self.base.h)
        return logits, self.base.aux_head(p)

    def feats(self, x, x_raw=None):
        return self.neck(self.base._main(x))

    def extract(self, x, x_raw=None):
        return self.feats(x)


# =========================================================================== #
# in-domain: metadata vocab from the store, train + the four permutation families
# =========================================================================== #
def cfhar_indomain(name, variant, fold, seed, n_folds=N_FOLDS, cfg=CFG,
                   specs=None, cmax=None, mode="consistent"):
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, n_folds)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    cmax = int(cmax or C)
    chans, positions = store_channel_catalog(name)
    vocab = make_vocab([chans], [positions])
    n_pos, n_lat, n_sen, n_ax = vocab_sizes(vocab)
    mids = meta_ids(chans, positions, vocab)[:C]
    match = match_cfhar(cmax, K, st["T"], n_pos, n_sen, variant)
    L._seed_all(seed)
    model = build_cfhar(cmax, K, st["T"], n_pos, n_sen, variant, m=match)
    model.set_meta(mids)
    p = L.n_params(model)
    model, hist = train_cfhar(model, Xtr, ytr, Xva, yva, K, seed, cfg, meta=mids)

    specs = specs if specs is not None else FIN_SPECS
    curve, maxdl = {"full": float(L.macro_f1_n(yte, cfhar_logits(model, Xte, mids).argmax(1), K))}, {}
    Z0 = cfhar_logits(model, Xte, mids)
    for sp in specs:
        if sp["kind"] == "full":
            continue
        pr = spec_perm(sp, C)
        if mode == "consistent":
            Xp, mp = np.ascontiguousarray(Xte[:, pr, :]), mids[pr]
        else:                                        # array-only (metadata frozen)
            Xp, mp = np.ascontiguousarray(Xte[:, pr, :]), mids
        Zp = cfhar_logits(model, Xp, mp)
        curve[F.fix_spec_name(sp)] = float(L.macro_f1_n(yte, Zp.argmax(1), K))
        if sp["kind"] in ("gperm", "aperm"):
            maxdl.setdefault(sp["kind"], []).append(float(np.abs(Z0 - Zp).max()))
    maxdl = {k: max(v) for k, v in maxdl.items()}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(dataset=name, model=variant, fold=int(fold), seed=int(seed), K=K,
                C=C, cmax=cmax, T=int(st["T"]), n_train=int(len(itr)),
                n_test=int(len(ite)), n_params=p, match=match, curve=curve,
                perm_max_dlogit=maxdl, meta_mode=mode,
                best_val_f1=hist["best_val_f1"], epochs_run=hist["epochs_run"],
                train_seconds=hist["train_seconds"], peak_rss_mb=L.peak_rss_mb(),
                state_hash=P.state_hash(model))


# =========================================================================== #
# heterogeneous cross-domain zero-shot
# =========================================================================== #
def cfhar_xhet(src, tgt, variant, fold, seed, n_folds=N_FOLDS, cfg=CFG, cmax=None,
               mode="consistent"):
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
    ch_s, pos_s = store_channel_catalog(src)
    ch_t, pos_t = store_channel_catalog(tgt)
    vocab = make_vocab([ch_s, ch_t], [pos_s, pos_t])
    n_pos, n_lat, n_sen, n_ax = vocab_sizes(vocab)
    ms = meta_ids(ch_s, pos_s, vocab)[:cs]
    mt = meta_ids(ch_t, pos_t, vocab)[:ct]
    match = match_cfhar(cmax, K, st_s["T"], n_pos, n_sen, variant)
    L._seed_all(seed)
    model = build_cfhar(cmax, K, st_s["T"], n_pos, n_sen, variant, m=match)
    model.set_meta(ms)
    p = L.n_params(model)
    model, hist = train_cfhar(model, Xtr, ytr, Xva, yva, K, seed, cfg, meta=ms)
    f1_in = float(L.macro_f1_n(yte, cfhar_logits(model, Xte, ms).argmax(1), K))
    Z_tg = cfhar_logits(model, Xtg, mt)
    f1_cross = float(L.macro_f1_n(ytg, Z_tg.argmax(1), K))
    perm = {}
    for kind in ("gperm", "aperm", "axswap"):
        pr = perm_array(kind, ct, 1)
        if mode == "consistent":
            Xp, mp = np.ascontiguousarray(Xtg[:, pr, :]), mt[pr]
        else:
            Xp, mp = np.ascontiguousarray(Xtg[:, pr, :]), mt
        Zp = cfhar_logits(model, Xp, mp)
        perm[kind] = dict(f1=float(L.macro_f1_n(ytg, Zp.argmax(1), K)),
                          max_abs_dlogit=float(np.abs(Z_tg - Zp).max()) if Z_tg.size else 0.0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(src=src, tgt=tgt, model=variant, fold=int(fold), seed=int(seed),
                K=K, common=common, Cs=cs, Ct=ct, cmax=cmax, T=int(st_s["T"]),
                n_train=int(len(itr)), n_test_tgt=int(len(itg)),
                f1_in=f1_in, f1_cross=f1_cross, perm=perm, n_params=p, match=match,
                meta_mode=mode, best_val_f1=hist["best_val_f1"],
                epochs_run=hist["epochs_run"], train_seconds=hist["train_seconds"],
                peak_rss_mb=L.peak_rss_mb(), state_hash=P.state_hash(model))


# =========================================================================== #
# few-shot cross-domain linear probe (unified D=64), mirrors hyb_lib.run_fewshot_hyb
# =========================================================================== #
def cfhar_fewshot(src, tgt, variant, fold, seed, shots=(1, 5, 10), n_folds=N_FOLDS,
                  cfg=CFG, probe_seeds=(0, 1, 2), unified=D_UNIF, cmax=None):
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
    cs, ct = Xtr.shape[1], st_t["C"]
    cmax = int(cmax or max(cs, ct))
    ch_s, pos_s = store_channel_catalog(src)
    ch_t, pos_t = store_channel_catalog(tgt)
    vocab = make_vocab([ch_s, ch_t], [pos_s, pos_t])
    n_pos, n_lat, n_sen, n_ax = vocab_sizes(vocab)
    ms = meta_ids(ch_s, pos_s, vocab)[:cs]
    mt = meta_ids(ch_t, pos_t, vocab)[:ct]
    match = match_cfhar(cmax, K, st_s["T"], n_pos, n_sen, variant)
    L._seed_all(seed)
    base = build_cfhar(cmax, K, st_s["T"], n_pos, n_sen, variant, m=match)
    base.set_meta(ms)
    d_nat = int(2 * L.FILTER_NUM)
    model = CFNeck(base, d_nat, int(unified), K) if unified is not None else base
    p = L.n_params(model)
    model, hist = train_cfhar(model, Xtr, ytr, Xva, yva, K, seed, cfg, meta=ms)

    groups = L.subj_folds(np.unique(st_t["subj"]), n_folds, seed=0)
    sup_subj = sorted(set(groups[fold]) | set(groups[(fold + 1) % n_folds]))
    qry_subj = sorted(set(groups[(fold + 2) % n_folds]) | set(groups[(fold + 3) % n_folds]))
    all_t = np.flatnonzero(rt >= 0)
    t_subj = st_t["subj"][all_t]
    sup_idx = L.cap_idx(all_t[np.isin(t_subj, np.asarray(sup_subj))], 8000, seed=15)
    qry_idx = L.cap_idx(all_t[np.isin(t_subj, np.asarray(qry_subj))], L.CAP_TEST, seed=14)
    Xsup, ysup = L.materialize(tgt, sup_idx), rt[sup_idx]
    Xqry, yqry = L.materialize(tgt, qry_idx), rt[qry_idx]
    base.set_meta(mt)                                   # target metadata for extraction
    if unified is not None:
        Fsup = H.extract_feats_hyb(model, Xsup)
        Fqry = H.extract_feats_hyb(model, Xqry)
    else:
        Fsup = cfhar_feats(base, Xsup, mt)
        Fqry = cfhar_feats(base, Xqry, mt)
    try:
        zs = float(L.macro_f1_n(yqry, cfhar_logits(model, Xqry, mt).argmax(1), K))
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
    return dict(src=src, tgt=tgt, model=variant, fold=int(fold), seed=int(seed),
                K=K, cmax=cmax, n_sup=int(len(Xsup)), n_qry=int(len(Xqry)),
                feat_dim=int(Fsup.shape[1]), d_nat=d_nat, unified=unified,
                n_params=p, shots=list(shots), probe_seeds=[int(q) for q in probe_seeds],
                probe_by_seed=by_seed, train_seconds=hist["train_seconds"],
                peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# baseline glue (delegates to the paper pipeline; identical to final/run_final.py)
# =========================================================================== #
def _base_aug(cfg):
    for c, m, a in BASELINES:
        if c == cfg:
            return None if a is None else H.make_aug(a[0], a[1])
    raise KeyError(cfg)


def _base_model(cfg):
    for c, m, a in BASELINES:
        if c == cfg:
            return m
    raise KeyError(cfg)


def baseline_indomain(name, cfg, fold, seed, specs=None):
    r = H.run_indomain_hyb(name, _base_model(cfg), fold, seed, aug=_base_aug(cfg),
                           specs=(specs or FIN_SPECS), with_drops=False, n_seed=2)
    r["model"] = cfg
    return r


def baseline_xhet(src, tgt, cfg, fold, seed):
    r = H.run_xhet_hyb(src, tgt, _base_model(cfg), fold, seed, aug=_base_aug(cfg))
    r["model"] = cfg
    return r


def baseline_fewshot(src, tgt, cfg, fold, seed, unified=D_UNIF):
    r = H.run_fewshot_hyb(src, tgt, _base_model(cfg), fold, seed, unified=unified,
                          aug=_base_aug(cfg))
    r["model"] = cfg
    return r


# =========================================================================== #
# determinism helper
# =========================================================================== #
def det_hash_cfhar(name, variant, fold=0, seed=0, n_folds=2, cfg=None):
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
        C = Xtr.shape[1]
        chans, positions = store_channel_catalog(name)
        vocab = make_vocab([chans], [positions])
        n_pos, n_lat, n_sen, n_ax = vocab_sizes(vocab)
        mids = meta_ids(chans, positions, vocab)[:C]
        match = match_cfhar(C, K, st["T"], n_pos, n_sen, variant)
        L._seed_all(seed)
        model = build_cfhar(C, K, st["T"], n_pos, n_sen, variant, m=match)
        model.set_meta(mids)
        model, hist = train_cfhar(model, Xtr, ytr, Xva, yva, K, seed, cfg, meta=mids)
        return P.state_hash(model), hist
    finally:
        L.CAP_TRAIN, L.CAP_VAL, L.CAP_TEST = old
