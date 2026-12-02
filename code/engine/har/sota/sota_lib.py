"""sota_lib -- HEAD-TO-HEAD vs TRUE SOTA invariant architectures + MIRROR probe.

Two hard facts from the survey (SURVEY_FRONTIER.md / SOTA_COMPARISON_PLAN.md):
  * HARD FACT A : our invariant baseline `setenc` is DEEP-SETS style, NOT the
    strongest accepted invariant architecture.  Set Transformer / TAC /
    Channel-Free / TRI-HAR are stronger   => "we beat the strongest invariant
    baseline" only holds *within our own baselines*.
  * HARD FACT B : TRI-HAR (arXiv:2608.15621, ISWC'26) was never put in the
    comparison.  TRI-HAR = "shared SO(3)-equivariant backbone + invariant
    projection per IMU location, fused in a FIXED location order".

The KEY HYPOTHESIS (from the survey, explicitly marked "[unverified], must be
measured"):  an SO(3)-equivariant / SO(3)-only-invariant architecture is built
from PROPER rotations (det=+1).  "Re-wearing a sensor mirrored" (贴反) is a
REFLECTION (det=-1, an odd/improper signed permutation) => it is NOT in SO(3),
hence such an architecture is NOT guaranteed to be invariant to it.  Our
`signed` protocol contains exactly these reflections.  If TRUE, the recovery
route covers a class the invariant route cannot.

WHAT THIS MODULE IMPLEMENTS (all param-matched to `setenc` to <=1%):
  settrans : Set Transformer (Lee et al., ICML 2019, arXiv:1810.00825) --
             ISAB + PMA over per-channel tokens.  Permutation-INVARIANT.
  tac      : Transform-Average-Concatenate (Luo et al., ICASSP 2020,
             arXiv:1910.14104) -- per-channel transform, channel-average,
             re-concat, transform, average.  Permutation-INVARIANT.
  o3inv    : O(3)-INVARIANT feature model -- per-block covariance eigenvalues
             (+ |gravity| + energy).  Invariant to the FULL O(3) (rotation AND
             reflection AND within-block channel permutation).
  so3inv   : SO(3)-ONLY invariant -- o3inv features PLUS a CHIRALITY
             (pseudoscalar) feature, which is invariant under SO(3) but FLIPS
             SIGN under a reflection.  => NOT O(3)-invariant.
  trihar   : TRI-HAR-style: per-location SO(3)-equivariant backbone + invariant
             projection (norms + CHIRALITY), fixed-order fusion.  SO(3)-invariant.
  trihar3  : the O(3) CONTROL of the same backbone (norms only, NO chirality).

  >>> TRI-HAR / VN / FER internals are NOT public (6-page ISWC paper; no code).
  >>> `trihar` is therefore an APPROXIMATION, NOT a strict reproduction:
      - backbone  : a minimal, PROVABLY-equivariant construction (scalar-weighted
                    channel mixing + norm-gated nonlinearity + scalar temporal
                    convolutions) instead of VN-EdgeConv / FER;
      - projection: the invariant layer = vector norms (+ chirality), the same
                    recipe the survey prescribes for the "O(3) vs SO(3)" controls.
      The only difference between `trihar` and `trihar3` is the chirality term,
      which ISOLATES the reflection-sensitivity mechanism.

LABEL-FREE DISCIPLINE : identity inference consumes only target-side inputs;
labels are used ONLY offline (F1).  NOTHING shared is modified.
"""
from __future__ import annotations

import json
import math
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
           os.path.join(HAR, "align7"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "xdom2"), os.path.join(HAR, "sym"),
           os.path.join(HAR, "deep"), os.path.join(HAR, "deep2"),
           os.path.join(HAR, "deep3"), os.path.join(HAR, "deep4"),
           os.path.join(HAR, "deep5"), os.path.join(HAR, "deep6"),
           os.path.join(HAR, "deep7"), os.path.join(HAR, "deep8"),
           os.path.join(HAR, "sota")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import align5_lib as A5          # noqa: E402
import align7_lib as A7          # noqa: E402
import xdom_lib as L             # noqa: E402
import xdom2_lib as X2           # noqa: E402
import deep2_lib as D2           # noqa: E402
import deep3_lib as D3           # noqa: E402
import deep5_lib as D5           # noqa: E402
import deep6_lib as D6           # noqa: E402
import deep7_lib as D7           # noqa: E402
from models.tinyhar import TinyHARBackbone   # noqa: E402

PROTO = dict(A5.PROTO)
ALL_DS = list(A7.ALL_DS)
FAM_AXIS_W = "perm_axis_within"
FAM_SENSOR = "perm_sensor"
FILTER_NUM = int(L.FILTER_NUM)
SP48 = D3.SP48
# improper (det = -1) elements of the signed-permutation group S_3^{+-}
IMPROPER = [k for k in range(len(SP48)) if float(np.linalg.det(SP48[k])) < 0]
PROPER = [k for k in range(len(SP48)) if float(np.linalg.det(SP48[k])) > 0]

REF_MODELS = ["concat", "setenc", "setfix_lev", "ord_attn"]
NEW_MODELS = ["settrans", "tac", "o3inv", "so3inv", "trihar", "trihar3"]
SOTA_MODELS = REF_MODELS + NEW_MODELS


# =========================================================================== #
# helpers
# =========================================================================== #
def _align(x, cmax):
    B, C, T = x.shape
    if C < cmax:
        x = torch.cat([x, x.new_zeros(B, cmax - C, T)], 1)
    elif C > cmax:
        x = x[:, :cmax]
    return x


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def _f1(model, X, y, K):
    return float(L.macro_f1_n(y, L.predict_logits(model, X).argmax(1), K))


def _logits(model, X):
    return np.asarray(L.predict_logits(model, X), np.float64)


# =========================================================================== #
# architecture 1 : Set Transformer  (Lee et al., ICML 2019)
# =========================================================================== #
class MHABlock(nn.Module):
    """Multihead Attention Block with pre-LN + FFN (Set Transformer building
    block).  Deterministic manual attention (no cudnn MHA)."""

    def __init__(self, d, heads=4, dff=None):
        super().__init__()
        d = int(d); heads = int(heads)
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        dff = int(dff or 2 * d)
        self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Linear(dff, d))

    def forward(self, Q, K):
        Qn, Kn = self.ln1(Q), self.ln1(K)
        N, Lq, d = Qn.shape
        Lk = Kn.shape[1]
        qq = self.q(Qn).reshape(N, Lq, self.h, self.dh).permute(0, 2, 1, 3)
        kk = self.k(Kn).reshape(N, Lk, self.h, self.dh).permute(0, 2, 1, 3)
        vv = self.v(Kn).reshape(N, Lk, self.h, self.dh).permute(0, 2, 1, 3)
        att = (qq @ kk.transpose(-1, -2)) / (self.dh ** 0.5)
        att = att.softmax(-1)
        o = (att @ vv).permute(0, 2, 1, 3).reshape(N, Lq, d)
        H = Q + self.o(o)
        return H + self.ff(self.ln2(H))


class SetTransformerHAR(nn.Module):
    """Shared per-channel encoder -> per-channel token -> ISAB(st) -> PMA ->
    MLP head.  Permutation-INVARIANT over channels (a true Set Transformer)."""

    def __init__(self, cmax, K, T, h=16, d=32, heads=4, m=4, depth=2,
                 headw=64, filter_num=FILTER_NUM):
        super().__init__()
        self.enc = X2.chan_enc(h)
        self.embed = nn.Linear(3 * h, d)
        self.I = nn.Parameter(torch.randn(m, d) * 0.02)
        self.isab = nn.ModuleList(
            [nn.ModuleList([MHABlock(d, heads), MHABlock(d, heads)])
             for _ in range(int(depth))])
        self.pma = MHABlock(d, heads)
        self.seeds = nn.Parameter(torch.randn(1, d) * 0.02)
        self.head = nn.Sequential(nn.Linear(d, int(headw)), nn.GELU(),
                                  nn.Linear(int(headw), K))

    def forward(self, x):
        B, C, T = x.shape
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B, C, -1, T)     # (B,C,h,T)
        tok = torch.cat([z.mean(-1), z.std(-1, unbiased=False),
                         z.max(-1).values], -1)                       # (B,C,3h)
        tok = self.embed(tok)                                         # (B,C,d)
        for a, b in self.isab:                       # ISAB(X) = MAB(X, MAB(I,X))
            H = a(self.I.expand(B, -1, -1), tok)
            tok = b(tok, H)
        pma = self.pma(self.seeds.expand(B, -1, -1), tok)             # (B,1,d)
        return self.head(pma[:, 0])


# =========================================================================== #
# architecture 2 : TAC  (Luo et al., ICASSP 2020)
# =========================================================================== #
class TACHAR(nn.Module):
    """Per-channel transform T1 -> channel AVERAGE -> concat(average) back to
    each channel -> transform T2 -> channel AVERAGE -> temporal backbone.
    Permutation- and number-of-channel invariant."""

    def __init__(self, cmax, K, T, h=16, blocks=2, headw=64, filter_num=FILTER_NUM):
        super().__init__()
        self.blocks = int(blocks)
        self.enc = X2.chan_enc(h)
        self.t1 = nn.ModuleList([nn.Conv1d(h, h, 1) for _ in range(self.blocks)])
        self.t2 = nn.ModuleList([nn.Conv1d(2 * h, h, 1) for _ in range(self.blocks)])
        self.backbone = TinyHARBackbone(2 * h, T, filter_num=filter_num)
        self.classifier = nn.Sequential(nn.Linear(2 * filter_num, int(headw)),
                                        nn.ReLU(), nn.Linear(int(headw), K))

    def forward(self, x):
        B, C, T = x.shape
        h = self.t1[0].out_channels
        z = self.enc(x.reshape(B * C, 1, T)).reshape(B * C, h, T)     # (B*C,h,T)
        for t1, t2 in zip(self.t1, self.t2):
            a = t1(z).reshape(B, C, h, T)                 # per-channel transform
            avg = a.mean(1, keepdim=True).expand(-1, C, -1, -1)
            z = t2(torch.cat([a, avg], 2).reshape(B * C, 2 * h, T))
        z = z.reshape(B, C, h, T)
        s = torch.cat([z.mean(1), z.max(1).values], 1)    # (B,2h,T) invariant
        return self.classifier(self.backbone(s))


# =========================================================================== #
# architectures 3/4 : O(3)-invariant vs SO(3)-only invariant feature models
# =========================================================================== #
def _block_chirality(X4):
    """X4 (B,M,3,T) -> (B,M,1) mean over t of the SCALAR TRIPLE PRODUCT
    det[v(t), v(t+d), v(t+2d)] / rms(v)^3, d = T//6.

    A PSEUDO-SCALAR: invariant under SO(3) (det=+1), SIGN-FLIPPING under a
    reflection (det=-1) -- exactly the quantity the survey prescribes to
    separate an O(3)-invariant from an SO(3)-only invariant model."""
    B, M, _, T = X4.shape
    d = max(1, T // 6)
    v0 = X4[..., :T - 2 * d].permute(0, 1, 3, 2)      # (B,M,N,3)
    v1 = X4[..., d:T - d].permute(0, 1, 3, 2)
    v2 = X4[..., 2 * d:].permute(0, 1, 3, 2)
    A = torch.stack([v0, v1, v2], dim=-1)             # (B,M,N,3,3) cols
    det = torch.linalg.det(A)                         # (B,M,N)
    sc = X4.pow(2).mean(dim=(2, 3)).sqrt()            # (B,M)
    chi = (det / (sc[..., None] ** 3 + 1e-6)).mean(dim=2, keepdim=True)
    return chi                                        # (B,M,1)


class InvFeatHAR(nn.Module):
    """Per-block INVARIANT features -> MLP classifier.

    features/block : covariance eigenvalues (3) + |gravity| (1) + log-energy (1)
                     [+ chirality (1) iff `chiral`].
    `chiral=False` -> invariant to the FULL O(3); `chiral=True` -> SO(3) only."""

    def __init__(self, cmax, K, T, chiral=False, hidden=128, headw=64, drop=0.1):
        super().__init__()
        self.M = int(cmax) // 3
        self.chiral = bool(chiral)
        fd = self.M * (6 if self.chiral else 5)
        self.bn = nn.BatchNorm1d(int(fd))
        self.mlp = nn.Sequential(nn.Linear(int(fd), int(hidden)), nn.ReLU(),
                                 nn.Dropout(drop),
                                 nn.Linear(int(hidden), int(headw)), nn.ReLU(),
                                 nn.Linear(int(headw), K))

    def _feats(self, x):                              # x (B,C,T)
        B, C, T = x.shape
        M = self.M
        X4 = x.reshape(B, M, 3, T)
        Yc = X4 - X4.mean(dim=3, keepdim=True)
        Cov = torch.einsum("bmct,bmdt->bmcd", Yc, Yc) / max(T, 1)      # E[XX^T]
        eye = torch.eye(3, device=x.device, dtype=x.dtype)[None, None]
        ev = torch.linalg.eigvalsh(Cov + 1e-6 * eye)                   # (B,M,3) asc
        gmag = X4.mean(dim=3).norm(dim=2, keepdim=True)                # (B,M,1) O(3)-inv
        energy = torch.log(Yc.pow(2).mean(dim=(2, 3)).unsqueeze(-1) + 1e-8)  # (B,M,1)
        cols = [ev, gmag, energy]
        if self.chiral:
            cols.append(_block_chirality(X4))
        return torch.cat(cols, dim=2).reshape(B, -1)

    def forward(self, x):
        return self.mlp(self.bn(self._feats(_align(x, 3 * self.M))))


# =========================================================================== #
# architectures 5/6 : TRI-HAR-style  (SO(3)-equivariant backbone + invariant proj)
# =========================================================================== #
class TriHAR(nn.Module):
    """Per-LOCATION shared equivariant backbone + invariant projection, then
    FIXED-order concat over locations -> MLP.

    Backbone (minimal, PROVABLY equivariant): scalar-weighted temporal lifts
    (applied identically to every one of the 3 vector components), a norm-gated
    nonlinearity, scalar-weighted channel mixing, another scalar temporal conv.

    Invariant projection per location : norms over the 3 components (pooled over
    time)  [+ CHIRALITY iff `chiral`].
        chiral=False -> O(3)-invariant  (the `trihar3` control)
        chiral=True  -> SO(3)-invariant only  (the TRI-HAR-style model)
    """

    def __init__(self, cmax, K, T, Cv=16, headw=64, chiral=True, ks=9,
                 filter_num=FILTER_NUM):
        super().__init__()
        self.M = int(cmax) // 3
        self.Cv = int(Cv)
        self.chiral = bool(chiral)
        self.lift = nn.Conv1d(1, self.Cv, ks, padding=ks // 2, bias=False)
        self.a1 = nn.Parameter(torch.ones(self.Cv))
        self.b1 = nn.Parameter(torch.zeros(self.Cv))
        self.W2 = nn.Parameter(torch.randn(self.Cv, self.Cv) * 0.1)
        self.a2 = nn.Parameter(torch.ones(self.Cv))
        self.b2 = nn.Parameter(torch.zeros(self.Cv))
        self.mix = nn.Conv1d(self.Cv, self.Cv, 1, bias=False)
        dloc = 2 * self.Cv + (1 if self.chiral else 0)
        self.head = nn.Sequential(nn.Linear(dloc * self.M, int(headw)), nn.ReLU(),
                                  nn.Linear(int(headw), K))

    def _tconv(self, V):                              # V (B,Cv,3,T)
        B, Cv, _, T = V.shape
        z = V.permute(0, 2, 1, 3).reshape(B * 3, Cv, T)
        z = self.mix(z)
        return z.reshape(B, 3, Cv, -1).permute(0, 2, 1, 3)

    def _loc(self, v):                                # v (B,3,T)
        B = v.shape[0]
        V = self.lift(v.reshape(B * 3, 1, v.shape[-1])).reshape(B, 3, self.Cv, -1)
        V = V.permute(0, 2, 1, 3)                        # (B,Cv,3,T)
        n = V.norm(dim=2)                                # (B,Cv,T) invariant
        V = V * torch.relu(self.a1[None, :, None] * n + self.b1[None, :, None])[:, :, None, :]
        V = torch.einsum("oc,bcdt->bodt", self.W2, V)
        n = V.norm(dim=2)
        V = V * torch.relu(self.a2[None, :, None] * n + self.b2[None, :, None])[:, :, None, :]
        V = self._tconv(V)
        n = V.norm(dim=2)                                # (B,Cv,T)
        feat = [n.mean(-1), n.max(-1).values]            # (B,Cv) each
        if self.chiral:
            X4 = v[:, None, :, :].expand(-1, 1, -1, -1)  # (B,1,3,T)
            feat.append(_block_chirality(X4)[:, 0, :])   # (B,1)
        return torch.cat(feat, dim=1)                    # (B,dloc)

    def forward(self, x):
        x = _align(x, 3 * self.M)
        B = x.shape[0]
        hs = [self._loc(x[:, 3 * m:3 * m + 3, :]) for m in range(self.M)]
        return self.head(torch.cat(hs, dim=1))


# =========================================================================== #
# parameter matching (<=1% of setenc) + builders
# =========================================================================== #
_MATCH_CACHE = {}


def match_new(cmax, K, T, h_ref=16, filter_num=FILTER_NUM):
    key = (int(cmax), int(K), int(T))
    if key in _MATCH_CACHE:
        return _MATCH_CACHE[key]
    target = L.n_params(L.SetTinyHAR(cmax, K, T, h=h_ref, filter_num=filter_num))
    out = dict(target_setenc=int(target), cmax=int(cmax), K=int(K), T=int(T))
    HEADW = (16, 32, 64, 128, 256, 512)

    def _fit_head(make, mains):
        """params are LINEAR in the head width -> solve analytically, then
        verify the two neighbouring integers."""
        best = None
        for mn in mains:
            p1 = L.n_params(make(mn, 1))
            p2 = L.n_params(make(mn, 2))
            c = p2 - p1
            if c <= 0:
                continue
            base = p1 - c
            hw = int(round((target - base) / c))
            for h in (hw - 1, hw, hw + 1):
                if h < 1:
                    continue
                p = L.n_params(make(mn, h))
                d = (p - target) / target
                if best is None or abs(d) < abs(best[0]):
                    best = (d, mn, h, p)
        return best

    b = _fit_head(lambda mn, hw: SetTransformerHAR(cmax, K, T, h=h_ref, d=mn,
                                                   heads=4, m=4, depth=2, headw=hw,
                                                   filter_num=filter_num),
                  range(16, 129, 4))
    out["settrans"] = dict(d=int(b[1]), headw=int(b[2]), params=int(b[3]),
                           diff=float(b[0]))
    b = _fit_head(lambda mn, hw: TACHAR(cmax, K, T, h=mn, blocks=2, headw=hw,
                                        filter_num=filter_num), range(4, 33))
    out["tac"] = dict(h=int(b[1]), headw=int(b[2]), params=int(b[3]), diff=float(b[0]))
    b = _fit_head(lambda mn, hw: InvFeatHAR(cmax, K, T, chiral=False, hidden=mn,
                                            headw=hw), range(32, 513, 16))
    out["o3inv"] = dict(hidden=int(b[1]), headw=int(b[2]), params=int(b[3]),
                        diff=float(b[0]))
    b = _fit_head(lambda mn, hw: InvFeatHAR(cmax, K, T, chiral=True, hidden=mn,
                                            headw=hw), range(32, 513, 16))
    out["so3inv"] = dict(hidden=int(b[1]), headw=int(b[2]), params=int(b[3]),
                         diff=float(b[0]))
    b = _fit_head(lambda mn, hw: TriHAR(cmax, K, T, Cv=mn, headw=hw, chiral=True,
                                        filter_num=filter_num), range(4, 65, 2))
    out["trihar"] = dict(Cv=int(b[1]), headw=int(b[2]), params=int(b[3]),
                         diff=float(b[0]))
    b = _fit_head(lambda mn, hw: TriHAR(cmax, K, T, Cv=mn, headw=hw, chiral=False,
                                        filter_num=filter_num), range(4, 65, 2))
    out["trihar3"] = dict(Cv=int(b[1]), headw=int(b[2]), params=int(b[3]),
                          diff=float(b[0]))
    _MATCH_CACHE[key] = out
    return out


def build_new(name, cmax, K, T, m):
    if name == "settrans":
        return SetTransformerHAR(cmax, K, T, h=16, d=m["settrans"]["d"], heads=4,
                                 m=4, depth=2, headw=m["settrans"]["headw"])
    if name == "tac":
        return TACHAR(cmax, K, T, h=m["tac"]["h"], blocks=2,
                      headw=m["tac"]["headw"])
    if name == "o3inv":
        return InvFeatHAR(cmax, K, T, chiral=False, hidden=m["o3inv"]["hidden"],
                          headw=m["o3inv"]["headw"])
    if name == "so3inv":
        return InvFeatHAR(cmax, K, T, chiral=True, hidden=m["so3inv"]["hidden"],
                          headw=m["so3inv"]["headw"])
    if name == "trihar":
        return TriHAR(cmax, K, T, Cv=m["trihar"]["Cv"], headw=m["trihar"]["headw"],
                      chiral=True)
    if name == "trihar3":
        return TriHAR(cmax, K, T, Cv=m["trihar3"]["Cv"],
                      headw=m["trihar3"]["headw"], chiral=False)
    raise KeyError(name)


_MODEL_CACHE = {}


def get_model_sota(ds, name, fold, seed, n_folds):
    key = (ds, name, int(fold), int(seed), int(n_folds))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if name in REF_MODELS:
        model, K, st, itr, iva, ite, hist = A7.get_model7(ds, name, fold, seed, n_folds)
        _MODEL_CACHE[key] = (model, K, st, itr, iva, ite, hist)
        return _MODEL_CACHE[key]
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds)
    Xtr, ytr = A5.materialize(ds, itr), y[itr]
    Xva, yva = A5.materialize(ds, iva), y[iva]
    cmax, T = int(Xtr.shape[1]), int(st["T"])
    m = match_new(cmax, K, T)
    L._seed_all(seed)
    model = build_new(name, cmax, K, T, m)
    L._seed_all(seed)
    model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, dict(L.CFG))
    _MODEL_CACHE[key] = (model, K, st, itr, iva, ite, hist)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _MODEL_CACHE[key]


# =========================================================================== #
# orientation: pure-reflection extension (improper signed permutations)
# =========================================================================== #
def apply_reflection(X0_raw, M, C, rng):
    """Per-block a uniform IMPROPER (det=-1) signed permutation -> a genuine
    'sensor re-worn mirrored' shift (a pure reflection, NOT a rotation)."""
    X = np.asarray(X0_raw, np.float64)
    n = X.shape[0]
    Y = np.array(X.reshape(n, M, 3, -1))
    for m in range(M):
        S = SP48[IMPROPER[int(rng.integers(0, len(IMPROPER)))]]
        Y[:, m] = np.einsum("ab,nbt->nat", S, Y[:, m])
    return np.ascontiguousarray(Y.reshape(n, C, -1), dtype=np.float32)


def apply_orientation_ext(X0_raw, M, C, kind, level, rng):
    if kind in ("none", None):
        return np.asarray(X0_raw, np.float32)
    if kind == "reflect":
        return apply_reflection(X0_raw, M, C, rng)
    return D6.apply_orientation(X0_raw, M, C, kind, level, rng)[0]


def _standardize(Xraw, mu, sd):
    X = np.asarray(Xraw, np.float32).copy()
    X -= mu.reshape(1, -1, 1)
    X /= sd.reshape(1, -1, 1)
    np.nan_to_num(X, copy=False)
    return X


def mirror_tensor(X, C, M):
    X = np.array(X, np.float32).copy()
    for m in range(M):
        X[:, 3 * m + 2, :] *= -1.0
    return X


def rot_tensor(X, C, M, rng):
    """Per-block random SO(3) rotation applied to the (already standardised)
    model input -- an exact orthogonal transform on the model's input space."""
    Xo = np.asarray(X, np.float64).copy()
    n = Xo.shape[0]
    Y = Xo.reshape(n, M, 3, -1)
    for m in range(M):
        Y[:, m] = np.einsum("ab,nbt->nat", D6._haar_rot(rng), Y[:, m])
    return np.ascontiguousarray(Y.reshape(n, C, -1), dtype=np.float32)


# =========================================================================== #
# the unified cell
# =========================================================================== #
ORI_LEVELS = (("none", 0), ("signed", 0), ("reflect", 0), ("rot", 30), ("rot", 90))


def cell_sota(ds, fold, seed=0, n_folds=None, models=SOTA_MODELS,
              ori_levels=ORI_LEVELS, probe_bs=1024):
    """Train every model ONCE on the canonical order, then evaluate:

      clean / val                     : canonical downstream macro-F1
      perm_drop (pp)                  : clean - F1(perm_axis_within)  [order sensitivity]
      f1_<ori>                        : deployment battery -- orientation applied to
                                        the RAW target then standardised (our protocol)
                                        (none/signed/reflect/rot30/rot90)
      probe_refl_gap / probe_refl_agree : ARCHITECTURE invariance probe on the
                                        standardised input -- logits(x) vs logits(MIRROR x)
      probe_rot_gap  / probe_rot_agree  : logits(x) vs logits(ROTATION x)
      f1_mirror                       : macro-F1 on the mirrored standardised test
    """
    t0 = time.perf_counter()
    n_folds = int(n_folds if n_folds is not None else A5.n_folds_for(ds))
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds)
    C, T, M = int(st["C"]), int(st["T"]), int(st["C"]) // 3

    Xte_raw = D3.materialize_raw(ds, ite)[0]          # RAW (unstandardised)
    mu, sd = L.store_stats(ds)
    Xte_std = A5.materialize(ds, ite)                 # standardised test
    yte = np.asarray(y[ite], np.int64)

    # permutation battery (perm_axis_within, perm_seed=1)
    P = A.gen_perm(C, FAM_AXIS_W, A.perm_rng(FAM_AXIS_W, 1, C))
    Xte_perm = A.apply_perm(Xte_std, P)

    # architecture probes (standardised space)
    Xmir = mirror_tensor(Xte_std, C, M)
    rng_rot = np.random.default_rng(20261013)
    Xrot = rot_tensor(Xte_std, C, M, rng_rot)

    # deployment battery: orientation on RAW, then standardise
    dep = {}
    for ok, lv in ori_levels:
        rng = D6.ori_rng(ok if ok != "reflect" else "signed", lv, ds, fold, 1, C)
        Xo_raw = apply_orientation_ext(Xte_raw, M, C, ok, lv, rng)
        dep["%s%s" % (ok, lv)] = _standardize(Xo_raw, mu, sd)
    del Xte_raw

    rows = []
    for name in models:
        t1 = time.perf_counter()
        model, Kk, stm, itrm, ivam, item, hist = get_model_sota(ds, name, fold, seed,
                                                                n_folds)
        assert Kk == K
        clean = _f1(model, Xte_std, yte, K)
        row = dict(model=name, n_params=int(L.n_params(model)),
                   val=float(hist["best_val_f1"]), epochs=int(hist["epochs_run"]),
                   train_s=float(hist["train_seconds"]),
                   clean=float(clean),
                   perm_drop_pp=float((clean - _f1(model, Xte_perm, yte, K)) * 100.0),
                   f1_mirror=float(_f1(model, Xmir, yte, K)))
        for k, Xo in dep.items():
            row["f1_%s" % k] = float(_f1(model, Xo, yte, K))
        # probes (relative logit change + argmax agreement)
        lg = _logits(model, Xte_std)
        lgm = _logits(model, Xmir)
        lgr = _logits(model, Xrot)
        def _gap(a, b):
            return float(np.median(np.linalg.norm(a - b, axis=1)
                                   / (np.linalg.norm(a, axis=1) + 1e-8)))
        row["probe_refl_gap"] = _gap(lg, lgm)
        row["probe_rot_gap"] = _gap(lg, lgr)
        row["probe_refl_agree"] = float((lg.argmax(1) == lgm.argmax(1)).mean())
        row["probe_rot_agree"] = float((lg.argmax(1) == lgr.argmax(1)).mean())
        row["wall_s"] = time.time() - t1
        rows.append(row)
        print("[CELLSOTA] %-20s f%d %-9s clean=%.3f signed=%.3f reflect=%.3f "
              "mirF1=%.3f reflGap=%.3f rot30=%.3f (%.0fs)"
              % (ds, fold, name, clean, row.get("f1_signed0", float("nan")),
                 row.get("f1_reflect0", float("nan")), row["f1_mirror"],
                 row["probe_refl_gap"], row.get("f1_rot30", float("nan")),
                 row["wall_s"]), flush=True)
    return dict(ds=ds, fold=int(fold), seed=int(seed), n_folds=int(n_folds),
                C=C, M=M, K=K, T=T, n_test=int(len(ite)), rows=rows,
                secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())


# =========================================================================== #
# invariance sanity probe (fresh, untrained models -- pure architecture property)
# =========================================================================== #
def arch_invariance_probe(ds, seed=0, models=NEW_MODELS, n=64):
    """Feed random windows through *freshly initialised* models and compare
    f(x) / f(R x) / f(mirror x).  This isolates the ARCHITECTURE's invariance
    from any training effect."""
    st = L.load(ds)
    C, T, M = int(st["C"]), int(st["T"]), int(st["C"]) // 3
    K = len(st["meta"]["classes_present"])
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, C, T)).astype(np.float32)
    Xmir = mirror_tensor(X, C, M)
    Xrot = rot_tensor(X, C, M, rng)
    out = {}
    for name in models:
        L._seed_all(seed)
        model = build_new(name, C, K, T, match_new(C, K, T)).to(L.DEVICE).eval()
        with torch.no_grad():
            def lg(Z):
                return np.asarray(L.predict_logits(model, Z), np.float64)
            a, b, c = lg(X), lg(Xmir), lg(Xrot)
        def _gap(u, v):
            return float(np.median(np.linalg.norm(u - v, axis=1)
                                   / (np.linalg.norm(u, axis=1) + 1e-8)))
        out[name] = dict(refl_gap=_gap(a, b), rot_gap=_gap(a, c),
                         refl_agree=float((a.argmax(1) == b.argmax(1)).mean()),
                         rot_agree=float((a.argmax(1) == c.argmax(1)).mean()))
    return out
