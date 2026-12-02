"""sys_lib -- Identifiability-Aware Symmetry Decomposition (IASD).

Design (the claim under test)
=============================
Split an equivariance/recovery system by the IDENTIFIABILITY of each part of the
sensor-configuration symmetry group:

  | symmetry part                         | identifiable?            | branch |
  |---------------------------------------|--------------------------|--------|
  | discrete (signed axis perm + block    | YES (gravity 1st moment  | RECOVER|
  | order),  G_exact = S_3^+- wr S_M      | + per-block covariance)  |        |
  | continuous proper rotation R in SO(3) | 2 DOF by gravity, 1 DOF  | EQUIV  |
  |                                       | residual (yaw about g)   |        |
  | reflection (det -1) inside S_3^+-     | NOT by SO(3)-equivariancy| (fail) |
  | uncertainty                           | --                       | GATE   |
  | training distribution expansion       | --                       | AUG    |

Key insight asserted:  RECOVERY needs identifiability; EQUIVARIANCE does not.
Hence "discrete -> recover, continuous -> equivariant" is principled, and the
system is a DECOMPOSITION rather than a choice among inv/equiv/recover.

FORWARD MODEL CHECK (Task 0)
----------------------------
`apply_ori(kind, rng)` realises the forward model  x_target = P . R . x_source
(P = slot permutation in G_exact, R = per-block O(3)).  `sys_units.py` verifies:
 (a) gravity is a SHARED WORLD REFERENCE:  g_target = R g_source, so a known
     gravity direction constrains R to 2 DOF and leaves exactly a 1-DOF family
     (rotation about g).  If this holds, the old blanket statement "continuous
     rotation is unidentifiable" is TOO STRONG: recovery can pin 2 of the 3 DOF.
 (b) the discrete group S_3^+- cannot represent a generic rotation (residual
     stays O(1) for angles 30..90 deg and for SO(3)).

Branches
--------
RECOVER  : A4 two-moment anchor (gravity + covariance, 48 signed perms) soft-fused
           with the sign-invariant base cost, decoded under G_exact.  Optional
           continuous "gravity+Kabsch" realignment (`mode='kabsch'`) which uses
           the 2-DOF gravity constraint to un-rotate a block before classifying.
EQUIV    : a SELF-IMPLEMENTED per-block Vector-Neuron (VN) SO(3)-equivariant
           encoder.  Readout "inv" (norms only) is O(3)-invariant;
           readout "chiral" adds a triple-product pseudoscalar, which is
           SO(3)-invariant but flips sign under a reflection (det=-1) -> it can
           NOT be invariant to the reflection half of S_3^+-.
INVARIANT: `setenc` (shared per-channel encoder + symmetric pool).
AUG      : order-sensitive backbone trained with random channel-permutation
           augmentation (distribution expansion only).
GATE     : split-conformal risk control on a label-free reliability score
           decides "trust RECOVER" vs "fall back to EQUIV".
FUSION   : (i) hard per-cell route, (ii) soft probability average, (iii) per-block
           routing.  These are the interface variants we ablate.

LABEL-FREE DISCIPLINE : every identity estimand touches only target-side raw
windows / feature bundles (A2.assert_no_labels).  Labels are used ONLY for (a)
model training on the source split, (b) offline scoring (F1 / repair ledger).
NOTHING shared is modified.  Determinism: single process, declared seeds.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in (HAR, os.path.join(HAR, "align"), os.path.join(HAR, "align2"),
           os.path.join(HAR, "align3"), os.path.join(HAR, "align4"),
           os.path.join(HAR, "align5"), os.path.join(HAR, "align6"),
           os.path.join(HAR, "align7"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "xdom2"), os.path.join(HAR, "sym"),
           os.path.join(HAR, "fix"), os.path.join(HAR, "paper"),
           os.path.join(HAR, "dep"), os.path.join(HAR, "deep"),
           os.path.join(HAR, "deep2"), os.path.join(HAR, "deep3"),
           os.path.join(HAR, "deep4"), os.path.join(HAR, "deep5"),
           os.path.join(HAR, "deep6"), os.path.join(HAR, "deep7"),
           os.path.join(HAR, "deep8"), os.path.join(HAR, "sys")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch                                    # noqa: E402
import torch.nn as nn                           # noqa: E402

import align_lib as A                           # noqa: E402
import align2_lib as A2                         # noqa: E402
import align7_lib as A7                         # noqa: E402
import xdom_lib as L                            # noqa: E402
import xdom2_lib as X2                          # noqa: E402
import deep_lib as DD                           # noqa: E402
import deep2_lib as D2                          # noqa: E402
import deep3_lib as D3                          # noqa: E402
import deep5_lib as D5                          # noqa: E402
import deep6_lib as D6                          # noqa: E402
import deep7_lib as D7                          # noqa: E402

from models.tinyhar import TinyHARBackbone      # noqa: E402

DEVICE = L.DEVICE
FILTER_NUM = L.FILTER_NUM
SP48, SP48_CLASS = D3.SP48, D3.SP48_CLASS
PERM6 = D3.PERM6

ALL_DS = list(A7.ALL_DS)                        # 10 libraries
PROTO = dict(cap_ref=4000, cap_test=12000, alpha=0.75, ref_seed=41, qry_seed=42)
SEEDS = (0, 1)
FAM = "perm_sensor"                             # whole-block reorder (exact label symmetry)

# full orientation ladder (per-block, applied on the target tensor)
LADDER = ["none", "signed", "rot30", "rot45", "rot60", "rot90", "so3", "o3"]
LADDER_DEG = {"none": 0, "signed": 0, "rot30": 30, "rot45": 45, "rot60": 60,
              "rot90": 90, "so3": "so3", "o3": "so3"}

feats = D5.feats
n_folds_for = D5.n_folds_for
window_idx = D5.window_idx
score_pred = D5.score_pred
cluster_boot = D5.cluster_boot
block_moment_bundle = D5.block_moment_bundle
fuse_decode = D5.fuse_decode
METRIC_KEYS = D5.METRIC_KEYS
assert_no_labels = A2.assert_no_labels


# =========================================================================== #
# 0. label-free guard
# =========================================================================== #
def label_free_guard_check():
    """assert_no_labels must REJECT a labelled bundle and ACCEPT a clean one."""
    try:
        A2.assert_no_labels({"y": np.arange(3)})
        return False
    except AssertionError:
        pass
    try:
        A2.assert_no_labels({"msig": np.zeros((3, 4))})
    except AssertionError:
        return False
    return True


def _crc(s):
    import zlib
    return int(zlib.crc32(str(s).encode("utf-8")) & 0xffff)


# =========================================================================== #
# 1. forward model :  x_target = P . R . x_source   (R in O(3) per block)
# =========================================================================== #
def _haar_so3(rng):
    Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q * np.sign(np.diag(R))
    Q = Q * np.sign(np.linalg.det(Q))
    return Q


def _haar_o3(rng):
    Q = _haar_so3(rng)
    if rng.random() < 0.5:                      # reflection (det = -1)
        Q[:, rng.integers(0, 3)] *= -1.0
    return Q


def ori_rng(kind, ds, fold, perm_seed, C):
    kk = {"none": 0, "signed": 1, "rot30": 2, "rot45": 3, "rot60": 4,
          "rot90": 5, "so3": 6, "o3": 7}.get(kind, 8)
    return np.random.default_rng(91000 + 131 * int(perm_seed) + 17 * int(C)
                                 + 41 * int(fold) + 7 * _crc(ds) + 613 * kk)


def apply_ori(X0_raw, M, C, kind, rng, pseudo=None):
    """Per-block orientation on the RAW target tensor.

    Returns (X_ori float32 (n,C,T), pmap (M,3)|None, n_reflect int).
      signed : per-block uniform element of S_3^+- (axis perm + sign flips)
      rot*   : per-block rotation about a random axis by `angle` deg
      so3    : per-block Haar SO(3)
      o3     : per-block Haar O(3)  (rotation OR reflection)
    pmap[m][b] = source axis landing in target axis b (identity relabel), None
    when the transform does not relabel a physical channel (rotations).

    宇称（R8.2，照 REFIT Eq.(1)）
    --------------------------------
    `pseudo`：长度 C 的 bool 掩码，True = 该通道属**轴向量/伪向量**（陀螺仪：
    ω̃ = det(A)·A·ω）。整块全为伪向量时，块内额外乘 det(A)（A 为该块矩阵），
    并同步翻转该块记录的**通道符号**（`signs`），否则 truth/oracle 臂会错。
    `pseudo=None` ⇒ 旧语义（一律按极性向量 ã = A·a 处理）。

    ⚠️ 已知限制（不在本函数内解）：`xd_UCI_HAR_multi`/`xd_WISDM_multi` 把**同一单元**
    的 acc 与 gyro 拆成两个独立块，二者物理上刚性耦合（同轴系）；本函数只修正
    **符号(det)** 语义，不修正"块独立"这一结构假设。
    """
    if kind == "none":
        return np.asarray(X0_raw, np.float32), None, 0, None
    if pseudo is not None:
        pseudo = np.asarray(pseudo, bool).reshape(-1)
        assert pseudo.shape == (C,), "pseudo 掩码长度应为 C=%d，实为 %d" % (C, pseudo.size)
        # [B5-#8 / D-B] 每个 3 元块必须"全伪 或 全不伪"；半伪块语义不明，
        # 旧行为会**静默按极性处理**，故此处显式拒绝。
        _pb = pseudo.reshape(M, 3)
        assert bool(np.all(_pb.all(axis=1) | ~_pb.any(axis=1))), \
            "pseudo 掩码存在**半伪块**（块内部分通道为 True）——语义不明，拒绝"
    X = np.asarray(X0_raw, np.float64)
    n = X.shape[0]
    Y = np.array(X.reshape(n, M, 3, -1))
    nrefl = 0

    def _ps(m):
        return False if pseudo is None else bool(pseudo[3 * m:3 * m + 3].all())

    if kind == "signed":
        pmap = np.zeros((M, 3), np.int64)
        signs = np.ones((M, 3), np.int64)
        for m in range(M):
            k = int(rng.integers(0, len(SP48)))
            S = SP48[k]
            Y[:, m] = np.einsum("ab,nbt->nat", S, Y[:, m])
            pi = np.asarray(SP48_CLASS[k], np.int64)     # slot b <- source pi[b]
            pmap[m] = pi
            d = -1 if np.linalg.det(S) < 0 else 1
            for b in range(3):
                s = -1 if S[b, pi[b]] < 0 else 1
                if _ps(m) and d < 0:
                    s = -s                       # 伪向量：额外 det 因子
                signs[m][b] = s
            if _ps(m) and d < 0:
                Y[:, m] *= -1.0
            nrefl += int(np.linalg.det(S) < 0)
        return (np.ascontiguousarray(Y.reshape(n, C, -1), np.float32), pmap, nrefl, signs)
    if kind.startswith("rot") or kind == "so3":
        ang = None if kind == "so3" else math.radians(float(LADDER_DEG[kind]))
        for m in range(M):
            if ang is None:
                R = _haar_so3(rng)
            else:
                ax = rng.standard_normal(3)
                R = D4_rot(ax, ang * float(rng.uniform(0.7, 1.0)))
            Y[:, m] = np.einsum("ab,nbt->nat", R, Y[:, m])
        return (np.ascontiguousarray(Y.reshape(n, C, -1), np.float32), None, 0, None)
    if kind == "o3":
        signs = np.ones((M, 3), np.int64) if pseudo is not None else None
        for m in range(M):
            R = _haar_o3(rng)
            Y[:, m] = np.einsum("ab,nbt->nat", R, Y[:, m])
            d = np.linalg.det(R)
            if _ps(m) and d < 0:
                Y[:, m] *= -1.0
                if signs is not None:
                    signs[m] = -1
            nrefl += int(d < 0)
        return (np.ascontiguousarray(Y.reshape(n, C, -1), np.float32), None, nrefl, signs)
    raise KeyError(kind)


def D4_rot(axis, ang):
    a = np.asarray(axis, float)
    nrm = float(np.linalg.norm(a))
    if nrm < 1e-12:
        return np.eye(3)
    a = a / nrm
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


truth_ident = D6.truth_ident


# =========================================================================== #
# 2. RECOVER branch
# =========================================================================== #
def recover_pred(Xref_raw, Xq_raw, M, Xref_std, Xq_std, kind="cov",
                 bases=("full", "saug")):
    """G_exact decode of the A4 two-moment anchor soft-fused with a base cost.

    bases: 'full' = deep2 sign-SENSITIVE coupling cost; 'saug' = deep7 sign-
    INVARIANT coupling cost.  One `feats` call is shared between them.
    Returns {base_name: (pred, info)}.
    """
    C = 3 * int(M)
    Rf = feats(Xref_std)
    Qf = feats(Xq_std)
    base_costs = {"full": D2.base_costs(Qf, Rf), "saug": D7.base_costs_saug(Qf, Rf)}
    del Qf, Rf
    bs = block_moment_bundle(Xref_raw, M, kind=kind)
    bt = block_moment_bundle(Xq_raw, M, kind=kind)
    out = {}
    for bname in bases:
        base_cost = base_costs[bname][0]
        bmap = np.asarray(D3.block_map(base_cost, M), np.int64)
        # per-block SIGNED axis decode: choose the best element of S_3^{+-} (48)
        # by the two-moment anchor on the matched (slot block t, source block s).
        # This uses BOTH moments and the FULL signed group, so the sign of the
        # two axes orthogonal to gravity is resolved by the covariance
        # (gravity alone leaves those signs unidentifiable).
        pred = np.empty(C, np.int64)
        sign = np.ones(C, np.int64)
        margins = []
        gr, fs = [], []
        for t in range(M):
            s = int(bmap[t])
            sc = D3.axis_scores(bs["g"][s], bs["Cov"][s], bt["g"][t], bt["Cov"][t],
                                1.0, 1.0)
            _, k, _, _ = sc[0]
            Pm = SP48[k]; pi = SP48_CLASS[k]                 # slot b <- source pi[b]
            for b in range(3):
                pred[3 * t + b] = 3 * s + pi[b]
                sign[3 * t + b] = -1 if Pm[b, pi[b]] < 0 else 1
            m1 = float(sc[0][0]); m2 = float(sc[1][0]) if len(sc) > 1 else m1
            margins.append((m2 - m1) / max(m1 + m2, 1e-12))
            gr.append(float(np.linalg.norm(bt["g"][t])))
            w = np.linalg.eigvalsh(bt["Cov"][t])[::-1]
            fs.append(float((w[0] - w[1]) / max(w[0], 1e-12)))
        out[bname] = (np.asarray(pred, np.int64), np.asarray(sign, np.int64),
                      dict(margin_min=float(min(margins)) if margins else 0.0,
                           margins=[float(x) for x in margins],
                           grav_ratio_min=float(min(gr)), frame_sep_min=float(min(fs)),
                           block_map=[int(x) for x in bmap]))
    return out


def recover_realign(Xref_raw, Xq_raw_perm, M, mode="kabsch"):
    """Continuous realignment of each target block toward the source frame.

    mode='grav'   : align ONLY the gravity direction (1st moment) -> exactly the
                    2 DOF that gravity fixes are removed, residual = 1 DOF (yaw
                    about gravity).
    mode='kabsch' : after gravity alignment, resolve the residual yaw by matching
                    the block's 2nd moment (covariance) in the plane orthogonal to
                    gravity (brute-force SO(2) search) -> the yaw is fixed too.

    Block t is matched to source block t (identity block map); callers with a
    decoded block map must pre-permute.  Returns X_aligned (n,C,T) float32.
    """
    Xs = np.asarray(Xref_raw, np.float64)
    Xt = np.asarray(Xq_raw_perm, np.float64)
    n = Xt.shape[0]
    Yt = np.array(Xt.reshape(n, M, 3, -1))
    Ys = np.asarray(Xs).reshape(Xs.shape[0], M, 3, -1)
    Cs = D3.block_second_moment(Xs, M, kind="cov")
    Ct = D3.block_second_moment(Xt, M, kind="cov")
    gs = Ys.mean(axis=(0, 3))                     # (M,3)
    gt = Yt.mean(axis=(0, 3))
    thetas = np.linspace(0.0, 2 * math.pi, 360, endpoint=False)
    for m in range(M):
        Q0 = _min_rot(gt[m], gs[m])
        Ctp = Q0 @ Ct[m] @ Q0.T
        if mode == "kabsch":
            u = gs[m] / max(np.linalg.norm(gs[m]), 1e-12)
            a = np.cross(u, [1.0, 0, 0])
            if np.linalg.norm(a) < 1e-6:
                a = np.cross(u, [0, 1.0, 0])
            a /= np.linalg.norm(a)
            b = np.cross(u, a)
            E = np.stack([a, b], axis=1)              # (3,2)
            A2 = E.T @ Ctp @ E
            B2 = E.T @ Cs[m] @ E
            best, bt = None, 0.0
            for th in thetas:
                c, s_ = math.cos(th), math.sin(th)
                R2 = np.array([[c, -s_], [s_, c]])
                r = float(np.linalg.norm(R2 @ A2 @ R2.T - B2))
                if best is None or r < best:
                    best, bt = r, th
            Q = _axis_angle(gs[m], bt) @ Q0
        else:
            Q = Q0
        Yt[:, m] = np.einsum("ab,nbt->nat", Q, Yt[:, m])
    return np.ascontiguousarray(Yt.reshape(n, -1, Yt.shape[-1]), np.float32)


def _min_rot(a, b):
    """minimal rotation taking unit(a) -> unit(b)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3)
    u, v = a / na, b / nb
    c = float(u @ v)
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:                          # antipodal -> 180 deg about any perp
        p = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
        ax = np.cross(u, p)
        ax /= max(np.linalg.norm(ax), 1e-12)
        return 2 * np.outer(ax, ax) - np.eye(3)
    ax = np.cross(u, v)
    return _axis_angle(ax, math.acos(min(max(c, -1.0), 1.0)))


def _axis_angle(ax, ang):
    n = np.linalg.norm(ax)
    if n < 1e-12:
        return np.eye(3)
    ax = ax / n
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def reorder_by_pred(Xp, pred, sign=None):
    """Undo the decoded slot->source map (and, if given, the per-slot SIGN):
    place source channel pred[j] (times sign[j]) into slot j."""
    Xp = np.asarray(Xp)
    if sign is not None:
        Xp = Xp * np.asarray(sign, np.int64).reshape(1, -1, 1).astype(Xp.dtype)
    Xi = np.empty_like(Xp)
    Xi[:, np.asarray(pred, np.int64), :] = Xp
    return Xi


# =========================================================================== #
# 3. EQUIVARIANT branch  (self-implemented Vector-Neuron encoder)
# =========================================================================== #
class VNLinear(nn.Module):
    """Vector-Neuron linear + gated nonlinearity.

    (s : (N,T,Cs), v : (N,T,3,Cv)) -> ((N,T,Cs'), (N,T,3,Cv'))
    Equivariance: v -> R v  implies  v' -> R v'  (R in O(3)); norms/gates are
    invariant, so the whole map is O(3)-equivariant in v and invariant in s.
    Reference: Deng et al. 2021 (Vector Neurons); Thomas et al. 2018.
    """

    def __init__(self, cs, cv, cs_out, cv_out):
        super().__init__()
        self.ws = nn.Linear(cs, cs_out)
        self.wv = nn.Parameter(torch.randn(cv, cv_out) / math.sqrt(max(cv, 1)))
        self.gate = nn.Linear(cs_out + cv_out, cv_out)

    def forward(self, s, v):
        s2 = self.ws(s)
        v2 = torch.einsum("ntac,cd->ntad", v, self.wv)
        nv = torch.linalg.norm(v2, dim=2)                 # (N,T,cv_out)
        g = torch.sigmoid(self.gate(torch.cat([s2, nv], -1)))
        v2 = v2 * g[:, :, None, :]
        return torch.relu(torch.cat([s2, nv], -1)), v2


class EquivHAR(nn.Module):
    """Per-block VN encoder -> invariant (optionally chiral) map -> block pool ->
    TinyHAR backbone.  SO(3)-equivariant; readout 'inv' is O(3)-invariant,
    readout 'chiral' keeps a triple-product pseudoscalar (reflection-sensitive).
    """

    def __init__(self, K, T, M, w=12, depth=2, d=24, filter_num=FILTER_NUM,
                 readout="chiral", extra_inv=True):
        super().__init__()
        self.M, self.w, self.readout = int(M), int(w), readout
        self.extra_inv = bool(extra_inv)
        self.layers = nn.ModuleList()
        cs, cv = 1, 1
        for _ in range(int(depth)):
            self.layers.append(VNLinear(cs, cv, w, w))
            cs, cv = 2 * w, w
        extra = 0 if readout == "inv" else 1
        extra += 3 if self.extra_inv else 0
        self.tconv = nn.Sequential(
            nn.Conv1d(2 * w + extra, int(d), 5, padding=2), nn.BatchNorm1d(int(d)),
            nn.ReLU(), nn.Conv1d(int(d), int(d), 5, padding=2),
            nn.BatchNorm1d(int(d)), nn.ReLU())
        self.backbone = TinyHARBackbone(2 * int(d), T, filter_num=filter_num)
        self.classifier = nn.Linear(2 * filter_num, K)

    def _scal(self, x):
        """per-block invariant (and, for 'chiral', reflection-odd) scalar map
        scal : (N, F, T) with N = B*M."""
        B, C, T = x.shape
        M = self.M
        Y = x.reshape(B, M, 3, T).permute(0, 1, 3, 2).reshape(B * M, T, 3, 1)
        s = torch.linalg.norm(Y, dim=2)                        # (N,T,1)
        v = Y
        for lay in self.layers:
            s, v = lay(s, v)
        # `s` already equals cat(prev_scalars, ||v||) from the last layer -> 2w
        scal = s
        if self.extra_inv:
            # O(3)-invariant elementary symmetric functions of the block's
            # within-window-centred covariance (deterministic, no eigendecomp):
            # tr(C), tr(C^2), det(C)  ->  complete rotation invariants of the
            # 3x3 second moment.
            Yb = Y[:, :, :, 0]                                 # (N,T,3)
            Yc = Yb - Yb.mean(1, keepdim=True)
            Cov = torch.einsum("nta,ntb->nab", Yc, Yc) / max(Yb.shape[1], 1)
            t1 = Cov.diagonal(dim1=-2, dim2=-1).sum(-1)                 # (N,)
            C2 = torch.einsum("nab,nbc->nac", Cov, Cov)
            t2 = C2.diagonal(dim1=-2, dim2=-1).sum(-1)
            t3 = torch.linalg.det(Cov + 1e-6 * torch.eye(3, device=Cov.device))
            inv3 = torch.stack([t1, t2, t3], -1)                        # (N,3)
            inv3 = inv3 / (inv3.abs().mean(0, keepdim=True) + 1e-8)
            scal = torch.cat([scal, inv3[:, None, :].expand(-1, Yb.shape[1], -1)], -1)
        if self.readout == "chiral":
            # signed volume of consecutive 3-D vector features: an SO(3)-invariant
            # PSEUDO-scalar (flips sign under a reflection, det = -1); kept LAST
            # so it is the single reflection-odd channel.  (A single input vector
            # channel makes channels 0..w-1 parallel, so the per-timestep triple
            # product would vanish; the *temporal* triple product is the
            # non-degenerate chirality carrier.)
            h = v[:, :, :, 0]                                  # (N,T,3)
            tri = torch.einsum("nta,nta->nt", torch.cross(h, torch.roll(h, -1, 1), dim=2),
                               torch.roll(h, -2, 1))
            scal = torch.cat([scal, tri[:, :, None]], -1)
        return scal.permute(0, 2, 1)                           # (N, F, T)

    def _block_feats(self, x):
        B, C, T = x.shape
        M = self.M
        z = self.tconv(self._scal(x)).reshape(B, M, -1, T)     # (B,M,dq,T)
        agg = torch.cat([z.mean(1), z.max(1).values], 1)       # (B,2dq,T)
        return self.backbone(agg)

    def forward(self, x):
        return self.classifier(self._block_feats(x))


def build_equiv(K, T, M, w, depth=2, d=24, readout="chiral"):
    return EquivHAR(K, T, M, w=w, depth=depth, d=d, readout=readout)


def equiv_norm(X, M):
    """O(3)-EQUIVARIANT normalisation: divide each sensor BLOCK by a single
    scalar (its RMS over the whole tensor).  A scalar divisor commutes with any
    rotation/reflection, so this normalisation preserves exact O(3) equivariance.

    This is deliberately NOT the pipeline's per-channel z-score: a per-channel
    affine map is not orthogonal, so it BREAKS exact O(3) equivariance (measured
    in `f1_down` as arm `equiv_pcz`).  The task's caution ("do not per-channel
    re-standardise") applies precisely here.
    """
    X = np.asarray(X, np.float64)
    n, C, T = X.shape
    Y = X.reshape(n, M, 3, T)
    sc = np.sqrt((Y ** 2).mean(axis=(0, 2, 3)))              # (M,) one scalar/block
    sc = np.maximum(sc, 1e-8)
    return np.ascontiguousarray((Y / sc[None, :, None, None]).reshape(n, C, T),
                                np.float32)


def match_equiv(K, T, M, target_params, depth=2, readout="chiral",
                wmax=32, dmax=48):
    """largest-closeness sweep of (VN width w, temporal-fusion width d) so the
    parameter count matches `target_params` (setenc) to <1% where possible."""
    best = None
    for w in range(2, int(wmax) + 1, 2):
        for d in range(8, int(dmax) + 1, 2):
            p = L.n_params(build_equiv(K, T, M, w, depth=depth, d=d, readout=readout))
            drel = (p - target_params) / target_params
            if best is None or abs(drel) < abs(best[0]):
                best = (drel, w, d, p)
                if abs(drel) < 0.005:
                    break
    return dict(w=int(best[1]), d=int(best[2]), params=int(best[3]),
                diff=float(best[0]))


def get_equiv_model(ds, fold, seed, n_folds, readout="chiral", cfg=None):
    """Train an EquivHAR on the canonical source split (O(3)-equivariant block
    normalisation), params matched to setenc within ~1%."""
    cfg = dict(cfg or L.CFG)
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds)
    C = int(st["C"]); M = C // 3
    Xtr = equiv_norm(L.materialize(ds, itr, standardize=False), M)
    Xva = equiv_norm(L.materialize(ds, iva, standardize=False), M)
    target = L.n_params(L.SetTinyHAR(C, K, st["T"]))
    m = match_equiv(K, st["T"], M, target, readout=readout)
    L._seed_all(seed)
    model = build_equiv(K, st["T"], M, m["w"], d=m["d"], readout=readout)
    L._seed_all(seed)
    model, hist = X2.train_model(model, Xtr, ytr=y[itr], Xva=Xva, yva=y[iva], K=K,
                                 seed=seed, cfg=cfg)
    return dict(model=model, K=K, st=st, itr=itr, iva=iva, ite=ite, hist=hist,
                match=m, setenc_params=int(target),
                params=int(L.n_params(model)), M=M, readout=readout)


def get_aug_model(ds, fold, seed, n_folds, cfg=None):
    """AUG branch: order-sensitive `concat` backbone trained with random channel-
    permutation augmentation (distribution expansion only)."""
    cfg = dict(cfg or L.CFG)
    st, y, itr, iva, ite, K = X2.in_domain_data(ds, fold, seed, n_folds)
    Xtr = L.materialize(ds, itr); Xva = L.materialize(ds, iva)
    C = int(Xtr.shape[1])
    m = X2.match_params(C, K, st["T"])
    L._seed_all(seed)
    model = X2.build_model("concat", C, K, st["T"], m)
    L._seed_all(seed)
    model, hist = X2.train_model(model, Xtr, y[itr], Xva, y[iva], K, seed, cfg,
                                 aug=X2.aug_perm)
    return dict(model=model, K=K, st=st, itr=itr, iva=iva, ite=ite, hist=hist,
                params=int(L.n_params(model)))


# =========================================================================== #
# 4. GATE (split-conformal risk control)
# =========================================================================== #
class ConformalGate:
    """Split-conformal gate on the label-free RECOVER reliability score.

    We calibrate on a SOURCE corpus of *known* orientations (the truth is known
    by construction -> no target labels).  The nonconformity is
        E = 1 - axis_top1(recover)          in [0,1]
    and the monotone "acceptance score" is the label-free `margin_min`.  For a
    nominal level alpha we pick tau = the largest threshold with calibrated
    P(E > eps | margin >= tau) <= alpha, i.e. the accepted set has (1-alpha)
    probability of recovering the axes to within eps.
    """

    def __init__(self, eps=0.5, alpha=0.1, mode="quantile"):
        self.eps, self.alpha, self.mode = float(eps), float(alpha), mode
        self.tau = None
        self.n = 0

    def fit(self, margins, errs):
        margins = np.asarray(margins, float)
        errs = np.asarray(errs, float)
        self.n = len(margins)
        if self.n == 0:
            self.tau = 0.0
            return self
        # candidates = observed margins (accept iff margin >= tau)
        cand = np.unique(margins)
        ok_tau = None
        for tau in cand:
            acc = margins >= tau
            if acc.sum() == 0:
                continue
            risk = float((errs[acc] > self.eps).mean())
            if risk <= self.alpha:
                if ok_tau is None or tau < ok_tau:
                    ok_tau = float(tau)
        self.tau = float(ok_tau if ok_tau is not None else float(margins.max()) + 1.0)
        return self

    def accept(self, margins):
        return np.asarray(margins, float) >= self.tau

    def to_json(self):
        return dict(eps=self.eps, alpha=self.alpha, tau=float(self.tau), n=int(self.n),
                    mode=self.mode)


# =========================================================================== #
# 5. FUSION interface variants
# =========================================================================== #
def _softmax(z):
    z = np.asarray(z, float)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(1, keepdims=True), 1e-300)


def fuse_soft(probs_list, weights):
    w = np.asarray(weights, float)
    w = w / max(w.sum(), 1e-12)
    out = np.zeros_like(np.asarray(probs_list[0], float))
    for p, wi in zip(probs_list, w):
        out += wi * np.asarray(p, float)
    return out


def fuse_route(probs_list, accept_idx):
    """Per-cell hard route: pick probs_list[i] per row given an index vector."""
    probs_list = [np.asarray(p, float) for p in probs_list]
    out = np.array(probs_list[0], float)
    for i in range(1, len(probs_list)):
        m = (np.asarray(accept_idx) == i)
        if m.any():
            out[m] = probs_list[i][m]
    return out


# =========================================================================== #
# 6. the ladder cell
# =========================================================================== #
def orientation_cell(ds, fold, perm_seed=1, ori="signed", seed=0,
                     cap_ref=None, cap_test=None, kind="cov",
                     blocks="all"):
    """RECOVER-only, zero-training cell over the full orientation ladder.

    Returns per-level: recover metrics (axis_top1/exact/block_top1), gravity-only
    and gravity+Kabsch realignment residual stats, and the label-free reliability.
    """
    t0 = time.perf_counter()
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds); C = int(st["C"]); M = C // 3
    n_folds = int(n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])
    Xref_raw, _ = D3.materialize_raw(ds, itr)
    Xq0_raw, _ = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)

    rng = ori_rng(ori, ds, fold, perm_seed, C)
    Xq_ori_raw, pmap, nrefl, osign = apply_ori(Xq0_raw, M, C, ori, rng)
    del Xq0_raw
    P = A.gen_perm(C, FAM, A.perm_rng(FAM, perm_seed, C))
    truth = truth_ident(C, M, P, pmap)
    sign_true = (np.ones(C, np.int64) if osign is None else
                 np.array([osign[int(P[j]) // 3][int(P[j]) % 3] for j in range(C)],
                          np.int64))

    def _std(X):
        Z = (X - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
        np.nan_to_num(Z, copy=False)
        return Z

    Xref_std = _std(Xref_raw)
    # NOTE: standardise with the SOURCE per-channel stats while the tensor is
    # still canonical (slot == physical channel), THEN permute -- permuting
    # before standardising would index the stats by slot, not by identity.
    Xq_perm_std = A.apply_perm(_std(Xq_ori_raw), P)
    Xq_perm_raw = A.apply_perm(Xq_ori_raw, P)

    res = recover_pred(Xref_raw, Xq_perm_raw, M, Xref_std, Xq_perm_std, kind=kind,
                       bases=("full", "saug"))
    recs, rels, sacc = {}, {}, {}
    for b in res:
        pred, sign, info = res[b]
        recs[b] = score_pred(pred, truth)
        recs[b]["sign_top1"] = float((sign == sign_true).mean())
        recs[b]["joint_top1"] = float(((pred == truth) & (sign == sign_true)).mean())
        rels[b] = info
        sacc[b] = sign
    pred = res["saug"][0]
    sign = res["saug"][1]
    rec = recs["saug"]

    # continuous-alignment residual diagnostics: compare the realigned target's
    # per-block 2nd moment (and gravity) with the SOURCE block statistics.
    Xq_dec = reorder_by_pred(Xq_perm_raw, pred, sign)
    Cs_ref = D3.block_second_moment(Xref_raw, M, kind="cov")
    gs_ref = np.asarray(Xref_raw, np.float64).reshape(
        Xref_raw.shape[0], M, 3, -1).mean(axis=(0, 3))
    resid = {}
    for mode in ("grav", "kabsch"):
        Xal = recover_realign(Xref_raw, Xq_dec, M, mode=mode)
        Ca = D3.block_second_moment(Xal, M, kind="cov")
        ga = np.asarray(Xal, np.float64).reshape(Xal.shape[0], M, 3, -1).mean(axis=(0, 3))
        resid[mode] = float(np.linalg.norm(Ca - Cs_ref) / max(np.linalg.norm(Cs_ref), 1e-12))
        resid[mode + "_grav"] = float(np.linalg.norm(ga - gs_ref) / max(np.linalg.norm(gs_ref), 1e-12))
    del Xq_dec, Xq_perm_raw
    return dict(ds=ds, fold=int(fold), perm_seed=int(perm_seed), ori=ori,
                C=int(C), M=int(M), n_folds=int(n_folds), seed=int(seed),
                n_reflect=int(nrefl), P=[int(x) for x in P],
                truth=[int(x) for x in truth], sign_true=[int(x) for x in sign_true],
                pred=[int(x) for x in pred], sign=[int(x) for x in sign],
                rec=rec, rec_full=recs["full"], rec_saug=recs["saug"],
                rel=rels["saug"], rel_full=rels["full"], resid=resid,
                secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())


def f1_down(ds, fold, perm_seed=1, ori="signed", seed=0, models=("concat", "setenc"),
            equiv=None, aug=False, cap_ref=None, cap_test=None, kind="cov",
            cfg=None):
    """Downstream macro-F1 cell: evaluates, on the SAME oriented+permuted target
    tensor, the branches and their fusions.

    Returns dict with per-arm macro-F1 (keyed arm name) on the target fold.
    """
    t0 = time.perf_counter()
    cfg = dict(cfg or L.CFG)
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds); C = int(st["C"]); M = C // 3
    n_folds = int(n_folds_for(ds))
    ms = A7.get_model7(ds, models[0], fold, seed, n_folds)
    _, K0, st0, itr0, iva0, ite0, _ = ms
    present = sorted(int(c) for c in st0["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    y_all = np.array([lut[int(v)] for v in st0["y"]], dtype=np.int64)

    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = window_idx(ds, te_s, cap_test, PROTO["qry_seed"])
    Xref_raw, _ = D3.materialize_raw(ds, itr)
    Xte0_raw, _ = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)
    yte = y_all[ite]

    rng = ori_rng(ori, ds, fold, perm_seed, C)
    Xte_ori_raw, pmap, nrefl, osign = apply_ori(Xte0_raw, M, C, ori, rng)
    del Xte0_raw
    P = A.gen_perm(C, FAM, A.perm_rng(FAM, perm_seed, C))
    truth = truth_ident(C, M, P, pmap)
    sign_true = (np.ones(C, np.int64) if osign is None else
                 np.array([osign[int(P[j]) // 3][int(P[j]) % 3] for j in range(C)],
                          np.int64))

    def _std(X):
        Z = (X - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
        np.nan_to_num(Z, copy=False)
        return Z

    Xref_std = _std(Xref_raw)
    # standardise (source stats, canonical slot==identity) FIRST, then permute.
    Xte_perm_std = A.apply_perm(_std(Xte_ori_raw), P)
    Xte_perm_raw = A.apply_perm(Xte_ori_raw, P)
    del Xte_ori_raw

    arms = {}
    # ---- baselines ----
    # model logits on the permuted tensor (no alignment) for concat
    concat_model = ms[0]
    Z = L.predict_logits(concat_model, Xte_perm_std)
    arms["noalign"] = float(L.macro_f1_n(yte, Z.argmax(1), K0))
    # oracle: undo the TRUE permutation -> canonical orientation but rotation kept
    X_oracle = reorder_by_pred(Xte_perm_std, truth)
    arms["oracle_perm"] = float(L.macro_f1_n(
        yte, L.predict_logits(concat_model, X_oracle).argmax(1), K0))

    # ---- INVARIANT branch (setenc) ----
    if "setenc" in models:
        me = A7.get_model7(ds, "setenc", fold, seed, n_folds)
        arms["inv"] = float(L.macro_f1_n(
            yte, L.predict_logits(me[0], Xte_perm_std).argmax(1), me[1]))

    # ---- AUG branch (order-sensitive backbone trained with perm augmentation) ----
    if aug is not None:
        arms["aug"] = float(L.macro_f1_n(
            yte, L.predict_logits(aug["model"], Xte_perm_std).argmax(1), aug["K"]))

    # ---- EQUIVARIANT branch ----
    if equiv is not None:
        Em = equiv["model"]
        Me = equiv.get("M", M)
        # (a) with the O(3)-EQUIVARIANT block normalisation (the designed input)
        Ze = equiv_norm(Xte_perm_raw, M)
        arms["equiv"] = float(L.macro_f1_n(
            yte, L.predict_logits(Em, Ze).argmax(1), equiv["K"]))
        # (b) with the pipeline's per-channel z-score: measures how much the
        #     non-orthogonal per-channel affine BREAKS O(3) equivariance.
        arms["equiv_pcz"] = float(L.macro_f1_n(
            yte, L.predict_logits(Em, Xte_perm_std).argmax(1), equiv["K"]))

    # ---- RECOVER branch ----
    res = recover_pred(Xref_raw, Xte_perm_raw, M, Xref_std, Xte_perm_std, kind=kind,
                       bases=("full", "saug"))
    recs, rels = {}, {}
    for b in res:
        pb, sb, ib = res[b]
        recs[b] = score_pred(pb, truth)
        recs[b]["sign_top1"] = float((sb == sign_true).mean())
        recs[b]["joint_top1"] = float(((pb == truth) & (sb == sign_true)).mean())
        rels[b] = ib
    pred, sign = res["saug"][0], res["saug"][1]     # primary (source-val choice)
    rec = recs["saug"]
    arms["recover"] = float(L.macro_f1_n(
        yte, L.predict_logits(concat_model,
                              reorder_by_pred(Xte_perm_std, pred, sign)).argmax(1), K0))
    arms["recover_perm_only"] = float(L.macro_f1_n(
        yte, L.predict_logits(concat_model,
                              reorder_by_pred(Xte_perm_std, pred)).argmax(1), K0))
    arms["recover_full"] = float(L.macro_f1_n(
        yte, L.predict_logits(concat_model,
                              reorder_by_pred(Xte_perm_std, res["full"][0],
                                              res["full"][1])).argmax(1), K0))
    arms["recover_axis_top1"] = float(rec["axis_top1"])
    arms["recover_joint_top1"] = float(rec["joint_top1"])
    # RECOVER + gravity-only / gravity+Kabsch continuous realignment
    X_rec_raw = reorder_by_pred(Xte_perm_raw, pred, sign)
    for mode, nm in (("grav", "recover_grav"), ("kabsch", "recover_kabsch")):
        Xal = recover_realign(Xref_raw, X_rec_raw, M, mode=mode)
        arms[nm] = float(L.macro_f1_n(
            yte, L.predict_logits(concat_model, _std(Xal)).argmax(1), K0))
    del X_rec_raw
    # BLOCK-ORDER-ONLY reorder, then continuous realignment: correct when the
    # within-block map is NOT a discrete symmetry (rotation regime), where
    # applying a meaningless axis map first would be harmful.
    bmap = rels["saug"]["block_map"]
    pred_blk = np.array([3 * int(bmap[j // 3]) + (j % 3) for j in range(C)], np.int64)
    X_blk_raw = reorder_by_pred(Xte_perm_raw, pred_blk)
    for mode, nm in (("grav", "block_grav"), ("kabsch", "block_kabsch")):
        Xal = recover_realign(Xref_raw, X_blk_raw, M, mode=mode)
        arms[nm] = float(L.macro_f1_n(
            yte, L.predict_logits(concat_model, _std(Xal)).argmax(1), K0))
    del X_blk_raw

    # ---- predicted PERMUTATION vs truth ----
    rec_perm = dict(axis_top1=rec["axis_top1"], exact=rec["exact"],
                    block_top1=rec["block_top1"], sign_top1=rec["sign_top1"],
                    joint_top1=rec["joint_top1"])
    out = dict(ds=ds, fold=int(fold), perm_seed=int(perm_seed), ori=ori,
               C=int(C), M=int(M), K=int(K0), n_folds=int(n_folds), seed=int(seed),
               n_reflect=int(nrefl), n_test=int(len(ite)), truth=[int(x) for x in truth],
               pred=[int(x) for x in pred], sign=[int(x) for x in sign],
               sign_true=[int(x) for x in sign_true], rec=rec_perm,
               rec_saug=recs["saug"], rec_full=recs["full"],
               rel=rels["saug"], rel_full=rels["full"],
               arms={k: (None if v is None else float(v)) for k, v in arms.items()},
               secs=float(time.perf_counter() - t0), peak_rss_mb=L.peak_rss_mb())
    print("[F1] %-20s f%d ps%d %-6s noalign=%.3f inv=%.3f equiv=%s rec=%.3f "
          "rec_kab=%.3f (%.0fs)" % (
              ds, fold, perm_seed, ori, arms["noalign"],
              arms.get("inv", float("nan")), _fmt(arms.get("equiv")),
              arms["recover"], arms["recover_kabsch"], out["secs"]), flush=True)
    return out


def _fmt(v):
    return "%.3f" % v if v is not None else "None"


def _std_back(Z, mu, sd):
    """inverse of the per-channel standardisation (std tensor -> raw tensor)."""
    return Z * sd.reshape(1, -1, 1) + mu.reshape(1, -1, 1)
