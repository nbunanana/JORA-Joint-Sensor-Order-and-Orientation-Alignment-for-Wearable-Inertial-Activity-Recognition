"""r_dai_ext.py -- 半合成连续破坏（P2-1）。不改 `r_dai.py`。

与 T0..T6（离散 SP48 重装原型）互补，这里注入**不在 SP48 群内**的连续破坏：
  G1  gain            单块整体增益 g=1.2（传感器标定漂移）
  G2  gain+offset     单块增益 g=1.2 + 偏置 0.2·(该块每通道 std)
  G3  旋转 10°         单块绕 y 轴 +10°（安装角度误差，小）
  G4  旋转 20°         同上 +20°（中）
  G5  旋转 45°         同上 +45°（大；与最近的 SP48 元等距）

约定与 `r_dai.py` 一致：破坏注入 raw 空间（避免 2μ/σ 偏置），真值由构造给出；
单块（t = fold % M）被破坏，其余块保持恒等。

注意：连续旋转无法被 SP48 精确修正，因此
  * `full48` 在 G3–G5 上是"离散等价"指标（真值取最近 SP48 元），小角度必然饱和；
  * 真正有信息量的是 `rotation_error_deg`（解码后残余测地角）与下游 `f1`。
"""
from __future__ import annotations

import numpy as np

import deep3_lib as D3

SP48 = D3.SP48

ARCH_SPEC = {
    "G1": dict(kind="gain", gain=1.2),
    "G2": dict(kind="gain_offset", gain=1.2, off_frac=0.2),
    "G3": dict(kind="rot", deg=10.0, axis=1),
    "G4": dict(kind="rot", deg=20.0, axis=1),
    "G5": dict(kind="rot", deg=45.0, axis=1),
}


def rot_axis(axis, deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    if int(axis) == 0:
        return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    if int(axis) == 1:
        return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def geodesic_deg(A, B):
    """两个 3x3 旋转之间的测地角（度）；对 det=-1 的带符号置换同样可算。"""
    c = (float(np.trace(np.asarray(A).T @ np.asarray(B))) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def nearest_sp48(R):
    d = [geodesic_deg(SP48[k], R) for k in range(len(SP48))]
    k = int(np.argmin(d))
    return k, float(d[k])


def make_arch_ext(name, M, fold):
    """返回 dict(perm, tb, Rs, gains, off_frac, kind, block)。"""
    if name not in ARCH_SPEC:
        raise ValueError(name)
    sp = ARCH_SPEC[name]
    M = int(M)
    tb = np.arange(M, dtype=np.int64)
    Rs = np.tile(np.eye(3), (M, 1, 1))
    gains = np.ones(M, np.float64)
    t0 = int(fold) % M
    if sp["kind"] == "gain":
        gains[t0] = float(sp["gain"])
    elif sp["kind"] == "gain_offset":
        gains[t0] = float(sp["gain"])
    else:
        Rs[t0] = rot_axis(sp["axis"], sp["deg"])
    return dict(perm=tb.copy(), tb=tb, Rs=Rs, gains=gains,
                off_frac=float(sp.get("off_frac", 0.0)),
                kind=sp["kind"], block=t0)


def corrupt_ext(clean_raw, spec):
    """按 spec 把破坏注入 raw 空间；返回 (X_obs, tb)。"""
    M = int(clean_raw.shape[1] // 3)
    X = np.empty_like(clean_raw)
    for t in range(M):
        s = int(spec["perm"][t])
        blk = clean_raw[:, 3 * s:3 * s + 3, :]
        if spec["kind"] in ("gain", "gain_offset"):
            out = float(spec["gains"][t]) * blk
            if spec["kind"] == "gain_offset":
                off = float(spec["off_frac"]) * blk.std(axis=(0, 2))
                out = out + off.reshape(1, 3, 1)
        else:
            out = np.einsum("ij,njt->nit", spec["Rs"][t], blk)
        X[:, 3 * t:3 * t + 3, :] = out
    return np.ascontiguousarray(X)
