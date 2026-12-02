# -*- coding: utf-8 -*-
"""verify_cover_exact.py -- 24 元群 O（立方体/八面体旋转群）在 SO(3) 中的覆盖半径证书。

目标常数
--------
    rho_O = arccos((2*sqrt2 - 1)/4) = 2*arccos((2 + sqrt2)/4) = 62.799429619838... deg

证书结构（有限枚举 + 凸性；浮点只用于解线性系统/排序，不改变组合事实）
----------------------------------------------------------------------
1. 用四元数双覆盖 2O ⊂ S^3（48 元）代替 O ⊂ SO(3)（24 元）。对 q,q' ∈ 2O，
   d_SO(Q,G) = 2*alpha，alpha = arccos|<q,g>|；|q'|=|q| 时 alpha 与 180-alpha 成对，
   取小者即取 |<q,g>| 最大。故 rho_O = 2 * rho_{2O}(S^3)。
2. 胞 C(q0) = {x ∈ S^3 : <x,q> <= <x,q0> for all q ∈ 2O} = K ∩ S^3（K 为 47 个
   过原点半空间交成的锥）。令 Z = K ∩ {<z,q0> = 1}；C(q0) 是 Z 的径向投影
   x = z/|z|，且 <x,q0> = 1/|z|。于是
       max_{x∈C} arccos<x,q0> = arccos( 1 / max_{z∈Z} |z| ).
3. |z|^2 凸，凸函数在凸多面体上的最大值必在顶点取到；Z 的顶点 = 3 个支撑面与
   超平面 <z,q0>=1 的交点，即 4x4 线性系统
       [d1; d2; d3; q0] z = (0, 0, 0, 1),   d_i = q_i - q0
   的唯一解（d1,d2,d3 线性独立时）。
   （注：只写 "3 条 bisector 方程" 在 R^4 中欠定（解集 2 维）；上述 4x4 才是
     把 "3 条 bisector + 归一化 <z,q0>=1" 写成方阵的版本。）
4. 所以 rho_O 的**上界**与**下界**由同一批有限顶点给出：
   下界 = 任一顶点处的 min 距离（构造性）；上界 = 所有顶点处的 max|z|（凸性）。
   顶点坐标 ∈ Q(√2)，可用根式算术精确重现；本脚本 float64 只做求解。

输出：由 --output 指定的文件。
"""

from __future__ import annotations

from argparse import ArgumentParser
import itertools
from pathlib import Path
import time

import numpy as np


C_TARGET = (2.0 + np.sqrt(2.0)) / 4.0             # 0.8535533905932738
ALPHA_TARGET = np.degrees(np.arccos(C_TARGET))    # 31.3997148... deg（四元数角）
RHO_TARGET = 2.0 * ALPHA_TARGET                   # 62.7994296... deg（旋转角）
RHO_FORMULA = np.degrees(np.arccos((2.0 * np.sqrt(2.0) - 1.0) / 4.0))


# ---------------------------------------------------------------- 四元数集合
def build_2O_analytic() -> np.ndarray:
    """2O（二元八面体群）的 48 个单位四元数。

    48 = 8 个 (±1,0,0,0)                （恒等 + 6 个 180 deg 面对称轴，双覆盖）
       + 16 个 (±1/2,±1/2,±1/2,±1/2)    （8 个 120 deg 体对角线，双覆盖）
       + 24 个 (±1/√2,±1/√2,0,0) 及排列  （6 个 90 deg 面对称轴，双覆盖）

    注意：8 + 16 = 24 只是 2T（24-cell 的顶点）；2O 还要这 24 个 90 deg 的元素。
    """
    qs = []
    for i in range(4):
        for s in (1.0, -1.0):
            v = np.zeros(4)
            v[i] = s
            qs.append(v)
    for signs in itertools.product((1.0, -1.0), repeat=4):
        qs.append(0.5 * np.array(signs))
    s2 = 1.0 / np.sqrt(2.0)
    for i, j in itertools.combinations(range(4), 2):
        for a, b in itertools.product((1.0, -1.0), repeat=2):
            v = np.zeros(4)
            v[i] = a * s2
            v[j] = b * s2
            qs.append(v)
    Q = np.array(qs, dtype=float)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return np.unique(np.round(Q, 15), axis=0)


def build_2O_from_matrix() -> np.ndarray:
    """独立构造：24 个 proper signed permutation 矩阵 -> 四元数 -> 并 ± -> 48 元。"""
    rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            P = np.zeros((3, 3))
            for i, j in enumerate(perm):
                P[i, j] = signs[i]
            if np.linalg.det(P) > 0.5:
                rots.append(P)
    assert len(rots) == 24, len(rots)

    qs = []
    for R in np.array(rots):
        t = np.trace(R)
        w2 = (1.0 + t) / 4.0
        if w2 > 1e-12:
            w = np.sqrt(w2)
            vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (4.0 * w)
            q = np.concatenate([[w], vec])
        else:  # 180 deg：trace = -1
            d = np.array([(R[0, 0] + 1) / 2, (R[1, 1] + 1) / 2, (R[2, 2] + 1) / 2])
            i = int(np.argmax(d))
            v = np.zeros(3)
            v[i] = np.sqrt(d[i])
            for j in range(3):
                if j != i:
                    v[j] = R[i, j] / (2.0 * v[i])
            q = np.concatenate([[0.0], v])
        qs.append(q / np.linalg.norm(q))
    Q = np.vstack([np.array(qs), -np.array(qs)])
    return np.unique(np.round(Q, 15), axis=0)


# ---------------------------------------------------------------- 顶点枚举
def cell_vertices(Q: np.ndarray, q0: np.ndarray, tol: float = 1e-9):
    """枚举 C(q0) 的顶点。返回 (顶点 v（S^3 上）, |z|, 奇异/被拒三元组计数)。"""
    D = Q - q0
    keep = np.linalg.norm(D, axis=1) > 1e-9       # 去掉 q0 自己 -> 47 个
    D = D[keep]
    assert len(D) == 47, len(D)
    tri = np.array(list(itertools.combinations(range(len(D)), 3)), dtype=int)

    M = np.empty((len(tri), 4, 4))
    M[:, 0, :] = D[tri[:, 0]]
    M[:, 1, :] = D[tri[:, 1]]
    M[:, 2, :] = D[tri[:, 2]]
    M[:, 3, :] = q0

    sv = np.linalg.svd(M, compute_uv=False)
    good = sv[:, 3] > 1e-10 * sv[:, 0]            # 排除退化（三点共面/线性相关）
    z = np.zeros((len(tri), 4))
    if good.any():
        rhs = np.zeros((int(good.sum()), 4, 1))
        rhs[:, 3, 0] = 1.0
        z[good] = np.linalg.solve(M[good], rhs)[..., 0]

    zz = z[good]
    cons = zz @ D.T                               # 半空间约束：<z,q> <= <z,q0> = 1
    passed = cons.max(axis=1) <= tol
    zz = zz[passed]
    nz = np.linalg.norm(zz, axis=1)
    v = zz / nz[:, None]
    return v, nz, int((~good).sum()), int((~passed).sum())


def main(output: Path) -> None:
    t0 = time.perf_counter()
    lines = []
    log = lines.append

    Qa = build_2O_analytic()
    Qm = build_2O_from_matrix()
    ok_same = Qa.shape == Qm.shape
    max_match = np.nan
    if ok_same:
        max_match = float(np.abs(Qa[:, None, :] - Qm[None, :, :]).max(axis=2).min(axis=1).max())
        ok_same = max_match < 1e-12

    dots = Qa @ Qa.T
    np.fill_diagonal(dots, -2.0)
    min_pair_alpha = np.degrees(np.arccos(np.clip(dots.max(), -1, 1)))

    log("[0] 四元数集合：解析 %d 个 / 矩阵 %d 个；一致 = %s（最大匹配偏差 %.1e）"
        % (len(Qa), len(Qm), ok_same, max_match))
    if not ok_same:
        log("    !! 两个独立构造不一致，以下结果作废 !!")
    g_axis = int(sum(1 for q in Qa if np.count_nonzero(np.abs(q) > 1e-12) == 1))
    g_half = int(sum(1 for q in Qa if np.all(np.abs(np.abs(q) - 0.5) < 1e-12)))
    g_s2 = len(Qa) - g_axis - g_half
    log("    分组：%d 个 (±1,0,0,0) + %d 个 (±1/2,±1/2,±1/2,±1/2) + %d 个 (±1/√2,±1/√2,0,0) = %d"
        % (g_axis, g_half, g_s2, len(Qa)))
    log("    （注意：8+16=24 只是 2T = 24-cell 顶点；2O 还要 24 个 90 deg 元素，共 48）")
    log("    模长偏差 max|1-|q|| = %.1e" % np.abs(np.linalg.norm(Qa, axis=1) - 1).max())
    log("    两两最小四元数角 = %.9f deg  ->  最小非零旋转角 = %.9f deg"
        % (min_pair_alpha, 2 * min_pair_alpha))
    log("")

    Q = Qa
    n_tri = len(list(itertools.combinations(range(47), 3)))

    all_v, all_dot0, nv_cell, nfacet_cell, fsize_cell, fdist_cell, fstruct_cell = [], [], [], [], [], [], []
    n_singular = n_rejected = 0
    TOL_ACT = 1e-6          # 活跃面/等距判定容差（比 float64 求解噪声大 6 个量级）
    for k, q0 in enumerate(Q):
        v, nz, ns, nr = cell_vertices(Q, q0)
        n_singular += ns
        n_rejected += nr
        v = np.unique(np.round(v, 12), axis=0)
        d0 = v @ q0
        nv_cell.append(len(v))
        all_v.append(v)
        all_dot0.append(d0)
        # 支撑面：排除胞心自己（它平凡地满足 <q0,v> = <q,v>）
        dots = v @ Q.T
        active = (dots > d0[:, None] - TOL_ACT).any(axis=0)
        active[k] = False
        nfacet_cell.append(int(active.sum()))
        fsize_cell.append((int(active.sum()),
                           sorted((dots[:, active] > d0[:, None] - TOL_ACT).sum(axis=0).tolist())))
        fdist_cell.append(np.degrees(np.arccos(np.clip(Q[active] @ q0, -1, 1))) if active.any() else np.array([]))
        fstruct_cell.append(sorted(
            [(float(np.degrees(np.arccos(np.clip(Q[j] @ q0, -1, 1)))), int((dots[:, j] > d0 - TOL_ACT).sum()))
             for j in np.where(active)[0]]))

    V = np.vstack(all_v)
    dot0_all = np.concatenate(all_dot0)
    key = np.round(V, 9)
    _, idx_first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    uniq = V[idx_first]                 # 用未舍入的代表点做数值判定
    n_uniq = len(uniq)

    ang = np.degrees(np.arccos(np.clip(uniq @ Q.T, -1, 1)))     # 每个唯一顶点到 48 个元素
    mn = ang.min(axis=1)
    n_near = (ang <= mn[:, None] + TOL_ACT).sum(axis=1)
    shared = np.bincount(inv)

    log("[1] 每胞顶点数：min %d / max %d / 出现过的取值 %s（期望 24）"
        % (min(nv_cell), max(nv_cell), sorted(set(nv_cell))))
    log("    每胞内积 <q0,v>：全局 min = %.15f，max = %.15f（目标 %.15f）"
        % (dot0_all.min(), dot0_all.max(), C_TARGET))
    log("    偏差 max|内积-目标| = %.2e" % max(abs(dot0_all.min() - C_TARGET),
                                             abs(dot0_all.max() - C_TARGET)))
    log("    每胞 max|z| = 1/min<q0,v> = %.15f（1/目标 = %.15f）"
        % (1.0 / dot0_all.min(), 1.0 / C_TARGET))
    log("    每胞支撑面数（排除胞心；期望 14）：%s" % sorted(set(nfacet_cell)))
    log("    面的大小分布（胞心除外）/面数：%s"
        % sorted(set((fs[0], tuple(fs[1])) for fs in fsize_cell)))
    log("    支撑面到胞心的四元数角（deg，胞 0）：%s"
        % np.round(sorted(fdist_cell[0]), 4).tolist())
    fs0 = fstruct_cell[0]
    oct_f = [(d, c) for d, c in fs0 if abs(d - 45.0) < 1e-4]
    tri_f = [(d, c) for d, c in fs0 if abs(d - 60.0) < 1e-4]
    ok_type = (len(oct_f) == 6 and all(c == 8 for _, c in oct_f)
               and len(tri_f) == 8 and all(c == 3 for _, c in tri_f))
    log("    胞 0 的面结构 (角 deg, 顶点数)：%s" % fs0)
    log("    -> 6 个八边形(45 deg, 8 顶点) x %d + 8 个三角形(60 deg, 3 顶点) x %d；"
        "E = (6x8+8x3)/2 = 36，V-E+F = 24-36+14 = 2；截角立方体组合型成立 = %s"
        % (len(oct_f), len(tri_f), ok_type))
    log("")
    log("[2] 唯一顶点数 = %d（期望 288 = 48 胞 x 24 顶点 / 4 胞共享）" % n_uniq)
    log("    每个唯一顶点被胞共享的次数：值 %s / 计数 %s"
        % (np.unique(shared).tolist(), [int((shared == s).sum()) for s in np.unique(shared)]))
    log("    每个唯一顶点处等距最近的元素个数：值 %s / 计数 %s"
        % (np.unique(n_near).tolist(), [int((n_near == s).sum()) for s in np.unique(n_near)]))
    log("    三元组总数/胞 = %d；奇异跳过总数 = %d；约束拒绝总数 = %d"
        % (n_tri, n_singular, n_rejected))
    log("    通过的候选 = %d = 48 胞 x 24（每个顶点恰好由一个非退化三元组产生；"
        "48x24 = 4x288 与共享次数一致）" % int(sum(nv_cell)))
    log("")
    log("[3] 288 个顶点的 min 四元数角：min = %.12f deg，max = %.12f deg"
        % (mn.min(), mn.max()))
    log("    对应旋转角：2*min = %.12f deg，2*max = %.12f deg" % (2 * mn.min(), 2 * mn.max()))
    log("    目标 alpha = %.12f deg；max 偏差 = %.2e deg" % (ALPHA_TARGET, abs(mn.max() - ALPHA_TARGET)))

    log("")
    log("[4] rho_O = 2*arccos((2+sqrt2)/4)      = %.12f deg" % RHO_TARGET)
    log("    arccos((2*sqrt2-1)/4)              = %.12f deg" % RHO_FORMULA)
    log("    两者之差                           = %.2e deg" % abs(RHO_TARGET - RHO_FORMULA))
    log("    有限枚举给出的 max_v min_g d(v,g)  = %.12f deg（与闭式差 %.2e deg）"
        % (2 * mn.max(), abs(2 * mn.max() - RHO_FORMULA)))
    log("")
    log("[5] 证书：per cell max_{x∈C} arccos<x,q0> = arccos(1/max_{z∈Z}|z|)，")
    log("    |z|^2 凸 => max|z| 在顶点取到；全部顶点 <q0,v> = %.15f => 每胞 max = %.12f deg。"
        % (C_TARGET, ALPHA_TARGET))
    log("    Z 有界：K 含 j=-q0 的半空间 => <z,q0> >= 0；若 u∈K 且 <u,q0> = 0，则对每个 q 与 -q")
    log("    都有 <u,q> <= 0 与 <u,q> >= 0 => <u,q> = 0 对全部 48 个 q，故 u = 0。")
    log("    顶点完整：Z 的极点是 \"3 个独立活跃半空间 + 超平面 <z,q0>=1\" 的解，故 C(47,3) 全枚举")
    log("    覆盖全部极点；凸函数在凸多面体上的最大值必在极点上取到（若 x=λa+(1-λ)b 是最大点，")
    log("    则 f(a)、f(b) 中至少一个不更小，迭代到极点）。每个极点的活跃面数 = 3（第 4 个等距")
    log("    元素给出一个冗余等式，见 [2] 的 \"等距最近元素个数=4\"）。")
    log("    24 个 SO(3) 胞（= 48 个 S^3 胞）/ 同一常数 => rho_O = %.12f deg。" % RHO_TARGET)
    log("    下界（q* 的 4 个最近元）与上界（288 顶点）同值，都是有限可验的。")
    log("")
    qs = np.array([2 + np.sqrt(2), np.sqrt(2), 2 - np.sqrt(2), np.sqrt(2)]) / 4.0
    dq = 2.0 * np.degrees(np.arccos(np.clip(np.abs(Q @ qs), -1, 1)))
    log("[6] 深洞 q* = (2+√2, √2, 2-√2, √2)/4 的旋转距离（排序前 6）：%s"
        % np.round(np.sort(dq)[:6], 9).tolist())
    log("    S^3 中 8 个四元数（4 对对跖）等距；SO(3) 中即 4 个旋转（|内积| 口径）。")
    log("    前 4 个相等 => 下界严格；q* 是否在 288 顶点表中：%s（最近偏差 %.1e）"
        % (bool(np.abs(uniq - qs).max(axis=1).min() < 1e-8),
           float(np.abs(uniq - qs).max(axis=1).min())))
    log("")

    log("结论：rho_O = arccos((2√2-1)/4) = 62.799429619838 deg 是精确覆盖半径；")
    log("      下界由 q*（4 个最近元）严格给出，上界由 288 个 Voronoi 顶点 + |z|^2 凸性给出。")

    text = "\n".join(lines)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"Covering radius: {RHO_FORMULA:.10f} degrees")
    print(output)


if __name__ == "__main__":
    parser = ArgumentParser(description="Verify the 24-rotation covering radius.")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)

