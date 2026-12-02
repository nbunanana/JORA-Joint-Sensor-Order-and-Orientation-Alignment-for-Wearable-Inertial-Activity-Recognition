"""E2E：联合 σ 恢复 + 逐块 verifier + gate + 校正（单块旋转 + 随机块置换）。

与 e2f_label.py 的唯一区别：观测流同时被**块置换**打乱，σ 由联合估计器
（profile LAP，交叉滞后）从无标签数据中恢复，之后才计算逐块 verifier。

流水线：
  obs = perm(rot_block(clean0, t0, angle))
  E1  = cost(Xref, obs[D])                   # 只用 D；σ̂ 在 D 上估（inductive）
  σ̂   = solve_order(min_k E1[:,:,PROPER])
  Xal = reorder(obs, σ̂)                      # 只恢复块序，不校正朝向
  S   = block_scores(Xal)[0]                 # 逐块 NLL_id − NLL_align（在 Ex 上算）
  R_t = S_t / max(mabs_t, floor)             # mabs 来自 out_e2f2_all.json 的 T0 行
  T   = max_t R_t，pick = argmax_t R_t

arms（都在同一条观测流 obs 上；pred/sign 由 f1_arm 应用）：
  clean    : 未受损的 clean0（天花板，与 arch 无关）
  identity : 完全不处理（pred=sign=恒等）
  ordtrue  : 按真置换只重排、不修旋转（= 块序信息的上限）
  sigma    : 按 σ̂ 只重排、不修旋转（与 ordtrue 配对 ⇒ 隔离 σ̂ 错代价）
  oracle   : 按真置换重排 + 修真正的被转块 t0（与 σ̂ 无关，定位+旋转上界）
  oracle_s : 按 σ̂ 重排 + 修 σ̂ 认为的被转块（含 σ̂ 定位误差，仅作诊断）
  pick     : σ̂ 重排 + 修 verifier 选中的块（离散 argmin-48）
  cont     : σ̂ 重排 + 选中块做连续 SO(3) refine（在 D 上）
  contT    : **真序** + 真被转块做连续 refine（隔离"连续算子"，不含 σ̂/verifier 误差）
  znorm    : σ̂ 重排 + 选中块零旋转仿射对齐（§17.31 对齐基线）
  znall    : σ̂ 重排 + **全块**逐通道仿射对齐（AdaBN 式最简强基线）
  all      : σ̂ 重排 + 全块离散校正
"""
from __future__ import annotations

import os

# **复现性红线**：本管线一律在 CPU 上跑。
# 实测同一 cell（DSADS f0 T0，输入张量哈希完全相同）：
#   CUDA 关闭  → f1_identity 0.3301
#   CUDA 可见 → f1_identity 0.1772   （GPU 的 conv/训练数值与 CPU 不同）
# 因此这里**硬赋值**（不用 setdefault）：任何外部导出的 CUDA_VISIBLE_DEVICES 都被忽略，
# 否则会静默产出与既有结果不可比的数。导入后再断言 DEVICE==cpu 兜底。
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# P0：线程数会改变训练数值（实测同 cell threads=1 -> clean .8683，threads=4 -> .9630），
# 因此这里**硬赋值**，任何外部导出都被忽略。canonical = 1 线程/进程。
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse                                                     # noqa: E402
import hashlib                                                      # noqa: E402
import itertools                                                    # noqa: E402
import json                                                         # noqa: E402
import sys                                                          # noqa: E402
import zlib                                                         # noqa: E402

import numpy as np                                                  # noqa: E402
import torch                                                        # noqa: E402

HAR = os.environ["JORA_HAR_CODE"]
for _p in ("par", "fair", "review", "xdom", "xdom2", "deep5", "deep6", "deep7",
           "align7", "align"):
    sys.path.insert(0, os.path.join(HAR, _p))

import merge_tca as MT                     # noqa: E402
import spec_tca as ST                      # noqa: E402
import par_lib as PAR                      # noqa: E402
import xdom2_lib as X2                     # noqa: E402
import align7_lib as A7                    # noqa: E402
import crosslag as XG                      # noqa: E402
import g_cont as GC                        # noqa: E402
import mt_joint as MJ                      # noqa: E402
from cmttta_v2 import split_idx            # noqa: E402
from pilot_p1c import PROPER               # noqa: E402
from e2f_v2 import block_scores, rot_y, rot_block   # noqa: E402
from e2f_label import f1_arm, ident, pred_sign_proper   # noqa: E402

ST.NPERSEG = 32
torch.set_num_threads(1)
_SHA16 = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()
                        ).hexdigest()[:16]
BASE = os.path.join(os.environ["JORA_EXPERIMENT_CODE"], "out_e2f2_all.json")
OUT = os.path.join(os.environ["JORA_EXPERIMENT_CODE"], "out_e2e_gate8.json")
import xdom_lib as XL                                              # noqa: E402
assert str(XL.DEVICE) == "cpu", "DEVICE=%s：本管线的结果只在 CPU 上可比" % (XL.DEVICE,)
print("[env] DEVICE=%s threads=%s" % (XL.DEVICE, os.environ.get("MKL_NUM_THREADS")),
      flush=True)


def _cov3(X, t):
    """3x3 covariance of block t from a raw (n, 3M, T) tensor."""
    Y = np.asarray(X[:, 3 * int(t):3 * int(t) + 3, :], np.float64)
    Y = Y - Y.mean(axis=2, keepdims=True)
    n, T = Y.shape[0], Y.shape[2]
    return np.einsum("nit,njt->ij", Y, Y) / max(n * T, 1)


def _is_cands(Ss, So):
    """IS/SBA closed-form candidates R = U_o D U_s^T.

    Enumerate all 6 eigenvector column permutations x 8 sign combos (48 candidates,
    det=+1 only). The permutation is required: `eigh` returns ascending eigenvalues
    and near-degenerate spectra can pair the wrong eigenvectors across domains
    (audit 2026-10-27: median init error 40.1 -> 29.5 deg, <15deg 20 -> 36 of 144).
    """
    _, Us = np.linalg.eigh(Ss)
    _, Uo = np.linalg.eigh(So)
    out = []
    for perm in itertools.permutations(range(3)):
        Up = Uo[:, list(perm)]
        for sg in itertools.product((1.0, -1.0), repeat=3):
            R = Up @ np.diag(sg) @ Us.T
            if abs(np.linalg.det(R) - 1.0) < 1e-8:
                out.append(R)
    return out


def _ang(A, B):
    return float(np.degrees(np.arccos(np.clip(
        (np.trace(A.T @ B) - 1) / 2, -1, 1))))


def perm_obs(clean, perm):
    assert clean.shape[1] == 3 * len(perm), (
        "通道数 %d != 3*M=%d：perm_obs 会留下未初始化列" % (clean.shape[1], 3 * len(perm)))
    out = np.zeros_like(clean)
    for t in range(len(perm)):
        out[:, 3 * t:3 * t + 3, :] = clean[:, 3 * int(perm[t]):3 * int(perm[t]) + 3, :]
    return out


def reorder(X, sig, M):
    assert sorted(int(x) for x in sig) == list(range(M)), "sig 不是置换：%s" % (list(sig),)
    out = np.zeros_like(X)
    for t in range(M):
        out[:, 3 * int(sig[t]):3 * int(sig[t]) + 3, :] = X[:, 3 * t:3 * t + 3, :]
    return out


def main(libs, out, archs=("T0", "S90", "S180"), base_path=None, folds=None, split=None):
    base = {}
    for r in json.load(open(base_path or BASE)):
        if r["arch"] == "T0":
            base[(r["ds"], r["fold"])] = r
    rows = []
    # 启动前预检：base 缺 key 会在训练完模型之后才 KeyError，白烧机时
    need = []
    for _ds in libs:
        _nf = int(MT.D5.n_folds_for(_ds))
        for _fo in (folds if folds else range(_nf)):
            if _fo < _nf:
                need.append((_ds, int(_fo)))
    miss = [k for k in need if k not in base]
    assert not miss, "base 缺 %d 个 (ds,fold)：%s" % (len(miss), miss[:8])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ds in libs:
        nf = int(MT.D5.n_folds_for(ds))
        for fo in (folds if folds else range(nf)):
            if fo >= nf:
                continue
            st = X2.in_domain_data(ds, fo, 0, nf)[0]
            y = PAR.y_of(st)
            model, K, _st7, itr, iva, ite, _hist = A7.get_model7(ds, "concat", fo, 0, nf)
            cell, clean0, M, mu, sd, tb, tk = MT.cell_setup(ds, fo, "T0")
            D, Ex, how = split_idx(cell, ds, y[cell["ite"]], split)
            fallback = bool(len(D) < 8)
            if fallback:
                D = Ex.copy()
            yte = y[cell["ite"]][Ex]
            kinds = MT.kinds_of("fq")
            mods = MT.fit_models(MT.build_Fs(
                ST.measures(cell["Xref_raw"], M), M, kinds))
            b0 = base[(ds, fo)]
            mabs = np.asarray(b0["mabs"], float)
            assert mabs.shape == (M,), "mabs 长度 %s != M=%d" % (mabs.shape, M)
            if int(np.sum(mabs <= 0)) or float(np.median(mabs)) <= 0:
                print("[warn] %s f%d mabs 异常：%d/%d 非正，median=%.3g（rp 会被 floor 放大）"
                      % (ds, fo, int(np.sum(mabs <= 0)), M, float(np.median(mabs))),
                      flush=True)
            floor = max(0.1 * float(np.median(mabs)), 1e-3)
            mpos = np.maximum(mabs, floor)
            # 置换（块级）与单块旋转
            seed = zlib.crc32(("%s|%d|e2e" % (ds, fo)).encode()) % 1000003
            rng = np.random.default_rng(seed)
            perm = rng.permutation(M)
            if M > 1 and np.array_equal(perm, np.arange(M)):
                perm = np.roll(perm, 1)
            t0 = int(fo) % int(M)
            # 未受损数据上的 F1（天花板），与 arch 无关，每 cell 只算一次
            _pi, _si = ident(M)
            f1_cln = f1_arm(model, K, cell, clean0, Ex, yte, M, _pi, _si)
            for arch in archs:
                if arch == "T0":
                    clean = clean0
                    ang = 0.0
                else:
                    ang = float(arch[1:])
                    clean = rot_block(clean0, t0, rot_y(ang))
                obs = perm_obs(clean, perm)
                # σ̂ 在 D 上估（inductive）；模型拟合与 R_t 用 D，S_t 与选块在 Ex 上（transductive）
                E1 = MJ.cost(cell["Xref_raw"], obs[D], M)
                A = E1[:, :, PROPER].min(axis=2)
                sig = np.asarray(XG.solve_order(A), np.int64)
                acc = float(np.mean([int(sig[t]) == int(perm[t]) for t in range(M)]))
                exact = bool(np.array_equal(sig, perm))
                # 参考块 s 在观测流中的位置
                inv = {int(sig[t]): int(t) for t in range(M)}
                Xal = reorder(obs, sig, M)
                S, _ = block_scores(Xal, D, Ex, mods, kinds, M)
                assert np.all(np.isfinite(S)), "S 含 nan/inf（%s f%d %s）：定位失效" % (
                    ds, fo, arch)
                rp = S / mpos
                pick = int(np.argmax(rp))                 # 参考块索引

                pid, sid = ident(M)
                ps, ss = pid.copy(), sid.copy()
                for t in range(M):
                    for b in range(3):
                        ps[3 * t + b] = 3 * int(sig[t]) + b
                # 真序臂（只重排、不修旋转）：与 f1_sigma 配对，用来隔离"σ̂ 错"的代价
                ptrue, strue = ident(M)
                for t in range(M):
                    for b in range(3):
                        ptrue[3 * t + b] = 3 * int(perm[t]) + b
                # 全块校正（argmin-48，按观测块索引索引）
                pfull, sfull = pred_sign_proper(E1, sig, M)
                # oracle@σ̂：按 σ̂ 重排 + 修 σ̂ 认为的被转块（含 σ̂ 定位误差，仅作诊断）
                po, so = ps.copy(), ss.copy()
                t_obs_move = int(inv.get(int(t0), -1))
                if arch != "T0" and t_obs_move >= 0:
                    for b in range(3):
                        po[3 * t_obs_move + b] = pfull[3 * t_obs_move + b]
                        so[3 * t_obs_move + b] = sfull[3 * t_obs_move + b]
                # oracle@true：按真置换重排 + 修真正的被转块 t0（与 σ̂ 无关，= 定位+旋转上界）
                # pred/sign 以「观测块索引」为下标（fair_lib._reorder 是 scatter），
                # 故修的是源块=t0 的那个观测块，其观测索引为 inv_true[t0]
                inv_true = {int(perm[t]): int(t) for t in range(M)}
                t_obs_true = int(inv_true[int(t0)])
                pot, sot = ptrue.copy(), strue.copy()
                if arch != "T0":
                    # 旋转必须按 ref 块 t0 估：pfull 用的是 E1[t, sig[t]]，σ̂ 在被转块上配错时
                    # 目标槽会变成 sig[t_obs_true]≠t0，留下未初始化槽；这里强制 bmap=t0
                    bmap_t = sig.copy()
                    bmap_t[t_obs_true] = int(t0)
                    pfix, sfix = pred_sign_proper(E1, bmap_t, M)
                    for b in range(3):
                        pot[3 * t_obs_true + b] = pfix[3 * t_obs_true + b]
                        sot[3 * t_obs_true + b] = sfix[3 * t_obs_true + b]
                pp, sp = ps.copy(), ss.copy()
                t_obs_pick = int(inv.get(int(pick), -1))
                if t_obs_pick >= 0:
                    for b in range(3):
                        pp[3 * t_obs_pick + b] = pfull[3 * t_obs_pick + b]
                        sp[3 * t_obs_pick + b] = sfull[3 * t_obs_pick + b]

                # 连续修复臂：在重排后的流上，对选中块做一次 SO(3) refine
                f1_cont = float("nan")
                f1_znorm = float("nan")
                f1_cont_is = float("nan")
                f1_cont_ms = float("nan")
                f1_rot_true = float("nan")
                Rr_pick, sl_pick = None, None
                d_disc = float("nan")
                d_is = float("nan")
                cost_disc = float("nan")
                cost_is = float("nan")
                c_disc = float("nan")
                c_is = float("nan")
                if t_obs_pick >= 0:
                    kk = int(PROPER[int(np.argmin(E1[t_obs_pick, int(pick)][PROPER]))])
                    Fm = MT.build_Fs(ST.measures(Xal[D], M), M, kinds)
                    Rr = GC.refine(mods[int(pick)], Fm[int(pick)], MT.SP48[kk],
                                   kinds, MT.NB)
                    Xal2 = np.array(Xal, copy=True)
                    sl = slice(3 * int(pick), 3 * int(pick) + 3)
                    Rr_pick, sl_pick = Rr, sl
                    Xal2[:, sl, :] = np.einsum("ij,njt->nit", Rr.T, Xal[:, sl, :])
                    pid2, sid2 = ident(M)
                    f1_cont = f1_arm(model, K, cell, Xal2, Ex, yte, M, pid2, sid2)
                    # (P0) IS 多起点臂已移除：05 §5.3.4 记录其端到端增益 +0.74pp 未检出。
                    Rr_ms, Xal_ms, f1_cont_ms = Rr, Xal2, f1_cont
                    is_jbest, n_is_cand = 0, 0
                    d_disc = d_is = e_disc = e_is = e_ms = float("nan")
                    cost_disc = cost_is = c_disc = c_is = float("nan")
                    f1_cont_is = float("nan")
                    # ---- 2x2 因子臂：真旋转已修，但不重排 ----
                    f1_rot_true = float("nan")
                    if arch != "T0" and t_obs_true >= 0:
                        Qtrue = rot_y(float(arch[1:]))
                        Xrt = np.array(obs, copy=True)
                        slr = slice(3 * t_obs_true, 3 * t_obs_true + 3)
                        Xrt[:, slr, :] = np.einsum("ij,njt->nit", Qtrue.T,
                                                   obs[:, slr, :])
                        f1_rot_true = f1_arm(model, K, cell, Xrt, Ex, yte, M,
                                             ident(M)[0], ident(M)[1])
                    else:
                        f1_rot_true = f1_arm(model, K, cell, obs, Ex, yte, M,
                                             ident(M)[0], ident(M)[1])
                    # 对齐臂（§17.31）：零旋转，只把选中块按 D 的观测统计映到源块
                    sl2 = slice(3 * int(pick), 3 * int(pick) + 3)
                    Bz = np.asarray(Xal[:, sl2, :], np.float64)
                    mu_o = Bz[D].mean(axis=(0, 2)).reshape(1, 3, 1)
                    sd_raw = Bz[D].std(axis=(0, 2))
                    sd_o = np.maximum(sd_raw, max(1e-3 * float(sd_raw.max()), 1e-6)
                                      ).reshape(1, 3, 1)
                    Bs = np.asarray(cell["Xref_raw"][:, sl2, :], np.float64)
                    mu_s = Bs.mean(axis=(0, 2)).reshape(1, 3, 1)
                    sd_sr = Bs.std(axis=(0, 2))
                    sd_s = np.maximum(sd_sr, max(1e-3 * float(sd_sr.max()), 1e-6)
                                      ).reshape(1, 3, 1)
                    Xz = np.array(Xal, copy=True)
                    Xz[:, sl2, :] = (Bz - mu_o) / sd_o * sd_s + mu_s
                    f1_znorm = f1_arm(model, K, cell, Xz, Ex, yte, M, pid2, sid2)

                # 真序 + 连续修复：隔离"连续算子"本身（不含 σ̂ 与 verifier 误差）
                # P0：T0 没有旋转可撤，contT 按定义 = clean（旧版会对 t0 强行 refine，
                # 得到 −0.94pp 的"null 算子伤害"，属口径错误）。
                XalT = reorder(obs, perm, M)
                pT, sT = ident(M)
                slT = slice(3 * int(t0), 3 * int(t0) + 3)
                if arch == "T0":
                    RrT = None
                    f1_contT = f1_cln
                else:
                    kkT = int(PROPER[int(np.argmin(E1[t_obs_true, int(t0)][PROPER]))])
                    FmT = MT.build_Fs(ST.measures(XalT[D], M), M, kinds)
                    RrT = GC.refine(mods[int(t0)], FmT[int(t0)], MT.SP48[kkT], kinds, MT.NB)
                    XalT2 = np.array(XalT, copy=True)
                    XalT2[:, slT, :] = np.einsum("ij,njt->nit", RrT.T, XalT[:, slT, :])
                    f1_contT = f1_arm(model, K, cell, XalT2, Ex, yte, M, pT, sT)

                # 真序全块仿射（干净对照）：与 contT 同真序，隔离"几何 vs 一阶矩"
                # 注意：与下面的 znall 不同，这里用 XalT（真序）而不是 Xal（σ̂ 序）
                mu_aT = XalT[D].mean(axis=(0, 2)).reshape(1, -1, 1)
                sd_aT_raw = XalT[D].std(axis=(0, 2)).astype(np.float64)
                sd_aT = np.maximum(sd_aT_raw, max(1e-3 * float(sd_aT_raw.max()), 1e-6)
                                   ).reshape(1, -1, 1)
                XrT = np.asarray(cell["Xref_raw"], np.float64)
                mu_rT = XrT.mean(axis=(0, 2)).reshape(1, -1, 1)
                sd_rT_raw = XrT.std(axis=(0, 2))
                sd_rT = np.maximum(sd_rT_raw, max(1e-3 * float(sd_rT_raw.max()), 1e-6)
                                   ).reshape(1, -1, 1)
                XaT = np.array(XalT, copy=True)
                XaT[:, :, :] = (np.asarray(XalT, np.float64) - mu_aT) / sd_aT * sd_rT + mu_rT
                f1_znallT = f1_arm(model, K, cell, XaT, Ex, yte, M, pT, sT)

                # 全块仿射对齐（AdaBN 式最简基线）：逐块、逐通道把 D 的均值方差映到源块
                # 注意：变量名不得与上面的 po/so（sign 数组）等冲突
                mu_a = Xal[D].mean(axis=(0, 2)).reshape(1, -1, 1)
                sd_a_raw = Xal[D].std(axis=(0, 2)).astype(np.float64)
                sd_a = np.maximum(sd_a_raw, max(1e-3 * float(sd_a_raw.max()), 1e-6)
                                  ).reshape(1, -1, 1)
                Xr = np.asarray(cell["Xref_raw"], np.float64)
                sd_r_raw = Xr.std(axis=(0, 2))
                mu_r = Xr.mean(axis=(0, 2)).reshape(1, -1, 1)
                sd_r = np.maximum(sd_r_raw, max(1e-3 * float(sd_r_raw.max()), 1e-6)
                                  ).reshape(1, -1, 1)
                Xa = np.array(Xal, copy=True)          # 保持 float32：模型输入必须是 float32
                Xa[:, :, :] = (np.asarray(Xal, np.float64) - mu_a) / sd_a * sd_r + mu_r
                f1_znall = f1_arm(model, K, cell, Xa, Ex, yte, M, pT, sT)

                # P0 联合臂：仿射之后**重新估计**旋转再施加（回答"几何是否被一阶矩吸收"）
                # 注意必须 re-refine：用仿射前的 R 会低估几何的增量。
                if arch == "T0":
                    f1_znallT_rot = f1_znallT
                    f1_znall_rot = f1_znall
                else:
                    Fm_aT = MT.build_Fs(ST.measures(XaT[D], M), M, kinds)
                    RrT_a = GC.refine(mods[int(t0)], Fm_aT[int(t0)], RrT, kinds, MT.NB)
                    XjT = np.array(XaT, copy=True)
                    XjT[:, slT, :] = np.einsum("ij,njt->nit", RrT_a.T, XaT[:, slT, :])
                    f1_znallT_rot = f1_arm(model, K, cell, XjT, Ex, yte, M, pT, sT)
                    if Rr_pick is not None:
                        Fm_a = MT.build_Fs(ST.measures(Xa[D], M), M, kinds)
                        Rr_a = GC.refine(mods[int(pick)], Fm_a[int(pick)], Rr_pick,
                                         kinds, MT.NB)
                        Xj = np.array(Xa, copy=True)
                        Xj[:, sl_pick, :] = np.einsum("ij,njt->nit", Rr_a.T,
                                                      Xa[:, sl_pick, :])
                        f1_znall_rot = f1_arm(model, K, cell, Xj, Ex, yte, M,
                                              pid2, sid2)
                    else:
                        f1_znall_rot = f1_znall
                # 地板诊断：有多少通道被地板抬过、最小抬升比（判断该 cell 的 znall 是否被地板主导）
                n_clip = int(np.sum(sd_a_raw < np.asarray(sd_a).ravel()))
                min_ratio = float((sd_a_raw / np.asarray(sd_a).ravel()).min())

                r = dict(ds=ds, fold=int(fo), arch=arch, M=int(M), moved=t0,
                         perm=[int(x) for x in perm], sig=[int(x) for x in sig],
                         sigma_acc=acc, sigma_exact=exact, Tplus=float(rp.max()),
                         pick=pick, pick_hit=bool(pick == t0),
                         t_obs_pick=t_obs_pick, t_obs_moved=t_obs_move,
                         t_obs_true=int(t_obs_true),
                         split=how, nD=int(len(D)), nEx=int(len(Ex)), D_is_Ex=fallback,
                         nf=int(nf), n_tr=int(len(itr)), n_va=int(len(iva)),
                         n_te=int(len(ite)),
                         yte_support=[int(x) for x in np.bincount(yte, minlength=K)],
                         threads=int(torch.get_num_threads()),
                         torch_ver=torch.__version__, np_ver=np.__version__,
                         script_sha16=_SHA16,
                         contT_defined=bool(arch != "T0"),
                         f1_znallT_rot=f1_znallT_rot, f1_znall_rot=f1_znall_rot,
                         S=[float(x) for x in S],
                         mabs=[float(x) for x in mabs],
                         n_clip=n_clip, min_sd_ratio=min_ratio,
                         f1_clean=f1_cln,
                         f1_identity=f1_arm(model, K, cell, obs, Ex, yte, M, pid, sid),
                         f1_ordtrue=f1_arm(model, K, cell, obs, Ex, yte, M, ptrue, strue),
                         f1_sigma=f1_arm(model, K, cell, obs, Ex, yte, M, ps, ss),
                         f1_oracle=f1_arm(model, K, cell, obs, Ex, yte, M, pot, sot),
                         f1_oracle_s=f1_arm(model, K, cell, obs, Ex, yte, M, po, so),
                         f1_pick=f1_arm(model, K, cell, obs, Ex, yte, M, pp, sp),
                         f1_cont=f1_cont,
                         f1_znorm=f1_znorm,
                         f1_contT=f1_contT,
                         f1_cont_is=f1_cont_is,
                         f1_cont_ms=f1_cont_ms,
                         f1_rot_true=f1_rot_true,
                         init_ang_disc=d_disc,
                         init_ang_is=d_is,
                         pick_ok=bool(int(t_obs_pick) == int(t_obs_true)),
                         n_is_cand=int(n_is_cand),
                         is_jbest=int(is_jbest),
                         err_disc_true=e_disc,
                         err_is_true=e_is,
                         err_ms_true=e_ms,
                         nll_init_disc=cost_disc,
                         nll_init_is=cost_is,
                         nll_ref_disc=c_disc,
                         nll_ref_is=c_is,
                         f1_znallT=f1_znallT,
                         f1_znall=f1_znall,
                         f1_all=f1_arm(model, K, cell, obs, Ex, yte, M, pfull, sfull))
                assert not fallback, "D_is_Ex 兜底 cell（%s f%d %s）：P0 口径要求 0" % (
                    ds, fo, arch)
                rows.append(r)
                # 逐 cell 原子落盘：长任务中途被杀也保留已完成部分
                with open(out + ".tmp", "w") as fh:
                    json.dump(rows, fh, indent=1)
                os.replace(out + ".tmp", out)
                print("[e2e] %-18s f%d %-4s M=%d%s | sig %d/%d exact %d | T+ %+5.2f pick %d moved %d"
                      " | idn %.3f odt %.3f cln %.3f sig %.3f znm %.3f oraT %.3f oraS %.3f"
                      " pk %.3f all %.3f"
                      % (ds, fo, arch, M, " [D=Ex]" if fallback else "",
                         int(round(acc * M)), M, int(exact), rp.max(),
                         pick, t0, r["f1_identity"], r["f1_ordtrue"], r["f1_clean"],
                         r["f1_sigma"], r["f1_znorm"], r["f1_oracle"],
                         r["f1_oracle_s"], r["f1_pick"], r["f1_all"]),
                      flush=True)
                print("      cont %.3f cT %.3f znA %.3f | pick_hit %d t_obs_pick %d true %d"
                      % (r["f1_cont"], r["f1_contT"], r["f1_znall"],
                         int(r["pick_hit"]), t_obs_pick, t_obs_true),
                      flush=True)
    # ---- 事后校验（数据已全部落盘，失败也不会丢结果）----
    bad = [r for r in rows
           if not all(np.isfinite(r["f1_" + k]) for k in ("cont", "znorm", "contT", "znall"))]
    assert not bad, "有 %d 个 cell 的 cont/znorm 为 nan（定位失败被静默丢弃）：%s" % (
        len(bad), [(b["ds"], b["fold"], b["arch"]) for b in bad[:5]])
    # 方向性护栏：arch=T0 时 obs 只是被置换，按真序重排后必须逐位还原成 clean0
    mis = [(r["ds"], r["fold"], r["arch"]) for r in rows
           if r["arch"] == "T0" and abs(r["f1_ordtrue"] - r["f1_clean"]) > 1e-6]
    assert not mis, "T0 下 f1_ordtrue != f1_clean（重排方向可能反了）：%s" % mis[:5]
    # 不变量（T0 时 oracle_s≡sigma、oracle≡ordtrue：无旋转可修，pot==ptrue、po==ps）
    mis2 = [(r["ds"], r["fold"]) for r in rows if r["arch"] == "T0"
            and (abs(r["f1_oracle_s"] - r["f1_sigma"]) > 1e-9
                 or abs(r["f1_oracle"] - r["f1_ordtrue"]) > 1e-9)]
    assert not mis2, "T0 下 oracle_s!=sigma 或 oracle!=ordtrue（pred/sign 被污染？）：%s" % mis2[:5]
    nfb = sum(1 for r in rows if r.get("D_is_Ex"))
    print("[e2e] D=Ex 兜底的 cell：%d/%d（汇总时须剔除）" % (nfb, len(rows)))
    # 诊断：σ̂ 在被转块上配对正确时，oracle 只剩"离散旋转估计"这一层误差
    ok = [r for r in rows if r["arch"] != "T0"
          and int(r["sig"][int(r["t_obs_true"])]) == int(r["moved"])]
    if ok:
        print("[e2e] 诊断：σ̂ 在被转块上配对正确的 %d 个 cell 中，oracle 精确等于 clean 的有 %d 个"
              % (len(ok), sum(1 for r in ok
                              if abs(r["f1_oracle"] - r["f1_clean"]) < 1e-6)))
    print("\n== E2E summary（已剔除 D=Ex 兜底 cell）==")
    for a in archs:
        rr = [r for r in rows if r["arch"] == a and not r.get("D_is_Ex")]
        if not rr:
            continue
        cont = [r["f1_cont"] for r in rr]
        assert all(np.isfinite(cont)), "f1_cont 有 nan（%d/%d）——定位失败被静默丢弃" % (
            sum(1 for x in cont if not np.isfinite(x)), len(cont))
        print("%-4s n=%2d | sig_exact %d/%d | T+ med %+0.3f max %+0.3f | "
              "idn %.3f odt %.3f cln %.3f sig %.3f znm %.3f cont %.3f"
              " | oraT %.3f oraS %.3f pk %.3f all %.3f cT %.3f znA %.3f"
              % (a, len(rr), sum(1 for r in rr if r["sigma_exact"]), len(rr),
                 float(np.median([r["Tplus"] for r in rr])),
                 float(np.max([r["Tplus"] for r in rr])),
                 np.mean([r["f1_identity"] for r in rr]),
                 np.mean([r["f1_ordtrue"] for r in rr]),
                 np.mean([r["f1_clean"] for r in rr]),
                 np.mean([r["f1_sigma"] for r in rr]),
                 np.mean([r["f1_znorm"] for r in rr]),
                 np.mean(cont),
                 np.mean([r["f1_oracle"] for r in rr]),
                 np.mean([r["f1_oracle_s"] for r in rr]),
                 np.mean([r["f1_pick"] for r in rr]),
                 np.mean([r["f1_all"] for r in rr]),
                 np.mean([r["f1_contT"] for r in rr]),
                 np.mean([r["f1_znall"] for r in rr])))
    print("[e2e] 依 M 分层（arch=T0 以外的合并，供判断主效应是否由M驱动）")
    for a in archs:
        if a == "T0":
            continue
        for m in sorted(set(int(r["M"]) for r in rows)):
            rr = [r for r in rows if r["arch"] == a and int(r["M"]) == m
                  and not r.get("D_is_Ex")]
            if not rr:
                continue
            print("  %-4s M=%d n=%2d | idn %.3f odt %.3f sig %.3f cont %.3f oraT %.3f"
                  % (a, m, len(rr),
                     np.mean([r["f1_identity"] for r in rr]),
                     np.mean([r["f1_ordtrue"] for r in rr]),
                     np.mean([r["f1_sigma"] for r in rr]),
                     np.mean([r["f1_cont"] for r in rr]),
                     np.mean([r["f1_oracle"] for r in rr])))
    print("E2E_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--folds", default="")
    ap.add_argument("--archs", default="T0,S90,S180")
    ap.add_argument("--split", default="", help="split_idx 的 variant；tsub=同被试内时间切（部署口径）")
    A = ap.parse_args()
    fl = [int(x) for x in A.folds.split(",") if x.strip()] or None
    ar = tuple(x for x in A.archs.split(",") if x)
    main([x for x in A.libs.split(",") if x], A.out, archs=ar,
         base_path=A.base, folds=fl, split=(A.split or None))
