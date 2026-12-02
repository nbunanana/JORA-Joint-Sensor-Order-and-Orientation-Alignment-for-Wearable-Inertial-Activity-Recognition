"""merge_tca.py -- 把本轮已证明有效的两条线合并为一个可辩护的方法，并在 T0..T6 全原型上评估。

两条有效线
----------
  A 块内参数化 `fq`（Im 互谱 18 维，spec_tca.py）: 在**固定块序**下 f48 相对 lag1
    +6.4/+5.0pp（T0/T5，4/5 库）。它是 Im 互谱 = 时滞反对称族的线性重参数化，
    不是新信息，只是条件更好的参数化。
  B 块序 `sv1_qap` 融合（crosslag.py）: B = z(Blk_FGW) + lam * z(B_cross)，B_cross
    来自块间 lag-1 互协方差的 3 个奇异值（独立左右 O(3) 作用下唯一不变量）。
    T5 相对纯 FGW 序 +10.1pp（5/5）。

合并 = A 的块内代价（决定 k） + B 的块序（决定 bmap）。
    f48[t] = [bmap(t)==tb(t)] AND [argmin_k E_phi[t, bmap(t)] == tk(t)]

唯一的选择准则（只用源域、不看目标标签）
----------------------------------------
  SO-J = source-domain LOSO synthetic-injection **joint full48**：
  逐 **源被试** u 留一；在其余源被试上拟合块模型（参数化 phi ∈ {lag1, lag2, fq}）；
  对留出的源被试注入**我们自己构造的**已知 (块置换 pi, 块内 SP48 k)（多种子），
  用与部署**完全相同**的块序目标（FGW 代价 z + lam*z(跨块 sv1 代价)，qap 求解）
  与块内代价评 joint full48。真值来自我们的注入，**目标域标签从不参与**。
  取 (phi, lam) = argmax 平均 joint full48；平局依次偏好：更大的 order 精度 ->
  更小的 lam（简约）-> 更靠前的 phi。

  为什么选它：
   (1) 它是唯一同时覆盖**两个误差源**的 label-free 准则（selLib 的 calib_pick 只注入
       同一个全局 SP48、且**不做块置换**，只评 argmin(E[t,t])，必然饱和：5 库全选 lag1；
       §5.20 的源域 LOSO 只选 lag，口径又只用真块序固定下的 k 精度）。本准则直接在
       源域上评 joint full48（块序 AND 块内），与部署指标同构。
   (2) 它与 selLib 的冲突用数据裁决：selLib 的饱和是**协议缺陷**（无块置换、无域移），
       SO-J 带 LOSO 域移 + 随机块置换，因此不饱和。若 SO-J 在源域上仍选 lag1/lam=0，
       那就说明源域准则本身**不可迁移**（探测不到目标域的块序增益）——这本身要如实报告。
   (3) 与 srcsel2 的关系：srcsel2 用 lag ∈ {1,2,3,5,10}（不含 fq）、块序代价用的是
       同一个 E 张量的 lse（不是 FGW+crosslag 融合）。SO-J 把 fq 与融合序纳入同一枚举。

用法
  cd ~/.hu_bridge && <py> har/review/merge_tca.py --select          # 先跑选择（36 cell）
  cd ~/.hu_bridge && <py> har/review/merge_tca.py --arch T5         # 逐原型评
  cd ~/.hu_bridge && <py> har/review/merge_tca.py --sum
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in ("par", "fair", "review", "xdom", "deep5", "deep6", "deep7",
           "align7", "align"):
    sys.path.insert(0, os.path.join(HAR, _p))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_NT = os.environ.get("SPEC_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", _NT)
os.environ.setdefault("MKL_NUM_THREADS", _NT)

import fair_lib as FL                        # noqa: E402
import deep3_lib as D3                       # noqa: E402
import deep5_lib as D5                       # noqa: E402
import deep7_lib as D7                       # noqa: E402
import align7_lib as A7                      # noqa: E402
import par_lib as PAR                        # noqa: E402
import cmttta_probe2 as P2                   # noqa: E402
import cmttta_full as CF                     # noqa: E402
from cmttta_v2 import split_idx, pred_from   # noqa: E402
from ext_baselines import sub                # noqa: E402
import spec_tca as ST                       # noqa: E402  (fq / measures / cost / tr)
import crosslag as XG                      # noqa: E402  (cross_mats / desc / qap)
import order_tca as OT                     # noqa: E402  (fgw_block_cost)
import xdom_lib as XL                      # noqa: E402
import r_dai as R_DAI
import r_dai_ext as R_EXT                      # noqa: E402

N48 = 48
SP48 = D3.SP48
SP48_DET = np.array([round(float(np.linalg.det(P))) for P in SP48], np.int64)
NB = len(ST.FBINS)
LIB5 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
        "xd_RealWorld_multi", "xd_Opportunity_multi")
ARCHS = ("T0", "T1", "T2", "T3", "T4", "T5", "T6")
LAMS = (0.0, 0.1, 0.3, 1.0, 3.0)
PARAMS = ("lag1", "lag2", "fq")
DIR = os.path.join(HAR, "review")
DEFAULT_SEL = os.path.join(DIR, "_merge_sel.json")


def zs(X):
    X = np.asarray(X, np.float64)
    return (X - X.mean()) / (X.std() + 1e-12)


# ======================================================================== #
# 0.  feature plumbing（与 spec_tca 逐字一致）
# ======================================================================== #
def sub_meas(meas, idx):
    """把 ST.measures 输出的逐窗特征按索引切子集（R / pv 是逐 lag 的 dict）。"""
    out = {}
    for k, v in meas.items():
        if isinstance(v, dict):
            out[k] = {l: np.asarray(vv)[idx] for l, vv in v.items()}
        else:
            out[k] = np.asarray(v)[idx]
    return out


def build_Fs(meas, M, kinds):
    return [ST.build_block(meas, m, kinds, NB) for m in range(M)]


def fit_models(Fs, cap=1200):
    """与 spec_tca.cost_tensor 完全相同的源模型（单高斯马氏 + 0.5 logdet）。"""
    dd = Fs[0].shape[1]
    mods = []
    for s in range(len(Fs)):
        F = sub(Fs[s], cap)
        mu = F.mean(0)
        S = np.cov(F.T)
        S = S + 1e-6 * max(float(np.trace(S)) / dd, 1e-12) * np.eye(dd)
        sgn, ld = np.linalg.slogdet(S)
        if not np.isfinite(ld) or sgn <= 0:
            raise ValueError("singular source covariance")
        mods.append((mu, np.linalg.inv(S), 0.5 * float(ld)))
    return mods


def eval_cost(mods, Ft, M, kinds, n_eval=0):
    """E[t,s,k]；与 spec_tca.cost_tensor 的目标侧逐字一致。"""
    E = np.empty((M, M, N48))
    for t in range(M):
        F0 = Ft[t]
        if n_eval and len(F0) > n_eval:
            F0 = F0[np.unique(np.linspace(0, len(F0) - 1, n_eval).astype(int))]
        Fcat = np.concatenate([ST.tr_feat(F0, P, kinds, NB) for P in SP48], 0)
        n = F0.shape[0]
        for s in range(M):
            mu, Pinv, ld = mods[s]
            d = Fcat - mu
            q = np.einsum("ij,jk,ik->i", d, Pinv, d)
            E[t, s] = 0.5 * q.reshape(N48, n).mean(1) + ld
    return E


def desc_sv1(X, M):
    """块间 lag-1 互协方差的 3 个奇异值（独立左右 O(3) 下唯一不变量）。"""
    P1 = XG.cross_mats(np.asarray(X, np.float64), M, 1).mean(0)
    z = np.zeros_like(P1)
    return XG.desc_set(z, P1, z, M, "sv1")


def fgw_blk(Xref_raw, Xtgt_raw, mu, sd, M):
    """order_tca / crosslag 同款 FGW 零滞后块代价 + 其最优块序。"""
    Rf = D5.feats(FL._std(Xref_raw, mu, sd))
    Qf = D5.feats(FL._std(Xtgt_raw, mu, sd))
    Blk = OT.fgw_block_cost(D7.base_costs_saug(Qf, Rf)[0], M)
    del Rf, Qf
    return Blk


def bmap_of(Blk, Ds, Dt, M, zf, lam):
    if lam is None or float(lam) <= 0.0:
        return XG.solve_order(Blk)
    return XG.bmap_qap(Ds, Dt, M, zf=zf, lam=float(lam))


def ev_arm(E, bmap, tb, tk, M, rt=None, rt_block=None):
    ks = np.array([int(np.argmin(E[t, int(bmap[t])])) for t in range(M)])
    ok = [(int(bmap[t]) == int(tb[t])) and (int(ks[t]) == int(tk[t]))
          for t in range(M)]
    ax = [(int(bmap[t]) == int(tb[t])) and
          (tuple(D3.SP48_CLASS[ks[t]]) == tuple(D3.SP48_CLASS[tk[t]]))
          for t in range(M)]
    od = [int(bmap[t]) == int(tb[t]) for t in range(M)]
    out = dict(f48=float(np.mean(ok)), axis=float(np.mean(ax)),
               order=float(np.mean(od)),
               bmap=[int(x) for x in bmap], kvec=[int(x) for x in ks])
    if rt is not None:
        out["rot_err_deg"] = float(np.mean(
            [R_EXT.geodesic_deg(SP48[int(ks[t])], rt[t]) for t in range(M)]))
        if rt_block is not None:
            out["rot_err_block_deg"] = float(
                R_EXT.geodesic_deg(SP48[int(ks[int(rt_block)])], rt[int(rt_block)]))
    return out


def f1_of(E, bmap, cell, dec, D, Ex, sds, M):
    try:
        pred, sign, _ = pred_from(E, bmap)
        X = FL.aligned_from_observed(
            cell, "recover", "A", CF.dec_with(dec, pred, sign, bmap))[Ex]
        return float(FL._f1(sds["model"], X, sds["y"][cell["ite"]][Ex], int(sds["K"])))
    except Exception:                                    # noqa: BLE001
        return float("nan")


def kinds_of(param):
    return ST.arm_kinds(param, NB)


# ======================================================================== #
# 1.  cell setup (corrupt)  —— 与 spec_tca/crosslag 同约定
# ======================================================================== #
def cell_setup(ds, fold, arch, cap_ref=None):
    cell = FL.make_cell(ds, int(fold), perm_seed=1, level="signed",
                        cap_ref=cap_ref)
    M = int(cell["M"])
    mu, sd = cell["mu"], cell["sd"]
    clean0 = (np.asarray(cell["Z_O"]) * sd[None, :, None]
              + mu[None, :, None]).astype(np.float32)
    rt = None
    if str(arch).startswith("G"):
        # P2-1 半合成连续破坏：不在 SP48 内，真值取最近 SP48 元
        sp = R_EXT.make_arch_ext(arch, M, fold)
        clean = R_EXT.corrupt_ext(clean0, sp)
        tb = np.asarray(sp["tb"], np.int64)
        tk = np.array([R_EXT.nearest_sp48(sp["Rs"][t])[0] for t in range(M)],
                      np.int64)
        rt = np.asarray(sp["Rs"], np.float64)
        rt_block = int(sp["block"])
    else:
        P, kinj = R_DAI.make_arch(arch, M, fold)
        clean = R_DAI.corrupt(clean0, P, kinj, M) if arch != "T0" else clean0
        tb = np.array([int(P[3 * t]) // 3 for t in range(M)], np.int64)
        tk = np.array([int(kinj[t]) for t in range(M)], np.int64)
        rt_block = None
    cell["X_obs_raw"] = clean
    cell["rt"] = rt
    cell["rt_block"] = rt_block
    cell["Z_L"] = FL._std(clean, mu, sd)
    return cell, clean, M, mu, sd, tb, tk


# ======================================================================== #
# 2.  唯一选择准则：source-domain LOSO synthetic-injection joint full48
# ======================================================================== #
def perm_P(perm, M):
    P = np.empty(3 * M, np.int64)
    for t in range(M):
        P[3 * t:3 * t + 3] = 3 * int(perm[t]) + np.arange(3)
    return P


def rand_arch(M, seed):
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(M)
    kv = rng.integers(0, 48, M)
    return perm, kv


def select_cell(ds, fold, params=PARAMS, lams=LAMS, n_loso=6, seeds=(11, 23),
                cap_fit=800, n_eval=600):
    t0 = time.perf_counter()
    cell = FL.make_cell(ds, int(fold), perm_seed=1, level="signed")
    M = int(cell["M"])
    mu, sd = cell["mu"], cell["sd"]
    Xr = np.asarray(cell["Xref_raw"], np.float32)
    subj = np.asarray(XL.load(ds)["subj"])[cell["itr"]]
    us = np.unique(subj)
    if n_loso and len(us) > int(n_loso):
        us = us[np.unique(np.linspace(0, len(us) - 1, int(n_loso)).astype(int))]
    ms_all = ST.measures(Xr, M)                   # 源池（全窗）
    acc = {}                                      # (param,lam) -> dict
    n_u_used = 0
    for u in us:
        Ab = np.flatnonzero(subj != u)
        Bb = np.flatnonzero(subj == u)
        if len(Bb) < 20 or len(Ab) < 50:
            continue
        n_u_used += 1
        msA = sub_meas(ms_all, Ab)
        mods = {p: fit_models(build_Fs(msA, M, kinds_of(p)), cap_fit)
                for p in params}
        # 源域参考编码（FGW 项）
        Rf = D5.feats(FL._std(Xr[Ab], mu, sd))
        Ds = desc_sv1(Xr[Ab], M)
        for sd_ in seeds:
            perm, kv = rand_arch(M, sd_)
            if M > 1 and int(np.sum(perm != np.arange(M))) == 0:
                perm, kv = rand_arch(M, 10 * sd_ + 7)
            Xc = R_DAI.corrupt(Xr[Bb], perm_P(perm, M), kv, M)
            tb = np.array([int(perm[t]) for t in range(M)], np.int64)
            tk = np.array([int(kv[t]) for t in range(M)], np.int64)
            Qf = D5.feats(FL._std(Xc, mu, sd))
            Blk = OT.fgw_block_cost(D7.base_costs_saug(Qf, Rf)[0], M)
            del Qf
            zf = zs(Blk)
            Dt = desc_sv1(Xc, M)
            mt = ST.measures(Xc, M)
            for p in params:
                E = eval_cost(mods[p], build_Fs(mt, M, kinds_of(p)), M,
                              kinds_of(p), n_eval)
                for lam in lams:
                    bm = bmap_of(Blk, Ds, Dt, M, zf, lam)
                    r = ev_arm(E, bm, tb, tk, M)
                    a = acc.setdefault((p, float(lam)),
                                       dict(f48s=[], orders=[], n=0))
                    a["f48s"].append(r["f48"])
                    a["orders"].append(r["order"])
                    a["n"] += 1
    tab = {}
    for (p, lam), a in acc.items():
        tab["%s|%.2f" % (p, lam)] = dict(
            f48=float(np.mean(a["f48s"])) if a["n"] else float("nan"),
            order=float(np.mean(a["orders"])) if a["n"] else float("nan"),
            n=int(a["n"]))
    best = pick_best(tab, params, lams)
    out = dict(ds=ds, fold=int(fold), M=M, n_u=int(n_u_used),
               seeds=list(seeds), params=list(params),
               lam_grid=[float(x) for x in lams],
               chosen=dict(param=best[0], lam=float(best[1])),
               chosen_score=tab.get("%s|%.2f" % (best[0], best[1])),
               table=tab, secs=float(time.perf_counter() - t0))
    print("[sel] %-22s f%d M=%d u=%d -> %s lam=%.2f (f48 %.3f / ord %.3f) "
          "%.1fs" % (ds, fold, M, n_u_used, best[0], best[1],
                     out["chosen_score"]["f48"], out["chosen_score"]["order"],
                     out["secs"]), flush=True)
    return out


def pick_best(tab, params, lams):
    best = None
    for p in params:
        for lam in lams:
            e = tab.get("%s|%.2f" % (p, float(lam)))
            if e is None or not np.isfinite(e["f48"]):
                continue
            key = (-e["f48"], -e["order"], float(lam), list(params).index(p))
            if best is None or key < best[0]:
                best = (key, p, float(lam))
    if best is None:
        return (params[0], float(lams[0]))
    return (best[1], best[2])


# ======================================================================== #
# 3.  评一个 cell
# ======================================================================== #
def run_cell(ds, fold, sds, arch, sel, want_f1=True, lag_fixed=0.1,
             eval_e=False, cap_ref=None, split_variant=None, src_stats=False):
    t0 = time.perf_counter()
    cell, clean, M, mu, sd, tb, tk = cell_setup(ds, fold, arch, cap_ref=cap_ref)
    D, Ex, how = split_idx(cell, ds, sds["y"][cell["ite"]],
                          variant=split_variant)
    if len(D) < 8:
        D = Ex.copy()
        how = how + "+fallback-overlap"
    sub_ = dict(cell)
    sub_["X_obs_raw"] = clean[D]
    sub_["Z_L"] = cell["Z_L"][D]
    dec = FL.decode_cell(sub_, with_full=False)
    bmap_saug = np.asarray(dec["bmap_saug"], np.int64)

    # P0-6 归一化消融：mu/sd 取源池（Xref_raw）而非全 store
    if src_stats:
        Xr0 = np.asarray(cell["Xref_raw"], np.float64)
        mu_n = Xr0.mean(axis=(0, 2))
        sd_n = Xr0.std(axis=(0, 2)) + 1e-8
    else:
        mu_n, sd_n = mu, sd
    Blk = fgw_blk(cell["Xref_raw"], clean[D], mu_n, sd_n, M)
    bm_fgw = XG.solve_order(Blk)
    zf = zs(Blk)
    Ds = desc_sv1(cell["Xref_raw"], M)
    Dt = desc_sv1(clean[D], M)

    phi = sel.get("param", "lag1")
    lam = float(sel.get("lam", 0.0))
    ms = ST.measures(cell["Xref_raw"], M)
    mt = ST.measures(clean[D], M)
    Fs_m11 = build_Fs(ms, M, kinds_of("m11"))
    Ft_m11 = build_Fs(mt, M, kinds_of("m11"))
    E_m11 = ST.cost_tensor(Fs_m11, Ft_m11, M, kinds_of("m11"), NB)
    within_E, within_Fs, within_Ft = {"m11": E_m11}, {"m11": Fs_m11}, {"m11": Ft_m11}
    for p in ("lag1", "lag2", "fq"):
        k = kinds_of(p)
        within_Fs[p] = build_Fs(ms, M, k)
        within_Ft[p] = build_Fs(mt, M, k)
        within_E[p] = ST.cost_tensor(within_Fs[p], within_Ft[p], M, k, NB)

    bm_fixed = bmap_of(Blk, Ds, Dt, M, zf, lag_fixed)
    rows = []

    def emit(arm, E, bmap, want_f1_arm=True):
        r = ev_arm(E, bmap, tb, tk, M, rt=cell.get("rt"),
                   rt_block=cell.get("rt_block"))
        ok = np.array([(int(bmap[t]) == int(tb[t])) and
                       (int(r["kvec"][t]) == int(tk[t])) for t in range(M)])
        det = SP48_DET[np.asarray(tk, np.int64)]
        r["full24"] = float(ok[det == 1].mean()) if (det == 1).any() else float("nan")
        r["full24_det-1"] = (float(ok[det == -1].mean())
                             if (det == -1).any() else float("nan"))
        r.update(dict(ds=ds, fold=int(fold), arch=arch, M=M, split=how, arm=arm,
                      true_bmap=[int(x) for x in tb], true_k=[int(x) for x in tk]))
        if want_f1 and want_f1_arm:
            r["f1"] = f1_of(E, bmap, cell, dec, D, Ex, sds, M)
        rows.append(r)

    emit("m11", E_m11, bm_fgw)
    emit("lag1", within_E["lag1"], bm_fgw)
    emit("lag2", within_E["lag2"], bm_fgw)
    emit("fq", within_E["fq"], bm_fgw)
    emit("within_sel", within_E[phi], bm_fgw)                 # 只换块内参数化
    emit("merge", within_E[phi], bmap_of(Blk, Ds, Dt, M, zf, lam))
    emit("merge_lag1", within_E["lag1"], bmap_of(Blk, Ds, Dt, M, zf, lam))
    emit("merge_fixed", within_E[phi], bm_fixed)
    emit("fq_merge", within_E["fq"], bmap_of(Blk, Ds, Dt, M, zf, lam))
    # 与已发表 crosslag（within=TCA/lam=0.1）逐字对照
    emit("xl_ref", within_E["lag1"], bmap_of(Blk, Ds, Dt, M, zf, 0.1))
    # 块序线单列（块内固定为 phi）
    emit("ord_only_sv1", within_E[phi],
         XG.bmap_qap(Ds, Dt, M, zf=None, lam=1.0))

    # ---- 归因臂（P0-3）：3(phi) x 2(lam) + oracle ---------------- #
    emit("m11_lam01", E_m11, bm_fixed, want_f1_arm=True)
    emit("fq_lam01", within_E["fq"], bm_fixed, want_f1_arm=True)
    emit("m11_sel", E_m11, bmap_of(Blk, Ds, Dt, M, zf, lam),
         want_f1_arm=False)
    emit("fq_truebmap", within_E["fq"], tb, want_f1_arm=False)
    best_lam, best_f48 = None, -np.inf
    for l in LAMS:
        rr = ev_arm(within_E["fq"], bmap_of(Blk, Ds, Dt, M, zf, l), tb, tk, M)
        if rr["f48"] > best_f48:
            best_f48, best_lam = rr["f48"], float(l)
    emit("fq_oraclelam", within_E["fq"],
         bmap_of(Blk, Ds, Dt, M, zf, best_lam), want_f1_arm=False)

    # ---- full48|E（P0-4）：bmap 在 D 求，代价张量在 E 建 -------- #
    nD, nE = int(len(D)), int(len(Ex))
    overlap = int(len(set(D.tolist()) & set(Ex.tolist())))
    if eval_e and nE >= 8:
        mtE = ST.measures(clean[Ex], M)
        eE = {}
        for p in ("m11", "lag1", "fq"):
            FtE = build_Fs(mtE, M, kinds_of(p))
            eE[p] = ST.cost_tensor(within_Fs[p], FtE, M, kinds_of(p), NB)
        arm2e = {"m11": "m11", "lag1": "lag1", "fq": "fq",
                 "fq_merge": "fq", "xl_ref": "lag1", "fq_lam01": "fq"}
        for r in rows:
            p = arm2e.get(r["arm"])
            if p is None:
                continue
            rr = ev_arm(eE[p], np.asarray(r["bmap"], np.int64), tb, tk, M)
            r["f48_E"] = rr["f48"]
            r["order_E"] = rr["order"]
            r["axis_E"] = rr["axis"]

    out = dict(ds=ds, fold=int(fold), arch=arch, M=M, split=how,
               sel=dict(param=phi, lam=lam), bmap_saug=[int(x) for x in bmap_saug],
               fgw_eq_saug=bool(np.array_equal(bm_fgw, bmap_saug)),
               nD=nD, nE=nE, overlap=overlap, eval_e=bool(eval_e),
               lag_fixed=float(lag_fixed), cap_ref=cap_ref,
               split_variant=split_variant, src_stats=bool(src_stats),
               arms={r["arm"]: r for r in rows},
               secs=float(time.perf_counter() - t0))
    print("[mrg] %-22s f%d %-3s M=%d %-11s | phi=%s lam=%.2f | m11 %.3f lag1 %.3f "
          "fq %.3f | within %.3f merge %.3f | ord fgw %.3f merge %.3f (%.1fs)"
          % (ds, fold, arch, M, how, phi, lam,
             out["arms"]["m11"]["f48"], out["arms"]["lag1"]["f48"],
             out["arms"]["fq"]["f48"], out["arms"]["within_sel"]["f48"],
             out["arms"]["merge"]["f48"], out["arms"]["m11"]["order"],
             out["arms"]["merge"]["order"], out["secs"]), flush=True)
    return out


# ======================================================================== #
# 4.  汇总
# ======================================================================== #
def _eqw(rows, arch, arm, key="f48"):
    libs = {}
    for r in rows:
        if r["arch"] != arch:
            continue
        libs.setdefault(r["ds"], []).append(r["arms"][arm][key])
    return {L: float(np.mean(v)) for L, v in sorted(libs.items()) if v}


def _ct(d, t95=2.776):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan"), 0
    se = float(np.std(d, ddof=1) / math.sqrt(len(d)))
    return (float(d.mean()), float(d.mean() - t95 * se), float(d.mean() + t95 * se),
            int(np.sum(d >= 0)))


def _signflip(d):
    d = np.asarray(d, float)
    obs = abs(float(d.mean()))
    s = np.array(list(itertools.product((-1.0, 1.0), repeat=len(d))))
    return float(np.mean(np.abs((s * d).mean(1)) >= obs - 1e-15))


def summarize(path, out_path=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    libs = sorted({r["ds"] for r in rows})
    arms = ["m11", "lag1", "lag2", "fq", "within_sel", "merge", "merge_lag1",
            "merge_fixed", "fq_merge", "xl_ref", "ord_only_sv1"]
    res = dict(n_cells=len(rows), libs=libs, table={}, order_table={},
               per_lib={})
    print("\n=== 库等权 f48（各库先按折平均，再 5 库等权） ===")
    print("%-13s" % "arm" + "".join("%10s" % a for a in ARCHS) + "   EQW|all")
    for arm in arms:
        line = "%-13s" % arm
        allv = []
        for ar in ARCHS:
            e = _eqw(rows, ar, arm)
            if not e:
                line += "%10s" % "-"
                continue
            v = float(np.mean(list(e.values())))
            allv.append(v)
            line += "%10.3f" % v
        line += "   %.3f" % float(np.mean(allv)) if allv else ""
        print(line)

    print("\n=== Δ vs m11（库等权，cluster-t 5 簇 df=4 t=2.776）+ ≥4/5 库非负 ===")
    print("%-13s" % "arm" + "".join("%26s" % a for a in ARCHS))
    for arm in ("lag1", "lag2", "fq", "within_sel", "merge", "merge_lag1",
                "merge_fixed", "fq_merge", "xl_ref"):
        line = "%-13s" % arm
        for ar in ARCHS:
            ea, em = _eqw(rows, ar, arm), _eqw(rows, ar, "m11")
            if not ea or not em:
                line += "%26s" % "-"
                continue
            d = [ea[L] - em[L] for L in libs if L in ea and L in em]
            m, lo, hi, nn = _ct(d)
            sf = _signflip(d) if len(d) == 5 else float("nan")
            res["table"].setdefault(arm, {})[ar] = dict(
                mean=m, lo=lo, hi=hi, nonneg=nn, signflip_p=sf,
                per_lib={L: float(ea[L] - em[L]) for L in libs if L in ea})
            line += "%26s" % ("%+.3f[%+.2f,%+.2f]%d/5" % (m, lo, hi, nn))
        print(line)

    print("\n=== 块序线单列：order 与 f48（块内固定为选定参数化） ===")
    print("%-13s %-4s" % ("arm", "arch") + "".join("%15s" % L[3:15] for L in libs) +
          "%9s%9s" % ("ORD_EQW", "F48_EQW"))
    for arm in ("lag1", "merge", "merge_lag1", "merge_fixed", "xl_ref",
                "ord_only_sv1"):
        for ar in ("T4", "T5", "T6", "T0", "T1", "T2", "T3"):
            eo, ef = _eqw(rows, ar, arm, "order"), _eqw(rows, ar, arm, "f48")
            if not eo:
                continue
            print("%-13s %-4s" % (arm, ar) +
                  "".join("%15.3f" % eo[L] for L in libs) +
                  "%9.3f%9.3f" % (np.mean(list(eo.values())),
                                  np.mean(list(ef.values()))))
            res["order_table"].setdefault(arm, {})[ar] = dict(
                order_lib=eo, f48_lib=ef,
                order=float(np.mean(list(eo.values()))),
                f48=float(np.mean(list(ef.values()))))

    print("\n=== 块序线 Δ：order / f48，相对 m11 的块序（FGW） ===")
    print("%-13s %-4s%s" % ("arm", "arch", "".join("%26s" % a for a in ("T4", "T5", "T6"))))
    for arm in ("merge", "merge_fixed", "ord_only_sv1"):
        line = "%-13s %-4s" % (arm, "ord")
        for ar in ("T4", "T5", "T6"):
            ea, em = _eqw(rows, ar, arm, "order"), _eqw(rows, ar, "m11", "order")
            if not ea:
                line += "%26s" % "-"
                continue
            d = [ea[L] - em[L] for L in libs if L in ea]
            m, lo, hi, nn = _ct(d)
            line += "%26s" % ("%+.3f[%+.2f,%+.2f]%d/5" % (m, lo, hi, nn))
        print(line)
        line = "%-13s %-4s" % (arm, "f48")
        for ar in ("T4", "T5", "T6"):
            ea, em = _eqw(rows, ar, arm, "f48"), _eqw(rows, ar, "m11", "f48")
            if not ea:
                line += "%26s" % "-"
                continue
            d = [ea[L] - em[L] for L in libs if L in ea]
            m, lo, hi, nn = _ct(d)
            line += "%26s" % ("%+.3f[%+.2f,%+.2f]%d/5" % (m, lo, hi, nn))
        print(line)

    print("\n=== 合并 vs 只换块内参数化（within_sel）：块序增益 ===")
    print("%-8s%s" % ("arch", "".join("%26s" % a for a in ("f48 Δ", "signflip_p"))))
    for ar in ARCHS:
        ea, ew = _eqw(rows, ar, "merge"), _eqw(rows, ar, "within_sel")
        if not ea:
            continue
        d = [ea[L] - ew[L] for L in libs if L in ea]
        m, lo, hi, nn = _ct(d)
        sf = _signflip(d) if len(d) == 5 else float("nan")
        res["table"].setdefault("merge_vs_within_sel", {})[ar] = dict(
            mean=m, lo=lo, hi=hi, nonneg=nn, signflip_p=sf,
            per_lib={L: float(ea[L] - ew[L]) for L in libs if L in ea})
        print("%-8s %+.3f[%+.2f,%+.2f] %d/5          %.4f"
              % (ar, m, lo, hi, nn, sf))

    print("\n=== 逐库 f48（m11 / fq / merge）+ 选定配置 ===")
    print("%-4s%-22s%9s%9s%9s   %s" % ("arch", "lib", "m11", "fq", "merge", "config"))
    for ar in ARCHS:
        for L in libs:
            rr = [r for r in rows if r["arch"] == ar and r["ds"] == L]
            if not rr:
                continue
            cfg = " ".join(sorted({"%s/%.2f" % (r["sel"]["param"], r["sel"]["lam"])
                                   for r in rr}))
            print("%-4s%-22s%9.3f%9.3f%9.3f   %s"
                  % (ar, L, np.mean([r["arms"]["m11"]["f48"] for r in rr]),
                     np.mean([r["arms"]["fq"]["f48"] for r in rr]),
                     np.mean([r["arms"]["merge"]["f48"] for r in rr]), cfg))
    if out_path:
        json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1,
                  default=float)
        print("\nwrote %s" % out_path)
    return res


# ======================================================================== #
# 5.  main
# ======================================================================== #
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--libs", default=",".join(LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--arch", default="T0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sel", default=DEFAULT_SEL)
    ap.add_argument("--sel-out", default=DEFAULT_SEL)
    ap.add_argument("--n-loso", type=int, default=6)
    ap.add_argument("--seeds", default="11,23")
    ap.add_argument("--no-f1", action="store_true")
    ap.add_argument("--no-model", action="store_true",
                    help="不训练分类器（full48 模型无关；必须配 --no-f1）")
    ap.add_argument("--lag-fixed", type=float, default=0.1)
    ap.add_argument("--eval-e", action="store_true",
                    help="同时在 E 上评估 full48（bmap 仍由 D 求）")
    ap.add_argument("--cap-ref", type=int, default=None,
                    help="源窗上限；None=默认 4000，0=全量")
    ap.add_argument("--split-variant", default=None,
                    help="D/E 切分敏感性：v2 / 55 / 60 / 65（默认 None）")
    ap.add_argument("--src-stats", action="store_true",
                    help="P0-6 归一化消融：块序项的 mu/sd 取源池而非全 store")
    ap.add_argument("--backbone", default="concat", choices=("concat", "setenc"),
                    help="P2-2 第二 backbone（只影响 F1）")
    ap.add_argument("--model-seed", type=int, default=0,
                    help="P2-2 训练种子（只影响 F1）")
    ap.add_argument("--allow-no-sel", action="store_true",
                    help="显式允许缺失 --sel（会退化为 lag1/λ=0，仅供诊断）")
    ap.add_argument("--sum", default=None)
    ap.add_argument("--sum-out", default=None)
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(int(_NT))

    if a.sum:
        summarize(a.sum, a.sum_out)
        return

    dss = tuple(x for x in a.libs.split(",") if x)

    if a.select:
        sel = {}
        if os.path.exists(a.sel_out):
            for l in open(a.sel_out, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    sel[(r["ds"], r["fold"])] = r
        fh = open(a.sel_out, "a", encoding="utf-8")
        seeds = tuple(int(x) for x in a.seeds.split(",") if x)
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            folds = (range(nf) if a.folds == "all"
                     else [int(x) for x in a.folds.split(",")])
            for fo in folds:
                if fo >= nf or (ds, fo) in sel:
                    continue
                r = select_cell(ds, fo, n_loso=a.n_loso, seeds=seeds)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
        fh.close()
        print("SELECT_DONE %s" % a.sel_out, flush=True)
        return

    sel = {}
    if os.path.exists(a.sel):
        for l in open(a.sel, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                sel[(r["ds"], r["fold"])] = r
    if not sel and not a.allow_no_sel:
        raise SystemExit("empty/missing --sel: %s (use --allow-no-sel for diagnostics)"
                         % a.sel)
    if a.no_model and not a.no_f1:
        raise SystemExit("--no-model requires --no-f1")
    print("[sel] loaded %d cells from %s" % (len(sel), a.sel), flush=True)
    out = a.out or os.path.join(DIR, "_merge_%s.jsonl" % a.arch)
    done = set()
    if os.path.exists(out):
        for l in open(out, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done.add((r["ds"], r["fold"], r["arch"]))
    with open(out, "a", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            folds = (range(nf) if a.folds == "all"
                     else [int(x) for x in a.folds.split(",")])
            for fo in folds:
                if fo >= nf or (ds, fo, a.arch) in done:
                    continue
                if a.no_model:
                    st = XL.load(ds)
                    y = PAR.y_of(st)
                    sds = dict(model=None, K=int(len(np.unique(y))), y=y)
                else:
                    model, K, st = A7.get_model7(ds, a.backbone, fo,
                                                 a.model_seed, nf)[:3]
                    sds = dict(model=model, K=int(K), y=PAR.y_of(st))
                s = sel.get((ds, fo), {}).get("chosen", dict(param="lag1", lam=0.0))
                r = run_cell(ds, fo, sds, a.arch, s, want_f1=not a.no_f1,
                             lag_fixed=a.lag_fixed, eval_e=a.eval_e,
                             cap_ref=a.cap_ref, split_variant=a.split_variant,
                             src_stats=a.src_stats)
                r["backbone"] = a.backbone
                r["model_seed"] = int(a.model_seed)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
    print("ALL_DONE %s" % out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
