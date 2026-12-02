"""spec_tca.py -- 频域交叉统计量 + 多尺度时滞：是否给出超出"单 lag"（lag1=TCA）的信息。

问题
----
已知 lag1（m11 + R_1，TCA）= 0.801(T0)/0.728(T5)。本脚本检验两类新输入是否能在
T0 与 T5 上都稳定超过 lag1 至少 +2pp（≥4/5 库非负）：

(A) 频域：块内 Welch 互谱的**虚部**（等价于 Hodge 伪向量）
      Im S_ab(f) = -(1/2) Σ_l A_ab(l) sin(2π f l),  A(l) = R_l - R_l^T
    即 Im 互谱 ⊂ span{反对称时滞}；它是**跨 lag 的线性重参数化**，但把符号信息
    聚合成低维、且按 sin(2πfl) 加权（低频谱分量自适应强调长 lag 结构）。
    **相干幅值 |S|/√(S_aa S_bb) 对符号是盲的**（R_l→D R_l D 不改变 |S_ab| 的
    对称组合模），故本脚本只用虚部。

(B) 多尺度时滞：lag ∈ {1,2,3,5,10}，比较
      raw 拼接 / 逆方差加权 / Fisher 型（label-free 锐度）加权 / 逐库选择。

变换约定（与 har/review 现有代码一致：观测 = 源被 P 作用）
  C -> P^T C P ; R_l -> P^T R_l P ; 伪向量 a -> det(P) P^T a ; g -> P^T g
  解码用 g 的符号盲组 [m11] 为基底，P 是"源->目标"前向变换。

用法
  python spec_tca.py --only xd_DSADS_multi:0 --arch T0        # 单 cell 自检
  python spec_tca.py --arch T0 --out .../_spec_tca_T0.jsonl
  python spec_tca.py --sum .../_spec_tca_T0.jsonl --base lag1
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
for _p in ("par", "fair", "review", "xdom", "deep5", "deep7", "align7"):
    sys.path.insert(0, os.path.join(HAR, _p))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_NT = os.environ.get("SPEC_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", _NT)
os.environ.setdefault("MKL_NUM_THREADS", _NT)

import fair_lib as FL                       # noqa: E402
import deep3_lib as D3                      # noqa: E402
import deep5_lib as D5                      # noqa: E402
import align7_lib as A7                     # noqa: E402
import par_lib as PAR                       # noqa: E402
import cmttta_probe2 as P2                  # noqa: E402
import cmttta_full as CF                    # noqa: E402
from cmttta_v2 import split_idx, pred_from  # noqa: E402
from ext_baselines import sub               # noqa: E402
from lag_ablate import lag_raw              # noqa: E402
from scipy.stats import t as tdist

N48 = 48
SP48 = D3.SP48
LIB5 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
        "xd_RealWorld_multi", "xd_Opportunity_multi")
LAGS = (1, 2, 3, 5, 10)
FBINS = (1, 2, 3, 4, 5, 6)          # 0.625..3.75 Hz @ 20Hz, nperseg=32
NPERSEG = 32


# ======================================================================== #
# 1.  变换 / 度量
# ======================================================================== #
def hodge(R):
    """反对称矩阵 (...,3,3) -> Hodge 伪向量 (...,3)。"""
    R = np.asarray(R, np.float64)
    return np.stack([0.5 * (R[..., 1, 2] - R[..., 2, 1]),
                     0.5 * (R[..., 2, 0] - R[..., 0, 2]),
                     0.5 * (R[..., 0, 1] - R[..., 1, 0])], axis=-1)


def welch_pv(Xraw, M, nperseg=NPERSEG, bins=FBINS):
    """(n,C,T) -> (n,M,3*nb)：逐轴 sd 归一化后的 Im 互谱伪向量。"""
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    hop = nperseg // 2
    starts = np.arange(0, T - nperseg + 1, hop)
    win = np.hanning(nperseg)
    out = np.empty((n, M, 3 * len(bins)), np.float64)
    for m in range(M):
        Y = X[:, 3 * m:3 * m + 3, :]
        Y = Y - Y.mean(axis=2, keepdims=True)
        sd = np.sqrt(np.maximum((Y ** 2).mean(axis=2), 1e-12))
        segs = np.stack([Y[:, :, s:s + nperseg] * win for s in starts], axis=1)
        F = np.fft.rfft(segs, axis=3)
        S = np.einsum("nsat,nsbt->nabt", F, np.conj(F)) / max(len(starts), 1)
        im = S.imag[:, :, :, list(bins)]
        im = im / np.maximum(sd[:, :, None, None] * sd[:, None, :, None], 1e-12)
        pv = np.stack([0.5 * (im[:, 1, 2] - im[:, 2, 1]),
                       0.5 * (im[:, 2, 0] - im[:, 0, 2]),
                       0.5 * (im[:, 0, 1] - im[:, 1, 0])], axis=1)   # (n,3,nb)
        # **bin-major** 布局：每 3 维 = 该 bin 的伪向量（变换按 bin 逐块施加）
        out[:, m] = np.transpose(pv, (0, 2, 1)).reshape(n, 3 * len(bins))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def measures(Xraw, M, lags=LAGS, fbins=FBINS):
    """一次抽齐所有块内度量（源/目标共用）；每块单独构造 m11。"""
    g, C = P2.block_window_feats(Xraw, M)
    R = {l: lag_raw(Xraw, M, l) for l in lags}
    m11 = np.stack([P2.feat_m11(g[:, m], C[:, m]) for m in range(M)], axis=1)
    return dict(m11=m11, R=R, pv={l: hodge(R[l]) for l in lags},
                fq=welch_pv(Xraw, M, NPERSEG, fbins))


def kind_dim(kind, nb):
    if kind == "m11":
        return 11
    if kind.startswith("R"):
        return 9
    if kind in ("fq", "fqAgg"):
        return 3 * nb
    return 3                                          # pv* / pvAgg


def tr_block(kind, B, P, nb):
    if kind == "m11":
        return P2.T_m11(B, P)
    if kind.startswith("R"):
        R = B.reshape(-1, 3, 3)
        return np.einsum("ji,njk,kl->nil", P, R, P).reshape(-1, 9)
    a = B.reshape(-1, 3)
    return (float(np.linalg.det(P)) * (a @ P)).reshape(B.shape)


def build_block(meas, m, kinds, nb):
    """按 kinds 顺序拼出块 m 的特征 (n,d)。"""
    out = []
    for kind in kinds:
        if kind == "m11":
            out.append(meas["m11"][:, m])
        elif kind.startswith("R"):
            out.append(meas["R"][int(kind[1:])][:, m].reshape(-1, 9))
        elif kind == "pvAgg":
            out.append(meas["_pvAgg"][:, m])
        elif kind == "fq":
            out.append(meas["fq"][:, m])
        elif kind == "fqAgg":
            out.append(meas["_fqAgg"][:, m])
        elif kind.startswith("pv"):
            out.append(meas["pv"][int(kind[2:])][:, m])
        else:
            raise KeyError(kind)
    return np.concatenate(out, axis=1)


def tr_feat(F, P, kinds, nb):
    out, j = [], 0
    for kind in kinds:
        d = kind_dim(kind, nb)
        out.append(tr_block(kind, F[:, j:j + d], P, nb))
        j += d
    return np.concatenate(out, axis=1)


# ---- 逆方差 / Fisher(label-free 锐度) 权重 ----------------------------- #
def inv_var_weights(blocks, M):
    """blocks: list of (n,M,3) 逐 lag 伪向量 -> 每 lag 一个标量权重 1/std。"""
    w = []
    for B in blocks:
        s = float(np.mean(np.std(B.reshape(-1, 3), axis=0))) + 1e-12
        w.append(1.0 / s)
    w = np.asarray(w)
    return w / w.sum()


def add_aggs(meas, M, lags=LAGS, fbins=FBINS):
    """在 meas 上补 _pvAgg / _fqAgg（逆方差加权的低维聚合，保持变换协变）。"""
    wl = inv_var_weights([meas["pv"][l] for l in lags], M)
    pv = sum(w * meas["pv"][l] for w, l in zip(wl, lags))          # (n,M,3)
    nb = len(fbins)
    bins_pv = [meas["fq"][:, :, 3 * k:3 * k + 3] for k in range(nb)]
    wf = inv_var_weights(bins_pv, M)
    fq = sum(w * b for w, b in zip(wf, bins_pv))
    meas["_pvAgg"] = pv
    meas["_fqAgg"] = fq
    return meas, dict(lag_weights=wl.tolist(), bin_weights=wf.tolist())


# ======================================================================== #
# 2.  代价张量 & 融合
# ======================================================================== #
def cost_tensor(Fs, Ft, M, kinds, nb, n_eval=0, cap=1200):
    dd = Fs[0].shape[1]
    E = np.empty((M, M, N48))
    mods = []
    for s in range(M):
        F = sub(Fs[s], cap)
        mu = F.mean(0)
        S = np.cov(F.T)
        S = S + 1e-6 * max(float(np.trace(S)) / dd, 1e-12) * np.eye(dd)
        sgn, ld = np.linalg.slogdet(S)
        if not np.isfinite(ld) or sgn <= 0:
            raise ValueError("singular source covariance")
        mods.append((mu, np.linalg.inv(S), 0.5 * float(ld)))
    for t in range(M):
        F0 = Ft[t]
        if n_eval and len(F0) > n_eval:
            F0 = F0[np.unique(np.linspace(0, len(F0) - 1, n_eval).astype(int))]
        Fcat = np.concatenate([tr_feat(F0, P, kinds, nb) for P in SP48], 0)
        n = F0.shape[0]
        for s in range(M):
            mu, Pi, ld = mods[s]
            d = Fcat - mu
            q = np.einsum("ij,jk,ik->i", d, Pi, d)
            E[t, s] = 0.5 * q.reshape(N48, n).mean(1) + ld
    return E


def _z(E):
    return (E - E.mean()) / (E.std() + 1e-12)


def _rank(E):
    nb = E.shape[2]
    flat = E.reshape(-1, nb)
    o = np.argsort(np.argsort(flat, axis=1), axis=1).astype(np.float64)
    return (o / max(nb - 1, 1)).reshape(E.shape)


def _sharp(E):
    """label-free 锐度：每 (t,s) 上 48 个假设的代价标准差（信息量代理）。"""
    return float(np.mean(np.std(E, axis=2)))


def fuse(Es, kind):
    if kind == "iv":                       # 等方差（逆方差）加权
        return sum(_z(E) for E in Es) / len(Es)
    if kind == "rank":                     # 秩融合
        return sum(_rank(E) for E in Es) / len(Es)
    if kind == "fisher":                   # label-free 锐度加权（Fisher 代理）
        s = np.array([_sharp(E) for E in Es])
        w = s / s.sum()
        return sum(wi * _z(E) for wi, E in zip(w, Es))
    raise KeyError(kind)


# ======================================================================== #
# 3.  单 cell
# ======================================================================== #
ARMS = (
    "m11", "lag1", "lag2", "lag12", "rawL", "ivL", "pvAgg",
    "fq", "fqAgg", "fqPv", "fuseIV", "fuseF", "fuseR",
)
CANDS = ("lag1", "lag2", "rawL", "fq", "fqPv", "pvAgg")
_CHOSEN = {}


def arm_kinds(arm, nb):
    if arm == "m11":
        return ["m11"]
    if arm == "lag1":
        return ["m11", "R1"]
    if arm == "lag2":
        return ["m11", "R2"]
    if arm == "lag12":
        return ["m11", "R1", "R2"]
    if arm == "rawL":
        return ["m11"] + ["R%d" % l for l in LAGS]
    if arm == "ivL":
        return ["m11"] + ["R%d" % l for l in LAGS]          # 权重见 build 前处理
    if arm == "pvAgg":
        return ["m11", "pvAgg"]
    if arm == "fq":
        return ["m11", "fq"]
    if arm == "fqAgg":
        return ["m11", "fqAgg"]
    if arm == "fqPv":
        return ["m11", "fq", "pv1", "pv2"]
    if arm in ("fuseIV", "fuseF", "fuseR"):
        return ["m11", "R1", "R2", "fq", "pvAgg"]           # 组成分子代价
    raise KeyError(arm)


def run(ds, fold, sds, arch="T0", arms=ARMS, n_eval=0, want_f1=True, selib=True):
    import r_dai as R
    t0 = time.perf_counter()
    cell = FL.make_cell(ds, int(fold), perm_seed=1, level="signed")
    M = int(cell["M"])
    mu, sd = cell["mu"], cell["sd"]
    clean0 = (np.asarray(cell["Z_O"]) * sd[None, :, None] + mu[None, :, None]).astype(np.float32)
    P, kinj = R.make_arch(arch, M, fold)
    clean = R.corrupt(clean0, P, kinj, M) if arch != "T0" else clean0
    tb = np.array([int(P[3 * t]) // 3 for t in range(M)])
    tk = np.array([int(kinj[t]) for t in range(M)])
    cell["X_obs_raw"] = clean
    cell["Z_L"] = FL._std(clean, mu, sd)
    D, Ex, how = split_idx(cell, ds, sds["y"][cell["ite"]])
    sub_ = dict(cell)
    sub_["X_obs_raw"] = clean[D]
    sub_["Z_L"] = cell["Z_L"][D]
    yE = sds["y"][cell["ite"]][Ex]
    dec = FL.decode_cell(sub_, with_full=False)
    bmap = np.asarray(dec["bmap_saug"], np.int64)

    ms = measures(cell["Xref_raw"], M)
    mt = measures(clean[D], M)
    ms, wS = add_aggs(ms, M)
    mt, wT = add_aggs(mt, M)
    nb = len(FBINS)

    # ivL：逐 lag 逆方差标量加权（label-free，标量权重保持变换协变）
    def iv_scaled(meas, w):
        return {l: wi * meas["R"][l] for l, wi in zip(LAGS, w)}
    ivS = iv_scaled(ms, wS["lag_weights"])
    ivT = iv_scaled(mt, wT["lag_weights"])

    out = dict(ds=ds, fold=int(fold), arch=arch, M=M, split=how, arms={},
               weights=dict(src=wS, tgt=wT))
    Ecache = {}
    for arm in arms:
        kinds = arm_kinds(arm, nb)
        if arm.startswith("fuse"):
            Es = []
            for k in ("m11", "R1", "R2", "fq", "pvAgg"):
                if k not in Ecache:
                    fsl = [build_block(ms, m, [k], nb) for m in range(M)]
                    ftl = [build_block(mt, m, [k], nb) for m in range(M)]
                    Ecache[k] = cost_tensor(fsl, ftl, M, [k], nb, n_eval=n_eval)
                Es.append(Ecache[k])
            E = fuse(Es, {"fuseIV": "iv", "fuseF": "fisher", "fuseR": "rank"}[arm])
        elif arm == "ivL":
            fsl = [np.concatenate([ms["m11"][:, m]] +
                                  [ivS[l][:, m].reshape(-1, 9) for l in LAGS], 1)
                   for m in range(M)]
            ftl = [np.concatenate([mt["m11"][:, m]] +
                                  [ivT[l][:, m].reshape(-1, 9) for l in LAGS], 1)
                   for m in range(M)]
            E = cost_tensor(fsl, ftl, M, kinds, nb, n_eval=n_eval)
        else:
            fsl = [build_block(ms, m, kinds, nb) for m in range(M)]
            ftl = [build_block(mt, m, kinds, nb) for m in range(M)]
            E = cost_tensor(fsl, ftl, M, kinds, nb, n_eval=n_eval)
        ks = np.array([int(np.argmin(E[t, int(bmap[t])])) for t in range(M)])
        ok = [(int(bmap[t]) == int(tb[t])) and (int(ks[t]) == int(tk[t]))
              for t in range(M)]
        ax = [(int(bmap[t]) == int(tb[t])) and
              (tuple(D3.SP48_CLASS[ks[t]]) == tuple(D3.SP48_CLASS[tk[t]]))
              for t in range(M)]
        rec = dict(f48=float(np.mean(ok)), axis=float(np.mean(ax)),
                   bok=float(np.mean(bmap == tb)))
        if want_f1:
            pred, sign, _ = pred_from(E, bmap)
            X = FL.aligned_from_observed(cell, "recover", "A",
                                        CF.dec_with(dec, pred, sign, bmap))[Ex]
            rec["f1"] = float(FL._f1(sds["model"], X, yE, int(sds["K"])))
        out["arms"][arm] = rec
    if selib:
        if ds not in _CHOSEN:
            _CHOSEN[ds] = calib_pick(cell["Xref_raw"], M)
        best, mean = _CHOSEN[ds]
        rec = dict(out["arms"][best])
        rec["sel_of"] = best
        out["arms"]["selLib"] = rec
        out["selib"] = dict(chosen=best, scores=mean)
    out["secs"] = float(time.perf_counter() - t0)
    print("[spec] %-22s f%d %-3s M=%d %-11s | " % (ds, fold, arch, M, how) +
          " ".join("%s %.3f" % (a, out["arms"][a]["f48"]) for a in arms) +
          "  (%.1fs)" % out["secs"], flush=True)
    return out


# ---- 逐库选择：源窗注入已知 P 的 label-free 合成自校准 ----------------- #
def calib_pick(Xref_raw, M, cands=CANDS, n_win=400, n_fit=800, ps=(5, 19, 33)):
    """用源窗 + 我们自己注入的已知 P 评估候选臂的块内 k 命中率。

    真值（注入的 P）由我们构造，**不使用真实标签**，故是合法的 label-free
    自校准协议。返回 (最优臂, 各臂命中率)。
    """
    nb = len(FBINS)
    ref = measures(Xref_raw, M)
    ref, _ = add_aggs(ref, M)
    Xs = Xref_raw
    scores = {c: [] for c in cands}
    for P0 in ps:
        Pm = SP48[P0]
        q = np.empty_like(Xs)
        for t in range(M):
            q[:, 3 * t:3 * t + 3, :] = np.einsum(
                "ij,njt->nit", Pm, Xs[:, 3 * t:3 * t + 3, :])
        cm = measures(q, M)
        cm, _ = add_aggs(cm, M)
        for c in cands:
            kinds = arm_kinds(c, nb)
            fsl = [build_block(ref, m, kinds, nb) for m in range(M)]
            # 自校准只用前 n_win 个目标窗（代价小）
            ftl = [build_block(cm, m, kinds, nb)[:n_win] for m in range(M)]
            E = cost_tensor(fsl, ftl, M, kinds, nb, n_eval=0, cap=n_fit)
            ok = [int(np.argmin(E[t, t])) == P0 for t in range(M)]
            scores[c].append(float(np.mean(ok)))
    mean = {c: float(np.mean(v)) for c, v in scores.items()}
    best = max(mean, key=lambda c: mean[c])
    return best, mean


# ======================================================================== #
# 4.  汇总
# ======================================================================== #
def summarize(path, base="lag1", arches=("T0", "T5")):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    libs = sorted({r["ds"] for r in rows})
    arms = sorted({a for r in rows for a in r["arms"]})
    print("\n=== %s：库等权 f48（每库各折等权） ===" % os.path.basename(path))
    hdr = "%-7s" % "arm" + "".join("%18s" % a for a in arches)
    print(hdr)
    tabs = {}
    for arm in arms:
        line = "%-7s" % arm
        for ar in arches:
            rr = [r for r in rows if r["arch"] == ar]
            if not rr:
                line += "%18s" % "-"
                continue
            lm = [np.mean([x["arms"][arm]["f48"] for x in rr if x["ds"] == L]) for L in libs]
            bm = [np.mean([x["arms"][base]["f48"] for x in rr if x["ds"] == L]) for L in libs]
            d = np.asarray(lm) - np.asarray(bm)
            mean = float(d.mean())
            se = float(np.std(d, ddof=1) / math.sqrt(len(d)))
            t95 = 2.776 * se
            nnon = int(np.sum(d >= 0))
            tabs.setdefault(arm, {})[ar] = dict(
                mean=mean, se=se, ci=[mean - t95, mean + t95], nonneg=nnon,
                abs_lib={L: float(v) for L, v in zip(libs, lm)},
                abs_eqw=float(np.mean(lm)),
                per_lib={L: float(v) for L, v in zip(libs, d)})
            line += "%18s" % ("%+.3f[%+.2f,%+.2f]%d/5" % (mean, mean - t95, mean + t95, nnon))
        print(line)
    print("\n=== 逐库绝对 f48（库等权在末列） ===")
    print("%-7s %-4s" % ("arm", "arch") + "".join("%16s" % L[3:15] for L in libs) + "%16s" % "EQW")
    for arm in arms:
        for ar in arches:
            if ar not in tabs.get(arm, {}):
                continue
            ab = tabs[arm][ar]["abs_lib"]
            print("%-7s %-4s" % (arm, ar) +
                  "".join("%16.3f" % ab[L] for L in libs) +
                  "%16.3f" % tabs[arm][ar]["abs_eqw"])
    print("\n=== 逐库 Δ vs %s（百分数）+ 精确 sign-flip p ===" % base)
    print("%-7s %-4s" % ("arm", "arch") + "".join("%16s" % L[3:15] for L in libs) +
          "%10s" % "signflip_p")
    for arm in arms:
        if arm == base:
            continue
        for ar in arches:
            if ar not in tabs.get(arm, {}):
                continue
            pl = tabs[arm][ar]["per_lib"]
            dv = np.array([pl[L] for L in libs])
            obs = abs(float(dv.mean()))
            s = np.array(list(itertools.product((-1.0, 1.0), repeat=len(dv))))
            p = float(np.mean(np.abs((s * dv).mean(1)) >= obs - 1e-15))
            tabs[arm][ar]["signflip_p"] = p
            print("%-7s %-4s" % (arm, ar) +
                  "".join("%16.2f" % (100 * pl[L]) for L in libs) +
                  "%10.4f" % p)
    return tabs


# ======================================================================== #
# 5.  main
# ======================================================================== #
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--arch", default="T0")
    ap.add_argument("--archs", default=None, help="逗号分隔，覆盖 --arch")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--only", default=None, help="ds:fold 单 cell 自检")
    ap.add_argument("--n-eval", type=int, default=0)
    ap.add_argument("--no-f1", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sum", default=None)
    ap.add_argument("--base", default="lag1")
    a = ap.parse_args(argv)

    if a.sum:
        summarize(a.sum, base=a.base)
        return

    import torch
    torch.set_num_threads(int(_NT))
    archs = [x for x in (a.archs.split(",") if a.archs else [a.arch]) if x]
    arms = tuple(x for x in a.arms.split(",") if x)
    if a.out is None:
        a.out = os.path.join(HAR, "review", "_spec_tca_%s.jsonl" % "_".join(archs))
    if a.only:
        ds, fo = a.only.split(":")
        model, K, st = A7.get_model7(ds, "concat", int(fo), 0, int(D5.n_folds_for(ds)))[:3]
        for ar in archs:
            r = run(ds, int(fo), dict(model=model, K=int(K), y=PAR.y_of(st)),
                    arch=ar, arms=arms, n_eval=a.n_eval, want_f1=not a.no_f1)
            print(json.dumps(r)[:400])
        return

    dss = tuple(x for x in a.libs.split(",") if x)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done.add((r["ds"], r["fold"], r["arch"]))
    with open(a.out, "a", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            folds = range(nf) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
            for fo in folds:
                for ar in archs:
                    if fo >= nf or (ds, fo, ar) in done:
                        continue
                    model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                    r = run(ds, fo, dict(model=model, K=int(K), y=PAR.y_of(st)),
                            arch=ar, arms=arms, n_eval=a.n_eval,
                            want_f1=not a.no_f1)
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
    print("ALL_DONE %s" % a.out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
