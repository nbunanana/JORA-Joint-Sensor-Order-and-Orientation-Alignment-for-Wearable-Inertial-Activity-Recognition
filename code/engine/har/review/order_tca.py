"""order_tca.py -- Order-TCA：用块级时滞指纹修块序（当前最大瓶颈）。

现状：块序来自 FGW 图匹配（`bmap_saug`），TCA 只改块内。
审查估计：T0 剩余误差 45.5%、T5 73.8% 来自块序；完美块序可到 0.895/0.915。

做法：
  1. 块级 FGW 代价 Blk_fgw（与 D3.block_map 同口径：块对内的最优 3x3 指派）
  2. 块级时滞指纹 d_m（R1 奇异值、反对称比、迹、C0 特征值、R2 迹）
  3. 融合 B = z(Blk_fgw) + λ z(B_lag)，Hungarian 得 bmap
  4. 块内仍用 TCA（m11+lag1）argmin
  5. λ 网格全报；源域选择留待下一步（先看曲线上限）

落盘：每个 (ds,fold,arch,lam) 一行，含 bmap/true_bmap/kvec/true_k。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in ("par", "fair", "review", "xdom", "deep5", "deep6", "deep7", "align7", "align"):
    sys.path.insert(0, os.path.join(HAR, _p))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import fair_lib as FL                       # noqa: E402
import deep3_lib as D3                      # noqa: E402
import deep5_lib as D5                      # noqa: E402
import deep7_lib as D7                      # noqa: E402
import align7_lib as A7                     # noqa: E402
import align_lib as A                       # noqa: E402
import par_lib as PAR                       # noqa: E402
import cmttta_probe2 as P2                  # noqa: E402
import cmttta_full as CF                    # noqa: E402
from cmttta_v2 import split_idx, pred_from  # noqa: E402
from ext_baselines import sub               # noqa: E402
from lag_anchor import lag_features, feats, fit_cost  # noqa: E402

N48 = 48
LIB5 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
        "xd_RealWorld_multi", "xd_Opportunity_multi")
LAMS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)


def fgw_block_cost(base, M):
    """与 D3.block_map 同口径：块对内最优 3x3 指派代价。"""
    cost = np.asarray(base, float)
    Blk = np.empty((M, M))
    for t in range(M):
        for s in range(M):
            sub = cost[3 * t:3 * t + 3, 3 * s:3 * s + 3]
            r, c = A._hung3(sub)
            Blk[t, s] = float(sub[r, c].sum())
    return Blk


def block_desc(Xraw, M):
    """每块 9 维时滞指纹（对窗口取均值）。"""
    R1 = lag_features(Xraw, M)                      # (n,M,9) 已按 sd 标准化
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    out = np.empty((M, 9), np.float64)
    for m in range(M):
        R = np.asarray(R1[:, m]).reshape(n, 3, 3)
        Rm = R.mean(0)
        sv = np.linalg.svd(Rm, compute_uv=False)
        asym = np.linalg.norm(Rm - Rm.T) / (np.linalg.norm(Rm) + 1e-12)
        tr = np.trace(Rm) / (np.linalg.norm(Rm) + 1e-12)
        Y = X[:, 3 * m:3 * m + 3, :]
        Y = Y - Y.mean(2, keepdims=True)
        Cm = np.einsum("nat,nbt->ab", Y, Y) / (n * T)
        ev = np.linalg.eigvalsh(Cm)[::-1]
        ev = ev / (ev.sum() + 1e-12)
        # R2 的迹（第二个时滞）
        R2 = np.einsum("nat,nbt->ab", Y[:, :, :-2], Y[:, :, 2:]) / (n * (T - 2))
        tr2 = np.trace(R2) / (np.linalg.norm(R) + 1e-12)
        out[m] = np.concatenate([sv, [asym, tr], ev, [tr2]])
    return np.nan_to_num(out)


def run(ds, fold, sds, arch="T0", lams=LAMS):
    import r_dai as R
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
    bmap_fgw = np.asarray(dec["bmap_saug"], np.int64)

    # FGW 块代价（复算 base_saug）
    Xref_std = FL._std(cell["Xref_raw"], mu, sd)
    Rf = D5.feats(Xref_std)
    Qf = D5.feats(cell["Z_L"][D])
    base_saug = D7.base_costs_saug(Qf, Rf)[0]
    Blk = fgw_block_cost(base_saug, M)
    del Rf, Qf, base_saug

    # 时滞块指纹
    ds_s = block_desc(cell["Xref_raw"], M)
    ds_t = block_desc(clean[D], M)
    scale = ds_s.std(0) + 1e-8
    B_lag = ((ds_t[:, None, :] - ds_s[None, :, :]) / scale) ** 2
    B_lag = B_lag.sum(-1)

    z = lambda X: (X - X.mean()) / (X.std() + 1e-12)
    Bf, Bl = z(Blk), z(B_lag)

    # 块内 TCA（预注册 lag1）
    gs, Cs = P2.block_window_feats(cell["Xref_raw"], M)
    gt, Ct = P2.block_window_feats(clean[D], M)
    Ls = lag_features(cell["Xref_raw"], M)
    Lt = lag_features(clean[D], M)
    Fs = [feats(gs[:, m], Cs[:, m], Ls[:, m], "m11+lag") for m in range(M)]
    Ft = [feats(gt[:, m], Ct[:, m], Lt[:, m], "m11+lag") for m in range(M)]
    E = fit_cost(Fs, Ft, M, "m11+lag")

    rows = []
    for lam in lams:
        B = Bf + lam * Bl
        bmap = CF.solve_order(B)[0]
        ks = np.array([int(np.argmin(E[t, int(bmap[t])])) for t in range(M)])
        ok = [(int(bmap[t]) == int(tb[t])) and (int(ks[t]) == int(tk[t])) for t in range(M)]
        ordok = [int(bmap[t]) == int(tb[t]) for t in range(M)]
        pred, sign, _ = pred_from(E, bmap)
        X = FL.aligned_from_observed(cell, "recover", "A",
                                     CF.dec_with(dec, pred, sign, bmap))[Ex]
        rows.append(dict(ds=ds, fold=int(fold), arch=arch, M=M, split=how, lam=float(lam),
                         f48=float(np.mean(ok)), order=float(np.mean(ordok)),
                         f1=float(FL._f1(sds["model"], X, yE, int(sds["K"]))),
                         bmap=[int(x) for x in bmap], true_bmap=[int(x) for x in tb],
                         kvec=[int(x) for x in ks], true_k=[int(x) for x in tk]))
    print("[ord] %-22s f%d %s M=%d | " % (ds, fold, arch, M) +
          " ".join("λ%.1f %.3f/%.3f" % (r["lam"], r["f48"], r["order"]) for r in rows),
          flush=True)
    return rows


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--arch", default="T0")
    ap.add_argument("--lams", default=",".join(str(x) for x in LAMS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = os.path.join(HAR, "review", "_ordertca_%s.jsonl" % a.arch)
    lams = tuple(float(x) for x in a.lams.split(","))
    import torch
    torch.set_num_threads(1)
    with open(a.out, "a", encoding="utf-8") as fh:
        for ds in (x for x in a.libs.split(",") if x):
            nf = int(D5.n_folds_for(ds))
            folds = range(nf) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
            for fo in folds:
                if fo >= nf:
                    continue
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                for r in run(ds, fo, dict(model=model, K=int(K), y=PAR.y_of(st)),
                             arch=a.arch, lams=lams):
                    fh.write(json.dumps(r) + "\n")
                fh.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
