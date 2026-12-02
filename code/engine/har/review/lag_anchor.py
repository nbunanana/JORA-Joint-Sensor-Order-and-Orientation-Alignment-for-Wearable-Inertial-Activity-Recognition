"""lag_anchor.py -- 方法候选：**时滞互协方差**作为定向锚（专攻符号）。

动机：协方差 C 是对称的，对"单轴符号翻转"完全盲；而
    R1 = E[x_t x_{t+1}^T]
在轴置换下协变 R1 -> P R1 P^T，且**非对称**，其非对角项在符号翻转时变号。
这是 REFIT（只用边缘矩）没有用到的信息。

特征：
  m11      : 现行 11 维（unit g, log|g|, logtr C, vech shape C）
  m11+lag  : 11 + 9（逐轴标准化后的 R1 全矩阵）
  lag      : 9 维
模型：每块单高斯（源域），逐窗马氏 + 0.5 logdet；块序用图匹配（隔离块内）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in ("par", "fair", "review", "xdom", "deep5", "deep7", "align7"):
    sys.path.insert(0, os.path.join(HAR, _p))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import fair_lib as FL                       # noqa: E402
import deep3_lib as D3                      # noqa: E402
import deep5_lib as D5                      # noqa: E402
import align7_lib as A7                     # noqa: E402
import par_lib as PAR                       # noqa: E402
import cmttta_probe2 as P2                  # noqa: E402
import cmttta_full as CF                    # noqa: E402
from cmttta_v2 import split_idx, pred_from  # noqa: E402
from ext_baselines import sub               # noqa: E402

N48 = 48
LIB5 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
        "xd_RealWorld_multi", "xd_Opportunity_multi")


def lag_features(Xraw, M):
    """(n,C,T) -> (n,M,9) 逐轴标准化的 lag-1 互协方差。"""
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    out = np.empty((n, M, 9), np.float64)
    for m in range(M):
        Y = X[:, 3 * m:3 * m + 3, :]
        Y = Y - Y.mean(axis=2, keepdims=True)
        R = np.einsum("nat,nbt->nab", Y[:, :, :-1], Y[:, :, 1:]) / max(T - 1, 1)
        sd = np.sqrt(np.maximum((Y ** 2).mean(axis=2), 1e-12))     # (n,3)
        den = sd[:, :, None] * sd[:, None, :]
        out[:, m] = (R / np.maximum(den, 1e-12)).reshape(n, 9)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def feats(g, C, L, mode):
    base = P2.feat_m11(g, C)
    if mode == "m11":
        return base
    if mode == "lag":
        return L
    return np.concatenate([base, L], axis=1)


def transform(F, P, mode):
    if mode == "m11":
        return P2.T_m11(F, P)
    if mode == "lag":
        # 与 T_m11 同约定：信号被 P^T 作用 => R1 -> P^T R1 P
        R = np.asarray(F).reshape(-1, 3, 3)
        Rt = np.einsum("ji,njk,kl->nil", P, R, P)
        return Rt.reshape(-1, 9)
    d = P2.T_m11(F[:, :11], P)
    R = np.asarray(F[:, 11:]).reshape(-1, 3, 3)
    Rt = np.einsum("ji,njk,kl->nil", P, R, P)
    return np.concatenate([d, Rt.reshape(-1, 9)], axis=1)


def fit_cost(Fs, Ft, M, mode, cap=1200):
    """每块单高斯 -> E[t,s,k]。Fs/Ft: list of (n,d) per block."""
    dd = Fs[0].shape[1]
    E = np.empty((M, M, N48))
    mods = []
    for s in range(M):
        F = sub(Fs[s], cap)
        mu = F.mean(0)
        Sg = np.cov(F.T)
        jit = 1e-6 * max(float(np.trace(Sg)) / dd, 1e-12)
        Sg = Sg + jit * np.eye(dd)
        sgn, ld = np.linalg.slogdet(Sg)
        if not np.isfinite(ld) or sgn <= 0:
            raise ValueError("singular source covariance (constant block?)")
        mods.append((mu, np.linalg.inv(Sg), 0.5 * float(ld)))
    for t in range(M):
        F0 = Ft[t]
        Fcat = np.concatenate([transform(F0, P, mode) for P in D3.SP48], 0)
        n = F0.shape[0]
        for s in range(M):
            mu, Pi, ld = mods[s]
            d = Fcat - mu
            q = np.einsum("ij,jk,ik->i", d, Pi, d)
            E[t, s] = 0.5 * q.reshape(N48, n).mean(1) + ld
    return E


def k_of(Pmat):
    for k in range(48):
        if np.allclose(D3.SP48[k], Pmat):
            return k
    raise ValueError("not in SP48")


def run(ds, fold, sds, arch="T0", modes=("m11", "m11+lag", "lag")):
    import r_dai as R
    cell = FL.make_cell(ds, int(fold), perm_seed=1, level="signed")
    M = int(cell["M"])
    mu, sd = cell["mu"], cell["sd"]
    clean0 = (np.asarray(cell["Z_O"]) * sd[None, :, None] + mu[None, :, None]).astype(np.float32)
    P, kinj = R.make_arch(arch, M, fold)
    clean = R.corrupt(clean0, P, kinj, M) if arch != "T0" else clean0
    true_bmap = np.array([int(P[3 * t]) // 3 for t in range(M)], np.int64)
    # 代价张量的约定：T_m11 作用 P^T，故 argmin P 就是"源->目标"的前向变换 kinj
    true_k = np.array([int(kinj[t]) for t in range(M)], np.int64)
    cell["X_obs_raw"] = clean
    cell["Z_L"] = FL._std(clean, mu, sd)
    D, Ex, how = split_idx(cell, ds, sds["y"][cell["ite"]])
    sub = dict(cell)
    sub["X_obs_raw"] = clean[D]
    sub["Z_L"] = cell["Z_L"][D]
    yE = sds["y"][cell["ite"]][Ex]
    dec = FL.decode_cell(sub, with_full=False)
    bmap = np.asarray(dec["bmap_saug"], np.int64)

    gs, Cs = P2.block_window_feats(cell["Xref_raw"], M)
    gt, Ct = P2.block_window_feats(clean[D], M)
    Ls = lag_features(cell["Xref_raw"], M)
    Lt = lag_features(clean[D], M)

    out = dict(ds=ds, fold=int(fold), arch=arch, M=M, split=how,
               true_bmap=[int(x) for x in true_bmap],
               true_k=[int(x) for x in true_k], arms={})
    for mode in modes:
        Fs = [feats(gs[:, m], Cs[:, m], Ls[:, m], mode) for m in range(M)]
        Ft = [feats(gt[:, m], Ct[:, m], Lt[:, m], mode) for m in range(M)]
        E = fit_cost(Fs, Ft, M, mode)
        ks = np.array([int(np.argmin(E[t, int(bmap[t])])) for t in range(M)])
        ok = [(int(bmap[t]) == int(true_bmap[t])) and (int(ks[t]) == int(true_k[t]))
              for t in range(M)]
        ax = [(int(bmap[t]) == int(true_bmap[t])) and
              (tuple(D3.SP48_CLASS[ks[t]]) == tuple(D3.SP48_CLASS[true_k[t]]))
              for t in range(M)]
        pred, sign, _ = pred_from(E, bmap)
        X = FL.aligned_from_observed(cell, "recover", "A",
                                     CF.dec_with(dec, pred, sign, bmap))[Ex]
        out["arms"][mode] = dict(
            f48=float(np.mean(ok)), axis=float(np.mean(ax)),
            f1=float(FL._f1(sds["model"], X, yE, int(sds["K"]))),
            kvec=[int(k) for k in ks])
    print("[lag] %-22s f%d %s M=%d %s | m11 %.3f +lag %.3f lag %.3f"
          % (ds, fold, arch, M, how, out["arms"]["m11"]["f48"],
             out["arms"]["m11+lag"]["f48"], out["arms"]["lag"]["f48"]), flush=True)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--arch", default="T0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = os.path.join(HAR, "review", "_lag_%s.jsonl" % a.arch)
    import torch
    torch.set_num_threads(int(os.environ.get("NT", "1")))
    dss = tuple(x for x in a.libs.split(",") if x)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done.add((r["ds"], r["fold"], r.get("arch", "T0")))
    with open(a.out, "a", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            folds = range(nf) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
            for fo in folds:
                if fo >= nf or (ds, fo, a.arch) in done:
                    continue
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                r = run(ds, fo, dict(model=model, K=int(K), y=PAR.y_of(st)), arch=a.arch)
                fh.write(json.dumps(r) + "\n")
                fh.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
