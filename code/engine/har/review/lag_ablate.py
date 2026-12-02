"""lag_ablate.py -- 机制消融：增益来自时滞项的**反对称（符号敏感）**部分吗？

R1 = E[x_t x_{t+1}^T] 可分解为
  Sym  = (R1 + R1^T)/2   -> 6 维（对称，符号盲）
  Asym = (R1 - R1^T)/2   -> 3 维（轴向量/伪向量，符号敏感）
变换：Sym -> P^T Sym P；Asym -> det(P) * P^T Asym（伪向量，反射多一个 det）。

臂：m11 / m11+sym6 / m11+asym3 / m11+lag9 / m11+lag2_9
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
from lag_anchor import lag_features, fit_cost  # noqa: E402

N48 = 48
LIB5 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
        "xd_RealWorld_multi", "xd_Opportunity_multi")
TRI = P2.TRI


def lag_raw(Xraw, M, lag=1):
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    out = np.empty((n, M, 3, 3), np.float64)
    for m in range(M):
        Y = X[:, 3 * m:3 * m + 3, :]
        Y = Y - Y.mean(axis=2, keepdims=True)
        R = np.einsum("nat,nbt->nab", Y[:, :, :-lag], Y[:, :, lag:]) / max(T - lag, 1)
        sd = np.sqrt(np.maximum((Y ** 2).mean(axis=2), 1e-12))
        out[:, m] = R / np.maximum(sd[:, :, None] * sd[:, None, :], 1e-12)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def parts(R):
    S = 0.5 * (R + R.transpose(0, 2, 1))
    a = 0.5 * np.stack([R[:, 1, 2] - R[:, 2, 1],
                        R[:, 2, 0] - R[:, 0, 2],
                        R[:, 0, 1] - R[:, 1, 0]], axis=1)
    return S, a


def feat(g, C, R, mode):
    base = P2.feat_m11(g, C)
    if mode == "m11":
        return base
    S, a = parts(R)
    if mode == "sym6":
        return np.concatenate([base, S[:, TRI[0], TRI[1]]], 1)
    if mode == "asym3":
        return np.concatenate([base, a], 1)
    return np.concatenate([base, R.reshape(len(R), 9)], 1)


def tr(F, P, mode):
    if mode == "m11":
        return P2.T_m11(F, P)
    d = P2.T_m11(F[:, :11], P)
    if mode == "sym6":
        S = np.zeros((len(F), 3, 3))
        S[:, TRI[0], TRI[1]] = F[:, 11:]
        S[:, TRI[1], TRI[0]] = F[:, 11:]
        Sq = np.einsum("ji,njk,kl->nil", P, S, P)
        return np.concatenate([d, Sq[:, TRI[0], TRI[1]]], 1)
    if mode == "asym3":
        a = F[:, 11:]
        det = np.sign(np.linalg.det(P))
        aq = det * (a @ P)
        return np.concatenate([d, aq], 1)
    R = F[:, 11:].reshape(-1, 3, 3)
    Rq = np.einsum("ji,njk,kl->nil", P, R, P)
    return np.concatenate([d, Rq.reshape(-1, 9)], 1)


def fit_cost2(Fs, Ft, M, mode, cap=1200):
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
        Fcat = np.concatenate([tr(F0, P, mode) for P in D3.SP48], 0)
        n = F0.shape[0]
        for s in range(M):
            mu, Pi, ld = mods[s]
            d = Fcat - mu
            q = np.einsum("ij,jk,ik->i", d, Pi, d)
            E[t, s] = 0.5 * q.reshape(N48, n).mean(1) + ld
    return E


def run(ds, fold, sds, arch="T0", modes=("m11", "sym6", "asym3", "lag9", "lag2")):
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
    bmap = np.asarray(dec["bmap_saug"], np.int64)

    gs, Cs = P2.block_window_feats(cell["Xref_raw"], M)
    gt, Ct = P2.block_window_feats(clean[D], M)
    Rs1 = lag_raw(cell["Xref_raw"], M, 1)
    Rt1 = lag_raw(clean[D], M, 1)
    Rs2 = lag_raw(cell["Xref_raw"], M, 2)
    Rt2 = lag_raw(clean[D], M, 2)

    out = dict(ds=ds, fold=int(fold), arch=arch, M=M, split=how, arms={})
    for mode in modes:
        if mode == "lag2":
            Fs = [feat(gs[:, m], Cs[:, m], Rs2[:, m], "lag9") for m in range(M)]
            Ft = [feat(gt[:, m], Ct[:, m], Rt2[:, m], "lag9") for m in range(M)]
            mname = "lag2"
        else:
            Fs = [feat(gs[:, m], Cs[:, m], Rs1[:, m], mode) for m in range(M)]
            Ft = [feat(gt[:, m], Ct[:, m], Rt1[:, m], mode) for m in range(M)]
            mname = mode
        E = fit_cost2(Fs, Ft, M, "lag9" if mname in ("lag9", "lag2") else mname)
        ks = np.array([int(np.argmin(E[t, int(bmap[t])])) for t in range(M)])
        ok = [(int(bmap[t]) == int(tb[t])) and (int(ks[t]) == int(tk[t])) for t in range(M)]
        pred, sign, _ = pred_from(E, bmap)
        X = FL.aligned_from_observed(cell, "recover", "A",
                                     CF.dec_with(dec, pred, sign, bmap))[Ex]
        out["arms"][mname] = dict(
            f48=float(np.mean(ok)),
            f1=float(FL._f1(sds["model"], X, yE, int(sds["K"]))))
    print("[abl] %-22s f%d %s M=%d | " % (ds, fold, arch, M) +
          " ".join("%s %.3f" % (k, v["f48"]) for k, v in out["arms"].items()),
          flush=True)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--arch", default="T0")
    ap.add_argument("--modes", default="m11,sym6,asym3,lag9,lag2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = os.path.join(HAR, "review", "_lagabl_%s.jsonl" % a.arch)
    import torch
    torch.set_num_threads(1)
    dss = tuple(x for x in a.libs.split(",") if x)
    with open(a.out, "a", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            folds = range(nf) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
            for fo in folds:
                if fo >= nf:
                    continue
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                r = run(ds, fo, dict(model=model, K=int(K), y=PAR.y_of(st)),
                        arch=a.arch, modes=tuple(x for x in a.modes.split(",") if x))
                fh.write(json.dumps(r) + "\n")
                fh.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
