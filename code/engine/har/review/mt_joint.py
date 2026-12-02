"""mt_joint.py -- 5 库同协议：随机置换 + 随机 proper 旋转下的联合对齐。

与 REALDISP 实验同一组对照（refit / fp / alt / joint / oracle），
但目标是合成破坏（k 为 proper、π 为随机置换），评估 full48 与 order。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _n in sorted(os.listdir(HAR)):
    _d = os.path.join(HAR, _n)
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import merge_tca as MT                    # noqa: E402
import spec_tca as ST                     # noqa: E402
from cmttta_v2 import split_idx           # noqa: E402
from pilot_p1c import PROPER              # noqa: E402
import zlib                               # noqa: E402


def make_arch(ds, fold, arch):
    """与 setup_arch 同构，但种子按 (ds, fold, arch) 派生，避免 36 个 cell 共用同一置换。"""
    seed = zlib.crc32(("%s|%d|%s" % (ds, fold, arch)).encode()) % 1000003
    cell = MT.FL.make_cell(ds, int(fold), perm_seed=1, level="signed")
    M = int(cell["M"])
    mu, sd = cell["mu"], cell["sd"]
    clean0 = (np.asarray(cell["Z_O"]) * sd[None, :, None]
              + mu[None, :, None]).astype(np.float32)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    if M > 1 and np.array_equal(perm, np.arange(M)):
        perm = np.roll(perm, 1)
    kv = PROPER[rng.integers(0, len(PROPER), M)]
    P = MT.perm_P(perm, M)
    clean = MT.R_DAI.corrupt(clean0, P, kv, M)
    cell["X_obs_raw"] = clean
    cell["Z_L"] = MT.FL._std(clean, mu, sd)
    tb = np.array([int(P[3 * t]) // 3 for t in range(M)], np.int64)
    tk = np.array([int(x) for x in kv], np.int64)
    return cell, clean, M, mu, sd, tb, tk


def cost(Xref, X, M, arm="fq"):
    """与 pilot_p1c.cost 完全一致（直接调 ST.cost_tensor，不做本地重写）。"""
    ms, mt = ST.measures(Xref, M), ST.measures(X, M)
    kinds = MT.kinds_of(arm)
    return ST.cost_tensor(MT.build_Fs(ms, M, kinds),
                          MT.build_Fs(mt, M, kinds), M, kinds, MT.NB)


def env_profile(X, M):
    X = np.asarray(X, np.float64)
    n, C, T = X.shape
    Z = X - X.mean(2, keepdims=True)
    Z = Z.reshape(n, M, 3, T)
    env = np.sqrt((Z ** 2).mean(axis=(2, 3)))
    sd = env.std(0) + 1e-12
    Ec = (env - env.mean(0)) / sd
    return (Ec.T @ Ec) / max(n, 1)


def eval_arm(E2, bm, tb, tk, M):
    E24 = np.full_like(E2, np.inf)
    E24[:, :, PROPER] = E2[:, :, PROPER]
    ks = np.array([int(np.argmin(E24[t, int(bm[t])])) for t in range(M)])
    ok = np.array([(int(bm[t]) == int(tb[t])) and (int(ks[t]) == int(tk[t]))
                   for t in range(M)])
    return dict(f48=float(ok.mean()),
                order=float(np.mean([int(bm[t]) == int(tb[t]) for t in range(M)])),
                exact=float(np.all([int(bm[t]) == int(tb[t]) for t in range(M)])))


def run_cell(ds, fold, arch, y):
    import crosslag as XG
    cell, clean, M, mu, sd, tb, tk = make_arch(ds, fold, arch)
    D, Ex = split_idx(cell, ds, y[cell["ite"]])[:2]
    # store 的 stride=50、T=100 ⇒ 相邻窗重叠 50%。先按 2 抽稀成互不重叠，
    # 再奇偶切，保证 H1/H2 之间最小间隔 100 样本。
    Es = Ex[::2]
    H1, H2 = Es[0::2], Es[1::2]
    if len(H1) < 6 or len(H2) < 6:
        H1 = H2 = Es
    E1 = cost(cell["Xref_raw"], clean[H1], M)
    E2 = cost(cell["Xref_raw"], clean[H2], M)
    A = E1[:, :, PROPER].min(axis=2)

    bm_j = XG.solve_order(A)
    bm_o = np.asarray(tb, np.int64)
    bm_r = np.arange(M)
    # fp：安装无关的能量包络指纹
    Pt = env_profile(clean[H1], M)
    Ps = env_profile(cell["Xref_raw"], M)
    Efp = ((Pt[:, None, :] - Ps[None, :, :]) ** 2).sum(-1)
    bm_f = XG.solve_order(Efp)
    # alt：从 fp 初始化交替
    bm_a = bm_f.copy()
    for _ in range(6):
        kv = np.array([int(PROPER[int(np.argmin(
            E1[t, int(bm_a[t])][PROPER]))]) for t in range(M)])
        Ea = np.array([[E1[t, s][int(kv[t])] for s in range(M)] for t in range(M)])
        bn = XG.solve_order(Ea)
        if np.array_equal(bn, bm_a):
            break
        bm_a = bn

    out = dict(ds=ds, fold=int(fold), arch=arch, M=M)
    out["refit"] = eval_arm(E2, bm_r, tb, tk, M)
    out["fp"] = eval_arm(E2, bm_f, tb, tk, M)
    out["alt"] = eval_arm(E2, bm_a, tb, tk, M)
    out["joint"] = eval_arm(E2, bm_j, tb, tk, M)
    out["oracle"] = eval_arm(E2, bm_o, tb, tk, M)
    print("[mtj] %-20s f%d %-3s | refit %.3f fp %.3f alt %.3f joint %.3f oracle %.3f"
          " | ord refit %.2f fp %.2f alt %.2f joint %.2f"
          % (ds, fold, arch, out["refit"]["f48"], out["fp"]["f48"], out["alt"]["f48"],
             out["joint"]["f48"], out["oracle"]["f48"],
             out["refit"]["order"], out["fp"]["order"], out["alt"]["order"],
             out["joint"]["order"]), flush=True)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--archs", default="P0,P1")
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_mtj.jsonl"))
    a = ap.parse_args(argv)
    with open(a.out, "a", encoding="utf-8") as fh:
        for ds in [x for x in a.libs.split(",") if x]:
            nf = int(MT.D5.n_folds_for(ds))
            y = MT.PAR.y_of(MT.XL.load(ds))
            for fo in (range(nf) if a.folds == "all"
                       else [int(x) for x in a.folds.split(",")]):
                if fo >= nf:
                    continue
                for ar in [x for x in a.archs.split(",") if x]:
                    r = run_cell(ds, fo, ar, y)
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
    print("MTJ_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
