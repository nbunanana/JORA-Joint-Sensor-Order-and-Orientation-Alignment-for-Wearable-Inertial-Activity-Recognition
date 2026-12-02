"""pilot_cont.py -- 连续安装偏移 δ 的轮廓似然。

对每个块，用 Nelder-Mead 在 SO(3) 上优化 δ（轴角 3 参数）：
  c_prof(k) = min_δ  cost(Rδ · SP48[k])
检验：(a) 失败块是否存在显著的连续偏移（说明“真值=恒等”的标签与数据不符）；
      (b) 轮廓化之后，真值与胜者谁更优（即连续 nuisance 能否改变离散判决）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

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
from pilot_p1c import setup_arch, PROPER  # noqa: E402

KINDS = MT.kinds_of("fq")
NB = MT.NB


def expm_so3(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    u = v / th
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def ang_of(v):
    return float(np.degrees(np.linalg.norm(v)))


def cell_mods(cell, M):
    ms = ST.measures(cell["Xref_raw"], M)
    return MT.fit_models(MT.build_Fs(ms, M, KINDS))


def cfun(mod, Ft, P, n=None):
    Fc = ST.tr_feat(Ft, P, KINDS, NB)
    mu, Pinv, ld = mod
    d = Fc - mu
    q = np.einsum("ij,jk,ik->i", d, Pinv, d)
    if n:
        q = q[np.unique(np.linspace(0, len(q) - 1, n).astype(int))]
    return float(0.5 * q.mean() + ld)


def prof(mod, Ft, P0, n=None, maxdeg=60.0):
    f = lambda v: cfun(mod, Ft, expm_so3(v) @ P0, n)
    best = (f(np.zeros(3)), np.zeros(3))
    for start in ([0, 0, 0], [0.3, 0, 0], [-0.3, 0, 0], [0, 0.3, 0], [0, -0.3, 0],
                  [0, 0, 0.3], [0, 0, -0.3]):
        r = minimize(f, np.array(start, float), method="Nelder-Mead",
                     options=dict(maxiter=300, xatol=1e-3, fatol=1e-4))
        v = r.x
        if ang_of(v) > maxdeg:
            v = v * (maxdeg / ang_of(v))
        val = f(v)
        if val < best[0]:
            best = (val, v)
    return best


def run_cell(ds, fold, arch, y, ncap=400):
    cell, clean, M, mu, sd, tb, tk = setup_arch(ds, fold, arch)
    Dtr, Ex = split_idx(cell, ds, y[cell["ite"]])[:2]
    H1, H2 = Ex[0::2], Ex[1::2]
    if len(H1) < 6 or len(H2) < 6:
        H1 = H2 = Ex
    mods = cell_mods(cell, M)
    F1 = MT.build_Fs(ST.measures(clean[H1], M), M, KINDS)
    E1 = np.zeros((M, M, 48))
    for t in range(M):
        for s in range(M):
            E1[t, s] = [cfun(mods[s], F1[t], P, ncap) for P in MT.SP48]
    import crosslag as XG
    bm = XG.solve_order(E1[:, :, PROPER].min(axis=2))
    rows = []
    for t in range(M):
        s = int(bm[t])
        c = E1[t, s][PROPER]
        kbest = int(PROPER[int(np.argmin(c))])
        ctrue = float(E1[t, s, int(tk[t])])
        cwin = float(E1[t, s, kbest])
        # 轮廓化：真值 vs 胜者
        pt, vt = prof(mods[s], F1[t], MT.SP48[int(tk[t])], ncap)
        pw, vw = prof(mods[s], F1[t], MT.SP48[kbest], ncap)
        rows.append(dict(t=t, s=s, true=int(tk[t]), win=kbest, ok=bool(kbest == int(tk[t])),
                         c_true=ctrue, c_win=cwin,
                         p_true=pt, p_win=pw,
                         off_true_deg=ang_of(vt), off_win_deg=ang_of(vw),
                         flip=bool(pt < pw)))
    n_ok = sum(r["ok"] for r in rows)
    n_flip = sum(r["flip"] and not r["ok"] for r in rows)
    print("[cont] %-20s f%d %-3s | acc %.2f | 失败块数 %d，其中轮廓化后真值胜出 %d | "
          "off_deg(true)=%s"
          % (ds, fold, arch, n_ok / M, M - n_ok, n_flip,
             [round(r["off_true_deg"], 1) for r in rows]), flush=True)
    return dict(ds=ds, fold=int(fold), arch=arch, M=M, blocks=rows)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--archs", default="T0")
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_cont.jsonl"))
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
    print("CONT_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
