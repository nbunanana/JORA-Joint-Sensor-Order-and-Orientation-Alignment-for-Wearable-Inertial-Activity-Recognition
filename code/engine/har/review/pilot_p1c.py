"""pilot_p1c.py -- 块序估计器对比（min / lse(β=n) / 24-restricted）+ 连续终点。

选择用 H1，评估用不相交的 H2。
变体：
  min     : A[t,s] = min_k E[t,s,k]
  lse     : A[t,s] = -logsumexp(-n·E[t,s,:]) / n     （正确的尺度）
  min24   : min over 24 proper
  lse24   : lse(β=n) over 24 proper
另报连续终点：期望测地误差 E[d(k, k*)]，后验 p(k) ∝ exp(-n·E)。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _name in sorted(os.listdir(HAR)):
    _d = os.path.join(HAR, _name)
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)
if HAR not in sys.path:
    sys.path.insert(0, HAR)

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import merge_tca as MT                    # noqa: E402
import spec_tca as ST                     # noqa: E402
from cmttta_v2 import split_idx           # noqa: E402

PROPER = np.flatnonzero(MT.SP48_DET == 1)


def geo_table():
    S = MT.SP48
    D = np.zeros((48, 48))
    for i in range(48):
        R = S[i]
        for j in range(48):
            c = (np.trace(R.T @ S[j]) - 1.0) / 2.0
            D[i, j] = np.degrees(np.arccos(np.clip(c, -1, 1)))
    return D


GEO = geo_table()


def cost(ref_raw, tgt_raw, M, arm="fq"):
    ms, mt = ST.measures(ref_raw, M), ST.measures(tgt_raw, M)
    kinds = MT.kinds_of(arm)
    return ST.cost_tensor(MT.build_Fs(ms, M, kinds),
                          MT.build_Fs(mt, M, kinds), M, kinds, MT.NB)


def lse(A, beta):
    m = A.min(axis=2, keepdims=True)
    return m[:, :, 0] - np.log(np.exp(-beta * (A - m)).sum(axis=2)) / beta


def setup_arch(ds, fold, arch):
    """T0–T6/G*：走 cell_setup；S<seed>：随机 48 元；P<seed>：随机 24 元(proper)。"""
    if not (arch[:1] in ("S", "P") and arch[1:].isdigit()):
        return MT.cell_setup(ds, fold, arch)
    seed = int(arch[1:])
    cell = MT.FL.make_cell(ds, int(fold), perm_seed=1, level="signed")
    M = int(cell["M"])
    mu, sd = cell["mu"], cell["sd"]
    clean0 = (np.asarray(cell["Z_O"]) * sd[None, :, None]
              + mu[None, :, None]).astype(np.float32)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    if M > 1 and np.array_equal(perm, np.arange(M)):
        perm = np.roll(perm, 1)
    if arch[0] == "S":
        kv = rng.integers(0, 48, M)
    else:
        kv = PROPER[rng.integers(0, len(PROPER), M)]
    P = MT.perm_P(perm, M)
    clean = MT.R_DAI.corrupt(clean0, P, kv, M)
    cell["X_obs_raw"] = clean
    cell["Z_L"] = MT.FL._std(clean, mu, sd)
    tb = np.array([int(P[3 * t]) // 3 for t in range(M)], np.int64)
    tk = np.array([int(x) for x in kv], np.int64)
    return cell, clean, M, mu, sd, tb, tk


def run_cell(ds, fold, arch, y, noqap=False, arm="fq"):
    import crosslag as XG
    cell, clean, M, mu, sd, tb, tk = setup_arch(ds, fold, arch)
    D, Ex = split_idx(cell, ds, y[cell["ite"]])[:2]
    if len(D) < 8:
        D = Ex.copy()
    H1, H2 = Ex[0::2], Ex[1::2]
    if len(H1) < 6 or len(H2) < 6:
        H1 = H2 = Ex
    nwin = max(len(H1), 1)

    E1 = cost(cell["Xref_raw"], clean[H1], M, arm)
    E2 = cost(cell["Xref_raw"], clean[H2], M, arm)

    cands = {
        "min": E1.min(axis=2),
        "lse": lse(E1, nwin),
        "min24": E1[:, :, PROPER].min(axis=2),
        "lse24": lse(E1[:, :, PROPER], nwin),
    }
    # ---- 与跨块 J 的联合（QAP 枚举）
    bms = {}
    for k, C in cands.items():
        bms[k] = XG.solve_order(C)
    if not noqap:
        Blk1 = MT.fgw_blk(cell["Xref_raw"], clean[H1], mu, sd, M)
        zf = MT.zs(Blk1)
        Dt1 = MT.desc_sv1(clean[H1], M)
        Ds = MT.desc_sv1(cell["Xref_raw"], M)
        qs = XG.all_perms(M)
        ar = np.arange(M)
        Jt = XG.qap_J(XG.dist_tensor(Ds, Dt1, M), qs, M)
        Ft = zf[ar[None, :], qs].sum(1)
        zJ = (Jt - Jt.mean()) / (Jt.std() + 1e-12)
        zF = (Ft - Ft.mean()) / (Ft.std() + 1e-12)

        def qap_with(A):
            Am = np.array([A[ar, q].sum() for q in qs])
            return qs[int(np.argmin(zJ + 0.1 * zF
                                    + (Am - Am.mean()) / (Am.std() + 1e-12)))]

        bms["ja"] = qap_with(cands["min"])
        bms["ja24"] = qap_with(cands["min24"])

    out = {}
    E2_24 = np.full_like(E2, np.inf)
    E2_24[:, :, PROPER] = E2[:, :, PROPER]
    for k, bm in bms.items():
        r = MT.ev_arm(E2, bm, tb, tk, M)
        # 连续终点：后验期望测地误差（k 一律在 48 元上解码）
        Pk = np.exp(-nwin * (E2 - E2.min(axis=2, keepdims=True)))
        Pk /= Pk.sum(axis=2, keepdims=True)
        err = 0.0
        for t in range(M):
            p = Pk[t, int(bm[t])]
            err += float((p * GEO[:, int(tk[t])]).sum())
        r["exp_geo"] = err / M
        r["bmap"] = [int(x) for x in bm]
        out[k] = r
        # 同块序、块内只在 24 元上解码
        r24 = MT.ev_arm(E2_24, bm, tb, tk, M)
        Pk24 = np.exp(-nwin * (E2_24 - E2_24.min(axis=2, keepdims=True)))
        Pk24 = np.where(np.isfinite(Pk24), Pk24, 0.0)
        Pk24 /= np.maximum(Pk24.sum(axis=2, keepdims=True), 1e-12)
        e24 = 0.0
        for t in range(M):
            p = Pk24[t, int(bm[t])]
            e24 += float((p * GEO[:, int(tk[t])]).sum())
        r24["exp_geo"] = e24 / M
        r24["bmap"] = [int(x) for x in bm]
        out[k + "d"] = r24
    print("[p1c] %-20s f%d %-3s | min %.3f min24 %.3f mind %.3f min24d %.3f"
          " | ja %.3f ja24d %.3f | geo min %.1f min24d %.1f"
          % (ds, fold, arch, out["min"]["f48"], out["min24"]["f48"],
             out["mind"]["f48"], out["min24d"]["f48"],
             out.get("ja", {}).get("f48", float("nan")),
             out["ja24d"]["f48"] if "ja24d" in out else float("nan"),
             out["min"]["exp_geo"], out["min24d"]["exp_geo"]), flush=True)
    return dict(ds=ds, fold=int(fold), arch=arch, M=M, **out)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--folds", default="all")
    ap.add_argument("--archs", default="T0,T5")
    ap.add_argument("--noqap", action="store_true", help="跳过 J/F 联合 QAP 臂")
    ap.add_argument("--arm", default="fq", help="特征组（fq/lag1/lag2/lag12/m11/fqPv…）")
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_p1c.jsonl"))
    a = ap.parse_args(argv)
    with open(a.out, "a", encoding="utf-8") as fh:
        for ds in [x for x in a.libs.split(",") if x]:
            nf = int(MT.D5.n_folds_for(ds))
            y = MT.PAR.y_of(MT.XL.load(ds))
            folds = range(nf) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
            for fo in folds:
                if fo >= nf:
                    continue
                for ar in [x for x in a.archs.split(",") if x]:
                    r = run_cell(ds, fo, ar, y, noqap=bool(a.noqap), arm=a.arm)
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
    print("P1C_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
