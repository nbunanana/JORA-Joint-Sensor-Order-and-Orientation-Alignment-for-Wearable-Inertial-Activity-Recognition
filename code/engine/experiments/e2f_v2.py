"""E2f-v2: 修正版逐块检测。

修复：
1) ST.NPERSEG=32（20 Hz × 1.6 s）；原脚本被 rd_joint2 的 80 覆盖。
2) 尺度用正量：c_t=median_b S_inj,t,b，s_t=max(1.4826*MAD_b, 0.1*|c_t|, 1e-3)；
   z_t=(S_t-c_t)/s_t；T=max_t z_t。注入只在 T0 clean 上算一次，条件无关。
3) 记录 S_inj 与 s_t，便于审计。
条件：T0 / S90 / S180 / K。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in ("par", "fair", "review", "xdom", "deep5", "deep6", "deep7",
           "align7", "align"):
    sys.path.insert(0, os.path.join(HAR, _p))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import merge_tca as MT                     # noqa: E402
import spec_tca as ST                      # noqa: E402
import fair_lib as FL                      # noqa: E402
import par_lib as PAR                      # noqa: E402
import xdom2_lib as X2                     # noqa: E402
import g_cont as GC                        # noqa: E402
import e2c_selfcal_gen as G                # noqa: E402
from cmttta_v2 import split_idx            # noqa: E402
from pilot_p1c import PROPER               # noqa: E402
from rd_joint2 import cost_vec as rd_cost  # noqa: E402

ST.NPERSEG = 32          # 关键修复：覆盖 rd_joint2 的 80（20 Hz / T=100）

I3 = np.eye(3)


def rot_y(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rot_block(clean, t, R):
    out = np.array(clean, copy=True)
    out[:, 3 * t:3 * t + 3, :] = np.einsum(
        "ij,njt->nit", R, clean[:, 3 * t:3 * t + 3, :])
    return out


def block_scores(clean, D, Ex, mods, kinds, M, return_k=False):
    Ft = MT.build_Fs(ST.measures(clean[D], M), M, kinds)
    Rs = []
    ks = []
    for t in range(M):
        c = rd_cost(mods[t], Ft[t])
        k = int(PROPER[int(np.argmin(c[PROPER]))])
        ks.append(k)
        Rs.append(GC.refine(mods[t], Ft[t], MT.SP48[k], kinds, MT.NB))
    F2 = MT.build_Fs(ST.measures(clean[Ex], M), M, kinds)
    S = np.array([GC.cost_R(mods[t], F2[t], I3, kinds, MT.NB)
                  - GC.cost_R(mods[t], F2[t], Rs[t], kinds, MT.NB)
                  for t in range(M)])
    if return_k:
        return S, Rs, ks
    return S, Rs


def run(libs, out, B=5, angles=(90.0, 180.0), folds=None,
        want=("T0", "S90", "S180", "K")):
    rows = []
    for ds in libs:
        nf = int(MT.D5.n_folds_for(ds))
        use = folds if folds else list(range(nf))
        for fo in use:
            if fo >= nf:
                continue
            st = X2.in_domain_data(ds, fo, 0, nf)[0]
            y = PAR.y_of(st)
            cell, clean0, M, mu, sd, tb, tk = MT.cell_setup(ds, fo, "T0")
            D, Ex = split_idx(cell, ds, y[cell["ite"]])[:2]
            if len(D) < 8:
                D = Ex.copy()
            kinds = MT.kinds_of("fq")
            mods = MT.fit_models(MT.build_Fs(
                ST.measures(cell["Xref_raw"], M), M, kinds))

            # 注入尺度：只在 T0 clean 上算一次（条件无关）
            rng = np.random.default_rng(7000 + 97 * fo)
            inj = []
            for b in range(B):
                Gs = G.BIG[rng.integers(0, len(G.BIG), M)]
                s, _ = block_scores(G.inject(clean0, Gs, M), D, Ex, mods, kinds, M)
                inj.append(s)
            inj = np.array(inj)                              # (B, M)
            c = np.median(inj, axis=0)                       # (M,)
            mad = 1.4826 * np.median(np.abs(inj - c), axis=0)
            s = np.maximum.reduce([mad, 0.1 * np.abs(c), np.full(M, 1e-3)])
            mabs = np.median(np.abs(inj), axis=0)            # 正尺度（备择响应）
            floor = max(0.1 * float(np.median(mabs)), 1e-3)
            mpos = np.maximum(mabs, floor)

            conds = [("T0", clean0, -1)]
            t0 = int(fo) % int(M)
            for a in angles:
                conds.append(("S%g" % a, rot_block(clean0, t0, rot_y(a)), t0))
            rngK = np.random.default_rng(1000 + fo)
            kv_t = PROPER[rngK.integers(1, len(PROPER), M)]
            cleanK = np.empty_like(clean0)
            for t in range(M):
                cleanK[:, 3 * t:3 * t + 3, :] = np.einsum(
                    "ij,njt->nit", MT.SP48[int(kv_t[t])],
                    clean0[:, 3 * t:3 * t + 3, :])
            conds.append(("K", cleanK, -1))
            conds = [x for x in conds if x[0] in want]

            for name, clean, moved in conds:
                S, Rs = block_scores(clean, D, Ex, mods, kinds, M)
                z = (S - c) / s
                rp = S / mpos
                rows.append(dict(ds=ds, fold=int(fo), arch=name, M=int(M), moved=moved,
                                 S=[float(x) for x in S], c=[float(x) for x in c],
                                 s=[float(x) for x in s], mabs=[float(x) for x in mabs],
                                 z=[float(x) for x in z], T=float(z.max()),
                                 Rplus=[float(x) for x in rp], Tplus=float(rp.max()),
                                 argmax=int(np.argmax(z)),
                                 argmax_plus=int(np.argmax(rp)),
                                 nD=int(len(D)), nEx=int(len(Ex)), B=int(B)))
                print("[e2f2] %-18s f%d %-4s M=%d | T %+6.2f | T+ %+6.2f | argmax %d moved %d"
                      % (ds, fo, name, M, z.max(), rp.max(),
                         int(np.argmax(z)), moved), flush=True)

    json.dump(rows, open(out, "w"), indent=1)
    print("\n== E2f-v2 summary ==")
    for key in ("T", "Tplus"):
        print("-- %s --" % key)
        for a in ["T0"] + ["S%g" % x for x in angles] + ["K"]:
            r = np.array([x[key] for x in rows if x["arch"] == a])
            if len(r) == 0:
                continue
            print("%-4s n=%2d | med %+0.2f | min %+0.2f | max %+0.2f"
                  % (a, len(r), np.median(r), r.min(), r.max()))
    for a in ["S%g" % x for x in angles]:
        rr = [x for x in rows if x["arch"] == a and x["moved"] >= 0]
        hit = sum(1 for x in rr if x["argmax"] == x["moved"])
        hitp = sum(1 for x in rr if x["argmax_plus"] == x["moved"])
        print("%-4s localization z %d/%d | plus %d/%d"
              % (a, hit, len(rr), hitp, len(rr)))
    print("E2F2_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--B", type=int, default=5)
    ap.add_argument("--folds", default="")
    ap.add_argument("--archs", default="T0,S90,S180,K")
    ap.add_argument("--out", default=os.path.join(
        os.environ["JORA_EXPERIMENT_CODE"], "out_e2f2.json"))
    A = ap.parse_args()
    fl = [int(x) for x in A.folds.split(",") if x.strip()] or None
    want = tuple(x for x in A.archs.split(",") if x)
    run([x for x in A.libs.split(",") if x], A.out, A.B, folds=fl, want=want)
