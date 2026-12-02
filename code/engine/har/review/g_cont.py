"""g_cont.py -- 连续精化在 5 库上的验证（orientation-only cells）。

与 rd_joint_cont.py 同算法，但数据换成 5 库的 cell：
  T0/G3/G4：真值 k = 恒等（不该动）
  K：每块随机 non-identity proper 旋转（该动）
臂：none / disc（离散 24 元）/ cont（离散 + SO(3) 细化）。
估计与细化都在 H1（D），评估在 H2（Ex）。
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
from cmttta_v2 import split_idx            # noqa: E402
from pilot_p1c import PROPER               # noqa: E402
from pilot_cont import expm_so3, ang_of    # noqa: E402
from rd_joint2 import cost_vec as rd_cost  # noqa: E402
from scipy.optimize import minimize        # noqa: E402

DIR = os.path.join(HAR, "review")
# 5 库是 20 Hz / T=100：nperseg 必须是 32（0.625–3.75 Hz）。
# 历史表（final.md 的 g_cont 行）是在 80 下跑的，与 e2f_* 不可比，已作废。
ST.NPERSEG = 32


def cost_R(mod, F, R, KINDS, NB):
    Z = ST.tr_feat(F, R, KINDS, NB) - mod[0]
    q = np.einsum("ij,jk,ik->i", Z, mod[1], Z)
    return float(0.5 * q.mean() + mod[2])


def refine(mod, F, R0, KINDS, NB, maxiter=120):
    def f(v):
        return cost_R(mod, F, expm_so3(v) @ R0, KINDS, NB)
    r = minimize(f, np.zeros(3), method="Nelder-Mead",
                 options=dict(maxiter=maxiter, xatol=1e-2, fatol=1e-4))
    v = r.x
    a = ang_of(v)
    if a > 60:
        v = v * (60.0 / a)
    return expm_so3(v) @ R0


def apply_R(X, Rs):
    Z = X.copy()
    for t in range(len(Rs)):
        Z[:, 3 * t:3 * t + 3, :] = np.einsum(
            "ij,njt->nit", Rs[t].T, X[:, 3 * t:3 * t + 3, :])
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--folds", default="0")
    ap.add_argument("--archs", default="T0,G3,G4,K")
    ap.add_argument("--tau-map", default="",
                    help="每库的连续增益阈值，如 ds=9.5,ds2=5.3；空=不门控")
    ap.add_argument("--out", default=os.path.join(DIR, "_gcont.jsonl"))
    A = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    TAU = {}
    for kv in [x for x in A.tau_map.split(",") if x]:
        k, v = kv.split("=")
        TAU[k] = float(v)
    rows = []
    for ds in [x for x in A.libs.split(",") if x]:
        nf = int(MT.D5.n_folds_for(ds))
        fls = list(range(nf)) if A.folds == "all" else [int(x) for x in A.folds.split(",")]
        for fo in fls:
            if fo >= nf:
                continue
            model, K, st = MT.A7.get_model7(ds, "concat", fo, 0, nf)[:3]
            sds = dict(model=model, K=int(K), y=PAR.y_of(st))
            for arch in [x for x in A.archs.split(",") if x]:
                if arch == "K":
                    cell = MT.FL.make_cell(ds, fo, perm_seed=1, level="signed")
                    M = int(cell["M"])
                    mu, sd = cell["mu"], cell["sd"]
                    clean0 = (np.asarray(cell["Z_O"]) * sd[None, :, None]
                              + mu[None, :, None]).astype(np.float32)
                    rng = np.random.default_rng(1000 + fo)
                    kv_t = PROPER[rng.integers(1, len(PROPER), M)]
                    clean = np.empty_like(clean0)
                    for t in range(M):
                        clean[:, 3 * t:3 * t + 3, :] = np.einsum(
                            "ij,njt->nit", MT.SP48[int(kv_t[t])],
                            clean0[:, 3 * t:3 * t + 3, :])
                    cell["X_obs_raw"] = clean
                    cell["Z_L"] = FL._std(clean, mu, sd)
                    tb = np.arange(M, dtype=np.int64)
                    tk = np.asarray(kv_t, np.int64)
                else:
                    cell, clean, M, mu, sd, tb, tk = MT.cell_setup(ds, fo, arch)

                D, Ex = split_idx(cell, ds, sds["y"][cell["ite"]])[:2]
                if len(D) < 8:
                    D = Ex.copy()
                kinds = MT.kinds_of("fq")
                ms = ST.measures(cell["Xref_raw"], M)
                mods = MT.fit_models(MT.build_Fs(ms, M, kinds))
                mt = ST.measures(clean[D], M)
                Ft = MT.build_Fs(mt, M, kinds)

                kv, Rs, Rg = [], [], []
                ident = np.eye(3)
                tau = TAU.get(ds, -1.0)
                for t in range(M):
                    c = rd_cost(mods[t], Ft[t])
                    k = int(PROPER[int(np.argmin(c[PROPER]))])
                    kv.append(k)
                    R0 = MT.SP48[k]
                    R = refine(mods[t], Ft[t], R0, kinds, MT.NB)
                    Rs.append(R)
                    if tau >= 0:
                        gain = cost_R(mods[t], Ft[t], ident, kinds, MT.NB) - \
                            cost_R(mods[t], Ft[t], R, kinds, MT.NB)
                        Rg.append(R if gain >= tau else ident.copy())
                    else:
                        Rg.append(R)
                kv = np.array(kv, np.int64)

                yE = sds["y"][cell["ite"]][Ex]
                def f1_rs(rs):
                    Xc = apply_R(clean[Ex], rs)
                    return float(FL._f1(model, FL._std(Xc, mu, sd), yE, int(K)))
                R_disc = [MT.SP48[int(kv[t])] for t in range(M)]
                rec = dict(ds=ds, fold=int(fo), arch=arch, M=int(M),
                           f1_none=float(FL._f1(model, FL._std(clean[Ex], mu, sd), yE, int(K))),
                           f1_disc=f1_rs(R_disc), f1_cont=f1_rs(Rs), f1_gate=f1_rs(Rg),
                           k=[int(x) for x in kv], k_true=[int(x) for x in tk],
                           ang=[float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
                                for R in Rs])
                rows.append(rec)
                print("[gcont] %-20s f%d %-3s | none %.3f disc %.3f cont %.3f gate %.3f"
                      % (ds, fo, arch, rec["f1_none"], rec["f1_disc"], rec["f1_cont"],
                         rec["f1_gate"]),
                      flush=True)
    json.dump(rows, open(A.out, "w"), indent=0)
    print("\n== summary ==")
    for k in ("f1_none", "f1_disc", "f1_cont", "f1_gate"):
        print("  %-8s %.4f" % (k, np.mean([r[k] for r in rows])))
    for a in sorted({r["arch"] for r in rows}):
        s = [r for r in rows if r["arch"] == a]
        print("  %-3s none %.3f disc %.3f cont %.3f gate %.3f"
              % (a, np.mean([r["f1_none"] for r in s]),
                 np.mean([r["f1_disc"] for r in s]), np.mean([r["f1_cont"] for r in s]),
                 np.mean([r["f1_gate"] for r in s])))
    print("GCONT_DONE")


if __name__ == "__main__":
    main()
