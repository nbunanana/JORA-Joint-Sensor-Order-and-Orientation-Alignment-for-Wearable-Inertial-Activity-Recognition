"""E2f 标签端点：检出块后应用该块的旋转，H2 准确率是否恢复。

arms（都只作用在单块 S90/S180 条件下）：
  none     : 不校正
  oracle   : 只校正被旋转的块（真值，离散精确）
  detected : 只校正 Rplus argmax 选中的块（用同一 E 的 argmin 旋转）
  all      : 校正所有块（g_cont 式）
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
import align7_lib as A7                    # noqa: E402
import mt_joint as MJ                      # noqa: E402
import cmttta_f1 as CF                     # noqa: E402
import deep3_lib as D3                     # noqa: E402
from cmttta_v2 import split_idx            # noqa: E402
from pilot_p1c import PROPER               # noqa: E402

ST.NPERSEG = 32


def pred_sign_proper(E, bmap, M):
    """与 CF.pred_sign_from 相同，但只在 24 个 proper signed permutation 上取 argmin。

    物理模型 Q ∈ SO(3)∩B3；48 元里的 24 个 improper 是反射，不可能由传感器重装产生。
    实测（`_chk_parity.py`）：直接对 48 元 argmin 时 126 个块里有 3 个落在 improper
    （2.4%，全部在 RealWorld f1）。
    """
    pred = np.empty(3 * M, np.int64)
    sign = np.ones(3 * M, np.int64)
    for t in range(M):
        s = int(bmap[t])
        k = int(PROPER[int(np.argmin(E[t, s][PROPER]))])
        Pm = D3.SP48[k]
        pi = D3.SP48_CLASS[k]
        for b in range(3):
            pred[3 * t + b] = 3 * s + pi[b]
            sign[3 * t + b] = -1 if Pm[b, pi[b]] < 0 else 1
    return pred, sign


def rot_y(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rot_block(clean, t, R):
    out = np.array(clean, copy=True)
    out[:, 3 * t:3 * t + 3, :] = np.einsum(
        "ij,njt->nit", R, clean[:, 3 * t:3 * t + 3, :])
    return out


def ident(M):
    pred = np.arange(3 * M, dtype=np.int64)
    sign = np.ones(3 * M, dtype=np.int64)
    return pred, sign


def f1_arm(model, K, cell, clean_cond, Ex, y_te, M, pred, sign):
    sub = dict(cell)
    sub["X_obs_raw"] = clean_cond[Ex]
    dec = CF.dec_with({}, pred, sign, bmap=np.arange(M))
    X = FL.aligned_from_observed(sub, "recover", "A", dec)
    return float(FL._f1(model, X, y_te, int(K)))


def run(libs, argmax_json, out, angles=(90.0, 180.0), est="ex"):
    am = {}
    if os.path.exists(argmax_json):
        for r in json.load(open(argmax_json)):
            if r["arch"].startswith("S"):
                am[(r["ds"], r["fold"], r["arch"])] = int(r.get("argmax_plus", -1))
    rows = []
    for ds in libs:
        nf = int(MT.D5.n_folds_for(ds))
        for fo in range(nf):
            st = X2.in_domain_data(ds, fo, 0, nf)[0]
            y = PAR.y_of(st)
            model, K, _ = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
            cell, clean0, M, mu, sd, tb, tk = MT.cell_setup(ds, fo, "T0")
            D, Ex = split_idx(cell, ds, y[cell["ite"]])[:2]
            if len(D) < 8:
                D = Ex.copy()
            yte = y[cell["ite"]][Ex]
            t0 = int(fo) % int(M)
            for a in angles:
                arch = "S%g" % a
                clean = rot_block(clean0, t0, rot_y(a))
                # est="ex"：与 §17.13 同协议（transductive）；
                # est="d" ：只用 D 估旋转，Ex 只用于评 f1（inductive 探针）
                E = MJ.cost(cell["Xref_raw"], clean[Ex if est == "ex" else D], M)
                pred, sign = pred_sign_proper(E, np.arange(M), M)
                pid, sid = ident(M)
                # oracle：只取被旋转块 t0
                po, so = pid.copy(), sid.copy()
                po[3 * t0:3 * t0 + 3] = pred[3 * t0:3 * t0 + 3]
                so[3 * t0:3 * t0 + 3] = sign[3 * t0:3 * t0 + 3]
                # detected：只取 argmax 块
                j = am.get((ds, fo, arch), -1)
                pdet, sdet = pid.copy(), sid.copy()
                if 0 <= j < M:
                    pdet[3 * j:3 * j + 3] = pred[3 * j:3 * j + 3]
                    sdet[3 * j:3 * j + 3] = sign[3 * j:3 * j + 3]
                r = dict(ds=ds, fold=int(fo), arch=arch, M=int(M), moved=t0, pick=j,
                         f1_none=f1_arm(model, K, cell, clean, Ex, yte, M, pid, sid),
                         f1_oracle=f1_arm(model, K, cell, clean, Ex, yte, M, po, so),
                         f1_detected=f1_arm(model, K, cell, clean, Ex, yte, M, pdet, sdet),
                         f1_all=f1_arm(model, K, cell, clean, Ex, yte, M, pred, sign))
                rows.append(r)
                print("[e2fl] %-18s f%d %-4s | none %.3f oracle %.3f det %.3f all %.3f | pick %d/%d"
                      % (ds, fo, arch, r["f1_none"], r["f1_oracle"],
                         r["f1_detected"], r["f1_all"], j, t0), flush=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("\n== summary ==")
    for a in ["S%g" % x for x in angles]:
        rr = [r for r in rows if r["arch"] == a]
        for k in ("f1_none", "f1_oracle", "f1_detected", "f1_all"):
            v = np.array([r[k] for r in rr])
            print("%-4s %-11s mean %.3f median %.3f" % (a, k, v.mean(), np.median(v)))
        d = np.array([r["f1_detected"] - r["f1_none"] for r in rr])
        o = np.array([r["f1_oracle"] - r["f1_none"] for r in rr])
        print("%-4s det-none %+0.3f | oracle-none %+0.3f | det/oracle %.2f"
              % (a, d.mean(), o.mean(), d.mean() / (o.mean() + 1e-9)))
    print("E2FL_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--argmax", default=os.path.join(
        os.environ["JORA_EXPERIMENT_CODE"], "out_e2f2_all.json"))
    ap.add_argument("--out", default=os.path.join(
        os.environ["JORA_EXPERIMENT_CODE"], "out_e2f_label.json"))
    ap.add_argument("--est", default="ex", choices=["ex", "d"],
                    help="旋转估计用的切分：ex=transductive（默认）；d=inductive")
    A = ap.parse_args()
    run([x for x in A.libs.split(",") if x], A.argmax, A.out, est=A.est)
