"""rd_feas.py -- REALDISP 真实重装：端到端可行性（对齐是否真的救回下游精度）。

源：若干被试的 ideal 安装；目标：留出被试的 self 安装（真·重装）。
条件：
  raw    : 不对齐
  disc   : 每块只做 24 元离散对齐
  cont   : 离散 + 连续偏移 profile（δ 优化）
  oracle : 目标用 ideal（无重装）——上界
下游：在源上训逻辑回归（33 类中的有效类），在三条件下评精度。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _n in sorted(os.listdir(HAR)):
    _d = os.path.join(HAR, _n)
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import merge_tca as MT                    # noqa: E402
import spec_tca as ST                     # noqa: E402
from pilot_p1c import PROPER              # noqa: E402
from pilot_cont import expm_so3, ang_of   # noqa: E402
from scipy.optimize import minimize       # noqa: E402

RD = os.environ["JORA_REALDISP_WINDOWS"]
NS = 9
ACC = [2 + 13 * m + np.arange(3) for m in range(NS)]
T, STRIDE = 250, 25
KINDS = MT.kinds_of("fq")
NB = MT.NB


def load(p, cap=1500, seed=0):
    import pandas as pd
    df = pd.read_csv(p, sep="\t", header=None, dtype=np.float32, engine="c")
    lab = df.iloc[:, -1].to_numpy(np.int64)
    cols = [2 + 13 * m + a for m in range(NS) for a in range(3)]
    acc = df.iloc[:, cols].to_numpy(np.float32)        # (n, 27) block-major
    X, Y = [], []
    i = 0
    n = len(lab)
    while i < n:
        if lab[i] <= 0:
            i += 1
            continue
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        for s in range(i, j - T + 1, STRIDE):
            X.append(np.ascontiguousarray(acc[s:s + T].T[None]))
            Y.append(int(lab[i]))
        i = j
    X = np.concatenate(X, 0).astype(np.float32)      # (n, 27, T)
    Y = np.array(Y, np.int64)
    if cap and len(X) > cap:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), cap, replace=False)
        idx.sort()
        X, Y = X[idx], Y[idx]
    return X, Y


def feats(X):
    return MT.build_Fs(ST.measures(X, NS), NS, KINDS)


def train_lr(F, Y, C):
    from sklearn.linear_model import LogisticRegression
    Z = np.concatenate(F, 1)
    mu, sd = Z.mean(0), Z.std(0) + 1e-8
    clf = LogisticRegression(max_iter=300, C=C, n_jobs=4)
    clf.fit((Z - mu) / sd, Y)
    return clf, mu, sd


def pred(clf, mu, sd, F):
    Z = (np.concatenate(F, 1) - mu) / sd
    return clf.predict(Z)


def align(mods, Ft, mode):
    """返回对齐后的目标特征列表（每块独立，bmap=identity）。"""
    out = []
    for t in range(NS):
        md = mods[t]
        best, bk = None, None
        for idx in PROPER:
            Z = ST.tr_feat(Ft[t], MT.SP48[int(idx)], KINDS, NB) - md[0]
            v = float((0.5 * np.einsum("ij,jk,ik->i", Z, md[1], Z) + md[2]).mean())
            if best is None or v < best:
                best, bk = v, int(idx)
        P0 = MT.SP48[bk]
        if mode == "disc":
            out.append(ST.tr_feat(Ft[t], P0, KINDS, NB))
            continue

        def f(v):
            Z = ST.tr_feat(Ft[t], expm_so3(v) @ P0, KINDS, NB) - md[0]
            return float((0.5 * np.einsum("ij,jk,ik->i", Z, md[1], Z) + md[2]).mean())

        r = minimize(f, np.zeros(3), method="Nelder-Mead",
                     options=dict(maxiter=120, xatol=1e-2, fatol=1e-3))
        v = r.x
        if ang_of(v) > 45:
            v = v * (45.0 / ang_of(v))
        out.append(ST.tr_feat(Ft[t], expm_so3(v) @ P0, KINDS, NB))
    return out


def align_full(mods, Ft, mode):
    """完整对齐：块序（LAP over 24-invariant cost）+ 每块朝向；返回规范块序特征。"""
    import crosslag as XG
    E = np.zeros((NS, NS))
    best_k = np.zeros((NS, NS), np.int64)
    for t in range(NS):
        for s in range(NS):
            md = mods[s]
            vals = []
            for idx in PROPER:
                Z = ST.tr_feat(Ft[t], MT.SP48[int(idx)], KINDS, NB) - md[0]
                vals.append(float((0.5 * np.einsum("ij,jk,ik->i", Z, md[1], Z) + md[2]).mean()))
            j = int(np.argmin(vals))
            E[t, s] = vals[j]
            best_k[t, s] = int(PROPER[j])
    bm = XG.solve_order(E)
    out = [None] * NS
    for t in range(NS):
        s = int(bm[t])
        md = mods[s]
        P0 = MT.SP48[int(best_k[t, s])]
        if mode == "disc":
            out[s] = ST.tr_feat(Ft[t], P0, KINDS, NB)
            continue

        def f(v):
            Z = ST.tr_feat(Ft[t], expm_so3(v) @ P0, KINDS, NB) - md[0]
            return float((0.5 * np.einsum("ij,jk,ik->i", Z, md[1], Z) + md[2]).mean())

        r = minimize(f, np.zeros(3), method="Nelder-Mead",
                     options=dict(maxiter=120, xatol=1e-2, fatol=1e-3))
        v = r.x
        if ang_of(v) > 45:
            v = v * (45.0 / ang_of(v))
        out[s] = ST.tr_feat(Ft[t], expm_so3(v) @ P0, KINDS, NB)
    return out, bm


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="1,2,3,4,5,6,7,8,9,10,14,15,16,17")
    ap.add_argument("--tgt", default="11,12,13")
    ap.add_argument("--setups", default="self")
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_rd.jsonl"))
    A = ap.parse_args()
    src_subj = [int(x) for x in A.src.split(",")]
    tgt_subj = [int(x) for x in A.tgt.split(",")]
    setups = [s for s in A.setups.split(",") if s]
    Fs, Ys = [], []
    for u in src_subj:
        p = os.path.join(RD, "subject%d_ideal.log" % u)
        if not os.path.exists(p):
            continue
        X, Y = load(p, cap=1200)
        F = feats(X)
        Fs.append(F)
        Ys.append(Y)
        print("[src] u%d n=%d classes=%d" % (u, len(Y), len(np.unique(Y))), flush=True)
    # 合并源特征（按块拼接）
    Fsrc = [np.concatenate([F[s] for F in Fs], 0) for s in range(NS)]
    Ysrc = np.concatenate(Ys)
    mods = MT.fit_models(Fsrc)
    clf, mu, sd = train_lr(Fsrc, Ysrc, 1.0)
    print("[src] trained on %d windows, %d classes" % (len(Ysrc), len(np.unique(Ysrc))),
          flush=True)

    res = {}
    recs = []
    for u in tgt_subj:
        # oracle：目标用 ideal（无重装）
        p = os.path.join(RD, "subject%d_ideal.log" % u)
        if os.path.exists(p):
            X, Y = load(p)
            Ft = feats(X)
            res.setdefault("oracle", []).append(float((pred(clf, mu, sd, Ft) == Y).mean()))
            print("[tgt] u%d oracle n=%d acc %.3f" % (u, len(Y), res["oracle"][-1]), flush=True)
        for setup in setups:
            p = os.path.join(RD, "subject%d_%s.log" % (u, setup))
            if not os.path.exists(p):
                continue
            X, Y = load(p)
            Ft = feats(X)
            row = dict(subj=u, setup=setup, n=int(len(Y)))
            row["raw"] = float((pred(clf, mu, sd, Ft) == Y).mean())
            Fa = align(mods, Ft, "disc")
            row["disc"] = float((pred(clf, mu, sd, Fa) == Y).mean())
            Fc = align(mods, Ft, "cont")
            row["cont"] = float((pred(clf, mu, sd, Fc) == Y).mean())
            Ff, bm = align_full(mods, Ft, "disc")
            row["full"] = float((pred(clf, mu, sd, Ff) == Y).mean())
            Fg, _ = align_full(mods, Ft, "cont")
            row["fullC"] = float((pred(clf, mu, sd, Fg) == Y).mean())
            row["bmap"] = [int(x) for x in bm]
            recs.append(row)
            for k in ("raw", "disc", "cont", "full", "fullC"):
                res.setdefault(k, []).append(row[k])
            print("[tgt] u%d %-8s n=%d | raw %.3f disc %.3f cont %.3f full %.3f "
                  "fullC %.3f | bmap %s"
                  % (u, setup, len(Y), row["raw"], row["disc"], row["cont"],
                     row["full"], row["fullC"], row["bmap"]), flush=True)
    with open(A.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(recs=recs, res=res)) + "\n")
    print("\n== summary (mean over recordings) ==")
    for k in ("oracle", "raw", "disc", "cont", "full", "fullC"):
        if k in res:
            print("  %-7s %.4f  %s" % (k, float(np.mean(res[k])),
                                        np.round(res[k], 3).tolist()))


if __name__ == "__main__":
    main()
