"""rd_joint2.py -- 修正版：真实重装 × 通道重标记（sensor-slot relabeling）。

相对 rd_joint.py 的五处修正（对应五份审查）：
 1. fp 臂不再泄漏真值列序：包络指纹在**观测到的（已置换）通道**上重算；
 2. 新增 ALT：真正的"先标定后匹配"交替迭代（k → 重算块序代价 → LAP），
    用来回答"联合 LAP 是否只是把两阶段做了一遍"；
 3. H1/H2 按**活动段**切（奇偶 run），而不是同一段内相邻窗；
 4. NPERSEG 按 5 s 窗重设（50 Hz → 80），使频带回到 0.625–3.75 Hz；
 5. 记录每臂 bmap 与 order 准确率，并按**被试**汇总。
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
os.environ.setdefault("OMP_NUM_THREADS", "4")

import merge_tca as MT                    # noqa: E402
import spec_tca as ST                     # noqa: E402
from pilot_p1c import PROPER              # noqa: E402
from pilot_cont import expm_so3, ang_of   # noqa: E402
from rd_feas import RD, NS                # noqa: E402
from scipy.optimize import minimize       # noqa: E402

ST.NPERSEG = 80                            # 50 Hz × 1.6 s = 80，恢复 0.625–3.75 Hz
KINDS = MT.kinds_of("fq")
NB = MT.NB
K_ID = int(MT.R_DAI.K_ID)
T = 250


def load_runs(p):
    """返回 (X, Y, run_id)：run = 一段连续标注。"""
    import pandas as pd
    df = pd.read_csv(p, sep="\t", header=None, dtype=np.float32, engine="c")
    lab = df.iloc[:, -1].to_numpy(np.int64)
    cols = [2 + 13 * m + a for m in range(NS) for a in range(3)]
    acc = df.iloc[:, cols].to_numpy(np.float32)
    X, Y, R = [], [], []
    i, n, run = 0, len(lab), 0
    while i < n:
        if lab[i] <= 0:
            i += 1
            continue
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        for s in range(i, j - T + 1, T):
            X.append(np.ascontiguousarray(acc[s:s + T].T[None]))
            Y.append(int(lab[i]))
            R.append(run)
        run += 1
        i = j
    return (np.concatenate(X, 0).astype(np.float32), np.array(Y, np.int64),
            np.array(R, np.int64))


def feats(X):
    return MT.build_Fs(ST.measures(X, NS), NS, KINDS)


def env_profile(X):
    n, C, Tn = X.shape
    Z = X - X.mean(2, keepdims=True)
    Z = Z.reshape(n, NS, 3, Tn)
    env = np.sqrt((Z ** 2).mean(axis=(2, 3)))
    sd = env.std(0) + 1e-12
    Ec = (env - env.mean(0)) / sd
    return (Ec.T @ Ec) / max(n, 1)


def cost_vec(mod, F):
    out = np.empty(48)
    for i, P in enumerate(MT.SP48):
        Z = ST.tr_feat(F, P, KINDS, NB) - mod[0]
        q = np.einsum("ij,jk,ik->i", Z, mod[1], Z)
        out[i] = 0.5 * q.mean() + mod[2]
    return out


def refine(mod, F, k):
    P0 = MT.SP48[int(k)]

    def f(v):
        Z = ST.tr_feat(F, expm_so3(v) @ P0, KINDS, NB) - mod[0]
        return float((0.5 * np.einsum("ij,jk,ik->i", Z, mod[1], Z) + mod[2]).mean())

    r = minimize(f, np.zeros(3), method="Nelder-Mead",
                 options=dict(maxiter=100, xatol=1e-2, fatol=1e-3))
    v = r.x
    if ang_of(v) > 45:
        v = v * (45.0 / ang_of(v))
    return v


def apply_al(F, bm, kvec):
    out = [None] * NS
    for t in range(NS):
        out[int(bm[t])] = ST.tr_feat(F[t], MT.SP48[int(kvec[t])], KINDS, NB)
    return out


def perms_for(seed):
    rng = np.random.default_rng(seed)
    ps = [("id", np.arange(NS))]
    p = np.arange(NS); p[[0, 1]] = p[[1, 0]]
    ps.append(("swap1", p.copy()))
    p = np.arange(NS); p[[0, 1, 2]] = p[[1, 2, 0]]
    ps.append(("cyc3", p.copy()))
    p = np.arange(NS)
    sel = rng.choice(NS, 5, replace=False)
    p[sel] = np.roll(sel, 1)
    ps.append(("perm5", p.copy()))
    ps.append(("rand9", rng.permutation(NS)))
    return ps


def main():
    from sklearn.linear_model import LogisticRegression
    import crosslag as XG
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-cap", type=int, default=900)
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_rdj2.jsonl"))
    A = ap.parse_args()

    names = sorted(n for n in os.listdir(RD) if n.endswith(".log"))
    subs = sorted({int(n.split("_")[0].replace("subject", "")) for n in names
                   if n[:-4].split("_")[1] == "ideal"})
    Fsrc, Ysrc, Eprof = {}, {}, {}
    for u in subs:
        X, Y, _ = load_runs(os.path.join(RD, "subject%d_ideal.log" % u))
        if len(X) > A.src_cap:
            idx = np.unique(np.linspace(0, len(X) - 1, A.src_cap).astype(int))
            X, Y = X[idx], Y[idx]
        Fsrc[u] = feats(X)
        Ysrc[u] = Y
        Eprof[u] = env_profile(X)

    rows = []
    for u in subs:
        Fs = [np.concatenate([Fsrc[v][s] for v in subs if v != u], 0) for s in range(NS)]
        Ys = np.concatenate([Ysrc[v] for v in subs if v != u])
        mods = MT.fit_models(Fs)
        Z = np.concatenate(Fs, 1)
        m0, s0 = Z.mean(0), Z.std(0) + 1e-8
        clf = LogisticRegression(max_iter=300, n_jobs=4).fit((Z - m0) / s0, Ys)
        ev = lambda F, Y: float((clf.predict((np.concatenate(F, 1) - m0) / s0) == Y).mean())
        # 第二读头：最近类质心（无优化、不同归纳偏置）
        cls = np.unique(Ys)
        Zs = (Z - m0) / s0
        cent = np.stack([Zs[Ys == c].mean(0) for c in cls])

        def ev_ncm(F, Y):
            Zt = (np.concatenate(F, 1) - m0) / s0
            d = ((Zt[:, None, :] - cent[None]) ** 2).sum(-1)
            return float((cls[d.argmin(1)] == Y).mean())

        def macro_f1(F, Y):
            P = clf.predict((np.concatenate(F, 1) - m0) / s0)
            fs = []
            for c in cls:
                tp = np.sum((P == c) & (Y == c))
                fp = np.sum((P == c) & (Y != c))
                fn = np.sum((P != c) & (Y == c))
                if tp + fn == 0:
                    continue
                fs.append(2 * tp / max(2 * tp + fp + fn, 1))
            return float(np.mean(fs)) if fs else float("nan")

        Esrc = np.mean([Eprof[v] for v in subs if v != u], 0)

        for setup in ["self", "mutual4", "mutual5", "mutual6", "mutual7"]:
            p = os.path.join(RD, "subject%d_%s.log" % (u, setup))
            if not os.path.exists(p):
                continue
            X, Y, R = load_runs(p)
            if np.linalg.norm(X.reshape(-1)) < 1e-6:
                continue
            runs = np.unique(R)
            if len(runs) < 8:
                continue
            h1 = np.flatnonzero(np.isin(R, runs[0::2]))
            h2 = np.flatnonzero(np.isin(R, runs[1::2]))
            if len(h1) < 10 or len(h2) < 10:
                continue
            F1, F2 = feats(X[h1]), feats(X[h2])
            C = np.empty((NS, NS, 48))
            for t in range(NS):
                for s in range(NS):
                    C[t, s] = cost_vec(mods[s], F1[t])
            ch = np.concatenate([[3 * int(q) + a for a in range(3)] for q in range(NS)])
            for tag, sig in perms_for(seed=1000 + u):
                chp = np.concatenate([[3 * int(sig[q]) + a for a in range(3)]
                                      for q in range(NS)])
                F1p = [F1[int(sig[t])] for t in range(NS)]
                F2p = [F2[int(sig[t])] for t in range(NS)]
                X1p = X[h1][:, chp]
                # joint
                E = np.array([[C[int(sig[t]), s][PROPER].min() for s in range(NS)]
                              for t in range(NS)])
                bm_j = XG.solve_order(E)
                kv_j = np.array([int(PROPER[int(np.argmin(
                    C[int(sig[t]), int(bm_j[t])][PROPER]))]) for t in range(NS)])
                # refit：恒等对应
                bm_r = np.arange(NS)
                kv_r = np.array([int(PROPER[int(np.argmin(
                    C[int(sig[t]), t][PROPER]))]) for t in range(NS)])
                # seq：k=恒等 匹配
                E1 = np.array([[C[int(sig[t]), s][K_ID] for s in range(NS)]
                               for t in range(NS)])
                bm_s = XG.solve_order(E1)
                kv_s = np.array([int(PROPER[int(np.argmin(
                    C[int(sig[t]), int(bm_s[t])][PROPER]))]) for t in range(NS)])
                # fp：观测侧包络指纹（无泄漏）
                Pobs = env_profile(X1p)
                Efp = np.array([[float(np.sum((Pobs[t] - Esrc[s]) ** 2))
                                 for s in range(NS)] for t in range(NS)])
                bm_f = XG.solve_order(Efp)
                kv_f = np.array([int(PROPER[int(np.argmin(
                    C[int(sig[t]), int(bm_f[t])][PROPER]))]) for t in range(NS)])
                # ALT：先匹配后标定，交替迭代（fp 初始化 / 恒等初始化各一）
                def alt_run(init):
                    bm = init.copy()
                    for _ in range(6):
                        kv = np.array([int(PROPER[int(np.argmin(
                            C[int(sig[t]), int(bm[t])][PROPER]))]) for t in range(NS)])
                        Ea = np.array([[C[int(sig[t]), s][int(kv[t])] for s in range(NS)]
                                       for t in range(NS)])
                        bn = XG.solve_order(Ea)
                        if np.array_equal(bn, bm):
                            break
                        bm = bn
                    kv = np.array([int(PROPER[int(np.argmin(
                        C[int(sig[t]), int(bm[t])][PROPER]))]) for t in range(NS)])
                    return bm, kv
                bm_a, kv_a = alt_run(bm_f)
                bm_b, kv_b = alt_run(np.arange(NS))
                # oracle
                bm_o = np.asarray(sig, np.int64)
                kv_o = np.array([int(PROPER[int(np.argmin(
                    C[int(sig[t]), int(sig[t])][PROPER]))]) for t in range(NS)])
                Yh = Y[h2]
                Al = {"raw": F2p,
                      "refit": apply_al(F2p, bm_r, kv_r),
                      "seq": apply_al(F2p, bm_s, kv_s),
                      "fp": apply_al(F2p, bm_f, kv_f),
                      "alt": apply_al(F2p, bm_a, kv_a),
                      "alt2": apply_al(F2p, bm_b, kv_b),
                      "joint": apply_al(F2p, bm_j, kv_j),
                      "oracle": apply_al(F2p, bm_o, kv_o)}
                rec = dict(subj=int(u), setup=setup, tag=tag, n1=int(len(h1)),
                           n2=int(len(h2)))
                for k, F in Al.items():
                    rec["acc_" + k] = ev(F, Yh)
                    rec["ncm_" + k] = ev_ncm(F, Yh)
                rec["f1_joint"] = macro_f1(Al["joint"], Yh)
                rec["f1_refit"] = macro_f1(Al["refit"], Yh)
                rec["f1_alt"] = macro_f1(Al["alt"], Yh)
                rec.update(dict(
                    ord_j=float(np.mean([int(bm_j[t]) == int(sig[t]) for t in range(NS)])),
                    ord_f=float(np.mean([int(bm_f[t]) == int(sig[t]) for t in range(NS)])),
                    ord_a=float(np.mean([int(bm_a[t]) == int(sig[t]) for t in range(NS)])),
                    ord_b=float(np.mean([int(bm_b[t]) == int(sig[t]) for t in range(NS)])),
                    bm_j=[int(x) for x in bm_j], bm_f=[int(x) for x in bm_f]))
                rows.append(rec)
                print("[rj2] u%-2d %-8s %-6s | raw %.3f refit %.3f seq %.3f fp %.3f "
                      "alt %.3f joint %.3f oracle %.3f | ord j/f/a %.2f/%.2f/%.2f"
                      % (u, setup, tag, rec["acc_raw"], rec["acc_refit"], rec["acc_seq"],
                         rec["acc_fp"], rec["acc_alt"], rec["acc_joint"],
                         rec["acc_oracle"], rec["ord_j"], rec["ord_f"], rec["ord_a"]),
                      flush=True)
    with open(A.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rows) + "\n")

    print("\n== 汇总（recording 等权）==")
    for tag in ["id", "swap1", "cyc3", "perm5", "rand9"]:
        sel = [r for r in rows if r["tag"] == tag]
        if not sel:
            continue
        g = lambda k: np.mean([r[k] for r in sel])
        print("  %-6s n=%3d | LR: raw %.3f refit %.3f seq %.3f fp %.3f alt %.3f alt2 %.3f "
              "joint %.3f oracle %.3f | ord j/a/b %.3f/%.3f/%.3f"
              % (tag, len(sel), g("acc_raw"), g("acc_refit"), g("acc_seq"),
                 g("acc_fp"), g("acc_alt"), g("acc_alt2"), g("acc_joint"),
                 g("acc_oracle"), g("ord_j"), g("ord_a"), g("ord_b")))
        print("         | NCM: raw %.3f refit %.3f alt %.3f joint %.3f oracle %.3f | "
              "macroF1 joint %.3f refit %.3f alt %.3f"
              % (g("ncm_raw"), g("ncm_refit"), g("ncm_alt"), g("ncm_joint"),
                 g("ncm_oracle"), g("f1_joint"), g("f1_refit"), g("f1_alt")))
    print("\n== 被试等权（rand9）==")
    sel = [r for r in rows if r["tag"] == "rand9"]
    us = sorted({r["subj"] for r in sel})
    for k in ("acc_raw", "acc_refit", "acc_fp", "acc_alt", "acc_joint"):
        print("  %-10s %.4f" % (k, np.mean([np.mean([r[k] for r in sel if r["subj"] == u])
                                            for u in us])))
    print("  subjects=%d recordings=%d" % (len(us), len(sel)))


if __name__ == "__main__":
    main()
