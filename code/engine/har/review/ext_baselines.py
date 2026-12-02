"""ext_baselines.py -- 外部基线：REFIT 式矩匹配 / Kabsch-Procrustes / 1-NN。

协议与 cmttta_v2 完全一致（D/E 互斥、同一冻结模型、同一 `recover` 算子、Hungarian、min 代价）。
每个基线只负责产出 E[t,s,k]，其余求解/还原/评测共用。

自检
----
`--self-check` 在 3 个 cell 上重算 A4 与 DENS_LSE，必须与 `_cmttta_v2_cells.jsonl` 一致。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in ("par", "fair", "review", "xdom", "deep5", "align7"):
    sys.path.insert(0, os.path.join(HAR, _p))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import fair_lib as FL                     # noqa: E402
import deep3_lib as D3                    # noqa: E402
import deep5_lib as D5                    # noqa: E402
import align7_lib as A7                   # noqa: E402
import par_lib as PAR                     # noqa: E402
import cmttta_probe2 as P2                # noqa: E402
import cmttta_full as CF                  # noqa: E402
from cmttta_v2 import split_idx, pred_from, block_metrics  # noqa: E402

LIB9 = P2.LIB9
N48 = P2.N48

# (pi, signs) -> k
KMAP = {}
for _k, _P in enumerate(D3.SP48):
    _pi = tuple(int(x) for x in D3.SP48_CLASS[_k])
    _sg = tuple(1 if _P[b, _pi[b]] > 0 else -1 for b in range(3))
    KMAP[(_pi, _sg)] = _k
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def sub(a, n):
    if len(a) <= n:
        return a
    idx = np.unique(np.linspace(0, len(a) - 1, n).astype(int))
    return a[idx]


def cost_refit(gs, Cs, gt, Ct, M, n_fit=1200):
    """REFIT 式：源块单高斯（11 维），逐窗马氏距离均值 + 0.5·log|Σ|。

    注意：log-det 对块内 k 是常数（正交变换不改变 |Σ|），但对**块序** s 不是。
    早期版本漏了它，会系统性偏向高方差源块（见 asd3.md §5.16 C5）。
    """
    E = np.empty((M, M, N48))
    S = []
    for s in range(M):
        F = P2.feat_m11(sub(gs[:, s], n_fit), sub(Cs[:, s], n_fit))
        mu = F.mean(0)
        Sg = np.cov(F.T)
        Sg = Sg + 1e-6 * (np.trace(Sg) / 11.0) * np.eye(11)   # 相对 jitter
        ld = 0.5 * float(np.linalg.slogdet(Sg)[1])
        S.append((mu, np.linalg.inv(Sg), ld))
    for t in range(M):
        F0 = P2.feat_m11(gt[:, t], Ct[:, t])
        Fcat = np.concatenate([P2.T_m11(F0, P) for P in D3.SP48], 0)  # (48*n,11)
        n = F0.shape[0]
        for s in range(M):
            mu, Pi, ld = S[s]
            d = Fcat - mu
            q = np.einsum("ij,jk,ik->i", d, Pi, d)
            E[t, s] = 0.5 * q.reshape(N48, n).mean(1) + ld
    return E


def _anchor(g, C, gthr):
    u = np.asarray(g, float)
    nu = np.linalg.norm(u)
    w, V = np.linalg.eigh(np.asarray(C, float))
    order = np.argsort(w)[::-1]
    v1, v2 = V[:, order[0]], V[:, order[1]]
    if nu < gthr:
        u = v1.copy()
    else:
        u = u / nu
    if v1 @ u < 0:
        v1 = -v1
    if v2 @ u < 0:
        v2 = -v2
    A = np.stack([u, v1, v2], 1)
    return A


def cost_kabsch(bs, bt, M):
    """Procrustes：R = U V^T（不强制 det=+1），再投影到 48 元离散。"""
    gn = np.array([np.linalg.norm(bs["g"][s]) for s in range(M)])
    gthr = 0.1 * float(np.median(gn) + 1e-9)
    As = [_anchor(bs["g"][s], bs["Cov"][s], gthr) for s in range(M)]
    At = [_anchor(bt["g"][t], bt["Cov"][t], gthr) for t in range(M)]
    E = np.empty((M, M, N48))
    for t in range(M):
        for s in range(M):
            U, _, Vt = np.linalg.svd(At[t] @ As[s].T)
            R = U @ Vt
            best = None
            for pi in PERMS:
                sc = sum(abs(R[b, pi[b]]) for b in range(3))
                if best is None or sc > best[0]:
                    best = (sc, pi)
            pi = best[1]
            sg = tuple(1 if R[b, pi[b]] > 0 else -1 for b in range(3))
            k = KMAP[(tuple(int(x) for x in pi), sg)]
            base = float(np.linalg.norm(At[t] - R @ As[s]) ** 2)
            E[t, s, :] = base
            E[t, s, k] = base - 1e-6      # 只在离散投影处打平，保持 argmin 语义
    return E


def cost_nn1(gs, Cs, gt, Ct, M, n_fit=1200):
    """1-NN：源特征自标准化，pooled 最近邻距离，按源块内部 1-NN 距离归一。"""
    E = np.empty((M, M, N48))
    S = []
    for s in range(M):
        F = P2.feat_m11(sub(gs[:, s], n_fit), sub(Cs[:, s], n_fit))
        mu, sd = F.mean(0), F.std(0) + 1e-9
        Z = (F - mu) / sd
        q = float(np.median(np.linalg.norm(Z[1:] - Z[:-1], axis=1))) + 1e-9
        S.append((mu, sd, Z, q))
    for t in range(M):
        F0 = P2.feat_m11(gt[:, t], Ct[:, t]).mean(0, keepdims=True)
        Fcat = np.concatenate([P2.T_m11(F0, P) for P in D3.SP48], 0)
        for s in range(M):
            mu, sd, Z, q = S[s]
            Zt = (Fcat - mu) / sd
            d = ((Zt[:, None, :] - Z[None, :, :]) ** 2).sum(2).min(1)
            E[t, s] = d.reshape(N48) / q
    return E


def run(ds, fold, ps, sds, n_fit=1200):
    t0 = time.perf_counter()
    cell = FL.make_cell(ds, int(fold), perm_seed=int(ps), level="signed")
    M = int(cell["M"])
    Tb, pi_true, sg_true = PAR.truth_parts(cell)
    y = sds["y"][cell["ite"]]
    D, Ex, how = split_idx(cell, ds, y)
    subc = dict(cell)
    subc["X_obs_raw"] = cell["X_obs_raw"][D]
    subc["Z_L"] = cell["Z_L"][D]

    gs, Cs = P2.block_window_feats(cell["Xref_raw"], M)
    gt, Ct = P2.block_window_feats(cell["X_obs_raw"][D], M)
    bs = D5.block_moment_bundle(cell["Xref_raw"], M, kind="cov")
    bt = D5.block_moment_bundle(cell["X_obs_raw"][D], M, kind="cov")

    EA = P2.a4_cost_tensor(bs, bt, M)
    mods = CF.fit_models(gs, Cs, M, n_fit=n_fit, seed=0)
    EG = CF.cost_tensor(mods["GMM"], gt, Ct, M, n_eval=None, cal=None)

    E = {"A4": EA, "DENS": EG,
         "REFIT": cost_refit(gs, Cs, gt, Ct, M, n_fit),
         "KABSCH": cost_kabsch(bs, bt, M),
         "NN1": cost_nn1(gs, Cs, gt, Ct, M, n_fit)}

    dec = FL.decode_cell(subc, with_full=False)
    model, K = sds["model"], sds["K"]
    yE = y[Ex]
    out = {}

    def put(name, Et, bmap):
        pred, sign, kvec = pred_from(Et, bmap)
        d = CF.dec_with(dec, pred, sign, bmap)
        blk, ax, fu, fc = block_metrics(bmap, kvec, Tb, pi_true, sg_true)
        X = FL.aligned_from_observed(cell, "recover", "A", d)[Ex]
        out[name] = dict(f1=float(FL._f1(model, X, yE, int(K))),
                         block_top1=blk, axis_top1=ax, full_blk=fu,
                         full_cell=fc, bmap=[int(x) for x in bmap])

    # 部署 A4：块序来自 decode_cell（与 v2 完全一致），块内 k 来自 A4 代价
    put("A4", EA, np.asarray(dec["bmap_saug"], np.int64))
    for name in ("DENS", "REFIT", "KABSCH", "NN1"):
        Et = E[name]
        bmap, _ = CF.solve_order(CF.block_cost(Et, "min"))
        put(name, Et, bmap)
    row = dict(ds=ds, fold=int(fold), perm_seed=int(ps), M=M, split=how,
               nD=int(len(D)), nE=int(len(Ex)),
               clean=float(FL._f1(model, np.asarray(cell["Z_O"])[Ex], yE, int(K))),
               arms=out, secs=float(time.perf_counter() - t0))
    print("[ext] %-20s f%d M=%d | A4 %.3f DENS %.3f REFIT %.3f KABSCH %.3f "
          "NN1 %.3f | %.0fs"
          % (ds, fold, M, out["A4"]["f1"], out["DENS"]["f1"],
             out["REFIT"]["f1"], out["KABSCH"]["f1"], out["NN1"]["f1"],
             row["secs"]), flush=True)
    return row


def self_check():
    p = os.path.join(os.path.expanduser("~"), "HU_PAPER/har/review/_cmttta_v2_cells.jsonl")
    ref = {(r["ds"], r["fold"]): r for r in
           (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}
    for ds, fo in (("xd_UCI_HAR_multi", 0), ("xd_HARTH_multi", 1),
                   ("xd_DSADS_multi", 2)):
        nf = int(D5.n_folds_for(ds))
        model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
        row = run(ds, fo, 1, dict(model=model, K=int(K), y=PAR.y_of(st)))
        r = ref[(ds, fo)]
        for a in ("A4", "DENS"):
            d = abs(row["arms"][a]["f1"] - r["arms"]["A4" if a == "A4" else "DENS_LSE"]["f1"])
            print("  check %-20s f%d %-4s |ΔF1|=%.2e  bmap_eq=%s"
                  % (ds, fo, a, d,
                     row["arms"][a]["bmap"] ==
                     r["arms"]["A4" if a == "A4" else "DENS_LSE"]["bmap"]))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--perm-seeds", default="1")
    ap.add_argument("--n-fit", type=int, default=1200)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_ext.jsonl"))
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    if a.self_check:
        self_check()
        return

    dss = tuple(x for x in (a.only.split(",") if a.only else LIB9) if x)
    folds = [int(x) for x in a.folds.split(",")]
    pseeds = [int(x) for x in a.perm_seeds.split(",")]
    with open(a.out, "a", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            for fo in folds:
                if fo >= nf:
                    continue
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                sds = dict(model=model, K=int(K), y=PAR.y_of(st))
                for ps in pseeds:
                    try:
                        r = run(ds, fo, ps, sds, a.n_fit)
                    except Exception as exc:               # noqa: BLE001
                        import traceback
                        print("[ext] %s f%d ERR %s" % (ds, fo, str(exc)[:160]))
                        traceback.print_exc()
                        continue
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
