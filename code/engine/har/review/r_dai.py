"""r_dai.py -- 半真实破坏臂（Deployment-Archetype Index corruption）。

不注入物理变换，只在**真实多位置记录的索引映射**上施加预注册的部署故障原型：
  T0 identity
  T1 单块单轴符号翻转（驱动极性）
  T2 单块两轴互换（轴序约定）
  T3 单块 90° 真旋转（刚体重装）
  T4 两块互换（端口插反）
  T5 互换 + 两块各 90°（重装后插错端口）
  T6 每块独立 90°（部分设备中招）
真值由构造给出；在 raw 空间注入（避免 2μ/σ 偏置）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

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
from ext_baselines import cost_refit      # noqa: E402

LIB5 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
        "xd_RealWorld_multi", "xd_Opportunity_multi")

P_SIGN = np.diag([1.0, 1.0, -1.0])
P_SWAP = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])
P_ROT = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def kidx(P):
    for k, Q in enumerate(D3.SP48):
        if np.allclose(Q, P):
            return k
    raise ValueError("not in SP48")


K_ID, K_SIGN, K_SWAP, K_ROT = kidx(np.eye(3)), kidx(P_SIGN), kidx(P_SWAP), kidx(P_ROT)


def make_arch(name, M, fold):
    """返回 (P_channel, kvec)。"""
    k = np.full(M, K_ID, np.int64)
    perm = np.arange(M)
    if name == "T0":
        pass
    elif name == "T1":
        k[fold % M] = K_SIGN
    elif name == "T2":
        k[fold % M] = K_SWAP
    elif name == "T3":
        k[fold % M] = K_ROT
    elif name == "T4":
        if M >= 2:
            perm[0], perm[1] = 1, 0
    elif name == "T5":
        if M >= 2:
            perm[0], perm[1] = 1, 0
            k[0] = K_ROT
            k[1] = K_ROT
    elif name == "T6":
        rng = np.random.default_rng(1000 * fold + M)
        sel = rng.random(M) < 0.5
        k[sel] = K_ROT
    else:
        raise ValueError(name)
    P = np.empty(3 * M, np.int64)
    for t in range(M):
        P[3 * t:3 * t + 3] = 3 * perm[t] + np.arange(3)
    return P, k


def corrupt(clean_raw, P, kvec, M):
    X = np.empty_like(clean_raw)
    for t in range(M):
        s = int(P[3 * t]) // 3
        blk = clean_raw[:, 3 * s:3 * s + 3, :]                # (n,3,T)
        X[:, 3 * t:3 * t + 3, :] = np.einsum(
            "ij,njt->nit", D3.SP48[int(kvec[t])], blk)
    return np.ascontiguousarray(X)


def run(ds, fold, arch, sds, n_fit=1200):
    cell0 = FL.make_cell(ds, int(fold), perm_seed=1, level="signed")
    M = int(cell0["M"])
    mu, sd = cell0["mu"], cell0["sd"]
    y = sds["y"][cell0["ite"]]
    clean = (np.asarray(cell0["Z_O"]) * sd[None, :, None] + mu[None, :, None]).astype(np.float32)
    P, kvec = make_arch(arch, M, fold)
    Xobs = corrupt(clean, P, kvec, M)

    cell = dict(cell0)
    cell["X_obs_raw"] = Xobs
    cell["Z_L"] = FL._std(Xobs, mu, sd)

    D, Ex, how = split_idx(cell, ds, y)
    sub = dict(cell)
    sub["X_obs_raw"] = Xobs[D]
    sub["Z_L"] = cell["Z_L"][D]

    gs, Cs = P2.block_window_feats(cell["Xref_raw"], M)
    gt, Ct = P2.block_window_feats(Xobs[D], M)
    bs = D5.block_moment_bundle(cell["Xref_raw"], M, kind="cov")
    bt = D5.block_moment_bundle(Xobs[D], M, kind="cov")
    EA = P2.a4_cost_tensor(bs, bt, M)
    ER = cost_refit(gs, Cs, gt, Ct, M, n_fit)

    dec = FL.decode_cell(sub, with_full=False)
    bmap_a4 = np.asarray(dec["bmap_saug"], np.int64)
    bmap_r, _ = CF.solve_order(CF.block_cost(ER, "min"))
    true_bmap = np.array([int(P[3 * t]) // 3 for t in range(M)])

    model, K = sds["model"], sds["K"]
    yE = y[Ex]
    tol = 1e-5 * max(float(np.abs(clean).max()), 1.0)

    def put(E, bmap):
        pred, sign, kv = pred_from(E, bmap)
        d = CF.dec_with(dec, pred, sign, bmap)
        Xr = FL._reorder(Xobs, pred, sign)
        ok = [bool(np.abs(Xr[:, 3 * t:3 * t + 3, :] -
                          clean[:, 3 * t:3 * t + 3, :]).max() <= tol)
              for t in range(M)]
        X = FL.aligned_from_observed(cell, "recover", "A", d)[Ex]
        return dict(f1=float(FL._f1(model, X, yE, int(K))),
                    block_top1=float(np.mean(np.asarray(bmap) == true_bmap)),
                    full48=float(np.mean(ok)), ok=ok,
                    bmap=[int(x) for x in bmap])

    out = dict(A4=put(EA, bmap_a4),
               R_WITHIN=put(ER, bmap_a4),
               A4_DORD=put(EA, bmap_r),
               R_JOINT=put(ER, bmap_r))
    row = dict(ds=ds, fold=int(fold), arch=arch, M=M, split=how,
               arms=out,
               clean=float(FL._f1(model, np.asarray(cell0["Z_O"])[Ex], yE, int(K))))
    print("[dai] %-20s f%d %s M=%d | A4 %.3f joint %.3f | full48 A4 %.2f joint %.2f"
          % (ds, fold, arch, M, out["A4"]["f1"], out["R_JOINT"]["f1"],
             out["A4"]["full48"], out["R_JOINT"]["full48"]), flush=True)
    return row


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--archs", default="T0,T1,T2,T3,T4,T5,T6")
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_rdai.jsonl"))
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    dss = tuple(x for x in (a.only.split(",") if a.only else LIB5) if x)
    folds = [int(x) for x in a.folds.split(",")]
    archs = [x for x in a.archs.split(",") if x]
    with open(a.out, "a", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            for fo in folds:
                if fo >= nf:
                    continue
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                sds = dict(model=model, K=int(K), y=PAR.y_of(st))
                for ar in archs:
                    try:
                        r = run(ds, fo, ar, sds)
                    except Exception as exc:                   # noqa: BLE001
                        import traceback
                        print("[dai] %s f%d %s ERR %s" % (ds, fo, ar, str(exc)[:140]))
                        traceback.print_exc()
                        continue
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
