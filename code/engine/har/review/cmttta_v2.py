"""cmttta_v2.py -- 修掉"解码窗 = 评估窗"的转导口子，并在同一批 cell 上做 204-cell 级
的 2x2 阶乘 + 块序求解器/边缘化对照。

与 cmttta_full.py 的差别（只改评估协议，不改模型）
--------------------------------------------------
1) 目标窗被切成互斥的 D（解码/校准）与 E（评估）：
   - 被试 >=2 的库：按被试切；
   - 否则若 recording >=2：按 recording 切；
   - 否则：按时间切，并在边界丢 2 个窗做 guard band。
2) A4 基线也只用 D 解码（`decode_cell` 作用在 D 子 cell 上），避免"16 窗密度 vs 全窗 A4"的不对称。
3) 不再对 D 做 linspace 子采样；D 多大就用多大。
4) 新增臂：min vs lse、Hungarian vs greedy、以及"什么都不做"（identity）。

臂（全部用 `recover` 算子，conv='A'）
  IDENT        : 不做恢复，直接用观测张量（部署下限）
  A4           : A4 代价 + A4 块序（部署解码器）
  A4cost_DORD  : A4 代价，但块序由 A4 代价的 Hungarian 解出（2x2 第三格）
  DENS_WITHIN  : 密度代价 + A4 块序
  DENS_LSE     : 密度代价 + lse 边缘化 + Hungarian（主臂）
  DENS_MIN     : 密度代价 + min 投影 + Hungarian
  DENS_GREEDY  : 密度代价 + lse + 贪心指派（无全局最优）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in (os.path.join(HAR, "par"), os.path.join(HAR, "fair"),
           os.path.join(HAR, "review"), os.path.join(HAR, "xdom")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import fair_lib as FL                       # noqa: E402
import xdom_lib as XL                       # noqa: E402
import deep5_lib as D5                      # noqa: E402
import par_lib as PAR                       # noqa: E402
import align7_lib as A7                     # noqa: E402
import cmttta_probe2 as P2                  # noqa: E402
import cmttta_full as CF                    # noqa: E402

LIB9 = P2.LIB9
N48 = P2.N48
ARMS = ("IDENT", "A4", "A4cost_DORD", "DENS_WITHIN",
        "DENS_LSE", "DENS_MIN", "DENS_GREEDY")


def split_idx(cell, ds, y, variant=None):
    """返回 (D, E)：互斥，且 **E 含全部类别**（否则 macro-F1 不可比）。

    优先按被试切；单被试库改为"按类分层的时间切分"（每类前 60% -> D，后 40% -> E，
    边界丢 2 个窗做 guard band）。不做按 recording 切分——实测 DSADS 的 rec 与活动
    顺序相关，会把整类划走，导致 clean(E) 只有 0.42（测量伪影，不是模型失败）。

    variant（仅用于敏感性，默认 None = 原行为）：
      "v2"         ：被试切时取另半个被试；
      55/60/65     ：strat-time 的切点百分比；
      "v1"         ：被试切时取原前半（与默认同，但 split 字段带 :v1）。
    """
    ite = np.asarray(cell["ite"])
    n = len(ite)
    st = XL.load(ds)
    subj = np.asarray(st["subj"])[ite]
    us = np.unique(subj)
    y = np.asarray(y)
    tag = "" if variant is None else ":%s" % variant
    if variant == "tsub":
        # 部署口径：**同一被试内**、按 (被试 × 类) 时间前后切（D 前 60% / E 后 40%）。
        # 与被试切不同：估计与评估来自同一被试（TTA 的真实场景），但窗口不重叠。
        d_list, e_list = [], []
        for u in us:
            mu = subj == u
            for c in np.unique(y):
                idx = np.flatnonzero(mu & (y == c))
                nc = len(idx)
                if nc < 5:
                    d_list.append(idx[::2]); e_list.append(idx[1::2]); continue
                cut = int(round(0.6 * nc))
                d_list.append(idx[:max(1, cut - 1)])
                e_list.append(idx[min(nc, cut + 1):])
        d = np.sort(np.concatenate([x for x in d_list if len(x)]))
        e = np.sort(np.concatenate([x for x in e_list if len(x)]))
        if len(e) < 8:
            d, e = np.array([], np.int64), np.arange(n)
        return d, e, "tsub"
    if len(us) >= 2:
        halves = np.array_split(np.arange(len(us)), 2)
        half = us[halves[1] if variant == "v2" else halves[0]]
        m = np.isin(subj, half)
        d, e = np.flatnonzero(m), np.flatnonzero(~m)
        # 若某类在 E 中缺失，则该划分不可用于 macro-F1 -> 退回分层时间切
        if len(np.unique(y[e])) == len(np.unique(y)):
            return d, e, "subject" + tag

    cut_frac = 0.6
    if variant is not None:
        try:
            v = float(variant)
            if v > 1:
                v = v / 100.0
            if 0.5 <= v <= 0.7:
                cut_frac = v
        except (TypeError, ValueError):
            pass
    d_list, e_list = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)          # 已按时间顺序
        nc = len(idx)
        if nc < 5:
            d_list.append(idx[::2]); e_list.append(idx[1::2])
            continue
        cut = int(round(cut_frac * nc))
        d_list.append(idx[:max(1, cut - 1)])
        e_list.append(idx[min(nc, cut + 1):])
    d = np.sort(np.concatenate([x for x in d_list if len(x)]))
    e = np.sort(np.concatenate([x for x in e_list if len(x)]))
    if len(e) < 8:
        d, e = np.array([], np.int64), np.arange(n)
    return d, e, "strat-time" + tag


def greedy_order(Blk):
    M = Blk.shape[0]
    used = set()
    bmap = np.empty(M, np.int64)
    for t in range(M):
        cand = [s for s in range(M) if s not in used]
        s = min(cand, key=lambda x: Blk[t, x])
        bmap[t] = s
        used.add(s)
    return bmap


def pred_from(E, bmap):
    return CF.pred_sign_from(E, np.asarray(bmap), E.shape[0])


def process(ds, fold, sds, perm_seed=1, n_fit=1200):
    t0 = time.perf_counter()
    cell = FL.make_cell(ds, int(fold), perm_seed=int(perm_seed), level="signed")
    M = int(cell["M"])
    Tb, pi_true, sg_true = PAR.truth_parts(cell)
    yte_all = sds["y"]
    D, Ex, how = split_idx(cell, ds, yte_all[cell["ite"]])
    if len(D) < 8:                       # 兜底：不允许空解码集
        D = Ex.copy()
        how = how + "+fallback-overlap"

    sub = dict(cell)
    sub["X_obs_raw"] = cell["X_obs_raw"][D]
    sub["Z_L"] = cell["Z_L"][D]

    # --- 源域矩 / 目标 D 的矩 ---
    gs, Cs = P2.block_window_feats(cell["Xref_raw"], M)
    gt, Ct = P2.block_window_feats(cell["X_obs_raw"][D], M)
    bs = D5.block_moment_bundle(cell["Xref_raw"], M, kind="cov")
    bt = D5.block_moment_bundle(cell["X_obs_raw"][D], M, kind="cov")

    EA = P2.a4_cost_tensor(bs, bt, M)
    mods = CF.fit_models(gs, Cs, M, n_fit=n_fit, seed=0)
    EG = CF.cost_tensor(mods["GMM"], gt, Ct, M, n_eval=None, cal=None)

    dec_a4 = FL.decode_cell(sub, with_full=False)
    bmap_a4 = np.asarray(dec_a4["bmap_saug"], np.int64)

    BlkA = CF.block_cost(EA, "lse")
    bmap_a4d, _ = CF.solve_order(BlkA)
    BlkL = CF.block_cost(EG, "lse")
    BlkM = CF.block_cost(EG, "min")
    bmap_l, _ = CF.solve_order(BlkL)
    bmap_m, _ = CF.solve_order(BlkM)
    bmap_g = greedy_order(BlkL)

    model, K, yte = sds["model"], sds["K"], sds["y"][cell["ite"]]
    yE = yte[Ex]

    def score(name, E, bmap):
        pred, sign, kvec = pred_from(E, bmap)
        d = CF.dec_with(dec_a4, pred, sign, bmap)
        blk, ax, fu, fc = block_metrics(bmap, kvec, Tb, pi_true, sg_true)
        X = FL.aligned_from_observed(cell, "recover", "A", d)[Ex]
        return dict(block_top1=blk, axis_top1=ax, full_blk=fu, full_cell=fc,
                    f1=float(FL._f1(model, X, yE, int(K))),
                    bmap=[int(x) for x in bmap])

    arms = {}
    arms["IDENT"] = dict(block_top1=None, axis_top1=None,
                         full_blk=None, full_cell=0,
                         f1=float(FL._f1(model, cell["Z_L"][Ex], yE, int(K))),
                         bmap=[-1] * M)
    arms["A4"] = score("A4", EA, bmap_a4)
    # 2x2 的第四格：块序来自**密度**、块内仍用 A4 代价
    arms["A4cost_DORD"] = score("A4cost_DORD", EA, bmap_l)
    arms["DENS_WITHIN"] = score("DENS_WITHIN", EG, bmap_a4)
    arms["DENS_LSE"] = score("DENS_LSE", EG, bmap_l)
    arms["DENS_MIN"] = score("DENS_MIN", EG, bmap_m)
    arms["DENS_GREEDY"] = score("DENS_GREEDY", EG, bmap_g)

    row = dict(ds=ds, fold=int(fold), perm_seed=int(perm_seed), M=M,
               split=how, nD=int(len(D)), nE=int(len(Ex)),
               overlap=int(len(set(D.tolist()) & set(Ex.tolist()))),
               clean=float(FL._f1(model, np.asarray(cell["Z_O"])[Ex], yE, int(K))),
               arms=arms, secs=float(time.perf_counter() - t0))
    print("[v2] %-20s f%d M=%d %s D=%d E=%d | ident %.3f A4 %.3f | "
          "densLSE %.3f densMIN %.3f greedy %.3f | clean %.3f (%.0fs)"
          % (ds, fold, M, how, len(D), len(Ex),
             arms["IDENT"]["f1"], arms["A4"]["f1"],
             arms["DENS_LSE"]["f1"], arms["DENS_MIN"]["f1"],
             arms["DENS_GREEDY"]["f1"], row["clean"], row["secs"]), flush=True)
    return row


def block_metrics(bmap, kvec, Tb, pi_true, sg_true):
    bm = np.asarray(bmap)
    blk = float(np.mean(bm == Tb))
    ax, fu = [], []
    for t, k in enumerate(kvec):
        Pm, pi = CF.D3.SP48[int(k)], CF.D3.SP48_CLASS[int(k)]
        sgn = np.array([-1 if Pm[b, pi[b]] < 0 else 1 for b in range(3)])
        ax.append(bool(np.all(pi == pi_true[t])))
        fu.append(bool(np.all(pi == pi_true[t]) and np.all(sgn == sg_true[t])))
    return blk, float(np.mean(ax)), float(np.mean(fu)), int(all(fu))


def boot(d, clus, n=8000, seed=17):
    uc = np.unique(clus)
    by = [np.flatnonzero(clus == c) for c in uc]
    rng = np.random.default_rng(seed)
    bs = np.empty(n)
    for i in range(n):
        idx = np.concatenate([by[j] for j in rng.integers(0, len(uc), len(uc))])
        bs[i] = d[idx].mean()
    return float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def cluster_t(d, clus):
    uc = np.unique(clus)
    m = np.array([d[clus == c].mean() for c in uc])
    se = m.std(ddof=1) / np.sqrt(len(m))
    return float(m.mean()), float(m.mean() - 2.306 * se), float(m.mean() + 2.306 * se)


def summarize(rows):
    print("\n=== 评估协议 ===")
    print("  cell=%d  split=%s  overlap=%s"
          % (len(rows), sorted({r["split"] for r in rows}),
             sorted({r["overlap"] for r in rows})))

    print("\n=== 主判据（单元=(ds,fold)，簇=库，recover 算子）===")
    out = {}
    for arm in ARMS[1:]:
        d = np.array([r["arms"][arm]["f1"] - r["arms"]["A4"]["f1"] for r in rows]) * 100
        cl = np.array([r["ds"] for r in rows])
        lo, hi = boot(d, cl)
        m, tlo, thi = cluster_t(d, cl)
        per = {c: float(d[cl == c].mean()) for c in np.unique(cl)}
        out[arm] = dict(mean=float(d.mean()), boot=[lo, hi], clt=[tlo, thi],
                        per_lib=per)
        print("  %-13s Δ=%+7.2fpp boot[%+7.2f,%+7.2f] clt[%+7.2f,%+7.2f] "
              "libs>0=%d/%d" % (arm, d.mean(), lo, hi, tlo, thi,
                                sum(1 for v in per.values() if v > 0), len(per)))
        print("      " + ", ".join("%s=%+.1f" % (k, v) for k, v in sorted(per.items())))

    print("\n=== 2x2 主效应（相对 A4）===")
    def g(r, a):
        return r["arms"][a]["f1"]
    cost = np.mean([(g(r, "DENS_WITHIN") - g(r, "A4")) for r in rows]) * 100
    order = np.mean([(g(r, "A4cost_DORD") - g(r, "A4")) for r in rows]) * 100
    joint = np.mean([(g(r, "DENS_LSE") - g(r, "A4")) for r in rows]) * 100
    print("  cost=%+.2f  order=%+.2f  interaction=%+.2f  joint=%+.2f"
          % (cost, order, joint - cost - order, joint))

    print("\n=== 求解器/边缘化对照（相对 DENS_LSE）===")
    for arm in ("DENS_MIN", "DENS_GREEDY"):
        d = np.array([g(r, arm) - g(r, "DENS_LSE") for r in rows]) * 100
        print("  %-13s %+.2fpp (min %+.2f, max %+.2f)"
              % (arm, d.mean(), d.min(), d.max()))

    print("\n=== F1 非单调 ===")
    for arm in ARMS:
        up = sum(1 for r in rows if r["arms"][arm]["f1"] > r["clean"] + 1e-9)
        print("  %-13s >clean %3d/%d" % (arm, up, len(rows)))
    print("  clean 均值=%.4f  A4=%.4f  DENS_LSE=%.4f"
          % (np.mean([r["clean"] for r in rows]),
             np.mean([r["arms"]["A4"]["f1"] for r in rows]),
             np.mean([r["arms"]["DENS_LSE"]["f1"] for r in rows])))
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--perm-seeds", default="1")
    ap.add_argument("--n-fit", type=int, default=1200)
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_cmttta_v2.json"))
    ap.add_argument("--jsonl",
                    default=os.path.join(HAR, "review", "_cmttta_v2_cells.jsonl"))
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)

    dss = tuple(x for x in (a.only.split(",") if a.only else LIB9) if x)
    folds = [int(x) for x in a.folds.split(",")]
    pseeds = [int(x) for x in a.perm_seeds.split(",")]
    rows, t0 = [], time.perf_counter()
    with open(a.jsonl, "w", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            for fo in folds:
                if fo >= nf:
                    continue
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                sds = dict(model=model, K=int(K), y=PAR.y_of(st))
                for ps in pseeds:
                    r = process(ds, fo, sds, perm_seed=ps, n_fit=a.n_fit)
                    rows.append(r)
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()

    stats = summarize(rows)
    payload = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), argv=list(argv),
                   n_cells=len(rows),
                   env=PAR.env_meta() if hasattr(PAR, "env_meta") else None,
                   stats=stats, rows=rows,
                   elapsed_s=float(time.perf_counter() - t0))
    json.dump(payload, open(a.out, "w", encoding="utf-8"), indent=1)
    print("\nwrote %s" % a.out)


if __name__ == "__main__":
    main(sys.argv[1:])
