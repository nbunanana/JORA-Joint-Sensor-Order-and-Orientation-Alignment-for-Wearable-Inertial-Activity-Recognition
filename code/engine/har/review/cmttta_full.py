"""cmttta_full.py -- CM-TTA as a COMPLETE method: the source-domain density
decodes BOTH the block order and the within-block 48, then cashes out through
the correct downstream operator (`recover`, NOT `recover_grav`).

WHAT IS NEW RELATIVE TO cmttta_f1.py / cmttta_probe2.py
-------------------------------------------------------
* probe2 / f1 FIXED the block order (oracle Tb, or the A4 `bmap_saug`) and only
  decoded the within-block signed axis map.  Here the SAME density produces
  `Blk[t,s]` (48 marginalised or min-projected) and the M x M block order is
  solved from it (Hungarian; exact M! enumeration on M<=5), after which the
  within-block 48 is decoded conditionally on that order.  That is the full
  claim: one density, both halves of G_exact.
* Downstream operator = `recover` for EVERY arm (A4 control included), because
  `recover_grav` appends a continuous rotation that is the WRONG inverse for
  level="signed" (measured: 0.7964 vs 0.7307 with the perfect discrete decode).
* Metrics: block_top1 / axis_top1 / full_exact / macro-F1, with paired deltas
  and library-cluster bootstrap (n=8000, seed=17).

DENSITY (the representation that matters)
-----------------------------------------
    [ unit(g)(3), log|g|(1), log tr(C)(1), vech(shape C)(6) ],  shape = C/tr(C)
i.e. `cmttta_probe2.feat_m11`.  Using eigvalsh(C) or log tr(C) alone is
invariant under the 48-element group and is structurally blind to orientation
(the earlier invalid test).

ARMS
----
  A4        : deployed baseline (D7 base cost -> block map; D3.axis_scores 48)
  KDE_*     : Gaussian KDE (sklearn KernelDensity) on the 11-dim features,
              scalar bandwidth by SOURCE-INTERNAL 3-fold CV (no test labels,
              no test-set tuning) + median log|g|/logtr domain-shift shift
  GMM_*     : full-covariance GMM on the same features, K by BIC, no shift
  *_within  : own 48 decode but the A4 block order (isolates "within-block only")
  *_lse     : own block order from Blk = -logsumexp_h log p   (marginalised)
  *_min     : own block order from Blk = min_h -log p         (ML / max-proj)

All numbers come from actually running this file.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in (os.path.join(HAR, "par"), os.path.join(HAR, "fair"),
           os.path.join(HAR, "review")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import fair_lib as FL                       # noqa: E402
import deep3_lib as D3                      # noqa: E402
import deep5_lib as D5                      # noqa: E402
import par_lib as PAR                       # noqa: E402
import align7_lib as A7                     # noqa: E402
import cmttta_probe2 as P2                  # noqa: E402

from sklearn.neighbors import KernelDensity            # noqa: E402
from scipy.optimize import linear_sum_assignment       # noqa: E402
from scipy.special import logsumexp                    # noqa: E402

LIB9 = P2.LIB9
N48 = P2.N48
MODE = ("lse", "min")
ARMS = ("A4", "KDE_within", "GMM_within",
        "KDE_lse", "KDE_min", "GMM_lse", "GMM_min")
METRICS = ("block_top1", "axis_top1", "full_exact", "f1")


# ======================================================================== #
# 1.  density models (core reused from probe2; KDE = sklearn per spec)
# ======================================================================== #
class SkKDE:
    """sklearn KernelDensity on z-scored features, scalar bandwidth."""

    def __init__(self, mu, sd, kd, h, cv_ll):
        self.mu, self.sd, self.kd, self.h, self.cv_ll = mu, sd, kd, h, cv_ll

    def logpdf(self, F):
        return self.kd.score_samples((np.asarray(F, np.float64) - self.mu) / self.sd)


def fit_sk_kde(F, seed=0, n_splits=3,
               grid_mult=(0.25, 0.40, 0.60, 0.85, 1.20, 1.70)):
    """Bandwidth chosen by SOURCE-INTERNAL k-fold log-likelihood.

    Grid is anchored on Scott's rule, h = scott * grid_mult.  Only source
    windows are touched; target data never enters the selection.
    """
    F = np.asarray(F, np.float64)
    mu = F.mean(0)
    sd = F.std(0) + 1e-9
    Z = (F - mu) / sd
    n, d = Z.shape
    scott = n ** (-1.0 / (d + 4.0))
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(n), n_splits)
    best_ll, best_h = -np.inf, scott
    for g in grid_mult:
        h = scott * g
        ll = 0.0
        for k in range(n_splits):
            va = parts[k]
            tr = np.concatenate([parts[j] for j in range(n_splits) if j != k])
            kd = KernelDensity(bandwidth=h, kernel="gaussian",
                               algorithm="ball_tree").fit(Z[tr])
            ll += float(kd.score_samples(Z[va]).sum())
        if ll > best_ll:
            best_ll, best_h = ll, h
    kd = KernelDensity(bandwidth=best_h, kernel="gaussian",
                       algorithm="ball_tree").fit(Z)
    return SkKDE(mu, sd, kd, best_h, best_ll)


def fit_models(gs, Cs, M, n_fit=1200, seed=0):
    """Per-source-block KDE and GMM on feat_m11."""
    def sub(a, n):
        if len(a) <= n:
            return a
        idx = np.unique(np.linspace(0, len(a) - 1, n).astype(int))
        return a[idx]

    kde, gmm, hs, Ks = [], [], [], []
    for s in range(M):
        F = P2.feat_m11(sub(gs[:, s], n_fit), sub(Cs[:, s], n_fit))
        mk = fit_sk_kde(F, seed=seed)
        mg = P2.GMMModel(seed=0).fit(F)
        kde.append(mk)
        gmm.append(mg)
        hs.append(float(mk.h))
        Ks.append(int(mg.K))
    return dict(KDE=kde, GMM=gmm, kde_h=hs, gmm_K=Ks)


def domain_shift(gs, Cs, gt, Ct):
    """Median log|g| / log tr(C) shift (label-free, transductive)."""
    lg_s = np.log(np.maximum(np.linalg.norm(gs.reshape(-1, 3), axis=1), 1e-12))
    lg_t = np.log(np.maximum(np.linalg.norm(gt.reshape(-1, 3), axis=1), 1e-12))
    lt_s = np.log(np.maximum(
        np.trace(Cs.reshape(-1, 3, 3), axis1=1, axis2=2), 1e-12))
    lt_t = np.log(np.maximum(
        np.trace(Ct.reshape(-1, 3, 3), axis1=1, axis2=2), 1e-12))
    return dict(logn_shift=float(np.median(lg_s) - np.median(lg_t)),
                logtr_shift=float(np.median(lt_s) - np.median(lt_t)))


def cost_tensor(models, gt, Ct, M, n_eval, cal=None):
    """E[t,s,k] = -mean_w log p_s(T_k f_w^t); batched over the 48 transforms.

    Numerically identical to cmttta_probe2.density_cost_tensor (same features,
    same transforms, same mean over the same subsampled windows), only the 48
    logpdf calls are stacked into one call per (t,s).
    """
    E = np.empty((M, M, N48), np.float64)
    for t in range(M):
        g, C = gt[:, t], Ct[:, t]
        F0 = P2.feat_m11(g, C)
        if cal is not None:
            F0 = F0.copy()
            F0[:, 3] += cal["logn_shift"]
            F0[:, 4] += cal["logtr_shift"]
        if n_eval is not None and len(F0) > n_eval:
            idx = np.unique(np.linspace(0, len(F0) - 1, n_eval).astype(int))
            F0 = F0[idx]
        Fcat = np.concatenate([P2.T_m11(F0, P) for P in D3.SP48], axis=0)
        n = F0.shape[0]
        for s in range(M):
            lp = models[s].logpdf(Fcat)
            E[t, s] = -lp.reshape(N48, n).mean(axis=1)
    return E


# ======================================================================== #
# 2.  block order: linear assignment (exact) + the requested approximations
# ======================================================================== #
def block_cost(E, mode):
    """(M,M) cost to MINIMISE over block assignments."""
    if mode == "lse":                       # -log sum_h p_h  (marginalised)
        return -logsumexp(-E, axis=2)
    return E.min(axis=2)                    # min_h -log p_h  (max-projection)


def solve_order(Blk, exact_enum=True):
    """Return (bmap, info).  Hungarian is exact for a linear block cost; the
    M! enumeration is run when M<=5 as requested (it must agree).  For M>5 we
    run Hungarian + 2-opt and report the number of improving swaps."""
    M = Blk.shape[0]
    r, c = linear_sum_assignment(Blk)
    bmap = np.empty(M, np.int64)
    bmap[r] = c
    hung = float(Blk[r, c].sum())
    info = dict(method="hungarian", hung=hung, enum=None, enum_match=None,
                n_2opt_improve=0)
    if exact_enum and M <= 5:
        best, bp = np.inf, None
        for p in itertools.permutations(range(M)):
            v = float(sum(Blk[t, p[t]] for t in range(M)))
            if v < best:
                best, bp = v, p
        info["enum"] = best
        info["enum_match"] = int(abs(best - hung) < 1e-9)
        info["method"] = "M!-enum"
        bmap = np.asarray(bp, np.int64)
    else:
        # 2-opt local search on the assignment (guards against a non-linear
        # extension of the cost; for the linear cost here it cannot improve).
        cur = float(Blk[np.arange(M), bmap].sum())
        improved = True
        while improved:
            improved = False
            for i in range(M):
                for j in range(i + 1, M):
                    cand = bmap.copy()
                    cand[i], cand[j] = cand[j], cand[i]
                    v = float(Blk[np.arange(M), cand].sum())
                    if v < cur - 1e-12:
                        bmap, cur = cand, v
                        info["n_2opt_improve"] += 1
                        improved = True
        info["method"] = "hungarian+2opt"
    return bmap, info


def pred_sign_from(E, bmap, M):
    pred = np.empty(3 * M, np.int64)
    sign = np.ones(3 * M, np.int64)
    kvec = np.empty(M, np.int64)
    for t in range(M):
        s = int(bmap[t])
        k = int(np.argmin(E[t, s]))
        kvec[t] = k
        Pm = D3.SP48[k]
        pi = D3.SP48_CLASS[k]
        for b in range(3):
            pred[3 * t + b] = 3 * s + pi[b]
            sign[3 * t + b] = -1 if Pm[b, pi[b]] < 0 else 1
    return pred, sign, kvec


def dec_with(dec, pred, sign, bmap):
    d = dict(dec)
    d["bmap_saug"] = [int(x) for x in bmap]
    d["pred_recover"] = np.asarray(pred, np.int64)
    d["sign_recover"] = np.asarray(sign, np.int64)
    return d


# ======================================================================== #
# 3.  one cell
# ======================================================================== #
def process_cell(ds, fold, sds, perm_seed=1, n_fit=1200, n_eval=1200,
                 verbose=True):
    t0 = time.perf_counter()
    cell = FL.make_cell(ds, int(fold), perm_seed=int(perm_seed), level="signed")
    M = int(cell["M"])
    Tb, pi_true, sg_true = PAR.truth_parts(cell)

    gs, Cs = P2.block_window_feats(cell["Xref_raw"], M)
    gt, Ct = P2.block_window_feats(cell["X_obs_raw"], M)
    bs = D5.block_moment_bundle(cell["Xref_raw"], M, kind="cov")
    bt = D5.block_moment_bundle(cell["X_obs_raw"], M, kind="cov")

    models = fit_models(gs, Cs, M, n_fit=n_fit, seed=0)
    cal = domain_shift(gs, Cs, gt, Ct)

    E = {}
    E["A4"] = P2.a4_cost_tensor(bs, bt, M)
    E["KDE"] = cost_tensor(models["KDE"], gt, Ct, M, n_eval, cal=cal)
    E["GMM"] = cost_tensor(models["GMM"], gt, Ct, M, n_eval, cal=None)

    # deployed A4 decode (D2 branch unused by `recover` -> skipped)
    dec_a4 = FL.decode_cell(cell, with_full=False)
    bmap_a4 = np.asarray(dec_a4["bmap_saug"], np.int64)

    arms = {}

    def register(name, dens, bmap, order_info=None, extra=None):
        pred, sign, kvec = pred_sign_from(E[dens], bmap, M)
        ec = P2.eval_costs(E[dens], np.asarray(bmap), pi_true, sg_true, M)
        rec = dict(dens=dens, bmap=[int(x) for x in bmap],
                   block_top1=float(np.mean(np.asarray(bmap) == Tb)),
                   block_all=int(all(int(bmap[t]) == int(Tb[t]) for t in range(M))),
                   axis_top1=float(ec["axis"]), axis_all=int(ec["axis_all"]),
                   full_block=float(ec["full"]), full_exact=int(ec["full_all"]),
                   axis_vec=[int(x) for x in ec["axis_vec"]],
                   full_vec=[int(x) for x in ec["full_vec"]],
                   k_vec=[int(x) for x in kvec],
                   pred=[int(x) for x in pred], sign=[int(x) for x in sign],
                   order=order_info)
        if extra:
            rec.update(extra)
        return rec

    # ---- A4 (control, same `recover` operator) --------------------------- #
    arms["A4"] = register("A4", "A4", bmap_a4,
                          dict(method="deployed", bmap_source="D7.base_costs_saug"))

    # ---- within-block only, A4 block order (matched decomposition) ------- #
    for arm, dens in (("KDE_within", "KDE"), ("GMM_within", "GMM")):
        arms[arm] = register(dens, dens, bmap_a4,
                             dict(method="fixed", bmap_source="A4"))

    # ---- joint: density decides block order as well ---------------------- #
    for arm_prefix, dens in (("KDE", "KDE"), ("GMM", "GMM")):
        for mode in MODE:
            Blk = block_cost(E[dens], mode)
            bmap, info = solve_order(Blk, exact_enum=True)
            info = dict(info)
            info["mode"] = mode
            arms["%s_%s" % (arm_prefix, mode)] = register(
                dens, dens, bmap, info)

    # ---- F1 through `recover` | A (identical operator for every arm) ----- #
    model, K, yte = sds["model"], sds["K"], sds["y"][cell["ite"]]

    def f1(d):
        X = FL.aligned_from_observed(cell, "recover", "A", d)
        return float(FL._f1(model, X, yte, int(K)))

    f1s = {}
    f1s["clean"] = float(FL._f1(model, cell["Z_O"], yte, int(K)))
    for name in ARMS:
        a = arms[name]
        d = dec_with(dec_a4, a["pred"], a["sign"], a["bmap"])
        f1s[name] = f1(d)
        arms[name]["f1"] = f1s[name]
    dec_or = dec_with(dec_a4, cell["truth"], cell["sign_true"], Tb)
    f1s["oracle"] = f1(dec_or)
    f1s["A4_as_deployed_grav"] = None

    # ---- bookkeeping ------------------------------------------------------ #
    row = dict(ds=ds, fold=int(fold), perm_seed=int(perm_seed), M=M,
               n_ref=int(len(gs)), n_qry=int(len(gt)),
               n_eval=int(min(n_eval, len(gt))),
               kde_h=models["kde_h"], gmm_K=models["gmm_K"], cal=cal,
               Tb=[int(x) for x in Tb], bmap_a4=[int(x) for x in bmap_a4],
               arms=arms, f1=f1s,
               oracle_tensor_eq_ZO=bool(np.allclose(
                   FL.aligned_from_observed(cell, "recover", "A", dec_or),
                   cell["Z_O"])),
               secs=float(time.perf_counter() - t0))
    if verbose:
        print("[cell] %-20s f%d s%d M=%d | blk A4=%.2f KDE=%.2f GMM=%.2f | "
              "axis A4=%.3f KDE=%.3f GMM=%.3f | F1 A4=%.4f KDE=%.4f GMM=%.4f "
              "orc=%.4f cln=%.4f | Hb=%s Kg=%s (%.0fs)"
              % (ds, fold, perm_seed, M,
                 arms["A4"]["block_top1"], arms["KDE_lse"]["block_top1"],
                 arms["GMM_lse"]["block_top1"],
                 arms["A4"]["axis_top1"], arms["KDE_lse"]["axis_top1"],
                 arms["GMM_lse"]["axis_top1"],
                 f1s["A4"], f1s["KDE_lse"], f1s["GMM_lse"],
                 f1s["oracle"], f1s["clean"],
                 ["%.2f" % x for x in models["kde_h"]],
                 models["gmm_K"], row["secs"]), flush=True)
    return row


# ======================================================================== #
# 4.  summary
# ======================================================================== #
def summarize(rows, n_boot=8000, seed=17, out=sys.stdout):
    def P(*a):
        print(*a, file=out)

    # pooled per-arm means
    P("\n=== per-cell table (operator = `recover`|A for every arm) ===")
    hdr = ("%-20s %2s %2s | %6s %5s %5s | %5s %5s %5s | %5s %5s %5s | "
           "%6s %6s %6s %6s"
           % ("ds", "f", "M", "blkA4", "blkK", "blkG", "axA4", "axK", "axG",
              "fuA4", "fuK", "fuG", "F1A4", "F1K", "F1G", "F1orc"))
    P(hdr)
    for r in rows:
        a = r["arms"]
        P("%-20s %2d %2d | %6.2f %5.2f %5.2f | %5.2f %5.2f %5.2f | "
          "%5.2f %5.2f %5.2f | %6.4f %6.4f %6.4f %6.4f"
          % (r["ds"], r["fold"], r["M"], a["A4"]["block_top1"],
             a["KDE_lse"]["block_top1"], a["GMM_lse"]["block_top1"],
             a["A4"]["axis_top1"], a["KDE_lse"]["axis_top1"],
             a["GMM_lse"]["axis_top1"],
             a["A4"]["full_block"], a["KDE_lse"]["full_block"],
             a["GMM_lse"]["full_block"],
             a["A4"]["f1"], a["KDE_lse"]["f1"], a["GMM_lse"]["f1"],
             r["f1"]["oracle"]))

    P("\n=== variant table (lse = marginalised, min = max-projection) ===")
    P("%-12s %8s %8s %8s %8s %8s" % ("arm", "block", "axis", "full_blk",
                                      "full_cell", "F1"))
    for arm in ARMS:
        P("%-12s %8.4f %8.4f %8.4f %8.4f %8.4f"
          % (arm,
             float(np.mean([r["arms"][arm]["block_top1"] for r in rows])),
             float(np.mean([r["arms"][arm]["axis_top1"] for r in rows])),
             float(np.mean([r["arms"][arm]["full_block"] for r in rows])),
             float(np.mean([r["arms"][arm]["full_exact"] for r in rows])),
             float(np.mean([r["arms"][arm]["f1"] for r in rows]))))
    P("%-12s %8s %8s %8s %8s %8.4f" % ("clean", "-", "-", "-", "-",
                                        float(np.mean([r["f1"]["clean"]
                                                       for r in rows]))))
    P("%-12s %8.4f %8.4f %8.4f %8.4f %8.4f"
      % ("oracle", 1.0, 1.0, 1.0, 1.0,
         float(np.mean([r["f1"]["oracle"] for r in rows]))))

    # paired stats
    stats = {}
    P("\n=== paired Delta vs A4 (cell-level, library-cluster bootstrap "
      "n=%d seed=%d) ===" % (n_boot, seed))
    for metric in METRICS:
        P("\n-- %s --" % metric)
        for arm in ARMS[1:]:
            d_by_lib = {}
            for r in rows:
                d_by_lib.setdefault(r["ds"], []).append(
                    r["arms"][arm][metric] - r["arms"]["A4"][metric])
            st = P2.stats_for(d_by_lib, n_boot=n_boot, seed=seed)
            st["cell_level"] = P2.cell_level(
                [r["arms"][arm][metric] - r["arms"]["A4"][metric]
                 for r in rows])
            st["per_library"] = {k: float(np.mean(v))
                                 for k, v in d_by_lib.items()}
            st["n_lib_positive"] = int(sum(1 for v in d_by_lib.values()
                                           if float(np.mean(v)) > 0))
            stats["%s|%s" % (metric, arm)] = st
            P("%-12s mean=%+.4f  boot95%%=[%+.4f,%+.4f]  t95%%=[%+.4f,%+.4f]  "
              "signflip_p=%.4f  cell_p=%.4f  libs>0: %d/%d"
              % (arm, st["mean"], st["ci_boot"][0], st["ci_boot"][1],
                 st["ci_t"][0], st["ci_t"][1], st["signflip_p"],
                 st["cell_level"]["p"], st["n_lib_positive"], len(d_by_lib)))
            P("             per-library: " + ", ".join(
                "%s=%+.3f" % (k, v) for k, v in sorted(st["per_library"].items())))

    # decomposition: joint - within, and within - A4
    P("\n=== decomposition (F1, same cells, same operator) ===")
    for arm_j, arm_w in (("KDE_lse", "KDE_within"), ("KDE_min", "KDE_within"),
                         ("GMM_lse", "GMM_within"), ("GMM_min", "GMM_within")):
        d_joint = [r["arms"][arm_j]["f1"] - r["arms"][arm_w]["f1"] for r in rows]
        d_within = [r["arms"][arm_w]["f1"] - r["arms"]["A4"]["f1"] for r in rows]
        P("%-10s within-A4=%+.4f   joint-within=%+.4f   joint-A4=%+.4f"
          % (arm_j, float(np.mean(d_within)), float(np.mean(d_joint)),
             float(np.mean(d_within)) + float(np.mean(d_joint))))

    # order-solver audit
    P("\n=== block-order solver audit ===")
    for arm in ("KDE_lse", "KDE_min", "GMM_lse", "GMM_min"):
        meth = [r["arms"][arm]["order"]["method"] for r in rows]
        em = [r["arms"][arm]["order"].get("enum_match") for r in rows]
        imp = [r["arms"][arm]["order"]["n_2opt_improve"] for r in rows]
        P("%-9s methods=%s  enum==hungarian on %d/%d enum cells  2opt_improve=%d"
          % (arm, sorted(set(meth)),
             sum(1 for x in em if x == 1),
             sum(1 for x in em if x is not None), int(sum(imp))))
    P("cells M<=5: %d, M>5: %d" % (sum(1 for r in rows if r["M"] <= 5),
                                   sum(1 for r in rows if r["M"] > 5)))
    P("oracle tensor == Z_O on all cells: %s"
      % all(r["oracle_tensor_eq_ZO"] for r in rows))
    return stats


# ======================================================================== #
# 5.  main
# ======================================================================== #
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--perm-seeds", default="1")
    ap.add_argument("--n-fit", type=int, default=1200)
    ap.add_argument("--n-eval", type=int, default=1200)
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_cmttta_full.json"))
    ap.add_argument("--jsonl",
                    default=os.path.join(HAR, "review", "_cmttta_full_cells.jsonl"))
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)

    dss = tuple(x for x in (a.only.split(",") if a.only else LIB9) if x)
    folds = [int(x) for x in a.folds.split(",")]
    pseeds = [int(x) for x in a.perm_seeds.split(",")]
    rows = []
    t_start = time.perf_counter()
    with open(a.jsonl, "w", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            for fo in folds:
                if fo >= nf:
                    continue
                tm = time.perf_counter()
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                sds = dict(model=model, K=int(K), st=st, y=PAR.y_of(st))
                print("[model] %-20s f%d K=%d %.1fs"
                      % (ds, fo, K, time.perf_counter() - tm), flush=True)
                for ps in pseeds:
                    r = process_cell(ds, fo, sds, perm_seed=ps,
                                     n_fit=a.n_fit, n_eval=a.n_eval)
                    rows.append(r)
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()

    stats = summarize(rows)
    payload = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"),
                   argv=list(argv), n_cells=len(rows),
                   n_libs=len({r["ds"] for r in rows}),
                   perm_seeds=pseeds, stats=stats, rows=rows,
                   elapsed_s=float(time.perf_counter() - t_start))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print("\nwrote %s\nwrote %s" % (a.out, a.jsonl))


if __name__ == "__main__":
    main(sys.argv[1:])
