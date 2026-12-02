"""cmttta_f1.py -- DOES the density-recovery axis advantage CASH OUT to macro-F1?

QUESTION (the only criterion for the CM-TTA headline)
-----------------------------------------------------
With the CORRECT representation ([unit(g), log|g|, logtr(C), vech(shape C)])
and a flexible density (KDE = K11, GMM = M11raw), the within-block axis_top1
rises from A4=0.7500 to K11=0.9286 (+17.9pp, cluster-bootstrap CI
[+1.85,+38.64], sign-flip p=0.039).  Does that translate into downstream
macro-F1 of the ALREADY TRAINED `concat` backbone?

PROTOCOL (as requested, identical to the audit `cmttta_probe2.py`)
------------------------------------------------------------------
For every cell (level="signed"):
  1. fit per-source-block densities on `Xref_raw` (n_fit=1200)
       K11    : Gaussian KDE, 11-dim, Scott bandwidth, 200 centres
                + median log|g| / logtr domain-shift calibration (probe2)
       M11raw : full-covariance GMM on the same 11-dim features, K by BIC,
                NO calibration
  2. score the 48 signed axis configs per (target block t, source block s):
       E[t,s,k] = -mean_w log p_s(P_k^T f_w^t)      (lower is better)
  3. FIXED BLOCK ORDER: bmap = dec["bmap_saug"] (the FGW block map used by
     `recover_grav|A`/`recover|A`), so the comparison is item-by-item with A4.
  4. dec_density = copy of dec with pred_recover/sign_recover replaced.
  5. macro-F1 with the SAME trained concat model (A7.get_model7(ds,"concat",
     fold,0,nf), the par_s2a path).

TWO DOWNSTREAM OPERATORS (both reported -- this is a finding, see below)
------------------------------------------------------------------------
  * `recover`      : X = std(reorder(X_obs, pred, sign))            (discrete only)
  * `recover_grav` : the above + per-block gravity realignment (continuous)

For level="signed" the corruption is a per-block signed permutation, so
`recover` is its exact inverse -- verified: pred=truth gives X == Z_O bit for
bit (max|diff|=0), F1 == clean|O.  `recover_grav` then applies an ADDITIONAL
rotation which is not part of the true transform; with pred=truth that
rotation *destroys* the input (UCI f0: clean 0.9355 -> 0.5683).  Therefore
`recover_grav` is anti-monotone in discrete-decode quality at this level and
cannot be used alone to judge a discrete decoder.  Both numbers are reported;
the verdict uses `recover` as primary and `recover_grav` as the
as-deployed cross-check.

SECONDARY "self": block order decoded by the density itself (exact M!
enumeration on the density log-cost) -- probe2's end-to-end arm.

STATS: Delta = F1(arm) - F1(A4), cell-level, library-cluster bootstrap
(n=8000, seed=17), per-library means, #libraries with positive mean Delta / 9.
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
           os.path.join(HAR, "review")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import fair_lib as FL            # noqa: E402
import deep3_lib as D3           # noqa: E402
import deep5_lib as D5           # noqa: E402
import deep7_lib as D7           # noqa: E402
import par_lib as PAR            # noqa: E402
import cmttta_probe2 as P2       # noqa: E402

LIB9 = P2.LIB9
OPS = ("recover", "recover_grav")
ARMS = ("K11", "M11raw", "K11_self", "M11raw_self")


def saug_bmap(cell):
    """The ONLY thing `recover*` takes from FL.decode_cell: bmap_saug.

    This is decode_cell's `D3.block_map(D7.base_costs_saug(Qf, Rf)[0], M)`.
    We skip decode_cell's D2 full-cost branch (unused by recover/recover_grav)
    because it dominates CPU time.
    """
    Xref_std = FL._std(cell["Xref_raw"], cell["mu"], cell["sd"])
    Rf = D5.feats(Xref_std)
    Qf = D5.feats(cell["Z_L"])
    base = D7.base_costs_saug(Qf, Rf)[0]
    return [int(x) for x in D3.block_map(base, int(cell["M"]))]


# ======================================================================== #
# 1.  density cost tensors (reuse probe2 code verbatim)
# ======================================================================== #
def build_costs(cell, n_fit=1200, n_eval=2000, n_kde=200, verbose=False):
    t0 = time.perf_counter()
    M = int(cell["M"])
    gs, Cs = P2.block_window_feats(cell["Xref_raw"], M)
    gt, Ct = P2.block_window_feats(cell["X_obs_raw"], M)
    bs = D5.block_moment_bundle(cell["Xref_raw"], M, kind="cov")
    bt = D5.block_moment_bundle(cell["X_obs_raw"], M, kind="cov")

    def sub(a, n):
        if len(a) <= n:
            return a
        idx = np.unique(np.linspace(0, len(a) - 1, n).astype(int))
        return a[idx]

    m_k11, m_gmm = [], []
    for s in range(M):
        F = P2.feat_m11(sub(gs[:, s], n_fit), sub(Cs[:, s], n_fit))
        m_k11.append(P2.KDEModel(ncenter=n_kde).fit(F))
        m_gmm.append(P2.GMMModel(seed=0).fit(F))

    lg_s = np.log(np.maximum(np.linalg.norm(gs.reshape(-1, 3), axis=1), 1e-12))
    lg_t = np.log(np.maximum(np.linalg.norm(gt.reshape(-1, 3), axis=1), 1e-12))
    lt_s = np.log(np.maximum(np.trace(Cs.reshape(-1, 3, 3), axis1=1, axis2=2), 1e-12))
    lt_t = np.log(np.maximum(np.trace(Ct.reshape(-1, 3, 3), axis1=1, axis2=2), 1e-12))
    cal_shift = dict(g_scale=None, C_scale=None,
                     logn_shift=float(np.median(lg_s) - np.median(lg_t)),
                     logtr_shift=float(np.median(lt_s) - np.median(lt_t)))

    E = {}
    E["A4"] = P2.a4_cost_tensor(bs, bt, M)
    E["K11"] = P2.density_cost_tensor(m_k11, gt, Ct, M, P2.feat_m11, P2.T_m11,
                                      n_kde, cal=cal_shift)
    E["M11raw"] = P2.density_cost_tensor(m_gmm, gt, Ct, M, P2.feat_m11,
                                         P2.T_m11, n_eval, cal=None)
    if verbose:
        print("    [costs] M=%d  %.1fs  K_gmm=%s"
              % (M, time.perf_counter() - t0, [m.K for m in m_gmm]), flush=True)
    return E


def pred_sign_from(E, bmap, M):
    """argmin-48 per target block -> (pred, sign, k_vec); mirrors decode_cell."""
    pred = np.empty(3 * M, np.int64)
    sign = np.ones(3 * M, np.int64)
    for t in range(M):
        s = int(bmap[t])
        k = int(np.argmin(E[t, s]))
        Pm = D3.SP48[k]
        pi = D3.SP48_CLASS[k]
        for b in range(3):
            pred[3 * t + b] = 3 * s + pi[b]
            sign[3 * t + b] = -1 if Pm[b, pi[b]] < 0 else 1
    return pred, sign


def dec_with(dec, pred, sign, bmap=None):
    d = dict(dec)
    d["pred_recover"] = np.asarray(pred, np.int64)
    d["sign_recover"] = np.asarray(sign, np.int64)
    if bmap is not None:
        d["bmap_saug"] = [int(x) for x in bmap]
    return d


# ======================================================================== #
# 2.  one cell
# ======================================================================== #
def process_cell(ds, fold, sds, n_fit=1200, n_eval=2000, n_kde=200,
                 verbose=True):
    t0 = time.perf_counter()
    cell = FL.make_cell(ds, int(fold), level="signed")
    M = int(cell["M"])
    Tb, pi_true, sg_true = PAR.truth_parts(cell)
    bmap = saug_bmap(cell)
    t_bmap = time.perf_counter()
    E = build_costs(cell, n_fit=n_fit, n_eval=n_eval, n_kde=n_kde,
                    verbose=verbose)
    t_costs = time.perf_counter()
    # exact reproduction of fair_lib.decode_cell's within-block decode
    pa4, sa4 = pred_sign_from(E["A4"], bmap, M)
    dec = dict(bmap_saug=bmap, pred_recover=pa4, sign_recover=sa4)
    if verbose:
        print("    [t] make_cell=%.1fs bmap=%.1fs costs=%.1fs"
              % (t_bmap - t0, t_bmap - t0, t_costs - t_bmap), flush=True)

    model, K = sds["model"], sds["K"]
    yte = sds["y"][cell["ite"]]

    def f1(d, op):
        X = FL.aligned_from_observed(cell, op, "A", d)
        return float(FL._f1(model, X, yte, int(K)))

    def dep_acc(pred, sign):
        pred = np.asarray(pred, np.int64); sign = np.asarray(sign, np.int64)
        tr = np.asarray(cell["truth"])[::3]
        return dict(ch=float(np.mean((pred == np.asarray(cell["truth"]))
                                     & (sign == np.asarray(cell["sign_true"])))),
                    axis=float(np.mean(pred[::3] // 3 == tr)),
                    sign=float(np.mean(sign == np.asarray(cell["sign_true"]))))

    out = dict(ds=ds, fold=int(fold), M=M, n_ref=int(len(cell["Xref_raw"])),
               n_qry=int(len(cell["X_obs_raw"])), bmap=bmap,
               f1={op: {} for op in OPS}, dep={}, axis_fixed={}, axis_Tb={},
               self_bmap={}, bmap_frac=float(np.mean(np.asarray(bmap) == Tb)))

    out["f1"]["clean"] = float(FL._f1(model, cell["Z_O"], yte, int(K)))

    # ---- A4 baseline = exactly `recover|A` and `recover_grav|A` ---------- #
    out["dep"]["A4"] = dep_acc(dec["pred_recover"], dec["sign_recover"])
    for op in OPS:
        out["f1"][op]["A4"] = f1(dec, op)

    # oracle = truth map through the SAME operator
    dec_or = dec_with(dec, cell["truth"], cell["sign_true"])
    for op in OPS:
        out["f1"][op]["oracle"] = f1(dec_or, op)
    out["oracle_tensor_eq_ZO"] = bool(np.allclose(
        FL.aligned_from_observed(cell, "recover", "A", dec_or), cell["Z_O"]))

    for arm in ("K11", "M11raw"):
        pred, sign = pred_sign_from(E[arm], bmap, M)
        d = dec_with(dec, pred, sign)
        out["dep"][arm] = dep_acc(pred, sign)
        for op in OPS:
            out["f1"][op][arm] = f1(d, op)
        out["axis_fixed"][arm] = P2.eval_costs(E[arm], np.asarray(bmap),
                                               pi_true, sg_true, M)["axis"]
        out["axis_Tb"][arm] = P2.eval_costs(E[arm], np.asarray(Tb),
                                            pi_true, sg_true, M)["axis"]
        # secondary: density-decoded block order
        bm_self = P2.best_assignment(P2.block_logcost(E[arm], density=True))
        pred_s, sign_s = pred_sign_from(E[arm], bm_self, M)
        ds_ = dec_with(dec, pred_s, sign_s, bmap=bm_self)
        out["dep"][arm + "_self"] = dep_acc(pred_s, sign_s)
        out["self_bmap"][arm] = [int(x) for x in bm_self]
        for op in OPS:
            out["f1"][op][arm + "_self"] = f1(ds_, op)

    out["axis_fixed"]["A4"] = P2.eval_costs(E["A4"], np.asarray(bmap), pi_true,
                                            sg_true, M)["axis"]
    out["axis_Tb"]["A4"] = P2.eval_costs(E["A4"], np.asarray(Tb), pi_true,
                                         sg_true, M)["axis"]
    out["secs"] = float(time.perf_counter() - t0)
    if verbose:
        print("[f1] %-20s f%d M=%d  clean=%.4f | rec A4=%.4f K11=%.4f "
              "M11raw=%.4f orc=%.4f | grav A4=%.4f K11=%.4f M11raw=%.4f "
              "orc=%.4f | dep_ch A4=%.2f K11=%.2f (%.1fs)"
              % (ds, fold, M, out["f1"]["clean"],
                 out["f1"]["recover"]["A4"], out["f1"]["recover"]["K11"],
                 out["f1"]["recover"]["M11raw"], out["f1"]["recover"]["oracle"],
                 out["f1"]["recover_grav"]["A4"],
                 out["f1"]["recover_grav"]["K11"],
                 out["f1"]["recover_grav"]["M11raw"],
                 out["f1"]["recover_grav"]["oracle"],
                 out["dep"]["A4"]["ch"], out["dep"]["K11"]["ch"],
                 out["secs"]), flush=True)
    return out


# ======================================================================== #
# 3.  summary
# ======================================================================== #
def summarize(rows, n_boot=8000, seed=17):
    stats = {}
    for op in OPS:
        print("\n################ operator = %s ################" % op)
        print("%-22s %2s %2s  %7s %7s %7s %7s  %7s %7s  %6s %6s"
              % ("ds", "f", "M", "A4", "K11", "M11raw", "oracle",
                 "dK11", "dM11", "axA4", "axK11"))
        for r in rows:
            f = r["f1"][op]
            print("%-22s %2d %2d  %.4f  %.4f  %.4f  %.4f  %+.4f %+.4f  "
                  "%.2f   %.2f"
                  % (r["ds"], r["fold"], r["M"], f["A4"], f["K11"],
                     f["M11raw"], f["oracle"], f["K11"] - f["A4"],
                     f["M11raw"] - f["A4"], r["axis_fixed"]["A4"],
                     r["axis_fixed"]["K11"]))

        print("\n-- paired Delta vs A4 (cell-level, library-cluster bootstrap)"
              " [%s] --" % op)
        for arm in ARMS:
            d_by_lib = {}
            for r in rows:
                d_by_lib.setdefault(r["ds"], []).append(
                    r["f1"][op][arm] - r["f1"][op]["A4"])
            st = P2.stats_for(d_by_lib, n_boot=n_boot, seed=seed)
            pos = sum(1 for v in d_by_lib.values() if float(np.mean(v)) > 0)
            st["per_library"] = {k: float(np.mean(v))
                                 for k, v in d_by_lib.items()}
            st["n_lib_positive"] = int(pos)
            stats["%s|%s" % (op, arm)] = st
            print("%-11s mean=%+.4f  95%%CI=[%+.4f,%+.4f]  signflip_p=%.4f  "
                  "libs>0: %d/%d"
                  % (arm, st["mean"], st["ci_boot"][0], st["ci_boot"][1],
                     st["signflip_p"], pos, len(d_by_lib)))
            print("            per-library: " + ", ".join(
                "%s=%+.3f" % (k, v) for k, v in
                sorted(st["per_library"].items())))

        d_or = [r["f1"][op]["oracle"] - r["f1"][op]["A4"] for r in rows]
        print("(oracle - A4) mean = %+.4f   [headroom of a perfect discrete "
              "decoder]" % float(np.mean(d_or)))

    print("\n=== diagnosis ===")
    for arm in ("A4", "K11", "M11raw"):
        ax = float(np.mean([r["axis_fixed"][arm] for r in rows]))
        ch = float(np.mean([r["dep"][arm]["ch"] for r in rows]))
        sg = float(np.mean([r["dep"][arm]["sign"] for r in rows]))
        tsg = float(np.mean([r["axis_Tb"][arm] for r in rows]))
        print("%-7s axis@bmap=%.4f  axis@Tb=%.4f  channel_exact=%.4f  "
              "sign_rate=%.4f" % (arm, ax, tsg, ch, sg))
    print("bmap_saug vs truth correct-block fraction: %.4f"
          % float(np.mean([r["bmap_frac"] for r in rows])))
    print("oracle tensor == Z_O on all cells:",
          all(r["oracle_tensor_eq_ZO"] for r in rows))
    print("clean|O mean F1 = %.4f" % float(np.mean([r["f1"]["clean"]
                                                    for r in rows])))
    return stats


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--n-fit", type=int, default=1200)
    ap.add_argument("--n-eval", type=int, default=2000)
    ap.add_argument("--n-kde", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(HAR, "review", "_cmttta_f1.json"))
    ap.add_argument("--jsonl",
                    default=os.path.join(HAR, "review", "_cmttta_f1_cells.jsonl"))
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    import align7_lib as A7

    dss = tuple(x for x in (a.only.split(",") if a.only else LIB9) if x)
    folds = [int(x) for x in a.folds.split(",")]
    rows = []
    with open(a.jsonl, "w", encoding="utf-8") as fh:
        for ds in dss:
            nf = int(D5.n_folds_for(ds))
            for fo in folds:
                if fo >= nf:
                    continue
                t0 = time.perf_counter()
                model, K, st = A7.get_model7(ds, "concat", fo, 0, nf)[:3]
                sds = dict(model=model, K=int(K), st=st, y=PAR.y_of(st))
                print("[model] %-20s f%d  K=%d  %.1fs"
                      % (ds, fo, K, time.perf_counter() - t0), flush=True)
                r = process_cell(ds, fo, sds, n_fit=a.n_fit, n_eval=a.n_eval,
                                 n_kde=a.n_kde)
                rows.append(r)
                fh.write(json.dumps(r) + "\n")
                fh.flush()

    stats = summarize(rows)
    payload = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), argv=list(argv),
                   n_cells=len(rows), n_libs=len({r["ds"] for r in rows}),
                   stats=stats, rows=rows)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print("\nwrote %s\nwrote %s" % (a.out, a.jsonl))


if __name__ == "__main__":
    main(sys.argv[1:])
