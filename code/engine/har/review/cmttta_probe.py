"""cmttta_probe.py -- mechanism probe for candidate (5) CM-TTA (training-free).

QUESTION
--------
Within-block 48-element signed axis permutations are unknown.  The existing A4
decoder scores the 48 candidates with the analytic two moments (block DC
`g` = gravity projection, block covariance `Cov`) via
`deep3_lib.axis_scores(g_s, Cs, g_t, Ct)`.  Candidate (5) claims that a *source
marginal density* p_S(features) fitted on source windows is a better scoring
function.  This probe compares the two, **with the true block order fixed**
(Tb from par_lib.truth_parts).  Fixing the true block order makes this a
MECHANISM test, NOT a deployable claim.

CONVENTIONS (load-bearing)
--------------------------
* fair_lib._within calls `axis_scores(bs[s], bt[t])`, i.e. SP48[k] acts on the
  SOURCE block and is compared with the TARGET block:  u_t ~ P u_s,
  C_t ~ P C_s P^T.  Therefore P = SP48[k] maps source -> target.
* Generative density of the observed target features under the source marginal:
      p(f_t | s, P) = N(f_t ; rho(P) mu_s, rho(P) Sigma_s rho(P)^T)
  which equals N(rho(P)^T f_t ; mu_s, Sigma_s).  We therefore inverse-transform
  the observed per-window features with Q = P^T before evaluating log N(.|mu_s,
  Sigma_s).  The opposite direction is *also* computed (analytically it equals
  the correct score at P^{-1}) and reported as a direction self-check.
* Per-window feature vector (PRIMARY, exactly the task's suggestion):
      f = [g(3), eigvalsh(Cov)(3), log trace(Cov)(1)]  (7 dims).
  Only g is orientation-carrying; the spectrum/log-energy model the activity
  mix.  A SECONDARY sensitivity arm uses the full 9-dim moment vector
  [g, vech(Cov)] -- this keeps the covariance orientation but, as diagnosed
  below, performs much worse.
* Density model: per source block, multivariate Gaussian fitted on the source
  window features with a relative jitter 1e-6 * (trace(Sigma)/d) * I for
  numerical stability (a plain 1e-6*I is scale dependent across libraries).

METRIC
------
Per block: top1 is correct iff SP48_CLASS[k] equals the true within-block axis
permutation pi_true[t] (as specified).  We additionally report a stricter
`full_k` variant (pi AND sign) as a secondary column.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _p in (os.path.join(HAR, "par"), os.path.join(HAR, "fair")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import fair_lib as FL           # noqa: E402  (inserts har sub-dirs on sys.path)
import deep3_lib as D3          # noqa: E402
import deep5_lib as D5          # noqa: E402
import par_lib as PAR           # noqa: E402

LIB9 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi", "xd_UCI_HAR_multi",
        "xd_WISDM_multi", "xd_RealWorld_multi", "xd_Opportunity_multi",
        "xd_HHAR", "xd_Capture24")
TRI = np.triu_indices(3)
N48 = len(D3.SP48)
assert N48 == 48


# --------------------------------------------------------------------------- #
# per-window equivariant features
# --------------------------------------------------------------------------- #
def block_window_feats(Xraw, M):
    """(n,C,T) -> g (n,M,3) per-window DC and Cov (n,M,3,3) per-window cov."""
    X = np.asarray(Xraw, np.float64)
    n, C, T = X.shape
    assert C == 3 * M
    g = X.mean(axis=2).reshape(n, M, 3)
    Cov = np.empty((n, M, 3, 3), np.float64)
    for m in range(M):
        Y = X[:, 3 * m:3 * m + 3, :]
        Y = Y - Y.mean(axis=2, keepdims=True)
        Cov[:, m] = np.einsum("nat,nbt->nab", Y, Y) / T
    return g, Cov


def _feat_inv(g, C):
    """PRIMARY: (g, eigvalsh(Cov), log trace) -- (n,7)."""
    ev = np.linalg.eigvalsh(C)
    le = np.log(np.maximum(np.trace(C, axis1=1, axis2=2), 1e-12))[:, None]
    return np.nan_to_num(np.concatenate([g, ev, le], axis=1),
                         nan=0.0, posinf=0.0, neginf=0.0)


def _feat_full(g, C):
    """SECONDARY: (g, vech(Cov)) -- (n,9)."""
    return np.nan_to_num(np.concatenate([g, C[:, TRI[0], TRI[1]]], axis=1),
                         nan=0.0, posinf=0.0, neginf=0.0)


def gauss_fit(F):
    mu = F.mean(axis=0)
    S = np.cov(F.T, bias=False)
    d = len(mu)
    jitter = 1e-6 * max(float(np.trace(S)) / d, 1e-12)
    S = S + jitter * np.eye(d)
    return mu, S


def gauss_logpdf(F, mu, S):
    L = np.linalg.cholesky(S)
    d = len(mu)
    y = np.linalg.solve(L, (F - mu).T)
    return -0.5 * (d * np.log(2.0 * np.pi) + 2.0 * np.sum(np.log(np.diag(L)))
                   + np.sum(y * y, axis=0))


def density_scores(g_t, C_t, mu_s, S_s, mode="inv"):
    """48 scores (lower = better) from the source marginal density.

    Candidate k -> P = SP48[k].  Correct generative direction: rho(P)^T f_t.
    mode="inv"  : f = [g, eigvalsh(Cov), log trace] (PRIMARY)
    mode="full" : f = [g, vech(Cov)]              (sensitivity)
    """
    n = len(g_t)
    ev = np.linalg.eigvalsh(C_t) if mode == "inv" else None
    le = (np.log(np.maximum(np.trace(C_t, axis1=1, axis2=2), 1e-12))[:, None]
          if mode == "inv" else None)
    F = np.empty((n, 7 if mode == "inv" else 9), np.float64)
    E = np.empty(N48, np.float64)
    for k in range(N48):
        Pm = D3.SP48[k]
        Q = Pm.T
        gq = g_t @ Q.T                                  # (Q g)^T rows
        if mode == "inv":
            F[:, :3] = gq
            F[:, 3:6] = ev
            F[:, 6:] = le
        else:
            Cq = np.einsum("ab,nbc,cd->nad", Q, C_t, Pm)  # P^T C P
            F[:, :3] = gq
            F[:, 3:] = Cq[:, TRI[0], TRI[1]]
        np.nan_to_num(F, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        E[k] = -float(gauss_logpdf(F, mu_s, S_s).mean())
    return E


def _mm(E):
    lo, hi = float(E.min()), float(E.max())
    return (E - lo) / (hi - lo) if hi > lo else np.zeros_like(E)


# --------------------------------------------------------------------------- #
# inverse table on the 48 group (for the direction self-check)
# --------------------------------------------------------------------------- #
def _build_inv():
    out = np.empty(N48, np.int64)
    for k in range(N48):
        hit = [j for j in range(N48) if np.array_equal(D3.SP48[j], D3.SP48[k].T)]
        assert len(hit) == 1
        out[k] = hit[0]
    return out


KINV = _build_inv()


def pi_of(k):
    return tuple(int(x) for x in D3.SP48_CLASS[k])


def full_k_of(pi, sg):
    return int(PAR.KTAB[(tuple(int(x) for x in pi), tuple(int(x) for x in sg))])


# --------------------------------------------------------------------------- #
# one cell
# --------------------------------------------------------------------------- #
def cell_probe(ds, fold, verbose=True):
    t0 = time.perf_counter()
    cell = FL.make_cell(ds, fold, level="signed")
    M = int(cell["M"])
    Tb, pi_true, sg_true = PAR.truth_parts(cell)
    bs = D5.block_moment_bundle(cell["Xref_raw"], M, kind="cov")
    bt = D5.block_moment_bundle(cell["X_obs_raw"], M, kind="cov")
    gs_w, Cs_w = block_window_feats(cell["Xref_raw"], M)
    gt_w, Ct_w = block_window_feats(cell["X_obs_raw"], M)

    blocks = []
    for t in range(M):
        s = int(Tb[t])
        # ---- A4 analytic two moments (true block order fixed) ----
        sc = D3.axis_scores(bs["g"][s], bs["Cov"][s], bt["g"][t], bt["Cov"][t],
                            1.0, 1.0)
        E4 = np.empty(N48, np.float64)
        for v, k, _eg, _ec in sc:
            E4[k] = v
        k4 = int(sc[0][1])
        # ---- source marginal density (primary: inv features) ----
        Fs = _feat_inv(gs_w[:, s], Cs_w[:, s])
        mu_s, S_s = gauss_fit(Fs)
        Ed = density_scores(gt_w[:, t], Ct_w[:, t], mu_s, S_s, mode="inv")
        kd = int(np.argmin(Ed))
        # ---- sensitivity: full moment vector (orientation of Cov included) --
        Ff = _feat_full(gs_w[:, s], Cs_w[:, s])
        mu_f, S_f = gauss_fit(Ff)
        Edf = density_scores(gt_w[:, t], Ct_w[:, t], mu_f, S_f, mode="full")
        kdf = int(np.argmin(Edf))
        # ---- fusion: per-block min-max normalised, equal weight ----
        Ef = _mm(E4) + _mm(Ed)
        kf = int(np.argmin(Ef))

        kt_ax = pi_true[t]
        kt_full = full_k_of(pi_true[t], sg_true[t])
        blocks.append(dict(
            t=t, s=s, n_ref=int(len(Fs)), n_qry=int(len(gt_w)),
            k_a4=k4, k_den=kd, k_den_fullcov=kdf, k_fuse=kf, k_true_full=kt_full,
            a4_ax=int(pi_of(k4) == tuple(kt_ax)),
            den_ax=int(pi_of(kd) == tuple(kt_ax)),
            den_fullcov_ax=int(pi_of(kdf) == tuple(kt_ax)),
            fuse_ax=int(pi_of(kf) == tuple(kt_ax)),
            a4_full=int(k4 == kt_full),
            den_full=int(kd == kt_full),
            fuse_full=int(kf == kt_full),
            agree_k=int(k4 == kd),
            agree_ax=int(pi_of(k4) == pi_of(kd)),
            # direction self-check: flipped score is exactly the correct score
            # at P^{-1}, so its argmin is KINV[k_den].
            agree_k_flipped=int(k4 == int(KINV[kd])),
            agree_ax_flipped=int(pi_of(k4) == pi_of(int(KINV[kd]))),
        ))

    row = dict(ds=ds, fold=int(fold), M=M, level="signed",
               n_ref=int(len(cell["Xref_raw"])), n_qry=int(len(cell["X_obs_raw"])),
               blocks=blocks,
               axis_top1_a4=float(np.mean([b["a4_ax"] for b in blocks])),
               axis_top1_den=float(np.mean([b["den_ax"] for b in blocks])),
               axis_top1_den_fullcov=float(np.mean([b["den_fullcov_ax"] for b in blocks])),
               axis_top1_fuse=float(np.mean([b["fuse_ax"] for b in blocks])),
               fullk_top1_a4=float(np.mean([b["a4_full"] for b in blocks])),
               fullk_top1_den=float(np.mean([b["den_full"] for b in blocks])),
               fullk_top1_fuse=float(np.mean([b["fuse_full"] for b in blocks])),
               agree_top1_k=float(np.mean([b["agree_k"] for b in blocks])),
               agree_top1_ax=float(np.mean([b["agree_ax"] for b in blocks])),
               agree_top1_k_flipped=float(np.mean([b["agree_k_flipped"] for b in blocks])),
               agree_top1_ax_flipped=float(np.mean([b["agree_ax_flipped"] for b in blocks])),
               secs=float(time.perf_counter() - t0))
    if verbose:
        print("[cell] %-20s f%d M=%d nref=%d nqry=%d  A4=%.3f den=%.3f "
              "den_fc=%.3f fuse=%.3f  agK=%.2f agAx=%.2f agKflip=%.2f (%.1fs)"
              % (ds, fold, M, row["n_ref"], row["n_qry"], row["axis_top1_a4"],
                 row["axis_top1_den"], row["axis_top1_den_fullcov"],
                 row["axis_top1_fuse"], row["agree_top1_k"],
                 row["agree_top1_ax"], row["agree_top1_k_flipped"], row["secs"]),
              flush=True)
    return row


# --------------------------------------------------------------------------- #
# cluster bootstrap (cluster = library)
# --------------------------------------------------------------------------- #
def cluster_boot(diffs_by_lib, n=8000, seed=17):
    keys = sorted(diffs_by_lib)
    sums = np.array([float(np.sum(diffs_by_lib[k])) for k in keys])
    cnts = np.array([len(diffs_by_lib[k]) for k in keys], np.int64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n, len(keys)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(n=n, seed=seed, n_clusters=len(keys),
                mean=float(means.mean()), lo=float(lo), hi=float(hi),
                boot_sd=float(means.std()))


def selftest_direction(ds="xd_DSADS_multi", fold=0):
    """Synthetic check of the transform direction: apply a known P0 to source
    windows, then the density argmin must be P0."""
    cell = FL.make_cell(ds, fold, level="signed")
    M = int(cell["M"])
    Tb, _pi, _sg = PAR.truth_parts(cell)
    gs, Cs = block_window_feats(cell["Xref_raw"], M)
    s = int(Tb[0])
    mu, S = gauss_fit(_feat_inv(gs[:, s], Cs[:, s]))
    ok = []
    for P0 in (3, 17, 35, 45):
        Pm = D3.SP48[P0]
        g2 = gs[:, s] @ Pm.T
        C2 = np.einsum("ab,nbc,dc->nad", Pm, Cs[:, s], Pm)
        ok.append(int(np.argmin(density_scores(g2, C2, mu, S))) == P0)
    return ok


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma separated dataset subset")
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--boot", type=int, default=8000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        ok = selftest_direction()
        print("synthetic direction selftest: %s" % ok)
        return
    dss = tuple(x for x in (a.only.split(",") if a.only else LIB9) if x)
    folds = [int(x) for x in a.folds.split(",")]

    rows = []
    for ds in dss:
        for f in folds:
            rows.append(cell_probe(ds, f))

    print("\n=== per (ds,fold) ===")
    print("ds,fold,M,nblk,A4,den,den_fullcov,fuse,A4_full,den_full,fuse_full")
    for r in rows:
        print("%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f"
              % (r["ds"], r["fold"], r["M"], len(r["blocks"]),
                 r["axis_top1_a4"], r["axis_top1_den"],
                 r["axis_top1_den_fullcov"], r["axis_top1_fuse"],
                 r["fullk_top1_a4"], r["fullk_top1_den"], r["fullk_top1_fuse"]))

    def pooled(key):
        v = [b[key] for r in rows for b in r["blocks"]]
        return float(np.mean(v)), len(v)

    print("\n=== pooled block-level (all cells) ===")
    for k in ("a4_ax", "den_ax", "den_fullcov_ax", "fuse_ax",
              "a4_full", "den_full", "fuse_full"):
        m, n = pooled(k)
        print("%-14s mean=%.4f  n_blocks=%d" % (k, m, n))

    print("\n=== direction self-check (vs A4 top1) ===")
    print("agreement at k level: correct-direction=%.3f  flipped=%.3f"
          % (float(np.mean([r["agree_top1_k"] for r in rows])),
             float(np.mean([r["agree_top1_k_flipped"] for r in rows]))))
    print("agreement at pi level: correct-direction=%.3f  flipped=%.3f"
          % (float(np.mean([r["agree_top1_ax"] for r in rows])),
             float(np.mean([r["agree_top1_ax_flipped"] for r in rows]))))

    d_by_lib = {}
    for r in rows:
        d_by_lib.setdefault(r["ds"], []).extend(
            [b["den_ax"] - b["a4_ax"] for b in r["blocks"]])
    boot = cluster_boot(d_by_lib, n=a.boot, seed=17)
    print("\n=== paired diff (density - A4), axis_top1, library-cluster bootstrap ===")
    print("mean=%.4f  95%%CI=[%.4f, %.4f]  n_boot=%d seed=17 clusters=%d"
          % (boot["mean"], boot["lo"], boot["hi"], boot["n"], boot["n_clusters"]))
    for k in sorted(d_by_lib):
        v = np.asarray(d_by_lib[k])
        print("  %-20s blocks=%2d  diff=%+.4f" % (k, len(v), float(v.mean())))

    d_by_lib_f = {}
    for r in rows:
        d_by_lib_f.setdefault(r["ds"], []).extend(
            [b["fuse_ax"] - b["a4_ax"] for b in r["blocks"]])
    boot_f = cluster_boot(d_by_lib_f, n=a.boot, seed=17)
    print("\n=== paired diff (fuse - A4), axis_top1 ===")
    print("mean=%.4f  95%%CI=[%.4f, %.4f]"
          % (boot_f["mean"], boot_f["lo"], boot_f["hi"]))

    d_by_lib_fc = {}
    for r in rows:
        d_by_lib_fc.setdefault(r["ds"], []).extend(
            [b["den_fullcov_ax"] - b["a4_ax"] for b in r["blocks"]])
    boot_fc = cluster_boot(d_by_lib_fc, n=a.boot, seed=17)
    print("\n=== paired diff (density_fullcov - A4), axis_top1 (sensitivity) ===")
    print("mean=%.4f  95%%CI=[%.4f, %.4f]"
          % (boot_fc["mean"], boot_fc["lo"], boot_fc["hi"]))

    # M == 1 subset (reported separately, as requested)
    m1 = [r for r in rows if r["M"] == 1]
    if m1:
        print("\n=== M==1 subset (reported separately) ===")
        for r in m1:
            print("%-20s f%d blocks=%d A4=%.3f den=%.3f fuse=%.3f"
                  % (r["ds"], r["fold"], len(r["blocks"]),
                     r["axis_top1_a4"], r["axis_top1_den"], r["axis_top1_fuse"]))
        print("M==1 pooled: A4=%.3f den=%.3f fuse=%.3f"
              % (np.mean([b["a4_ax"] for r in m1 for b in r["blocks"]]),
                 np.mean([b["den_ax"] for r in m1 for b in r["blocks"]]),
                 np.mean([b["fuse_ax"] for r in m1 for b in r["blocks"]])))

    print("\n=== conclusion ===")
    verdict = ("density > A4" if boot["lo"] > 0 else
               ("density < A4" if boot["hi"] < 0 else "no significant difference"))
    print("density vs A4 (axis_top1, paired, cluster bootstrap): %s" % verdict)
    print("NOTE: true block order Tb was FIXED from par_lib.truth_parts -> this is")
    print("      a MECHANISM test, NOT a deployable claim.")
    out = dict(rows=rows, pooled={k: pooled(k) for k in
                                  ("a4_ax", "den_ax", "den_fullcov_ax", "fuse_ax",
                                   "a4_full", "den_full", "fuse_full")},
               boot_den_minus_a4=boot, boot_fuse_minus_a4=boot_f,
               boot_den_fullcov_minus_a4=boot_fc, verdict=verdict,
               fixed_true_block_order=True)
    print("\n=== JSON ===")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
