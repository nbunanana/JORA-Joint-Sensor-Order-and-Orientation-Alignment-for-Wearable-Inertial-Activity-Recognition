"""E2c-selfcal-gen: readout-free calibration of the large-shift gate.

The certificate statistic S0 and the injected-large scores depend only on the
source descriptor/NLL and the rotation estimator, not on the neural readout.
Verified: S0 from this pipeline matches e2c_gcont_score.py exactly on DSADS
(max |diff| = 0) even when the readout is absent.

This script therefore skips model training entirely. It only needs the fold's
index split and labels (for split_idx's class coverage), then runs the exact
g_cont per-block estimator on D, scores on Ex, and repeats with B injected
large proper rotations. Output decisions are joined to the main GPU endpoint
table for policy evaluation.

No target labels are used anywhere in the statistic or the threshold.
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
import g_cont as GC                        # noqa: E402
import xdom2_lib as X2                     # noqa: E402
from cmttta_v2 import split_idx            # noqa: E402
from pilot_p1c import PROPER               # noqa: E402
from rd_joint2 import cost_vec as rd_cost  # noqa: E402

I3 = np.eye(3)
_ANG = np.array([np.degrees(np.arccos(np.clip((MT.SP48[k][0, 0]
                + MT.SP48[k][1, 1] + MT.SP48[k][2, 2] - 1) / 2, -1, 1)))
                for k in range(48)])
BIG = np.array([int(k) for k in PROPER if _ANG[int(k)] >= 90.0])


def score_of(clean, D, Ex, mods, kinds, M):
    Ft = MT.build_Fs(ST.measures(clean[D], M), M, kinds)
    Rs = []
    for t in range(M):
        c = rd_cost(mods[t], Ft[t])
        k = int(PROPER[int(np.argmin(c[PROPER]))])
        Rs.append(GC.refine(mods[t], Ft[t], MT.SP48[k], kinds, MT.NB))
    F2 = MT.build_Fs(ST.measures(clean[Ex], M), M, kinds)
    dif = [GC.cost_R(mods[t], F2[t], I3, kinds, MT.NB)
           - GC.cost_R(mods[t], F2[t], Rs[t], kinds, MT.NB) for t in range(M)]
    return float(np.mean(dif)), Rs


def inject(clean, Gs, M):
    out = np.array(clean, copy=True)
    for t in range(M):
        out[:, 3 * t:3 * t + 3, :] = np.einsum(
            "ij,njt->nit", MT.SP48[Gs[t]], clean[:, 3 * t:3 * t + 3, :])
    return out


def _ang(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def run(libs, out, B=5, folds=None, archs=("T0", "G3", "G4", "K"),
        split="main"):
    rows = []
    for ds in libs:
        nf = int(MT.D5.n_folds_for(ds))
        use = folds if folds else list(range(nf))
        for fo in use:
            st = X2.in_domain_data(ds, fo, 0, nf)[0]
            y = PAR.y_of(st)
            for arch in archs:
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
                else:
                    cell, clean, M, mu, sd, tb, tk = MT.cell_setup(ds, fo, arch)

                if split == "lf":
                    n = len(cell["ite"])
                    cut = int(0.6 * n)
                    D, Ex = np.arange(cut), np.arange(cut, n)
                else:
                    D, Ex = split_idx(cell, ds, y[cell["ite"]])[:2]
                if len(D) < 8:
                    D = Ex.copy()
                kinds = MT.kinds_of("fq")
                mods = MT.fit_models(MT.build_Fs(
                    ST.measures(cell["Xref_raw"], M), M, kinds))

                S0, Rs0 = score_of(clean, D, Ex, mods, kinds, M)

                rng = np.random.default_rng(7000 + 97 * fo + len(arch)
                                            + ord(arch[0]))
                sinj = []
                for b in range(B):
                    Gs = BIG[rng.integers(0, len(BIG), M)]
                    s, _ = score_of(inject(clean, Gs, M), D, Ex, mods, kinds, M)
                    sinj.append(s)
                sinj = np.array(sinj)
                ratio = float(S0 / (np.median(sinj) + 1e-9))

                rows.append(dict(ds=ds, fold=int(fo), arch=arch, M=int(M),
                                 score=S0, sinj=[float(x) for x in sinj],
                                 ratio=ratio, split=split,
                                 ang=[_ang(R) for R in Rs0],
                                 tau_self=float(np.percentile(sinj, 5)),
                                 keep_self=bool(S0 > np.percentile(sinj, 5)),
                                 keep_ratio=bool(ratio > 0.2)))
                print("[gen] %-18s f%d %-3s | S0 %+7.2f | inj med %7.2f "
                      "min %7.2f | r %5.3f"
                      % (ds, fo, arch, S0, np.median(sinj), sinj.min(), ratio),
                      flush=True)

    json.dump(rows, open(out, "w"), indent=1)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--B", type=int, default=5)
    ap.add_argument("--folds", default="")
    ap.add_argument("--archs", default="T0,G3,G4,K")
    ap.add_argument("--split", default="main", choices=("main", "lf"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "out_e2c_selfcal_gen.json"))
    A = ap.parse_args()
    fl = [int(x) for x in A.folds.split(",") if x != ""] or None
    ar = tuple(x for x in A.archs.split(",") if x)
    run([x for x in A.libs.split(",") if x], A.out, A.B, fl, ar, A.split)
    print("E2C_SELFCAL_GEN_DONE")
