"""align3_lib -- coverage/ablation extension of the relational-alignment study.

Builds on D:\\HU_PAPER\\har\\align2\\align2_lib.py (relation features, FGW, EM)
which builds on align_lib.py (permutation convention, G_exact search, marginal
signature, recovery stats, folds).  Nothing shared is modified.

NEW IN ALIGN3
-------------
  * permutation-ensembling control  (test-time average over K random channel
    orders / subsets; NO identification)                                    [baseline 1]
  * invariant baseline family (setenc / setlev / setfix_lev) and order-
    sensitive family (concat / official TinyHAR / RF) evaluated in the SAME
    protocol (channels unknown-order at test time)
  * reproduced `cfhar` (Channel-Free HAR, h2h\\h2h_lib.py) as baseline        [baseline 2]
  * majority-class prior anchor
  * Mixup regularised control ("is the alignment gain just regularisation?") [baseline 5]
  * S3 subset / drop-out scenario (k channels unavailable at test time)
  * signature-set / cost-composition / window-count ablations
  * alignment-tax curve for all five stores

LABEL-FREE DISCIPLINE
    every identity-inference entry point calls `A2.assert_no_labels` and only
    sees input windows / feature bundles.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

HAR = os.environ["JORA_HAR_CODE"]
for _p in (HAR, os.path.join(HAR, "align"), os.path.join(HAR, "align2"),
           os.path.join(HAR, "xdom2"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "sym"), os.path.join(HAR, "fix"),
           os.path.join(HAR, "h2h"), os.path.join(HAR, "hyb"),
           os.path.join(HAR, "paper"), os.path.join(HAR, "final")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import align_lib as A            # noqa: E402
import align2_lib as A2          # noqa: E402
import xdom_lib as L             # noqa: E402
import xdom2_lib as X2           # noqa: E402
import sym_lib as S              # noqa: E402

CFG = dict(A.CFG)
N_FOLDS = A.N_FOLDS
FAMILIES = A.FAMILIES
LOSS = ["perm_sensor", "perm_axis_global", "perm_axis_within"]   # in G_exact
ALL_DS = ["xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
          "xd_Opportunity_multi", "xd_RealWorld_multi"]


# =========================================================================== #
# permutation ensembling  (baseline 1) -- test-time, no identification
# =========================================================================== #
def _softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(1, keepdims=True), 1e-300)


@torch.no_grad()
def ens_probs(model, X, K, seed, mode="perm", bs=1024):
    """Average softmax over K random channel re-orderings (`perm`) or random
    (C-1)-subsets (`sub`) of the OBSERVED input X (n,C,T).  K=1, perm == B."""
    rng = np.random.default_rng(int(seed))
    C = X.shape[1]
    acc = None
    for _ in range(int(K)):
        if mode == "perm" and C > 1:
            p = rng.permutation(C)
            Xk = np.ascontiguousarray(X[:, p, :])
        elif mode == "sub" and C > 2:
            keep = np.sort(rng.choice(C, size=C - 1, replace=False))
            q = rng.permutation(len(keep))
            Xk = np.ascontiguousarray(X[:, keep[q], :])
        else:
            Xk = X
        pr = _softmax(L.predict_logits(model, Xk, bs=bs))
        acc = pr if acc is None else acc + pr
    return acc / float(K)


# =========================================================================== #
# S3 : subset / drop-out scenario
# =========================================================================== #
def gen_kept(C, k, seed):
    """Random subset of C-k available channels, returned in canonical order."""
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(C, size=C - int(k), replace=False))


def hung_rect(cost):
    """Rectangular assignment: cost (n_row, n_col), n_row <= n_col."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(np.asarray(cost, np.float64))
    pred = np.empty(cost.shape[0], np.int64)
    pred[r] = c
    return pred


def _block_capacity_cost(cost, M):
    """Restrict each target row to its best source BLOCK (capacity 3 per block),
    the drop-out analogue of the G_exact = S_3 wr S_M constraint."""
    Ca, C = cost.shape
    if not M or C != 3 * M:
        return cost
    bc = cost.reshape(Ca, M, 3).min(2)          # (Ca, M) closest axis in block
    rep = np.repeat(bc, 3, axis=1)              # (Ca, 3M) capacity 3 / block
    pred_blk = hung_rect(rep)
    out = np.full((Ca, C), 1e6, np.float64)
    for j in range(Ca):
        s = pred_blk[j] // 3
        out[j, s * 3:s * 3 + 3] = cost[j, s * 3:s * 3 + 3]
    return out


def infer_partial(Qf, Rf, algo="joint", M=None, norm="dim"):
    """Assign the Ca available target channels to C source slots (injective)."""
    A2.assert_no_labels(Qf)
    A2.assert_no_labels(Rf)
    Qn = A2.node_features(Qf)
    Rn = A2.node_features(Rf)
    if algo == "flat_msig":
        cost = A2.node_cost(np.asarray(Qf["msig"]), np.asarray(Rf["msig"]), norm)
    elif algo == "flat_node":
        cost = A2.node_cost(Qn, Rn, norm)
    elif algo == "gexpart":
        cost = _block_capacity_cost(A2.node_cost(Qn, Rn, norm), M)
    else:
        raise KeyError(algo)
    return hung_rect(cost), cost


def place_kept(Xa, pred, C):
    """(n,Ca,T) available channels -> (n,C,T) with channel j at slot pred[j]."""
    n, Ca, T = Xa.shape
    Xf = np.zeros((n, C, T), np.float32)
    Xf[:, pred, :] = Xa
    return Xf


def partial_stats(pred, true_slots):
    p = np.asarray(pred)
    t = np.asarray(true_slots)
    return dict(top1=float((p == t).mean()), exact=bool(np.array_equal(p, t)),
                n_avail=int(len(t)))


# =========================================================================== #
# models / baselines (generic builder)
# =========================================================================== #
def build_generic(name, cmax, K, T, cfhar_variant="cfhar"):
    """Return (model, kind) with kind in {'sensitive','invariant','rf','cfhar'}."""
    if name in ("concat", "shamperm"):
        return S.build("concat", K, T, S.all_matches(cmax, K, T)), "sensitive"
    if name == "setenc":
        return S.build("setenc", K, T, S.all_matches(cmax, K, T)), "invariant"
    if name == "setlev":
        return S.build("setlev", K, T, S.all_matches(cmax, K, T)), "invariant"
    if name == "pad":
        return L.PadTinyHAR(cmax, K, T), "sensitive"
    if name == "tinierhar":
        from models.tinierhar import TinierHAR
        return TinierHAR(cmax, K, T), "sensitive"
    if name == "rf":
        return None, "rf"
    if name.startswith("cfhar"):
        return ("cfhar", cfhar_variant), "cfhar"
    if name.startswith("setfix"):
        import fix_lib as Fx
        m = Fx.match_all_fix(cmax, K, T)
        mod, _ = Fx.build_fix(name, cmax, K, T, m)
        return mod, "invariant"
    raise KeyError(name)


# ---- cfhar glue ------------------------------------------------------------
def cfhar_setup(name, K, C, T, variant):
    import h2h_lib as HH
    chans, positions = HH.store_channel_catalog(name)
    vocab = HH.make_vocab([chans], [positions])
    n_pos, n_lat, n_sen, n_ax = HH.vocab_sizes(vocab)
    mids = HH.meta_ids(chans, positions, vocab)[:C]
    match = HH.match_cfhar(C, K, T, n_pos, n_sen, variant)
    model = HH.build_cfhar(C, K, T, n_pos, n_sen, variant, m=match)
    model.set_meta(mids)
    return model, mids, match, HH


# ---- RF glue ---------------------------------------------------------------
def rf_fit(Xtr, ytr, seed=42):
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=100, max_depth=8,
                                min_samples_leaf=10, random_state=seed, n_jobs=1)
    rf.fit(L.rf_features(Xtr), np.asarray(ytr))
    return rf


def rf_probs(rf, X):
    from sklearn.ensemble import RandomForestClassifier  # noqa: F401
    return rf.predict_proba(L.rf_features(X))


def reslice_feat(Xfeat, C, pred):
    """Channel-block (13 cols/channel) feature matrix -> reordered by pred."""
    Fd = 13
    return Xfeat.reshape(len(Xfeat), C, Fd)[:, pred, :].reshape(len(Xfeat), C * Fd)


# =========================================================================== #
# Mixup training (generic-regularisation control)  (baseline 5)
# =========================================================================== #
def train_mixup(model, Xtr, ytr, Xva, yva, K, seed, cfg=CFG, alpha=0.2):
    L._seed_all(seed)
    if L.DET:
        L._det()
    DEV = L.DEVICE
    model = model.to(DEV)
    cw = L._class_weights(ytr, K)
    Xtr = torch.from_numpy(np.ascontiguousarray(Xtr))
    ytr = torch.from_numpy(np.asarray(ytr)).long()
    Xva = torch.from_numpy(np.ascontiguousarray(Xva))
    n = Xtr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["max_epochs"]))
    gen = torch.Generator().manual_seed(seed)
    lossfn = nn.CrossEntropyLoss(weight=cw, reduction="none")
    best_f1, best_sd, bad, ep_run = -1.0, None, 0, 0
    t0 = time.time()
    for ep in range(cfg["max_epochs"]):
        ep_run = ep + 1
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg["bs"]):
            idx = perm[i:i + cfg["bs"]]
            xb = Xtr[idx].to(DEV)
            yb = ytr[idx].to(DEV)
            lam = float(np.random.default_rng(seed * 131 + ep * 17 + i).beta(alpha, alpha))
            perm2 = torch.randperm(xb.shape[0], generator=gen)
            xb2 = lam * xb + (1 - lam) * xb[perm2]
            opt.zero_grad(set_to_none=True)
            out = model(xb2)
            loss = lam * lossfn(out, yb) + (1 - lam) * lossfn(out, yb[perm2])
            loss.mean().backward()
            opt.step()
        sched.step()
        f1 = L.macro_f1_n(yva, L.predict_logits(model, Xva).argmax(1), K)
        if f1 > best_f1 + 1e-6:
            best_f1, bad = f1, 0
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model, dict(best_val_f1=best_f1, epochs_run=ep_run,
                       train_seconds=time.time() - t0)


# =========================================================================== #
# feature bundles (cached per window set)
# =========================================================================== #
def feats(X, max_windows=None):
    kw = {} if max_windows is None else dict(max_windows=int(max_windows))
    return A2.relation_features(X, **kw)


# =========================================================================== #
# downstream evaluation: four arms (+ ensembling, + baselines) with training
# =========================================================================== #
def _f1(model, X, yte, K):
    return float(L.macro_f1_n(yte, L.predict_logits(model, X).argmax(1), K))


def run_down_once(name, model_name, fold, seed, cfg=None, families=LOSS,
                  perm_seeds=(1, 2), ens_Ks=(5, 10, 25, 50),
                  s3_ks=(1, 3, 5), cmax=None, cfhar_variant="cfhar",
                  alpha=0.75, do_s3=True, do_ens=True, test_cap=12000,
                  ens_sub=False):
    """Train one model on canonical order; evaluate the unknown-order test.

    Arms per permutation family:  B no-align / C oracle / D inferred(aligned)
    plus K-ensembling curves and the S3 (drop-out) scenario.
    """
    cfg = dict(cfg or CFG)
    L._seed_all(seed)
    if L.DET:
        L._det()
    st, y, itr, iva, ite, K = X2.in_domain_data(name, fold, seed, N_FOLDS)
    ite = L.cap_idx(ite, test_cap, seed=99)
    Xtr, ytr = L.materialize(name, itr), y[itr]
    Xva, yva = L.materialize(name, iva), y[iva]
    Xte, yte = L.materialize(name, ite), y[ite]
    C = Xtr.shape[1]
    M = C // 3
    cmax = int(cmax or C)

    kind = None
    rf = None
    hh = mids = None
    if model_name == "rf":
        kind = "rf"
        rf = rf_fit(Xtr, ytr, seed=seed)
        hist = dict(train_seconds=0.0, epochs_run=0, best_val_f1=float("nan"))
    elif model_name.startswith("cfhar"):
        kind = "cfhar"
        model, mids, match, hh = cfhar_setup(name, K, C, st["T"], cfhar_variant)
        L._seed_all(seed)
        model, hist = hh.train_cfhar(model, Xtr, ytr, Xva, yva, K, seed, cfg, meta=mids)
    elif model_name == "mixup":
        kind = "sensitive"
        model = S.build("concat", K, st["T"], S.all_matches(cmax, K, st["T"]))
        L._seed_all(seed)
        model, hist = train_mixup(model, Xtr, ytr, Xva, yva, K, seed, cfg)
    else:
        model, kind = build_generic(model_name, cmax, K, st["T"], cfhar_variant)
        L._seed_all(seed)
        aug = X2.aug_perm if model_name == "shamperm" else None
        model, hist = X2.train_model(model, Xtr, ytr, Xva, yva, K, seed, cfg, aug=aug)

    # unified evaluation of a (possibly reordered) full-C test tensor
    CFMETA = (kind == "cfhar")

    def predict_logits(X, meta=None):
        if kind == "rf":
            return np.log(np.maximum(rf_probs(rf, X), 1e-12))
        if kind == "cfhar":
            return hh.cfhar_logits(model, X, mids if meta is None else meta)
        return L.predict_logits(model, X)

    def score(X, meta=None):
        return float(L.macro_f1_n(yte, predict_logits(X, meta).argmax(1), K))

    def ens_curve(X, Ks, sseed, mode="perm"):
        """Single pass up to max(Ks) random orders, recording metrics at each K
        in Ks (so K=50 reuses the first 25 passes for K=25 ...)."""
        rng = np.random.default_rng(int(sseed))
        Cn = X.shape[1]
        acc = None
        votes = []
        res = {}
        Ks = sorted(int(k) for k in Ks)
        for t in range(1, Ks[-1] + 1):
            if mode == "perm" and Cn > 1:
                p = rng.permutation(Cn)
                Xk = np.ascontiguousarray(X[:, p, :])
            elif mode == "sub" and Cn > 2:
                keep = np.sort(rng.choice(Cn, size=Cn - 1, replace=False))
                q = rng.permutation(len(keep))
                Xk = np.ascontiguousarray(X[:, keep[q], :])
            else:
                Xk = X
            lg = np.asarray(predict_logits(Xk))
            acc = _softmax(lg) if acc is None else acc + _softmax(lg)
            votes.append(lg.argmax(1))
            if t in Ks:
                probavg = float(L.macro_f1_n(yte, (acc / float(t)).argmax(1), K))
                V = np.stack(votes, 1)
                mv = np.array([np.bincount(r, minlength=K).argmax() for r in V])
                res[str(t)] = dict(probavg=probavg,
                                   vote=float(L.macro_f1_n(yte, mv, K)))
        return res

    n_params = (L.n_params(model) if kind != "rf" and model is not None else -1)
    out = dict(dataset=name, model=model_name, cfhar_variant=cfhar_variant,
               fold=int(fold), seed=int(seed), C=int(C), M=int(M), K=int(K),
               T=int(st["T"]), n_train=int(len(itr)), n_test=int(len(ite)),
               kind=kind, n_params=int(n_params), alpha=float(alpha),
               f1_clean=score(Xte),
               state_hash=(X2.state_hash(model) if kind != "rf" else "rf"),
               train_seconds=hist["train_seconds"], epochs_run=hist["epochs_run"],
               peak_rss_mb=L.peak_rss_mb(), perms={}, s3={}, ens={})

    # label-free reference features from source-train windows
    Rf = feats(Xtr)
    Rn = A2.node_features(Rf)
    Ds = A2.graph_dissim(Rf["pearson"])

    # ---- S1 / S2 : channel-order unknown ----
    f1_C = score(Xte, (mids if CFMETA else None))     # oracle is family-independent
    _P0 = A.gen_perm(C, "perm_sensor", A.perm_rng("perm_sensor", 1, C))
    assert np.array_equal(A.restore(A.apply_perm(Xte, _P0), _P0), Xte), \
        "oracle restore not exact"
    for fam in families:
        cells = []
        for ps in perm_seeds:
            P = A.gen_perm(C, fam, A.perm_rng(fam, ps, C))
            Xp = A.apply_perm(Xte, P)
            mP = (mids[P] if CFMETA else None)
            f1_B = score(Xp, mP)
            Qf = feats(Xp)
            Qn = A2.node_features(Qf)
            Dt = A2.graph_dissim(Qf["pearson"])
            # D: joint FGW + G_exact (the align2 primary method)
            Tj, _ = A2.fgw_matching(Rn, Qn, Ds, Dt, alpha=alpha, eps=0.05, n_outer=60)
            gw = A2._gw_grad(Dt, Ds, Tj)
            gw = gw / max(np.abs(gw).max(), 1e-12)
            cn = A2.node_cost(Qn, Rn, "dim")
            cost_j = (1 - alpha) * (cn / max(cn.max(), 1e-12)) + alpha * gw
            predD = A.gexact_to_pred(M, *A.gexact_search(cost_j, M)[1:])
            Xi = np.empty_like(Xp)
            Xi[:, predD, :] = Xp
            rec = dict(**A.recovery_stats(predD, P),
                       f1_inferred=score(Xi, (mids[predD] if CFMETA else None)),
                       pred=predD.tolist(), P=P.tolist())
            # flattened (no G_exact) D for the G_exact-contribution ablation
            predF = A.hungarian_assign(cost_j)
            XiF = np.empty_like(Xp)
            XiF[:, predF, :] = Xp
            rec_flat = dict(**A.recovery_stats(predF, P),
                            f1_inferred=score(XiF, (mids[predF] if CFMETA else None)))
            cells.append(dict(perm_seed=int(ps), P=P.tolist(),
                              f1_perm=f1_B, f1_oracle=f1_C, D=rec,
                              D_flat=rec_flat))
        out["perms"][fam] = cells

    # ---- ensembling curves (on the perm_sensor-permuted test) ----
    if do_ens and kind != "cfhar":
        fam = "perm_sensor"
        Xp = A.apply_perm(Xte, A.gen_perm(C, fam, A.perm_rng(fam, 1, C)))
        out["ens"]["perm"] = ens_curve(Xp, ens_Ks, 1000, "perm")
        if ens_sub and kind not in ("rf",):
            out["ens"]["sub"] = ens_curve(Xp, ens_Ks, 2000, "sub")

    # ---- alignment-tax curve (r = fraction of correctly restored channels) ----
    if kind == "sensitive":
        fam = "perm_sensor"
        P = A.gen_perm(C, fam, A.perm_rng(fam, 1, C))
        Xp = A.apply_perm(Xte, P)
        mP = (mids[P] if CFMETA else None)
        rng = np.random.default_rng(12345 + C)
        tax = {}
        for r in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
            kk = int(round(r * C))
            slots = rng.permutation(C)[:kk]
            Pall = A.gen_perm(C, "perm_axis_within", rng)
            pred = Pall.copy()
            pred[slots] = P[slots]
            Xi = np.empty_like(Xp)
            Xi[:, pred, :] = Xp
            tax["%.2f" % r] = score(Xi, (mids[pred] if CFMETA else None))
        out["tax"] = dict(r=tax, f1_perm=score(Xp, mP),
                          f1_clean=out["f1_clean"])

    # ---- S3 : drop-out ----
    if do_s3 and kind != "cfhar":
        for k in s3_ks:
            if not (1 <= k <= C - 3):
                continue
            kept = gen_kept(C, k, 700 + k)
            Xa = np.ascontiguousarray(Xte[:, kept, :])
            # additional unknown reorder of the kept channels
            perm_a = np.random.default_rng(900 + k).permutation(len(kept))
            Xap = np.ascontiguousarray(Xa[:, perm_a, :])
            true_slots = kept[perm_a]                       # slot j holds this origin
            f1B = score(np.ascontiguousarray(_pad_to(Xap, C)))
            Xc = place_kept(Xap, true_slots, C)
            f1C = score(Xc)
            Qf = feats(Xap)
            pd, _ = infer_partial(Qf, Rf, "flat_node", M)
            pg, _ = infer_partial(Qf, Rf, "gexpart", M)
            pm, _ = infer_partial(Qf, Rf, "flat_msig", M)
            f1D = score(place_kept(Xap, pd, C))
            f1G = score(place_kept(Xap, pg, C))
            f1M = score(place_kept(Xap, pm, C))
            ens3 = ens_curve(np.ascontiguousarray(_pad_to(Xap, C)), (5,), 5000, "perm")
            out["s3"][str(k)] = dict(
                kept=kept.tolist(), perm_a=perm_a.tolist(),
                f1_A_invariant=out["f1_clean"],
                # raw Ca-channel input (meaningful for C-flexible invariant models);
                # fixed-C-feature models (rf/tinierhar) reuse the padded arm
                f1_native=(score(np.ascontiguousarray(Xap)) if kind == "invariant" else f1B),
                f1_B=f1B, f1_C=f1C,
                D_joint=dict(**partial_stats(pd, true_slots), f1=f1D),
                D_gexpart=dict(**partial_stats(pg, true_slots), f1=f1G),
                D_msig=dict(**partial_stats(pm, true_slots), f1=f1M),
                ens=ens3)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _pad_to(X, C):
    """Pad/truncate (n,C',T) to exactly C channels (zeros)."""
    n, Cc, T = X.shape
    if Cc == C:
        return X
    if Cc > C:
        return X[:, :C, :]
    out = np.zeros((n, C, T), np.float32)
    out[:, :Cc, :] = X
    return out


# =========================================================================== #
# recovery-only ablations (no training) -- S1/S2 + alpha + cost + windows
# =========================================================================== #
def recovery_cell(Xref, Xq0, C, fam, ps, alpha_list=(0.0, .25, .5, .75, .9, 1.0),
                  win_list=(50, 100, 250, 500, 1000, 2000, 4000)):
    """All recovery diagnostics for one (ref, query, family, perm_seed)."""
    M = C // 3
    P = A.gen_perm(C, fam, A.perm_rng(fam, ps, C))
    Rf = feats(Xref)
    Qf = feats(A.apply_perm(Xq0, P))
    Rn = A2.node_features(Rf)
    Qn = A2.node_features(Qf)
    Ds = A2.graph_dissim(Rf["pearson"])
    Dt = A2.graph_dissim(Qf["pearson"])

    preds = A2.infer_all(Qf, Rf, alpha=0.75, M=M)
    preds.pop("_extra", None)
    algo = {k: A.recovery_stats(v, P) for k, v in preds.items()}

    # ---- alpha sweep (joint FGW + G_exact) ----
    cost_n = A2.node_cost(Qn, Rn, "dim")
    cost_n = cost_n / max(cost_n.max(), 1e-12)
    amap = {}
    for a in alpha_list:
        Tj, _ = A2.fgw_matching(Rn, Qn, Ds, Dt, alpha=a, eps=0.05, n_outer=60)
        gw = A2._gw_grad(Dt, Ds, Tj)
        gw = gw / max(np.abs(gw).max(), 1e-12)
        cj = (1 - a) * cost_n + a * gw
        amap["%.2f" % a] = A.recovery_stats(
            A.gexact_to_pred(M, *A.gexact_search(cj, M)[1:]), P)

    # ---- signature-set ablation (node cost) : marginal / relational / both ----
    def _gx(Qnode, Rnode):
        c = A2.node_cost(Qnode, Rnode, "dim")
        return A.recovery_stats(A.gexact_to_pred(M, *A.gexact_search(c, M)[1:]), P)
    sig = dict(msig_only=_gx(np.asarray(Qf["msig"], np.float32),
                             np.asarray(Rf["msig"], np.float32)),
               rel_only=_gx(np.asarray(Qf["node_rel"], np.float32),
                            np.asarray(Rf["node_rel"], np.float32)),
               all=_gx(Qn, Rn))

    # ---- window-count curve (how many unlabelled windows are enough) ----
    wcurve = {}
    for w in win_list:
        try:
            Rw = feats(Xref, max_windows=w)
            Qw = feats(A.apply_perm(Xq0, P), max_windows=w)
            Rw_n = A2.node_features(Rw)
            Qw_n = A2.node_features(Qw)
            Dw_s = A2.graph_dissim(Rw["pearson"])
            Dw_t = A2.graph_dissim(Qw["pearson"])
            cwn = A2.node_cost(Qw_n, Rw_n, "dim")
            cwn = cwn / max(cwn.max(), 1e-12)
            Tw, _ = A2.fgw_matching(Rw_n, Qw_n, Dw_s, Dw_t, alpha=0.75,
                                    eps=0.05, n_outer=40)
            gww = A2._gw_grad(Dw_t, Dw_s, Tw)
            gww = gww / max(np.abs(gww).max(), 1e-12)
            pred = A.gexact_to_pred(M, *A.gexact_search(0.25 * cwn + 0.75 * gww, M)[1:])
            wcurve[str(w)] = A.recovery_stats(pred, P)
        except Exception as e:      # noqa: BLE001
            wcurve[str(w)] = dict(error=str(e))
    return dict(dataset=None, C=int(C), M=int(M), family=fam, perm_seed=int(ps),
                algos=algo, alpha_gexact=amap, signature=sig, window_curve=wcurve)


# =========================================================================== #
# feature discriminability (per-feature power)  -- reuses align2 diagnostics
# =========================================================================== #
def feature_rank(F, conf_blocks=(0, 1, 2)):
    from scipy.stats import rankdata
    names, X = [], []
    Rm = np.asarray(F["msig"], np.float64)
    for j in range(Rm.shape[1]):
        X.append(Rm[:, j]); names.append(f"msig{j}")
    Nr = np.asarray(F["node_rel"], np.float64)
    nrn = ["deg", "corr_global", "q25", "q50", "q75", "qmax", "dev_sig"]
    for j in range(Nr.shape[1]):
        X.append(Nr[:, j]); names.append(nrn[j] if j < len(nrn) else f"noderel{j}")
    X = np.stack(X, 1)
    lab = np.arange(X.shape[0]) // 3
    m = np.isin(lab, conf_blocks)
    Xs, ls = X[m], lab[m]
    rows = []
    for j, nm in enumerate(names):
        v = Xs[:, j]
        g = v.mean()
        cls = np.unique(ls)
        sb = sum(len(v[ls == c]) * (v[ls == c].mean() - g) ** 2 for c in cls)
        sw = sum(((v[ls == c] - v[ls == c].mean()) ** 2).sum() for c in cls)
        fisher = float(sb / max(sw, 1e-12) * (len(v) - len(cls)) / max(len(cls) - 1, 1))
        rows.append(dict(dim=nm, fisher=fisher, spread=float(v.std())))
    rows.sort(key=lambda d: -d["fisher"])
    return rows[:20]
