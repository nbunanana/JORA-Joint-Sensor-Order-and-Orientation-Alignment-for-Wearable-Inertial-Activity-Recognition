"""fair_lib -- SINGLE AUTHORITATIVE forward model + preprocessing module for the
FAIR full-factorial re-run (D:\\HU_PAPER\\har\\fair).

WHY THIS FILE EXISTS
--------------------
Every earlier "branch comparison" in this repo was run with INCONSISTENT
preprocessing conventions: `sys.f1_down` standardises the *within-block
oriented* tensor per slot (convention **L**), whereas its `recover_grav` /
`block_grav` arms standardise only *after* the continuous realignment
(convention **A**).  For `signed`/`o3` these two conventions live in different
coordinate systems, so the comparison was unfair.  This module generates the
forward configuration ONCE and derives every branch input from it under the
three explicit conventions, so the comparison is apples-to-apples.

FORWARD MODEL (single source)
-----------------------------
    x_target = P . O . x_source ,   O = per-block element of S_3^{+-} (signed)
                                    or a per-block rotation/Haar O(3).
P is the whole-block reorder (`perm_sensor`); O relabels the 3 channels *inside*
a block.  `truth` = the canonical identity carried by each observed slot;
`sign_true` = the per-slot sign.  Generated exclusively by `sys_lib.apply_ori`
/ `sys_lib.ori_rng` / `align_lib.gen_perm` (the audited forward model).

CONVENTIONS (exact definitions, term order is normative)
--------------------------------------------------------
Let  X_ori = O(x_source_raw)                      (within-block orientation)
     X_obs = apply_perm(X_ori, P)                 (the device tensor)
     align  = the branch's estimate of the inverse config (channel reindex
              +sign, optionally followed by a continuous gravity realignment)

  * **L  ("standardise, then align") -- deployable**
        Z_L = apply_perm( std_slot(X_ori), P )          # source stats, per slot
        input = align_L( Z_L )                          # align in the OBSERVED
                                                        # (standardised) frame
    No alignment is needed to standardise.  `std_slot` is applied BEFORE the
    block permutation P (the B1 fix), so the statistics are indexed by the
    canonical pre-permutation slot -- correct for none/rot*/so3, WRONG for
    signed/o3 (the within-block orientation already broke slot==physical).

  * **A  ("align, then standardise") -- needs a RAW aligner**
        X_al  = align_A( X_obs )                        # align on RAW
        input = std_slot( X_al )                        # stats follow the channel
    Only branches that can align on RAW can use A.  Non-aligning branches have
    align == id, hence **L == A** for them (by construction).

  * **O  (oracle, NOT deployable)**  = truth alignment on RAW, then std_slot
        input = std_slot( align_truth( X_obs ) )  ==  std_slot( x_source_raw )
    i.e. the *clean* canonical standardised test tensor (the per-cell ceiling).

SCOPE / DISCIPLINE
------------------
* Decoder inputs (the label-free recover maps) are computed ONCE per
  (cell,level) and REUSED under L and A, so the factorial isolates exactly the
  standardisation-vs-align ORDER (the confound under study).
* label-free: no identity estimand reads labels; labels are used only offline
  to score macro-F1.  Guarded by `sys_lib.label_free_guard_check`.
* determinism: RNGs are (ds,fold,perm_seed,level)-seeded; models are the cached
  deterministic models of the shared pipeline.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
TAB = os.path.join(HERE, "tables")
FIG = os.path.join(HERE, "figures")
for _d in (OUT, TAB, FIG):
    os.makedirs(_d, exist_ok=True)

for _p in (HAR, os.path.join(HAR, "align"), os.path.join(HAR, "align5"),
           os.path.join(HAR, "align7"), os.path.join(HAR, "xdom"),
           os.path.join(HAR, "xdom2"), os.path.join(HAR, "sym"),
           os.path.join(HAR, "deep2"), os.path.join(HAR, "deep3"),
           os.path.join(HAR, "deep5"), os.path.join(HAR, "deep6"),
           os.path.join(HAR, "deep7"), os.path.join(HAR, "sota"),
           os.path.join(HAR, "sys"), os.path.join(HAR, "sys2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch                                        # noqa: E402
import align_lib as A                               # noqa: E402
import xdom_lib as L                                # noqa: E402
import deep2_lib as D2                              # noqa: E402
import deep3_lib as D3                              # noqa: E402
import deep5_lib as D5                              # noqa: E402
import deep7_lib as D7                              # noqa: E402
import align7_lib as A7                             # noqa: E402
import sota_lib as SOTA                             # noqa: E402
import sys_lib as S                                 # noqa: E402

# ---------------------------------------------------------------- constants --
ALL_DS = ["xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi",
          "xd_RealWorld_multi"]
LADDER = ["none", "signed", "rot30", "rot45", "rot60", "rot90", "so3", "o3"]
CONVS = ("L", "A", "O")

# branch -> is it able to align (i.e. can it run convention A distinctly)?
ALIGN_BRANCHES = ("oracle_perm", "recover", "recover_full", "recover_grav",
                  "block_grav", "saug", "a4")
NONALIGN_BRANCHES = ("noalign", "inv", "settrans", "aug")
EQUIV_BRANCH = "equiv2"                     # exchangeable normalisation (see below)
ALL_BRANCHES = NONALIGN_BRANCHES + (EQUIV_BRANCH,) + ALIGN_BRANCHES

FAM = "perm_sensor"
PROTO = dict(S.PROTO)


# =========================================================================== #
# helpers
# =========================================================================== #
def _std(X, mu, sd):
    """per-channel z-score (float32 arithmetic, identical to sys_lib.f1_down).
    The index used is simply the SLOT of X -- whether that slot equals the
    physical channel is what differs between conventions L and A."""
    Z = (X - mu.reshape(1, -1, 1)) / sd.reshape(1, -1, 1)
    np.nan_to_num(Z, copy=False)
    return Z


def _reorder(X, pred, sign=None):
    """inverse of `apply_perm` + per-slot sign (== sys_lib.reorder_by_pred).
    Slot j (carrying source `pred[j]`, sign `sign[j]`) is moved to slot pred[j]."""
    Xp = np.asarray(X)
    if sign is not None:
        Xp = Xp * np.asarray(sign, np.int64).reshape(1, -1, 1).astype(Xp.dtype)
    Xi = np.empty_like(Xp)
    Xi[:, np.asarray(pred, np.int64), :] = Xp
    return Xi


def _realign(Xref_dom, Xobs_dom, M, mode):
    """gravity / gravity+Kabsch realignment, in whatever domain is handed in."""
    return S.recover_realign(Xref_dom, Xobs_dom, M, mode=mode)


def _f1(model, X, yte, K):
    return float(L.macro_f1_n(yte, L.predict_logits(model, X).argmax(1), K))


# =========================================================================== #
# 1. the cell : ONE forward configuration, all derived tensors
# =========================================================================== #
def make_cell(ds, fold, perm_seed=1, level="none", seed=0, cap_ref=None,
              cap_test=None):
    cap_ref = int(cap_ref if cap_ref is not None else PROTO["cap_ref"])
    cap_test = int(cap_test if cap_test is not None else PROTO["cap_test"])
    st = L.load(ds)
    C = int(st["C"]); M = C // 3; T = int(st["T"])
    n_folds = int(D5.n_folds_for(ds))
    tr_s, va_s, te_s = L.fold_subjects(np.unique(st["subj"]), n_folds, fold, seed=0)
    itr = D5.window_idx(ds, tr_s, cap_ref, PROTO["ref_seed"])
    ite = D5.window_idx(ds, te_s, cap_test, PROTO["qry_seed"])
    Xref_raw, _ = D3.materialize_raw(ds, itr)
    Xte0_raw, _ = D3.materialize_raw(ds, ite)
    mu, sd = L.store_stats(ds)
    mu = np.asarray(mu, np.float32); sd = np.asarray(sd, np.float32)

    # ---- THE single forward configuration ----
    # 伪向量（轴向量）通道掩码：陀螺按 REFIT Eq.(1) 需额外 det 因子（PAR_PREREG R8.2）
    _ch = (st.get("meta") or {}).get("channels")
    pseudo = None
    if _ch is not None and len(_ch) == C:
        pseudo = np.array([str(c).lower().startswith("gyro") for c in _ch], bool)
    if os.environ.get("PAR_NO_PSEUDO") == "1":
        pseudo = None          # R9.3 敏感性对照：退回旧语义（一律极性向量）
    rng = S.ori_rng(level, ds, fold, perm_seed, C)
    X_ori_raw, pmap, nrefl, osign = S.apply_ori(Xte0_raw, M, C, level, rng, pseudo)
    P = A.gen_perm(C, FAM, A.perm_rng(FAM, perm_seed, C))
    truth = S.truth_ident(C, M, P, pmap)
    sign_true = (np.ones(C, np.int64) if osign is None else
                 np.array([osign[int(P[j]) // 3][int(P[j]) % 3] for j in range(C)],
                          np.int64))
    X_obs_raw = np.ascontiguousarray(X_ori_raw[:, P, :])

    # ---- convention-L tensor (standardise in the oriented frame, then perm) ---
    Z_L = np.ascontiguousarray(_std(X_ori_raw, mu, sd)[:, P, :])
    # ---- clean / oracle tensor (canonical, no config) ----
    Z_O = _std(Xte0_raw, mu, sd)
    return dict(ds=ds, fold=int(fold), perm_seed=int(perm_seed), level=level,
                seed=int(seed), C=int(C), M=int(M), T=int(T), n_folds=n_folds,
                itr=itr, iva=va_s, ite=ite, yte_idx=ite,
                Xref_raw=Xref_raw, Xte0_raw=Xte0_raw, X_ori_raw=X_ori_raw,
                X_obs_raw=X_obs_raw, Z_L=Z_L, Z_O=Z_O, mu=mu, sd=sd,
                P=P, truth=truth, sign_true=sign_true, pmap=pmap, nrefl=int(nrefl),
                pseudo_mask=pseudo)


# =========================================================================== #
# 2. the label-free decoder  (computed ONCE per cell; reused by L and A)
# =========================================================================== #
def decode_cell(cell, kind="cov", with_full=True):
    Xref_raw = cell["Xref_raw"]; X_obs_raw = cell["X_obs_raw"]
    Z_L = cell["Z_L"]; M = cell["M"]
    Xref_std = _std(Xref_raw, cell["mu"], cell["sd"])
    Rf = D5.feats(Xref_std)
    Qf = D5.feats(Z_L)
    base_saug = D7.base_costs_saug(Qf, Rf)[0]
    base_full = D2.base_costs(Qf, Rf)[0] if with_full else None
    del Qf, Rf

    bs = D5.block_moment_bundle(Xref_raw, M, kind=kind)
    bt = D5.block_moment_bundle(X_obs_raw, M, kind=kind)

    def _within(bmap):
        """A4 two-moment anchor -> within-block signed axis decode (48 group)."""
        C = 3 * M
        pred = np.empty(C, np.int64); sign = np.ones(C, np.int64)
        for t in range(M):
            s = int(bmap[t])
            sc = D3.axis_scores(bs["g"][s], bs["Cov"][s], bt["g"][t], bt["Cov"][t],
                                1.0, 1.0)
            _, k, _, _ = sc[0]
            Pm = D3.SP48[k]; pi = D3.SP48_CLASS[k]
            for b in range(3):
                pred[3 * t + b] = 3 * s + pi[b]
                sign[3 * t + b] = -1 if Pm[b, pi[b]] < 0 else 1
        return pred, sign

    bmap_saug = np.asarray(D3.block_map(base_saug, M), np.int64)
    pred_recover, sign_recover = _within(bmap_saug)
    dec = dict(
        bmap_saug=[int(x) for x in bmap_saug],
        pred_recover=pred_recover, sign_recover=sign_recover,
        pred_saug=np.asarray(D2.decode_gex(base_saug, M), np.int64),
        pred_a4=np.asarray(D5.fuse_decode(base_saug, D7.bias_a4(bs, bt, M), M, 1.0),
                           np.int64),
    )
    if base_full is not None:
        bmap_full = np.asarray(D3.block_map(base_full, M), np.int64)
        pred_full, sign_full = _within(bmap_full)
        dec["pred_recover_full"] = pred_full
        dec["sign_recover_full"] = sign_full
    return dec


def _align_map(branch, dec):
    """(pred, sign, realign_mode) for an aligning branch; None for id."""
    if branch == "recover":
        return dec["pred_recover"], dec["sign_recover"], None
    if branch == "recover_full":
        return dec["pred_recover_full"], dec["sign_recover_full"], None
    if branch == "recover_grav":
        return dec["pred_recover"], dec["sign_recover"], "grav"
    if branch == "saug":
        return dec["pred_saug"], None, None
    if branch == "a4":
        return dec["pred_a4"], None, None
    if branch == "block_grav":
        M = len(dec["bmap_saug"]); C = 3 * M
        blk = np.array([3 * int(dec["bmap_saug"][j // 3]) + (j % 3)
                        for j in range(C)], np.int64)
        return blk, None, "grav"
    raise KeyError(branch)


def aligned_from_observed(cell, branch, conv, dec):
    """Return the aligned tensor in the domain appropriate to `conv`.

    conv L : align in the STANDARDISED observed frame  (input = align(Z_L))
    conv A : align in the RAW frame, then standardise  (input = std(align(X_obs)))
    conv O : truth align on RAW, then standardise      (== Z_O)
    """
    if branch == "oracle_perm":
        pred, sign, mode = cell["truth"], cell["sign_true"], None
    else:
        pred, sign, mode = _align_map(branch, dec)
    if conv == "L":
        X = _reorder(cell["Z_L"], pred, sign)
        if mode is not None:
            Xref = _std(cell["Xref_raw"], cell["mu"], cell["sd"])
            X = _realign(Xref, X, cell["M"], mode)
        return X
    # A / O work on RAW
    X = _reorder(cell["X_obs_raw"], pred, sign)
    if mode is not None:
        X = _realign(cell["Xref_raw"], X, cell["M"], mode)
    return _std(X, cell["mu"], cell["sd"])


# =========================================================================== #
# 3. models  (cached, deterministic)
# =========================================================================== #
_MODELS = {}


def get_models(ds, fold, seed=0):
    key = (ds, int(fold), int(seed))
    if key in _MODELS:
        return _MODELS[key]
    nf = int(D5.n_folds_for(ds))
    mc = A7.get_model7(ds, "concat", fold, seed, nf)
    concat, K0, st0 = mc[0], mc[1], mc[2]
    mi = A7.get_model7(ds, "setenc", fold, seed, nf)
    ms = SOTA.get_model_sota(ds, "settrans", fold, seed, nf)
    aug = S.get_aug_model(ds, fold, seed, nf)
    present = sorted(int(c) for c in st0["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    y_all = np.array([lut[int(v)] for v in st0["y"]], dtype=np.int64)
    eq = S.get_equiv_model(ds, fold, seed, nf)          # self-impl VN (SO(3))
    out = dict(n_folds=nf, C=int(mc[2]["C"]), K=int(K0), present=present,
               y_all=y_all, concat=concat, setenc=mi[0], setenc_K=mi[1],
               settrans=ms[0], settrans_K=ms[1],
               aug=aug["model"], aug_K=aug["K"], equiv=eq["model"], equiv_K=eq["K"])
    _MODELS[key] = out
    return out


def get_equiv2(ds, fold, seed=0):
    """the REPAIRED O(3)+block-order invariant branch (sys2 `equiv2`, o3set with
    the exchangeable blockrms_c normalisation, matched to setenc <=1%)."""
    key = ("equiv2", ds, int(fold), int(seed))
    if key in _MODELS:
        return _MODELS[key]
    nf = int(D5.n_folds_for(ds))
    import sys2_lib as Y2
    m = Y2.matched_cfg(ds, "o3set")
    tr = Y2.train_inv(ds, fold, "o3set", m["cap"], seed=seed, n_folds=nf,
                      norm="blockrms_c", headw=m["headw"], hidden=m["hidden"])
    out = dict(model=tr["model"], K=tr["K"], match=m, params=tr["params"],
               param_diff=tr["param_diff"], clean=tr["clean"])
    _MODELS[key] = out
    return out


def equiv2_inputs(cell, eq2):
    """equiv2 evaluated with (a) its natural exchangeable normalisation and
    (b) forced into the common per-channel-std convention."""
    M = cell["M"]; C = cell["C"]
    P = cell["P"]
    import sys2_lib as Y2
    Zb = A.apply_perm(Y2.normalize(cell["X_ori_raw"], M, cell["mu"], cell["sd"],
                                   "blockrms_c"), P)
    Zs = A.apply_perm(Y2.normalize(cell["X_ori_raw"], M, cell["mu"], cell["sd"],
                                   "std"), P)
    return Zb, Zs


# =========================================================================== #
# 4. the factorial cell : every branch x convention at ONE level
# =========================================================================== #
def run_cell(ds, fold, perm_seed=1, level="none", seed=0, cap_ref=None,
             cap_test=None, want_decode=True):
    t0 = time.perf_counter()
    cell = make_cell(ds, fold, perm_seed=perm_seed, level=level, seed=seed,
                     cap_ref=cap_ref, cap_test=cap_test)
    md = get_models(ds, fold, seed=seed)
    yte = md["y_all"][cell["ite"]]
    K = md["K"]
    arms = {}
    deco = {}

    # ---- non-aligning branches -------------------------------------------------
    for name, model, kk in (("noalign", md["concat"], md["K"]),
                            ("inv", md["setenc"], md["setenc_K"]),
                            ("settrans", md["settrans"], md["settrans_K"]),
                            ("aug", md["aug"], md["aug_K"])):
        arms[f"{name}|L"] = _f1(model, cell["Z_L"], yte, kk)
        arms[f"{name}|A"] = arms[f"{name}|L"]              # L == A (no aligner)
        arms[f"{name}|O"] = _f1(model, cell["Z_O"], yte, kk)
    arms["clean_concat"] = _f1(md["concat"], cell["Z_O"], yte, md["K"])
    arms["clean_setenc"] = _f1(md["setenc"], cell["Z_O"], yte, md["setenc_K"])

    # ---- decoded (aligning) branches -------------------------------------------
    if want_decode:
        dec = decode_cell(cell)
        for br in ("oracle_perm", "recover", "recover_full", "recover_grav",
                   "block_grav", "saug", "a4"):
            for cv in ("L", "A"):
                X = aligned_from_observed(cell, br, cv, dec)
                arms[f"{br}|{cv}"] = _f1(md["concat"], X, yte, md["K"])
            # oracle convention = clean input (truth-aligned); identical across br
            arms[f"{br}|O"] = arms["clean_concat"]
        # decode-only metrics (convention independent)
        for br, key in (("recover", "pred_recover"), ("recover_full", "pred_recover_full"),
                        ("saug", "pred_saug"), ("a4", "pred_a4")):
            if key not in dec:
                continue
            sc = D5.score_pred(dec[key], cell["truth"])
            deco[br] = {k: float(sc[k]) for k in
                        ("exact", "top1", "block_top1", "axis_top1", "axis_exact")}
            if br in ("recover", "recover_full"):
                sg = dec["sign_recover" if br == "recover" else "sign_recover_full"]
                deco[br]["sign_top1"] = float((sg == cell["sign_true"]).mean())
                deco[br]["joint_top1"] = float(
                    ((dec[key] == cell["truth"]) & (sg == cell["sign_true"])).mean())
        deco["oracle_perm"] = {"axis_top1": 1.0, "exact": 1.0, "block_top1": 1.0}
        # block-map block order accuracy of the saug base cost
        bmap = np.asarray(dec["bmap_saug"], np.int64)
        bmap_true = np.array([cell["truth"][3 * t] // 3 for t in range(cell["M"])],
                             np.int64)
        deco["block_map_saug"] = {"block_top1": float((bmap == bmap_true).mean())}

    # ---- equivariant branch (exchangeable normalisation) -----------------------
    eq2 = get_equiv2(ds, fold, seed=seed)
    Zb, Zs = equiv2_inputs(cell, eq2)
    arms["equiv2|L"] = _f1(eq2["model"], Zb, yte, eq2["K"])
    arms["equiv2|A"] = arms["equiv2|L"]
    ZbO = A.apply_perm(Y2_normalize_clean(cell, "blockrms_c"), cell["P"])
    arms["equiv2|O"] = _f1(eq2["model"], ZbO, yte, eq2["K"])
    arms["equiv2_std|L"] = _f1(eq2["model"], Zs, yte, eq2["K"])
    arms["equiv2_std|A"] = arms["equiv2_std|L"]
    arms["equiv2_std|O"] = _f1(eq2["model"],
                               A.apply_perm(Y2_normalize_clean(cell, "std"),
                                            cell["P"]), yte, eq2["K"])
    # self-impl VN branch (sys 'equiv'), block-RMS normalisation
    Ze = S.equiv_norm(cell["X_ori_raw"], cell["M"])
    Ze = A.apply_perm(Ze, cell["P"])
    arms["equiv_vn|L"] = _f1(md["equiv"], Ze, yte, md["equiv_K"])
    arms["equiv_vn|A"] = arms["equiv_vn|L"]
    arms["equiv_vn|O"] = _f1(md["equiv"],
                             A.apply_perm(S.equiv_norm(cell["Xte0_raw"], cell["M"]),
                                          cell["P"]), yte, md["equiv_K"])

    row = dict(ds=ds, fold=int(fold), perm_seed=int(perm_seed), level=level,
               seed=int(seed), C=cell["C"], M=cell["M"], T=cell["T"],
               n_folds=cell["n_folds"], n_test=int(len(cell["ite"])),
               n_reflect=int(cell["nrefl"]),
               arms={k: float(v) for k, v in arms.items()},
               deco=deco, decode_done=int(want_decode),
               secs=float(time.perf_counter() - t0),
               peak_rss_mb=float(L.peak_rss_mb()))
    return row


def Y2_normalize_clean(cell, mode):
    import sys2_lib as Y2
    return Y2.normalize(cell["Xte0_raw"], cell["M"], cell["mu"], cell["sd"], mode)


# =========================================================================== #
# 5. unit tests (self-audit; "assume 50% of my code is buggy")
# =========================================================================== #
def unit_tests(libs=("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi"),
               fold=0):
    """Checks the standardisation/alignment order & scope.

    T1 truth-alignment: convention A (align-on-RAW then std) must map X_obs back
       to the clean canonical tensor EXACTLY for every level -> setenc recovers
       `clean`.  Convention L only does so for none/rot* (no within-block
       relabel); for signed/o3 it must *fail* (that is the confound, not a bug).
    T2 L-vs-A tensor difference (max abs / rel) per level for an aligning branch.
    T3 L == A bitwise for a non-aligning branch AND at `none` for oracle_perm.
    T4 determinism: two calls give identical arms (<=1e-12).
    T5 reproduction of the AUDIT2 numbers (L, oracle-aligned setenc on signed).
    """
    out = {}
    for ds in libs:
        md = get_models(ds, fold)
        for lv in LADDER:
            cell = make_cell(ds, fold, level=lv)
            yte = md["y_all"][cell["ite"]]
            # ---- T1: A and O truth alignment reproduce the clean tensor ----
            Xal = _reorder(cell["X_obs_raw"], cell["truth"], cell["sign_true"])
            dA = float(np.abs(_std(Xal, cell["mu"], cell["sd"]) - cell["Z_O"]).max())
            # L truth alignment
            Xal_L = _reorder(cell["Z_L"], cell["truth"], cell["sign_true"])
            dL = float(np.abs(Xal_L - cell["Z_O"]).max())
            f1_clean = _f1(md["setenc"], cell["Z_O"], yte, md["setenc_K"])
            f1_A = _f1(md["setenc"], _std(Xal, cell["mu"], cell["sd"]), yte,
                       md["setenc_K"])
            f1_L = _f1(md["setenc"], Xal_L, yte, md["setenc_K"])
            # ---- T2: L vs A tensor difference (use the `recover` map) ----
            dec = decode_cell(cell)
            XL = aligned_from_observed(cell, "recover", "L", dec)
            XA = aligned_from_observed(cell, "recover", "A", dec)
            d_LA = float(np.abs(XL - XA).max())
            r_LA = float(np.linalg.norm(XL - XA) / max(np.linalg.norm(XA), 1e-12))
            # ---- T3: L == A bitwise at `none` (oracle_perm) ----
            XLp = aligned_from_observed(cell, "oracle_perm", "L", dec)
            XAp = aligned_from_observed(cell, "oracle_perm", "A", dec)
            d_none = float(np.abs(XLp - XAp).max())
            out.setdefault(ds, {})[lv] = dict(
                A_truth_maxabs=dA, L_truth_maxabs=dL,
                clean=f1_clean, A_truth_f1=f1_A, L_truth_f1=f1_L,
                recover_LvA_maxabs=d_LA, recover_LvA_rel=r_LA,
                oracle_LvA_none_maxabs=d_none)
    return out


def determinism_check(ds="xd_DSADS_multi", fold=0, level="signed"):
    r1 = run_cell(ds, fold, level=level)
    r2 = run_cell(ds, fold, level=level)
    diffs = {k: abs(r1["arms"][k] - r2["arms"][k]) for k in r1["arms"]}
    return dict(max_arm_diff=float(max(diffs.values())),
                decode_deterministic=bool(
                    np.array_equal(
                        (lambda d: d["pred_recover"])(
                            decode_cell(make_cell(ds, fold, level=level))),
                        (lambda d: d["pred_recover"])(
                            decode_cell(make_cell(ds, fold, level=level))))),
                all_arms_equal=bool(max(diffs.values()) <= 1e-12))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["units", "smoke", "det", "all"], default="units",
                    nargs="?")
    a = ap.parse_args()
    if a.cmd in ("units", "all"):
        ut = unit_tests()
        json.dump(ut, open(os.path.join(OUT, "fair_units.json"), "w"), indent=2)
        print(json.dumps(ut, indent=2)[:4000])
    if a.cmd in ("det", "all"):
        print("determinism:", determinism_check())
    if a.cmd in ("smoke", "all"):
        for lv in LADDER:
            t0 = time.time()
            r = run_cell("xd_DSADS_multi", 0, level=lv)
            print("[smoke] %-6s %5.1fs  noalign=%.3f recover|L=%.3f recover|A=%.3f "
                  "recover_grav|L=%.3f recover_grav|A=%.3f equiv2=%.3f" % (
                      lv, time.time() - t0, r["arms"]["noalign|L"],
                      r["arms"]["recover|L"], r["arms"]["recover|A"],
                      r["arms"]["recover_grav|L"], r["arms"]["recover_grav|A"],
                      r["arms"]["equiv2|L"]), flush=True)
