"""par_lib -- P3-DIAG 支撑库（实现 `har/review/PAR_PREREG.md` R6.9 的落盘 schema）。

纪律（用户规则：自写代码默认 50% 有问题）
------------------------------------------------
* 一律**复用**既有实现（`fair_lib.make_cell/decode_cell/_reorder/_std/aligned_from_observed`、
  `deep3_lib.axis_scores`、`deep5_lib.block_moment_bundle`），**不自行重写**任何解码/矩估计。
* 所有"帧依赖"的旧指标（top1/block_top1/sign_top1/joint_top1/axis_top1）只作**附录**落盘，
  不作门禁、不作选择器特征（R6.1）。
* 每个函数都带断言；`python par_lib.py selftest` 会逐项核对已知实测值。

口径
----
`slot block t` 的**真源块** `Tb[t] = truth[3t]//3`；`_within` 的语义是
`pred[3t+b] = 3*s + pi[b]`、`sign[3t+b] = sg[b]`，其中 `P[b, pi[b]] = sg[b]`（`_build_group`）。
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
PAR = os.path.join(HAR, "par")
OUT = os.path.join(PAR, "out")
os.makedirs(OUT, exist_ok=True)
for _p in (os.path.join(HAR, "fair"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import fair_lib as FL          # noqa: E402  (它会把 har 下各子目录塞进 sys.path)
import deep3_lib as D3         # noqa: E402
import deep5_lib as D5         # noqa: E402
import xdom_lib as L           # noqa: E402

LIB9 = ("xd_DSADS_multi", "xd_PAMAP2_multi", "xd_HARTH_multi", "xd_UCI_HAR_multi",
        "xd_WISDM_multi", "xd_RealWorld_multi", "xd_Opportunity_multi",
        "xd_HHAR", "xd_Capture24")
LEVELS = ("none", "signed", "rot30")
TAUS = (0.1, 0.5, 1.0, 2.0)
KGRID = (1, 2, 4, 8, 16, 32, 48)
N_RANDBLK = 30


# --------------------------------------------------------------------------- #
# 0. (pi, sg) -> k 的双射（用于在"真值映射"上定位 k_true）
# --------------------------------------------------------------------------- #
def _build_ktable():
    tab = {}
    for k in range(len(D3.SP48)):
        P = np.asarray(D3.SP48[k])
        pi = tuple(int(x) for x in D3.SP48_CLASS[k])
        sg = tuple(-1 if P[b, pi[b]] < 0 else 1 for b in range(3))
        assert (pi, sg) not in tab, "SP48 的 (pi,sg) 不是双射 —— 分组约定有变"
        tab[(pi, sg)] = k
    assert len(tab) == len(D3.SP48) == 48, "SP48 规模异常: %d" % len(D3.SP48)
    return tab


KTAB = _build_ktable()
PERM6 = list(itertools.permutations(range(3)))
CIDX = np.array([PERM6.index(tuple(int(x) for x in D3.SP48_CLASS[k]))
                 for k in range(len(D3.SP48))], np.int64)
assert CIDX.shape == (48,) and set(CIDX.tolist()) == set(range(6)), "类索引异常"


# --------------------------------------------------------------------------- #
# 1. 真值 / 解码 的"分块分解"
# --------------------------------------------------------------------------- #
def truth_parts(cell):
    """-> (Tb (M,), pi_true list[M] of 3-tuple, sg_true list[M] of 3-tuple)"""
    M, C = int(cell["M"]), int(cell["C"])
    truth = np.asarray(cell["truth"], np.int64)
    sg = np.asarray(cell["sign_true"], np.int64)
    assert truth.shape == (C,) and sg.shape == (C,)
    Tb = np.array([truth[3 * t] // 3 for t in range(M)], np.int64)
    # 前向是"整块置换 + 块内轴置换"，故同一槽块的三槽必须落在同一源块
    for t in range(M):
        assert len({int(truth[3 * t + b] // 3) for b in range(3)}) == 1, \
            "truth 未按块对齐（槽块 %d 的 3 槽不在同一源块）" % t
    pi = [tuple(int(truth[3 * t + b] - 3 * Tb[t]) for b in range(3)) for t in range(M)]
    sgt = [tuple(int(sg[3 * t + b]) for b in range(3)) for t in range(M)]
    for t in range(M):
        assert sorted(pi[t]) == [0, 1, 2], \
            "truth 的块内轴映射不是置换: %s" % (pi[t],)
        assert all(x in (1, -1) for x in sgt[t]), "符号非 ±1: %s" % (sgt[t],)
    return Tb, pi, sgt


def decode_parts(dec):
    """解码出的 (bmap, pi, sg)，语义与 `_within` 一致"""
    bmap = np.asarray(dec["bmap_saug"], np.int64)
    M = len(bmap)
    pr = np.asarray(dec["pred_recover"], np.int64)
    sg = np.asarray(dec["sign_recover"], np.int64)
    assert pr.shape == (3 * M,)
    pi = [tuple(int(pr[3 * t + b] - 3 * bmap[t]) for b in range(3)) for t in range(M)]
    sgt = [tuple(int(sg[3 * t + b]) for b in range(3)) for t in range(M)]
    for t in range(M):
        assert all(0 <= x < 3 for x in pi[t]), "pi 越界"
    return bmap, pi, sgt


def build_pred(blockmap, pi_list, sg_list, M):
    """由 (块序, 逐块轴 perm, 逐块符号) 造出 (pred, sign)"""
    pred = np.empty(3 * M, np.int64)
    sign = np.empty(3 * M, np.int64)
    for t in range(M):
        for b in range(3):
            pred[3 * t + b] = 3 * int(blockmap[t]) + int(pi_list[t][b])
            sign[3 * t + b] = int(sg_list[t][b])
    return pred, sign


# --------------------------------------------------------------------------- #
# 2. 以真值块序为条件的 48 元后验（G1′）
# --------------------------------------------------------------------------- #
def block_posteriors(cell, dec, mode="true"):
    """每块 -> dict(E48(48,), korder(48,), s_ref, [k_true, rank_true])

    mode="true"：s = Tb[t]（**真值源块**）—— G1′ 专用；**含真值，非无标签**，
                 须落盘到 `post`（不得喂给 gate_g06/g2 的特征）。
    mode="dec" ：s = bmap[t]（**FGW 解码源块**）—— **无标签**，落盘到 `post_lf`；
                 此时 `k_true`/`rank_true` **无定义且不写入**（白名单断言强制）。
    """
    assert mode in ("true", "dec")
    M = int(cell["M"])
    bs = D5.block_moment_bundle(cell["Xref_raw"], M, kind="cov")
    bt = D5.block_moment_bundle(cell["X_obs_raw"], M, kind="cov")
    if mode == "true":
        Tb, pi_true, sg_true = truth_parts(cell)
        src = [int(x) for x in Tb]
    else:
        assert "bmap_saug" in dec, "mode=dec 需要解码块序 bmap_saug"
        src = [int(x) for x in np.asarray(dec["bmap_saug"], np.int64)]
    assert len(src) == M
    out = []
    for t in range(M):
        s = int(src[t])
        assert 0 <= s < M, "源块索引越界: %d" % s
        sc = D3.axis_scores(bs["g"][s], bs["Cov"][s], bt["g"][t], bt["Cov"][t],
                            1.0, 1.0)
        assert len(sc) == 48
        E = np.full(48, np.nan, np.float64)
        order = np.empty(48, np.int64)
        for j, item in enumerate(sc):
            v, k = float(item[0]), int(item[1])
            E[k] = v
            order[j] = k
        assert not np.isnan(E).any() and set(order.tolist()) == set(range(48))
        rec = dict(E48=E, korder=order.tolist(), s_ref=s)
        if mode == "true":
            k_true = KTAB[(pi_true[t], sg_true[t])]
            rec["k_true"] = int(k_true)
            rec["rank_true"] = int(np.flatnonzero(order == k_true)[0])
        out.append(rec)
    return out, bs, bt


# 无标签白名单：post_lf 的键只允许这些（出现 k_true/rank_true/truth 即泄漏）
LF_POST_KEYS = ("E48", "korder", "s_ref", "t")


def assert_lf_post(posts):
    """断言 post_lf 是**无标签**的（R7 §B1-#1 / §B2-#2）。"""
    for p in posts:
        extra = set(p.keys()) - set(LF_POST_KEYS)
        assert not extra, "post_lf 含非无标签键（泄漏）: %s" % sorted(extra)
    return True


def mass_hit_from_post(post, tau):
    """给定 τ，算每块的 (hit@K, mass@K) 与 ent6/ent48/margin。"""
    E = np.asarray(post["E48"], np.float64)
    order = np.asarray(post["korder"], np.int64)
    Es = E[order] - E.min()                     # 数值稳定
    w = np.exp(-Es / tau)
    w = w / w.sum()
    cum = np.cumsum(w)
    # 【D-Q（G5）】`post_lf` 按其白名单**不含** `rank_true`（无标签）⇒ `hit` 无定义，
    # 此前会 KeyError。现改为返回 `None` 并**不抛**，避免把"无标签产物"当有标签用。
    if "rank_true" in post:
        hit = {K: bool(post["rank_true"] < K) for K in KGRID}
    else:
        hit = {K: None for K in KGRID}
    mass = {K: float(cum[min(K, 48) - 1]) for K in KGRID}
    ent48 = float(-(w * np.log(np.maximum(w, 1e-300))).sum())
    cmin = np.full(6, np.inf)
    for k in range(48):
        cmin[CIDX[k]] = min(cmin[CIDX[k]], E[k])
    c = cmin - cmin.min()
    w6 = np.exp(-c / tau)
    w6 = w6 / w6.sum()
    ent6 = float(-(w6 * np.log(np.maximum(w6, 1e-300))).sum())
    margin = float(Es[1] - Es[0])
    return dict(hit=hit, mass=mass, ent6=ent6, ent48=ent48, margin12=margin)


def gravity_ratio_block(cell, bt):
    M = int(cell["M"])
    dc = cell["X_obs_raw"].mean(axis=(0, 2))
    return D3.gravity_ratio(dc, M, np.asarray(cell["sd"], np.float64)).tolist()


def spectral_gap_block(bt):
    M = int(bt["Cov"].shape[0])
    corr = np.empty_like(bt["Cov"])
    for m in range(M):
        d = np.sqrt(np.maximum(np.diag(bt["Cov"][m]), 1e-18))
        corr[m] = bt["Cov"][m] / np.outer(d, d)
    return D3.frame_separation(corr).tolist()


# --------------------------------------------------------------------------- #
# 3. 机制核对臂（G-0.5）
# --------------------------------------------------------------------------- #
MECH_KEYS = ("truth", "decode", "truthblk_decwithin", "decblk_truthwithin",
             "truthblk_decwithin_truesign", "decblk_truthwithin_decsign",
             "decblk_decwithin_truesign", "truth_dec_sign", "truth_flipall",
             "randblk_mean", "randblk_sd", "randblk_max",
             "swap_mean", "swap_min", "swap_max", "swap_n",
             "oracle_grav", "tensdist_dec")


def _f1A(cell, model, K, yte, pred, sign):
    X = FL._std(FL._reorder(cell["X_obs_raw"], pred, sign), cell["mu"], cell["sd"])
    return float(FL._f1(model, X, yte, K))


def mech_arms(cell, dec, model, K, yte, seed=0, n_rand=N_RANDBLK):
    """机制核对臂：**2×2×2 全枚举**（block/pi/sign ∈ {true,dec}）+ 单块对换全枚举
    + coherent 随机块序 + 天棚 + 张量距离。R7 §B1-#8/#13、R6.9 重建。
    """
    M = int(cell["M"])
    assert M >= 1
    Tb, pi_t, sg_t = truth_parts(cell)
    bmap, pi_d, sg_d = decode_parts(dec)
    pt, st_ = build_pred(Tb, pi_t, sg_t, M)            # = truth / sign_true
    pd, sd_ = build_pred(bmap, pi_d, sg_d, M)          # = decode
    # 断言：这两者必须与 fair_lib 里的 cell["truth"]/sign 完全一致
    assert np.array_equal(pt, np.asarray(cell["truth"], np.int64)), "truth 重建失败"
    assert np.array_equal(st_, np.asarray(cell["sign_true"], np.int64)), "sign_true 重建失败"

    def arm(blk, pi_l, sg_l):
        p, s = build_pred(blk, pi_l, sg_l, M)
        return _f1A(cell, model, K, yte, p, s)

    # ---- 2×2×2 全枚举：char1=块序(T/D)，char2=块内轴 pi(T/D)，char3=符号 sg(T/D)
    cube = {
        "TTT": arm(Tb,  pi_t, sg_t),
        "TDD": arm(Tb,  pi_d, sg_d),
        "TDT": arm(Tb,  pi_d, sg_t),
        "TTD": arm(Tb,  pi_t, sg_d),
        "DTT": arm(bmap, pi_t, sg_t),
        "DTD": arm(bmap, pi_t, sg_d),
        "DDT": arm(bmap, pi_d, sg_t),
        "DDD": arm(bmap, pi_d, sg_d),
    }
    out = dict(cube=cube)
    out["truth"] = cube["TTT"]
    out["decode"] = cube["DDD"]
    out["truthblk_decwithin"] = cube["TDD"]
    out["decblk_truthwithin"] = cube["DTT"]
    out["truth_dec_sign"] = cube["TTD"]
    out["truthblk_decwithin_truesign"] = cube["TDT"]
    out["decblk_truthwithin_decsign"] = cube["DTD"]
    out["decblk_decwithin_truesign"] = cube["DDT"]
    out["truth_flipall"] = arm(Tb, pi_t, [tuple(-x for x in t) for t in sg_t])

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_rand):
        sigma = rng.permutation(M)
        p3, s3 = build_pred(sigma[Tb], pi_t, sg_t, M)
        vals.append(_f1A(cell, model, K, yte, p3, s3))
    out["randblk_mean"] = float(np.mean(vals))
    out["randblk_sd"] = float(np.std(vals))
    out["randblk_max"] = float(np.max(vals))
    # ---- 单块对换全枚举（coherent：只换块序，不动块内 pi/sg）
    sw = []
    for i in range(M):
        for j in range(i + 1, M):
            blk2 = np.array(Tb, np.int64)
            blk2[i], blk2[j] = blk2[j], blk2[i]
            p4, s4 = build_pred(blk2, pi_t, sg_t, M)
            sw.append(_f1A(cell, model, K, yte, p4, s4))
    out["swap_n"] = int(len(sw))
    out["swap_mean"] = float(np.mean(sw)) if sw else float("nan")
    out["swap_min"] = float(np.min(sw)) if sw else float("nan")
    out["swap_max"] = float(np.max(sw)) if sw else float("nan")
    # 天棚：真值离散 + 连续重力再对齐
    import sys_lib as S
    Xo = FL._reorder(cell["X_obs_raw"], pt, st_)
    Xg = S.recover_realign(cell["Xref_raw"], Xo, M, mode="grav")
    out["oracle_grav"] = float(FL._f1(model, FL._std(Xg, cell["mu"], cell["sd"]),
                                      yte, K))
    # 张量距离
    Xd = FL._std(FL._reorder(cell["X_obs_raw"], pd, sd_), cell["mu"], cell["sd"])
    out["tensdist_dec"] = float(np.linalg.norm(Xd - cell["Z_O"]))
    return out


# --------------------------------------------------------------------------- #
# 4. 单 cell 的完整记录
# --------------------------------------------------------------------------- #
def y_of(st):
    present = sorted(int(c) for c in st["meta"]["classes_present"])
    lut = {c: i for i, c in enumerate(present)}
    return np.array([lut[int(v)] for v in st["y"]], dtype=np.int64)


def diag_row(ds, fold, level, dec, cell, only_label_free=True, model=None, K=None,
             yte=None, seed=0, perm_seed=1):
    M = int(cell["M"])
    posts, bs, bt = block_posteriors(cell, dec, mode="true")
    posts_lf, _, _ = block_posteriors(cell, dec, mode="dec")
    assert_lf_post(posts_lf)
    deco = {}
    for br, key in (("recover", "pred_recover"), ("recover_full", "pred_recover_full"),
                    ("saug", "pred_saug"), ("a4", "pred_a4")):
        if key in dec:
            sc = D5.score_pred(np.asarray(dec[key], np.int64),
                               np.asarray(cell["truth"], np.int64))
            deco[br] = {k: float(v) for k, v in sc.items()}
    bmap_full = [int(x) for x in np.asarray(dec["pred_recover_full"])[::3] // 3] \
        if "pred_recover_full" in dec else None
    bmap_anchor = [int(x) for x in np.asarray(dec["pred_a4"])[::3] // 3]
    bmap_saug = [int(x) for x in np.asarray(dec["bmap_saug"])]
    Tb, _, _ = truth_parts(cell)
    bms = {"saug": bmap_saug, "anchor": bmap_anchor, "full": bmap_full}
    # 无标签：三个 bmap 的**两两**不等率（R7 §B1-#3）
    dis_pair = {}
    for a in range(3):
        for b in range(a + 1, 3):
            na, nb = ("saug", "anchor", "full")[a], ("saug", "anchor", "full")[b]
            if bms[na] is not None and bms[nb] is not None:
                dis_pair["%s_%s" % (na, nb)] = float(
                    (np.asarray(bms[na], np.int64) != np.asarray(bms[nb], np.int64)).mean())
    # 含真值（仅诊断附录，不得作特征）
    agree_truth = {nm: float((np.asarray(bm, np.int64) == Tb).mean())
                   for nm, bm in bms.items() if bm is not None}

    def _post_items(posts_list):
        return [dict(t=t, s_ref=posts_list[t]["s_ref"], E48=[float(x) for x in posts_list[t]["E48"]],
                     korder=posts_list[t]["korder"],
                     **({"k_true": int(posts_list[t]["k_true"]),
                         "rank_true": int(posts_list[t]["rank_true"])}
                        if "k_true" in posts_list[t] else {}))
                for t in range(M)]

    row = dict(ds=ds, fold=int(fold), level=level, perm_seed=int(perm_seed),
               seed=int(seed),
               C=int(cell["C"]), M=M, T=int(cell["T"]), n_test=int(len(cell["ite"])),
               truth=[int(x) for x in np.asarray(cell["truth"])],
               sign_true=[int(x) for x in np.asarray(cell["sign_true"])],
               deco=deco,
               blockorder=dict(saug=bmap_saug, anchor=bmap_anchor, full=bmap_full,
                               dis_pair=dis_pair,            # 无标签
                               agree_with_truth=agree_truth,  # ← 含真值，附录
                               Tb=[int(x) for x in Tb]),
               # 真块序条件下的 48 元后验（**含真值**）：G1′ 专用
               post=_post_items(posts),
               # 解码块序条件下的 48 元后验（**无标签**）：G0.6/G2′ 特征专用
               post_lf=_post_items(posts_lf),
               spec_gap=spectral_gap_block(bt), grav_ratio=gravity_ratio_block(cell, bt))
    if "recover" in deco:
        row["blockaxis_mean"] = float(deco["recover"]["blockaxis_mean"])
        row["blockaxis_worst"] = float(deco["recover"]["blockaxis_worst"])
    if not only_label_free:
        assert model is not None and yte is not None and K is not None
        row["mech"] = mech_arms(cell, dec, model, K, yte, seed=seed)
    return row


# --------------------------------------------------------------------------- #
# 4b. 跨机标定（S0）：产物元数据 + 源码指纹
# --------------------------------------------------------------------------- #
# 参与"结果生成"的源文件（改动其中任何一个都改变产物语义）
# 【R9 扩容】原清单只 8 项，漏掉 align/deep6/sota 等真正决定朝向与解码的文件（V1/V2 审计）
_SRC_FILES = ("fair/fair_lib.py", "fair/fair_backbone.py",
              "par/par_lib.py", "par/par_diag.py", "par/par_blkheur.py",
              "sys/sys_lib.py", "sys2/sys2_lib.py", "sym/sym_lib.py",
              "align/align_lib.py", "align2/align2_lib.py",
              "align3/align3_lib.py", "align4/align4_lib.py",
              "align5/align5_lib.py", "align6/align6_lib.py",
              "align7/align7_lib.py",
              "deep/deep_lib.py", "deep2/deep2_lib.py", "deep3/deep3_lib.py",
              "deep4/deep4_lib.py", "deep5/deep5_lib.py", "deep6/deep6_lib.py",
              "deep7/deep7_lib.py", "deep8/deep8_lib.py",
              "xdom/xdom_lib.py", "xdom2/xdom2_lib.py",
              "sota/sota_lib.py", "models/tinyhar.py")
# 【B2/D-E】补入 `sym/align3/align4/align5/align6`（此前被 SRC 成员 import 却不在表内）
# 【B-15 修】驱动脚本本身**不在 `_SRC_FILES`**，但其 arm-set/schema 改动同样改变产物语义
#   ⇒ 单独取一枚 driver 指纹，写入 meta 与续跑键，补上这处闸门盲区。
_DRIVER_FILES = ("par/par_s2a.py", "par/par_d14.py", "par/par_e1_joint.py",
                 "par/par_e1_strongbaseline.py", "par/par_e1_fgwcost.py",
                 "par/par_e1_f1.py", "par/par_jade.py")


def src_missing():
    """【B5-#11 / D-D】返回 `_SRC_FILES` 中**缺失**的文件相对路径清单。

    背景：缺文件时指纹记 `<missing>`，**两台机若缺同一文件会得到相同指纹** ⇒
    静默世代混淆。⇒ 把缺失清单**写进 meta**，使该情形**可见**（不改指纹数值、
    避免因缺文件而直接 raise 打断远端运行）。
    """
    return [rel for rel in _SRC_FILES
            if not os.path.exists(os.path.join(HAR, *rel.split("/")))]


def src_fingerprint():
    """对 `_SRC_FILES` 的**内容**取 sha256（前 16 位）；缺文件记 `<missing>`。"""
    import hashlib
    h = hashlib.sha256()
    for rel in _SRC_FILES:
        p = os.path.join(HAR, *rel.split("/"))
        h.update(rel.encode())
        h.update(b"\0")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                h.update(fh.read())
        else:
            h.update(b"<missing>")
    return h.hexdigest()[:16]


def driver_fingerprint():
    """【B-15 修】对 `_DRIVER_FILES`（驱动脚本）取 sha256（前 16 位）。"""
    import hashlib
    h = hashlib.sha256()
    for rel in _DRIVER_FILES:
        p = os.path.join(HAR, *rel.split("/"))
        h.update(rel.encode())
        h.update(b"\0")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                h.update(fh.read())
        else:
            h.update(b"<missing>")
    return h.hexdigest()[:16]


def env_meta():
    """产物元数据（S0）：跨机/跨后端混表校验的唯一依据。

    实测（2026-10-16 `_probe_threads.py`）：**GPU 路径确定且对线程数不敏感**
    （threads=default 与 1 逐位相同）；**CPU 路径对线程数敏感**（值不同）。
    ⇒ 训练类产物的 (machine, device, threads) 必须一致才可配对。
    """
    import platform
    import socket
    import torch
    return dict(machine=socket.gethostname(),
                platform=platform.platform(),
                torch=torch.__version__,
                cuda=bool(torch.cuda.is_available()),
                device=str(L.DEVICE),
                threads=int(torch.get_num_threads()),
                # [D-F] 把"宇称开关"与"缺失源文件"并入 meta，避免两臂/两机被当同世代
                no_pseudo=(os.environ.get("PAR_NO_PSEUDO") == "1"),
                src_missing=src_missing(),
                src_sha256=src_fingerprint(),
                driver_sha256=driver_fingerprint())


# --------------------------------------------------------------------------- #
# 5. 自检（S0 分层：machfree = 机器无关 / local = 本机金标）
# --------------------------------------------------------------------------- #
def _sel_setup():
    """机器无关的公共装配（只做张量代数/解码，不训练）。"""
    cell = FL.make_cell("xd_DSADS_multi", 0, level="signed")
    dec = FL.decode_cell(cell)
    Tb, _, _ = truth_parts(cell)
    return cell, dec, Tb


def _t_machfree():
    """机器无关断言：全机（本机/远端）必须逐条通过。"""
    ok = []
    # T1: (pi,sg)->k 双射
    ok.append(("KTAB 双射 48", len(KTAB) == 48))
    # T2: 真值重建 + 与干净张量逐位一致（none/signed，**全 9 库**）
    bad2 = []
    for ds in LIB9:
        for lv in ("none", "signed"):
            cell = FL.make_cell(ds, 0, level=lv)
            Tb, pi_t, sg_t = truth_parts(cell)
            pt, st_ = build_pred(Tb, pi_t, sg_t, cell["M"])
            if not np.array_equal(pt, np.asarray(cell["truth"])):
                bad2.append((ds, lv, "truth"))
            X = FL._std(FL._reorder(cell["X_obs_raw"], pt, st_), cell["mu"], cell["sd"])
            if float(np.abs(X - cell["Z_O"]).max()) != 0.0:
                bad2.append((ds, lv, "align"))
    ok.append(("truth 重建 + 对齐==Z_O 逐位，全 9 库×none/signed (失败 %d: %s)"
               % (len(bad2), bad2[:3]), not bad2))
    # T2b 【R8.2】宇称掩码：含 gyro 的库必须被标记，纯加速度库必须为空
    gy = []
    for ds in LIB9:
        cell = FL.make_cell(ds, 0, level="none")
        pm = cell.get("pseudo_mask")
        if pm is not None and int(np.asarray(pm).sum()):
            gy.append(ds)
    ok.append(("pseudo_mask 非空 == {UCI_HAR_multi, WISDM_multi} (%s)" % ",".join(sorted(gy)),
               set(gy) == {"xd_UCI_HAR_multi", "xd_WISDM_multi"}))
    cell, dec, Tb = _sel_setup()
    # T4: block_top1(pred) == block_map_saug.block_top1
    bmap = np.asarray(dec["bmap_saug"], np.int64)
    ok.append(("block 断言", bool(np.array_equal(
        np.asarray(dec["pred_recover"])[::3] // 3, bmap))))
    # T5 [B2-2] post_lf 无标签（白名单）
    posts_t, _, _ = block_posteriors(cell, dec, mode="true")
    posts_lf, _, _ = block_posteriors(cell, dec, mode="dec")
    ok.append(("post_lf 白名单无泄漏", assert_lf_post(posts_lf)))
    ok.append(("post(true) 含 k_true/rank_true", all("k_true" in p for p in posts_t)))
    ok.append(("post_lf 不含 k_true(泄漏)", all("k_true" not in p for p in posts_lf)))
    ok.append(("dec 模式 s_ref == bmap_saug",
               [int(p["s_ref"]) for p in posts_lf] == [int(x) for x in bmap]))
    # T6 [B2-3] 标准化路径：先标准化后置换 == Z_L，且 ≠ 先置换后标准化
    Zpath = FL._std(cell["X_ori_raw"], cell["mu"], cell["sd"])[:, cell["P"], :]
    ok.append(("_std(ori)[:,P,:] == Z_L 逐位",
               float(np.abs(Zpath - cell["Z_L"]).max()) == 0.0))
    dA = float(np.abs(FL._std(cell["X_obs_raw"], cell["mu"], cell["sd"]) - cell["Z_L"]).max())
    ok.append(("先置换后标准化 ≠ Z_L (maxabs=%.3g)" % dA, dA > 0))
    # T8 [B2-6] mass_hit 自洽
    h = mass_hit_from_post(posts_t[0], 1.0)
    ok.append(("mass@48 == 1", abs(h["mass"][48] - 1.0) < 1e-9))
    ok.append(("mass 随 K 单调", all(h["mass"][a] <= h["mass"][b] + 1e-12
                                    for a, b in zip(KGRID[:-1], KGRID[1:]))))
    ok.append(("hit ≡ rank_true < K", all(bool(h["hit"][K]) == (posts_t[0]["rank_true"] < K)
                                          for K in KGRID)))
    # T9 [B2-7] diag_row 键 ⊇ R6.9 必列（label-free 路径，不训练）
    r = diag_row("xd_DSADS_multi", 0, "signed", dec, cell, only_label_free=True)
    need = {"ds", "fold", "level", "perm_seed", "seed", "C", "M", "T", "n_test",
            "truth", "sign_true", "deco", "blockorder", "post", "post_lf",
            "spec_gap", "grav_ratio", "blockaxis_mean", "blockaxis_worst"}
    ok.append(("diag_row 键完整 (缺 %s)" % sorted(need - set(r.keys())), need <= set(r.keys())))
    ok.append(("blockorder 含无标签 dis_pair",
               {"saug", "anchor", "full", "dis_pair", "agree_with_truth", "Tb"}
               <= set(r["blockorder"].keys())))
    ok.append(("blockaxis_mean/worst ∈ [0,1]",
               all(0.0 <= r[k] <= 1.0 for k in ("blockaxis_mean", "blockaxis_worst"))))
    return ok


def _t_localgold():
    """本机金标断言：含**训练**（device/线程/BLAS 敏感），只在参考机上跑。"""
    ok = []
    cell, dec, Tb = _sel_setup()
    M = int(cell["M"])
    # T3: 复现已知机制值（DSADS f0 signed）
    md = FL.get_models("xd_DSADS_multi", 0, seed=0)
    yte = md["y_all"][cell["ite"]]
    m = mech_arms(cell, dec, md["concat"], md["K"], yte)
    expect = {"truth": 0.9928, "decode": 0.9880, "truthblk_decwithin": 0.4748,
              "decblk_truthwithin": 0.3400, "truth_dec_sign": 0.4748,
              "truth_flipall": 0.0429}
    for k, v in expect.items():
        ok.append(("复现 %s (%.4f vs %.4f)" % (k, m[k], v), abs(m[k] - v) < 5e-4))
    # T7 [B2-5] mech 2×2×2 全枚举 + 单块对换计数
    ok.append(("mech cube 8 键", set(m["cube"].keys())
               == {"TTT", "TDD", "TDT", "TTD", "DTT", "DTD", "DDT", "DDD"}))
    ok.append(("swap_n == M(M-1)/2 (%d)" % (M * (M - 1) // 2), m["swap_n"] == M * (M - 1) // 2))
    ok.append(("cube TTT == truth", m["cube"]["TTT"] == m["truth"]))
    ok.append(("cube DDD == decode", m["cube"]["DDD"] == m["decode"]))
    return ok


def selftest(tier="all"):
    """tier ∈ {machfree, local, all}。返回 (是否全过, 结果列表)。"""
    assert tier in ("machfree", "local", "all"), "未知 tier: %s" % tier
    ok = []
    if tier in ("machfree", "all"):
        ok += _t_machfree()
    if tier in ("local", "all"):
        ok += _t_localgold()
    bad = [n for n, v in ok if not v]
    for n, v in ok:
        print(("  OK  " if v else "  FAIL") + " " + n)
    print("\nselftest[%s] on %s device=%s threads=%d: %d/%d passed"
          % (tier, env_meta()["machine"], env_meta()["device"],
             env_meta()["threads"], len(ok) - len(bad), len(ok)))
    return len(bad) == 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        tier = sys.argv[2] if len(sys.argv) > 2 else "all"
        sys.exit(0 if selftest(tier) else 1)
    if cmd == "meta":
        print(json.dumps(env_meta(), indent=2))
        sys.exit(0)
    raise SystemExit("unknown cmd: %s" % cmd)
