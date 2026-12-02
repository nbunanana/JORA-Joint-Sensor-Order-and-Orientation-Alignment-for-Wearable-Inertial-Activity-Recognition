#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""rd_tent_shot -- P0-2 外部 baseline：TENT 与 SHOT-IM 的 head-to-head

为什么单独一个脚本
------------------
`rd_coral.py` 的两条闭式二阶对齐臂不改变模型（纯 numpy），而 TENT/SHOT 需要
**在线修改网络参数**，因此必须：
  (1) 每个 arm 前后把模型恢复到同一个 state_dict 快照（否则 cell 内 arm 互相污染、
      cell 间经由 A7.get_model7 的缓存互相污染）；
  (2) 冻结随机性：G0 口径（CPU / 1 线程 / 逐 cell 固定 seed）。
本脚本除此之外与 `rd_coral.py` 逐字同口径（同一 180-cell 网格、同一 σ̂ 重排后的
观测流、同一 D/Ex 切分、同一 F1 端点、同一 bootstrap）。

两条新臂（都作用在 σ̂ 重排后的 Xal 上，作用域 = 全部块；不能修块序）
  tent_sig    : TENT（Wang et al., ICLR 2021）。只用**无标签**目标输入 D 做熵最小，
                只更新 BatchNorm 的仿射参数 (γ, β)；其余权重冻结；适配期间
                model.train()（BN 用 batch 统计，这是 TENT 的定义）。
                超参与仓库既有实现 `har/tta/tta_lib.py:270-299` 相同
                （SGD lr=1e-3 momentum=0.9、bs=64、1 epoch）。
                **主读数采用离线 TTA 口径**：D 上适配完，Ex 上 `model.eval()` 取
                logits（BN 用适配后的 running stats）。理由：本工作的全部对比臂
                都在 eval 态读，且本仓库既有的 tent 臂（`_e2e_r2_p0.py:661-669`）
                也是这个口径；若这里改用 train 态 batch 统计，比较就混入了
                "评估态"差异，不是适配本身的差异。
                三个诊断字段（不进主表）：
                  f1_bnstat_none     : 不适配、仅 train 态前向 —— 隔离"评估态"效应
                  f1_tent_bnms       : 官方 `forward_and_adapt` 口径（train 态前向
                                       + dropout 生效）
                  f1_tent_bnms_nodrop: 同上但 dropout 关
                ⚠️ 适配 batch 按固定 seed 打乱：本工作的 strat-time 划分使 D 按类
                成块排列，顺序切片会让每个 64-批几乎只含单一类别，BN 的 batch
                统计退化成"类内归一化"（划分伪影，不是数据属性）。
  shotim_sig  : SHOT-IM（Liang et al., ICML 2020 的 IM-only 变体）。源分类头冻结，
                编码器可训，目标函数 = 熵最小 + 类别多样性（最大化平均预测的熵）；
                **不做**球面 k-means、**不做**伪标签自训练（这两步是 full SHOT 的
                第 2/3 步，本变体按 SHOT-IM 定义去掉）。
                ⚠️ 该臂会改编码器权重，违反本工作的"冻结仪器"前提 ⇒ 只作
                head-to-head 参照，不是可部署变体（正文必须写明）。

回归校验（硬性）
  f1_none / f1_sigma / f1_znall / f1_clean / pick / Tplus / nD / nEx / M / moved /
  sigma_exact 必须与 canonical 快照 `P0_merged.json`（`_e2e_p0.py`，
  sha16=e574ed3801a054d6，180 cells）逐位一致（|diff| ≤ 1e-9）。

用法（远端单库分段，再 --merge 汇总）
  python rd_tent_shot.py --libs xd_DSADS_multi --out ~/HU_PAPER/_ts_p0 --logname run_dsads.log
  python rd_tent_shot.py --merge --out ~/HU_PAPER/_ts_p0
"""
from __future__ import annotations

import os

# ---- 复现性红线：与 _e2e_p0.py 一致（CPU / 1 线程；硬赋值，忽略外部导出）----
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse                                                     # noqa: E402
import collections                                                  # noqa: E402
import copy                                                         # noqa: E402
import hashlib                                                      # noqa: E402
import json                                                         # noqa: E402
import sys                                                          # noqa: E402
import time                                                         # noqa: E402
import zlib                                                         # noqa: E402

import numpy as np                                                  # noqa: E402

HAR = os.environ["JORA_HAR_CODE"]
QOD = os.environ["JORA_EXPERIMENT_CODE"]
BASE0 = os.path.join(os.environ["JORA_DATA"], "results", "synthetic_cells.json")
OUT0 = os.path.join(os.environ["JORA_OUTPUT"], "baselines")
sys.path[:0] = [HAR, QOD]
import torch                                                        # noqa: E402
import torch.nn as nn                                               # noqa: E402
import merge_tca as MT                                             # noqa: E402
import spec_tca as ST                                              # noqa: E402
import par_lib as PAR                                              # noqa: E402
import xdom2_lib as X2                                             # noqa: E402
import xdom_lib as XL                                              # noqa: E402
import align7_lib as A7                                            # noqa: E402
import mt_joint as MJ                                              # noqa: E402
import crosslag as XG                                              # noqa: E402
import fair_lib as FL                                              # noqa: E402
from cmttta_v2 import split_idx                                     # noqa: E402
from pilot_p1c import PROPER                                       # noqa: E402
from e2f_v2 import block_scores, rot_y, rot_block                  # noqa: E402
from e2f_label import f1_arm, ident                                # noqa: E402

ST.NPERSEG = 32
torch.set_num_threads(1)
assert str(XL.DEVICE) == "cpu", "DEVICE=%s：本管线只在 CPU 上可比" % (XL.DEVICE,)
_SHA16 = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()
                        ).hexdigest()[:16]
BASE = BASE0
ARCHS = ("T0", "S45", "S60", "S90", "S180")
ARMS = ("none", "sigma", "znall", "tent_sig", "shotim_sig")

_LOG = None


def log(msg=""):
    print(msg, flush=True)
    if _LOG is not None:
        _LOG.write(msg + "\n")
        _LOG.flush()


# ======================================================================== #
# 0.  model-level TTA  (TENT / SHOT-IM)
# ======================================================================== #
def _bn_modules(model):
    return [m for m in model.modules()
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]


def _head_prefix(model):
    """源分类头的参数前缀（冻结它 = SHOT 的 'freeze source classifier'）。"""
    for name in ("classifier", "head"):
        if hasattr(model, name):
            return name + "."
    raise AttributeError("模型既无 classifier 也无 head")


def std_of(cell, X):
    """与 `f1_arm` 内部完全相同的标准化（raw → z-score，float32）。"""
    return FL._std(np.asarray(X, np.float32).copy(), cell["mu"], cell["sd"])


def tent_eval(model, Xstd, seed, lr=1e-3, momentum=0.9, bs=64, n_epoch=1):
    """TENT：熵最小化，只更新 BN 仿射参数（γ/β）；编码器与分类头冻结。

    超参与 `har/tta/tta_lib.py:270-299` 相同（SGD lr=1e-3 momentum=0.9、bs=64、
    1 epoch），但**评估态不同**：那份旧实现适配后 `model.eval()` 再取 logits
    （BN 用源+目标混合的 EMA running stats），而本脚本按官方实现
    （`ttt.py: forward_and_adapt` 直接返回 train 态前向的 logits）保持 train 态
    评估、BN 用评估 batch 的统计。两者不可混用；本臂只采用后者。

    适配 batch 用固定 seed **打乱**顺序。原因：本工作的 strat-time 划分
    （`cmttta_v2.split_idx`）使 D 按类别成块排列，顺序切片会让每个 64-批几乎
    只含单一类别，BN 的 batch 统计退化成"类内归一化"——这是划分方式的伪影，
    不是数据属性。官方 TENT 用的是 shuffle=True 的 loader。
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model.requires_grad_(False)
    model.train()
    params = []
    for m in _bn_modules(model):
        m.requires_grad_(True)
        m.weight.requires_grad_(True)
        m.bias.requires_grad_(True)
        params += [m.weight, m.bias]
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum)
    rng = np.random.default_rng(int(seed))
    n = len(Xstd)
    for _ in range(int(n_epoch)):
        order = rng.permutation(n)
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            xb = torch.from_numpy(np.ascontiguousarray(Xstd[idx]))
            lg = model(xb).float()
            loss = -(lg.log_softmax(1) * lg.softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    for m in _bn_modules(model):
        m.eval()
    model.eval()


def shotim_eval(model, Xstd, seed, lr=1e-3, momentum=0.9, wd=5e-4, bs=64,
                n_epoch=5):
    """SHOT-IM：IM loss（熵最小 + 类别多样性），编码器可训、源分类头冻结。

    L = L_ent + L_div
      L_ent = -mean_n sum_k p_nk log p_nk            （逐样本置信）
      L_div = sum_k  p̄_k log p̄_k                     （p̄ = 批量平均预测；最小化它
                                                        ⇒ 最大化边缘熵 ⇒ 防止塌到一类）
    不做球面 k-means、不做伪标签自训练（这两步属 full SHOT；本臂按 SHOT-IM 定义去掉）。
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model.requires_grad_(False)
    hp = _head_prefix(model)
    head = getattr(model, hp.rstrip("."))
    head.requires_grad_(False)
    params = [p for n, p in model.named_parameters() if not n.startswith(hp)]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=wd)
    model.train()                       # BN 用 batch 统计 + dropout 开启（训练态）
    rng = np.random.default_rng(int(seed))
    n = len(Xstd)
    for _ in range(int(n_epoch)):
        order = rng.permutation(n)
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            xb = torch.from_numpy(np.ascontiguousarray(Xstd[idx]))
            lg = model(xb).float()
            p = lg.softmax(1)
            l_ent = -(p * p.clamp_min(1e-12).log()).sum(1).mean()
            m = p.mean(0)
            l_div = (m * m.clamp_min(1e-12).log()).sum()
            (l_ent + l_div).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
    model.eval()


def _f1_std(model, Xstd, yte, K):
    return float(XL.macro_f1_n(yte, XL.predict_logits(model, Xstd).argmax(1),
                               int(K)))


def _f1_bnbatch(model, Xstd, yte, K, seed, bs=64, dropout=True):
    """TENT 官方评估态：train 态前向（BN 用评估 batch 的统计），可关 dropout。

    `model.eval()` 会切到 EMA running stats（源+目标混合），那不是 TENT 的定义。
    batch 同样按固定 seed 打乱（理由见 `tent_eval` 的 docstring：Ex 也是按类成
    块的，顺序切片会让 BN 的统计退化成类内归一化），预测按原下标写回。
    """
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train(bool(dropout))
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(Xstd))
    P = np.zeros((len(Xstd), int(K)), np.float32)
    with torch.no_grad():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb = torch.from_numpy(np.ascontiguousarray(Xstd[idx]))
            P[idx] = model(xb).float().numpy()
    model.eval()
    return float(XL.macro_f1_n(yte, P.argmax(1), int(K)))


# ======================================================================== #
# 1.  one cell  (逐行照抄 rd_coral.py / _e2e_p0.py 的 canonical 口径)
# ======================================================================== #
def perm_obs(clean, perm):
    assert clean.shape[1] == 3 * len(perm)
    out = np.zeros_like(clean)
    for t in range(len(perm)):
        out[:, 3 * t:3 * t + 3, :] = clean[:, 3 * int(perm[t]):3 * int(perm[t]) + 3, :]
    return out


def reorder(X, sig, M):
    assert sorted(int(x) for x in sig) == list(range(M))
    out = np.zeros_like(X)
    for t in range(M):
        out[:, 3 * int(sig[t]):3 * int(sig[t]) + 3, :] = X[:, 3 * t:3 * t + 3, :]
    return out


def znall(Xal, Xref, D):
    """逐字照抄 _e2e_p0.py（float32 赋值顺序保持一致 ⇒ 可逐位回归）。"""
    mu_a = Xal[D].mean(axis=(0, 2)).reshape(1, -1, 1)
    sd_a_raw = Xal[D].std(axis=(0, 2)).astype(np.float64)
    sd_a = np.maximum(sd_a_raw, max(1e-3 * float(sd_a_raw.max()), 1e-6)
                      ).reshape(1, -1, 1)
    Xr = np.asarray(Xref, np.float64)
    sd_r_raw = Xr.std(axis=(0, 2))
    mu_r = Xr.mean(axis=(0, 2)).reshape(1, -1, 1)
    sd_r = np.maximum(sd_r_raw, max(1e-3 * float(sd_r_raw.max()), 1e-6)
                      ).reshape(1, -1, 1)
    Xa = np.array(Xal, copy=True)
    Xa[:, :, :] = (np.asarray(Xal, np.float64) - mu_a) / sd_a * sd_r + mu_r
    return Xa


def run_cell(ds, fo, archs, base, tent_lr, shot_lr, shot_ep, do_arms):
    """跑一个 (ds, fold) 的全部 arch；返回 rows。"""
    nf = int(MT.D5.n_folds_for(ds))
    st = X2.in_domain_data(ds, fo, 0, nf)[0]
    y = PAR.y_of(st)
    model, K, _st7, itr, iva, ite, _hist = A7.get_model7(ds, "concat", fo, 0, nf)
    cell, clean0, M, mu, sd, tb, tk = MT.cell_setup(ds, fo, "T0")
    D, Ex, how = split_idx(cell, ds, y[cell["ite"]], None)
    fallback = bool(len(D) < 8)
    if fallback:
        D = Ex.copy()
    yte = y[cell["ite"]][Ex]
    kinds = MT.kinds_of("fq")
    mods = MT.fit_models(MT.build_Fs(
        ST.measures(cell["Xref_raw"], M), M, kinds))
    b0 = base[(ds, fo, "T0")]
    mabs = np.asarray(b0["mabs"], float)
    floor = max(0.1 * float(np.median(mabs)), 1e-3)
    mpos = np.maximum(mabs, floor)
    seed = zlib.crc32(("%s|%d|e2e" % (ds, fo)).encode()) % 1000003
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    if M > 1 and np.array_equal(perm, np.arange(M)):
        perm = np.roll(perm, 1)
    t0 = int(fo) % int(M)
    pid, sid = ident(M)
    f1_cln = f1_arm(model, K, cell, clean0, Ex, yte, M, pid, sid)

    # ---- 唯一快照：每个 arm 之前恢复（TENT/SHOT 会就地改参数/BN 统计）----
    SNAP = copy.deepcopy(model.state_dict())
    BN_MOM = [(m, m.momentum) for m in _bn_modules(model)]

    def reset():
        model.load_state_dict(SNAP)
        for m, mom in BN_MOM:
            m.momentum = mom
        for p in model.parameters():
            p.requires_grad_(True)
        model.eval()
        # 必须清 .grad：TENT 最后一次 backward 后的残差梯度会存到 BN 的 γ/β 上，
        # 若不清，下一个 arm（SHOT-IM）的第一步 SGD 会把它算进去（且经 momentum
        # 扩散若干步），读数就不再是独立臂。
        model.zero_grad(set_to_none=True)

    rows = []
    for arch in archs:
        if arch == "T0":
            clean, ang = clean0, 0.0
        else:
            ang = float(arch[1:])
            clean = rot_block(clean0, t0, rot_y(ang))
        obs = perm_obs(clean, perm)
        E1 = MJ.cost(cell["Xref_raw"], obs[D], M)
        A = E1[:, :, PROPER].min(axis=2)
        sig = np.asarray(XG.solve_order(A), np.int64)
        acc = float(np.mean([int(sig[t]) == int(perm[t]) for t in range(M)]))
        exact = bool(np.array_equal(sig, perm))
        Xal = reorder(obs, sig, M)
        S, _ = block_scores(Xal, D, Ex, mods, kinds, M)
        assert np.all(np.isfinite(S))
        rp = S / mpos
        pick = int(np.argmax(rp))

        ps, ss = pid.copy(), sid.copy()
        for t in range(M):
            for b in range(3):
                ps[3 * t + b] = 3 * int(sig[t]) + b
        # ---- 回归臂（与 rd_coral 逐字同口径）----
        r = dict(ds=ds, fold=int(fo), arch=arch, M=int(M), moved=t0,
                 perm=[int(x) for x in perm], sig=[int(x) for x in sig],
                 sigma_acc=acc, sigma_exact=exact, Tplus=float(rp.max()),
                 pick=pick, pick_hit=bool(pick == t0),
                 nD=int(len(D)), nEx=int(len(Ex)), D_is_Ex=fallback,
                 n_tr=int(len(itr)), n_va=int(len(iva)), n_te=int(len(ite)),
                 split=how, C=int(3 * M), T=int(cell["T"]),
                 yte_support=[int(x) for x in np.bincount(yte, minlength=K)],
                 threads=int(torch.get_num_threads()),
                 torch_ver=torch.__version__, np_ver=np.__version__,
                 script_sha16=_SHA16,
                 f1_clean=f1_cln,
                 f1_none=f1_arm(model, K, cell, obs, Ex, yte, M, pid, sid),
                 f1_sigma=f1_arm(model, K, cell, obs, Ex, yte, M, ps, ss),
                 f1_znall=f1_arm(model, K, cell, znall(Xal, cell["Xref_raw"], D),
                                 Ex, yte, M, pid, sid))

        # ---- TENT（BN 仿射，熵最小）----
        if "tent_sig" in do_arms:
            reset()
            Xs = std_of(cell, Xal)
            sd_t = zlib.crc32(("%s|%d|%s|tent" % (ds, fo, arch)).encode()
                              ) % 1000003
            try:
                # 诊断 0：**不适配**，只用 train 态的 batch 统计做一次前向。
                # 作用：把"评估态（BN 用 batch 统计）"与"适配本身"的效应分开。
                # 必须单独 reset：train 态前向会按 momentum 改写 BN running stats，
                # 若先跑这一步再适配，D-only 的前提就被 Ex 的统计污染了。
                r["f1_bnstat_none"] = _f1_bnbatch(model, Xs[Ex], yte, K, sd_t,
                                                  dropout=False)
                reset()
                tent_eval(model, Xs[D], seed=sd_t, lr=tent_lr)
                # 主读数：离线 TTA 口径 —— D 上 train 态适配，Ex 上 eval 态取 logits
                # （BN 用适配后更新的 running stats）。与仓库既有 tent 臂
                # （`_e2e_r2_p0.py:661-669`）以及全部冻结臂的评估态一致。
                r["f1_tent_sig"] = _f1_std(model, Xs[Ex], yte, K)
                # 诊断：官方 `forward_and_adapt` 口径（train 态前向，BN 用 batch 统计）
                r["f1_tent_bnms"] = _f1_bnbatch(model, Xs[Ex], yte, K, sd_t,
                                                dropout=True)
                r["f1_tent_bnms_nodrop"] = _f1_bnbatch(model, Xs[Ex], yte, K,
                                                       sd_t, dropout=False)
                r["tent_lr"] = float(tent_lr)
            finally:
                reset()

        # ---- SHOT-IM（编码器 IM，源头冻结）----
        if "shotim_sig" in do_arms:
            reset()
            Xs = std_of(cell, Xal)
            try:
                shotim_eval(model, Xs[D], seed=zlib.crc32(
                    ("%s|%d|%s|shot" % (ds, fo, arch)).encode()) % 1000003,
                    lr=shot_lr, n_epoch=shot_ep)
                r["f1_shotim_sig"] = _f1_std(model, Xs[Ex], yte, K)
                r["shot_lr"] = float(shot_lr)
                r["shot_epochs"] = int(shot_ep)
            finally:
                reset()

        rows.append(r)
        log("[ts] %-18s f%d %-4s M=%d | sig %d/%d exact %d | T+ %+5.2f pick %d/"
              "moved %d | none %.4f sig %.4f znA %.4f | tent %.4f shot %.4f"
              % (ds, fo, arch, M, int(round(acc * M)), M, int(exact), rp.max(),
                 pick, t0, r["f1_none"], r["f1_sigma"], r["f1_znall"],
                 r.get("f1_tent_sig", float("nan")),
                 r.get("f1_shotim_sig", float("nan"))))
    return rows


# ======================================================================== #
# 2.  regression check against the canonical snapshot
# ======================================================================== #
def check(base, rows, tol=1e-9):
    pairs = (("f1_none", "f1_identity"), ("f1_sigma", "f1_sigma"),
             ("f1_znall", "f1_znall"), ("f1_clean", "f1_clean"),
             ("pick", "pick"), ("Tplus", "Tplus"), ("nD", "nD"),
             ("nEx", "nEx"), ("M", "M"), ("moved", "moved"))
    worst = collections.defaultdict(float)
    bad = []
    nref = 0
    for r in rows:
        k = (r["ds"], r["fold"], r["arch"])
        if k not in base:
            continue
        nref += 1
        b = base[k]
        d = {}
        for mine, theirs in pairs:
            d[mine] = abs(float(r[mine]) - float(b[theirs]))
            worst[theirs] = max(worst[theirs], d[mine])
        worst["sigma_exact_mismatch"] = max(
            worst["sigma_exact_mismatch"],
            0.0 if bool(r["sigma_exact"]) == bool(b["sigma_exact"]) else 1.0)
        if any(v > tol for v in d.values()) or \
                bool(r["sigma_exact"]) != bool(b["sigma_exact"]):
            bad.append((k, d))
    log("[regress] 与 %s 对比：%d/%d 个 (ds,fold,arch) 命中"
        % (os.path.basename(BASE), nref, len(rows)))
    if nref != len(rows):
        log("[regress] WARN：%d 行在快照里找不到基行（未参与校验）"
            % (len(rows) - nref))
    log("[regress] 最大 |diff|：%s"
        % ", ".join("%s=%.3g" % (k, v) for k, v in sorted(worst.items())))
    if bad:
        log("[regress] FAIL：%d 个 cell 不一致；前 5 个：" % len(bad))
        for k, d in bad[:5]:
            log("   %s -> %s" % (k, {a: "%.3g" % v for a, v in d.items()}))
    else:
        log("[regress] PASS（全部 |diff|=0 ≤ %.0e）" % tol)
    return bad


DS_SHORT = {"xd_DSADS_multi": "dsads", "xd_HARTH_multi": "harth",
            "xd_Opportunity_multi": "opp", "xd_PAMAP2_multi": "pamap2",
            "xd_RealWorld_multi": "rw"}


# ======================================================================== #
# 3.  summary: fold-cluster percentile bootstrap（与 rd_coral 同口径）
# ======================================================================== #
def boot(d, B=20000, seed=20261029):
    ks = sorted(d)
    m = np.array([d[k] for k in ks])
    rng = np.random.default_rng(seed)
    bs = m[rng.integers(0, len(m), (B, len(m)))].mean(1)
    return float(m.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarize(rows, archs, do_arms, B, seed):
    out = {}
    new = [a for a in ("tent_sig", "shotim_sig") if a in do_arms]
    for a in archs:
        rr = [r for r in rows if r["arch"] == a]
        if not rr:
            continue
        means = {k: float(np.mean([r["f1_" + k] for r in rr])) for k in ARMS}
        pair = {}
        for arm in new:
            for ref in ("sigma", "znall", "none"):
                g = collections.defaultdict(list)
                for r in rr:
                    g[(r["ds"], r["fold"])].append(100.0 * (r["f1_" + arm]
                                                           - r["f1_" + ref]))
                dd = {k: float(np.mean(v)) for k, v in g.items()}
                mu, lo, hi = boot(dd, B, seed)
                dif = [100.0 * (r["f1_" + arm] - r["f1_" + ref]) for r in rr]
                pair["%s_minus_%s" % (arm, ref)] = dict(
                    delta=mu, lo=lo, hi=hi,
                    W=int(sum(1 for x in dif if x > 0)),
                    L=int(sum(1 for x in dif if x < 0)),
                    T=int(sum(1 for x in dif if abs(x) < 1e-9)), n=len(rr))
        out[a] = dict(n=len(rr),
                      n_clusters=len({(r["ds"], r["fold"]) for r in rr}),
                      sig_exact=int(sum(1 for r in rr if r["sigma_exact"]),
                                    ) / len(rr),
                      means=means, pair=pair)
    return out


# ======================================================================== #
# 4.  main
# ======================================================================== #
def main(libs, archs, out_dir, folds, tent_lr, shot_lr, shot_ep, base_path,
         B, seed, do_check=True, logname="run.log", merge=False):
    global _LOG
    os.makedirs(out_dir, exist_ok=True)
    _LOG = open(os.path.join(out_dir, logname), "a", encoding="utf-8")
    t_all = time.time()
    log("")
    log("=" * 78)
    log("[env] DEVICE=%s threads=%s torch=%s np=%s script_sha16=%s"
        % (XL.DEVICE, os.environ.get("MKL_NUM_THREADS"), torch.__version__,
           np.__version__, _SHA16))
    log("[cmd] %s" % " ".join(sys.argv))
    log("[cfg] libs=%s archs=%s folds=%s tent_lr=%g shot_lr=%g shot_ep=%d out=%s"
        % (libs, archs, folds if folds else "all", tent_lr, shot_lr, shot_ep,
           out_dir))
    base = {}
    if base_path and os.path.exists(base_path):
        for r in json.load(open(base_path, encoding="utf-8")):
            base[(r["ds"], int(r["fold"]), r["arch"])] = r
    log("[cfg] 参照快照 %s：%d 条 (ds,fold,arch)" % (base_path, len(base)))
    do_arms = ("tent_sig", "shotim_sig")
    all_rows = []
    if merge:
        for ds in libs:
            p = os.path.join(out_dir, DS_SHORT.get(ds, ds) + ".json")
            if os.path.exists(p):
                rr = json.load(open(p, encoding="utf-8"))
                all_rows.extend(rr)
                log("[merge] %s：%d cells" % (p, len(rr)))
        archs = tuple(a for a in ARCHS if any(r["arch"] == a for r in all_rows))
        log("[merge] 合计 %d cells；archs=%s" % (len(all_rows), archs))
    else:
        for ds in libs:
            nf = int(MT.D5.n_folds_for(ds))
            use = folds if folds else list(range(nf))
            rows_ds = []
            fn = os.path.join(out_dir, DS_SHORT.get(ds, ds) + ".json")
            for fo in use:
                if fo >= nf:
                    continue
                t0 = time.time()
                rr = run_cell(ds, fo, archs, base, tent_lr, shot_lr, shot_ep,
                              do_arms)
                rows_ds.extend(rr)
                all_rows.extend(rr)
                with open(fn + ".tmp", "w", encoding="utf-8") as fh:
                    json.dump(rows_ds, fh, indent=1)
                os.replace(fn + ".tmp", fn)
                log("[time] %s f%d：%d cells %.1fs（累计 %.1fs）"
                    % (ds, fo, len(rr), time.time() - t0, time.time() - t_all))
    bad = check(base, all_rows) if do_check else []
    summ = summarize(all_rows, archs, do_arms, B, seed)
    log("")
    log("== summary（折等权均值；Δ 为配对差，单位 pp；CI=fold 簇 "
        "percentile bootstrap B=%d seed=%d）==" % (B, seed))
    log("%-5s %3s %6s | %6s %6s %6s %8s %8s | %6s"
        % ("arch", "n", "sigX%", "none", "sigma", "znall", "tent_sig",
           "shotim", "clean"))
    for a in archs:
        s = summ.get(a)
        if not s:
            continue
        m = s["means"]
        log("%-5s %3d %5.1f | %6.4f %6.4f %6.4f %8.4f %8.4f | %6.4f"
            % (a, s["n"], 100 * s["sig_exact"], m["none"], m["sigma"],
               m["znall"], m["tent_sig"], m["shotim_sig"],
               float(np.mean([r["f1_clean"] for r in all_rows
                              if r["arch"] == a]))))
    log("")
    for a in archs:
        s = summ.get(a)
        if not s:
            continue
        for key, v in sorted(s["pair"].items()):
            log("%-5s %-26s Δ %+7.3f pp  95%%CI [%+7.2f,%+7.2f]  W/L/T %d/%d/%d"
                % (a, key, v["delta"], v["lo"], v["hi"], v["W"], v["L"], v["T"]))
        log("")
    with open(os.path.join(out_dir, "_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(summary=summ, regress_fail=[str(k) for k, _ in bad],
                       n_rows=len(all_rows), cfg=dict(
                           libs=libs, archs=archs, folds=folds,
                           tent_lr=tent_lr, shot_lr=shot_lr, shot_ep=shot_ep,
                           base=base_path, boot_B=B, boot_seed=seed,
                           script_sha16=_SHA16)), fh, indent=1)
    log("[done] rows=%d %.1fs -> %s" % (len(all_rows), time.time() - t_all,
                                        out_dir))
    if bad:
        log("[done] 回归校验 FAIL（%d 个 cell 不一致）" % len(bad))
        return 2
    log("[done] 回归校验 PASS / RD_TENT_SHOT_DONE")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", default=",".join(MT.LIB5))
    ap.add_argument("--archs", default="T0,S45,S60,S90,S180")
    ap.add_argument("--folds", default="")
    ap.add_argument("--out", default=OUT0)
    ap.add_argument("--tent-lr", type=float, default=1e-3)
    ap.add_argument("--shot-lr", type=float, default=1e-3)
    ap.add_argument("--shot-epochs", type=int, default=5)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--logname", default="run.log")
    ap.add_argument("--merge", action="store_true")
    A = ap.parse_args()
    fl = [int(x) for x in A.folds.split(",") if x.strip()] or None
    ar = tuple(x for x in A.archs.split(",") if x)
    sys.exit(main([x for x in A.libs.split(",") if x], ar, A.out, fl,
                  A.tent_lr, A.shot_lr, A.shot_epochs, A.base, A.boot, A.seed,
                  do_check=not A.no_check, logname=A.logname, merge=A.merge))
