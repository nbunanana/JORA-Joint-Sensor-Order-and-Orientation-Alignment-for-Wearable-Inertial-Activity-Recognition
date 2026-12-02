"""rd_real_loc.py -- REALDISP 真实位移的块级检测（无注入、无置换）。

目的：回答"我们的块级统计量能不能在**真实**位移上工作"。
REALDISP 的 mutualK = 指导员把 K 个传感器移动（旋转+平移），K=4..7；
self = 受试者自己戴 3 个。**我们没有"哪几个传感器被移动"的逐条真值**，
但有一个可falsify的预测：**被判定为异常（z>1.645）的块数应随 K 单调增加**。

协议：
- 源模型：LOSO，用其它 16 人的 ideal 拟合 9 个块的密度（无标签、不用测试被试）。
- 对每个 (subject, setup)：取头一半 run，算每块 S_t = NLL(id) − NLL(refined)，
  用该被试 **ideal** 的 S 分布做标准化（ideal 对 mods 也是 held-out 的）。
- 报告每个 setup 的"异常块数"与平均 z。

若 mutual4 < mutual5 < mutual6 < mutual7，且 self 介于中间，说明统计量在真实
位移上有效；若全部 setup 都一样高，说明它只反映"换了一天"的会话漂移。
"""
from __future__ import annotations

import collections
import os
import sys

import numpy as np

HAR = os.environ["JORA_HAR_CODE"]
for _n in sorted(os.listdir(HAR)):
    _d = os.path.join(HAR, _n)
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import merge_tca as MT                     # noqa: E402
import spec_tca as ST                      # noqa: E402
from pilot_p1c import PROPER               # noqa: E402
from pilot_cont import expm_so3            # noqa: E402
from rd_feas import RD, NS                 # noqa: E402
import rd_joint2 as RJ                     # noqa: E402

ST.NPERSEG = 80
KINDS = MT.kinds_of("fq")
NB = MT.NB
SETUPS = ["ideal", "self", "mutual4", "mutual5", "mutual6", "mutual7"]


def balanced_split(R):
    """按 run 贪心分配到两半，保证窗数均衡（旧代码按奇偶分，空 run 会让两半失衡）。"""
    runs = np.unique(R)
    if len(runs) < 3:
        return None
    cnt = {int(r): int((R == r).sum()) for r in runs}
    h1, h2 = [], []
    s1 = s2 = 0
    for r in runs:
        if s1 <= s2:
            h1.append(int(r))
            s1 += cnt[int(r)]
        else:
            h2.append(int(r))
            s2 += cnt[int(r)]
    a = np.flatnonzero(np.isin(R, h1))
    b = np.flatnonzero(np.isin(R, h2))
    if len(a) < 20 or len(b) < 20:
        return None
    return a, b


def path_of(u, setup):
    for p in (os.path.join(RD, "subject%d_%s.log" % (u, setup)),
              os.path.join(RD, "extracted", "subject%d_%s.log" % (u, setup))):
        if os.path.exists(p):
            return p
    return None


def block_S(mod, F):
    """S = NLL(I) − NLL(best proper discrete + 60° refine)，以及 refine 后的旋转。"""
    c = RJ.cost_vec(mod, F)
    k = int(PROPER[int(np.argmin(c[PROPER]))])
    v = RJ.refine(mod, F, k)
    P = expm_so3(v) @ MT.SP48[k]
    Z = ST.tr_feat(F, P, KINDS, NB) - mod[0]
    c_al = float((0.5 * np.einsum("ij,jk,ik->i", Z, mod[1], Z) + mod[2]).mean())
    Z0 = F - mod[0]
    c_id = float((0.5 * np.einsum("ij,jk,ik->i", Z0, mod[1], Z0) + mod[2]).mean())
    return c_id - c_al, P


def main():
    names = sorted(n for n in os.listdir(RD) if n.endswith(".log"))
    subs = sorted({int(n.split("_")[0].replace("subject", "")) for n in names
                   if n[:-4].split("_")[1] == "ideal"})
    print("subjects", len(subs), flush=True)
    Fsrc = {u: RJ.feats(RJ.load_runs(path_of(u, "ideal"))[0]) for u in subs}
    reps = collections.defaultdict(list)     # setup -> list of (S vector)
    for u in subs:
        Fs = [np.concatenate([Fsrc[v][s] for v in subs if v != u], 0)
              for s in range(NS)]
        mods = MT.fit_models(Fs)
        for setup in SETUPS:
            p = path_of(u, setup)
            if p is None:
                continue
            X, Y, R = RJ.load_runs(p)
            if np.linalg.norm(X.reshape(-1)) < 1e-6 or float(np.std(X)) < 1e-3:
                continue
            sp = balanced_split(R)
            h = np.arange(len(X)) if sp is None else sp[0]
            if len(h) < 20:
                continue
            F = RJ.feats(X[h])
            S = np.array([block_S(mods[t], F[t])[0] for t in range(NS)])
            reps[setup].append((int(u), S))
            print("[%2d %-8s] S=%s" % (u, setup, np.array2string(S, precision=1, max_line_width=200)),
                  flush=True)

    # 留一（LOO）标准化：被评被试自己的 ideal 不参与 m/sd
    ideal = np.array([S for _, S in reps["ideal"]])
    print("\nideal S: mean %.2f sd %.2f" % (ideal.mean(), ideal.std()))
    print("%-9s %5s %8s %8s %8s" % ("setup", "n", "meanZ", "cnt>1.645", "frac"))
    for setup in SETUPS:
        rows = reps[setup]
        if not rows:
            continue
        zs, cnts = [], []
        for u, S in rows:
            others = [S2 for v, S2 in reps["ideal"] if v != u]
            if len(others) < 2:
                m, sd = ideal.mean(0), ideal.std(0) + 1e-6
            else:
                A = np.array(others)
                m, sd = A.mean(0), A.std(0) + 1e-6
            z = (S - m) / sd
            zs.append(float(z.mean()))
            cnts.append(int((z > 1.645).sum()))
        print("%-9s %5d %8.2f %8.2f %8.3f"
              % (setup, len(rows), float(np.mean(zs)), float(np.mean(cnts)),
                 float(np.mean(cnts)) / NS), flush=True)


if __name__ == "__main__":
    main()
