r"""
energy_select.py —— 能量意义下的 C:按"删除代价"而不是按振幅选 NS 个构型(交接文档 53- 第 7 节第 1 条)
不训练、不用网络,只用精确对角化。

背景:
    调试日志第 3 节的 C = 池内精确基态按 |c|² 取 top-NS,只是"按振幅选"的上限,不是子空间的上限。
    微扰论下构型 j 的能量贡献 ≈ |c_j|²·(H_jj − E),比振幅多一个因子 (H_jj − E):
    深层激发的 H_jj − E 大,按振幅排序会系统性低估它们。

判据(删除代价,严格的未弛豫结果):
    设 c 为 H 在池 U 上的归一化基态、E_U 为本征值。把 c_j 置零、其余振幅不动,能量升高
        ΔE_j = |c_j|²·(H_jj − E_U) / (1 − |c_j|²)
    推导:E′ = (E_U − |c_j|²H_jj − 2 c_j Σ_{k≠j} H_jk c_k)/(1 − |c_j|²),
          代入本征方程 Σ_{k≠j} H_jk c_k = (E_U − H_jj) c_j 即得。
    对 S 外构型,一阶下它就是 PT2(Epstein–Nesbet)能量贡献 |⟨j|H|ψ⟩|²/(H_jj − E),
    所以 S 内、S 外构型可以用同一个分数排序。与振幅判据相比只多乘了 (H_jj − E_U)。

对每个 NS 测六个子空间(T₁(S) = E_exact(S) − E_REF,绝对误差,单位 D):
    A_iter  一跳迭代 S ← top-NS of GS(S ∪ N(S)),按 |c|²       (= 第 38 项,1024 应为 1.86e-5,自检)
    E_iter  同上,按删除代价 ΔE_j                                (主对照:论文协议下"按能量排序的完美网络")
    A_pool  第 38 项的大池 U₆(离 S₀ ≤ 6 跳)一次性按 |c|² 取 top-NS (= 第 38 项 / 调试日志第 6 节的 1.90–2.0e-5)
    E_pool  同上,一次性按 ΔE_j 取
    A_prune 在 U₆ 上逐批删掉 |c|² 最小的一批、重新对角化,直到剩 NS 个(考虑弛豫)
    E_prune 同上,逐批删掉 ΔE_j 最小的一批                         (不受一跳限制、考虑弛豫的版本)
    每对 A_* / E_* 只差判据这一个变量。

成分统计(参照 = U₆ 精确基态 c_true、E_true,作真基态代理):
    按激发深度(config.excitation_depth;深度 > K_WINDOW 即窗口外)分组的个数与 c_true 的 |c|² 质量;
    离 S₀ 的跳数分布;自旋翻转伙伴被截断边界拆开的个数;
    A_iter vs E_iter、A_pool vs E_prune 的差集:多收进 / 被挤掉的构型的深度分布与 H_jj − E_true。

自检:
    ① 在 U₁ = S₀ ∪ N(S₀) 上抽 5 个构型,比较 ΔE_j 公式与真实的 E_exact(U₁ \ {j}) − E_U
      (真实值是弛豫后的,应 ≤ 公式且接近);
    ② 池内 min(H_jj − E_true) > 0(删除代价非负)。

输出:打印 + logs/energy_select_{commit}.npz(各子空间的位串、T₁、c_true、H_jj、激发深度、迭代轨迹)。
运行:python energy_select.py [NS ...](默认 256 512 1024;约 5–15 分钟,只用 CPU)
"""

import os
import sys
import time
import numpy as np

import os, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
from hyperpara import physics
from config import ini_config, project_H, lowest_eig, K_WINDOW, excitation_depth, _intlist_to_bits
from ham_NO import H_act_on
# 复用第 38 项的造池与扩展函数(reach_offline.py 本身不改;它在 import 时会把命令行参数解析成整数 NS 列表,
# 本脚本的命令行参数也只有整数 NS,所以兼容)
from reach_offline import expand, bfs_shells, E_REF, N_ITER_MAX, H_MAX
from diag_split import git_commit_tag

assert physics.No == 1, "本脚本按单轨道写(两个自旋块)"
NS_LIST = tuple(int(a) for a in sys.argv[1:]) or (256, 512, 1024)
METHODS = ("A_iter", "E_iter", "A_pool", "E_pool", "A_prune", "E_prune")

B = physics.Nb + 1                     # 每个自旋块的位数(与 sym_check.py 相同)


def P_s(s):
    """自旋翻转:低 B 位(σ=0 块)与高 B 位(σ=1 块)互换(同 sym_check.P_s;那边 import 了 JAX,这里不引入)。"""
    return ((s & ((1 << B) - 1)) << B) | (s >> B)


# ====================================================================
# 精确对角化与两种判据
# ====================================================================
def gs_info(H):
    """H(稀疏)的基态:返回 (E, |c|² 已归一化, 对角元 H_jj)。"""
    E, c = lowest_eig(H)
    c2 = np.abs(c) ** 2
    return E, c2 / c2.sum(), np.asarray(H.diagonal()).real


def del_score(c2, d, E):
    """删除代价 ΔE_j = |c_j|²(H_jj − E)/(1 − |c_j|²)(未弛豫,严格);越大越该留下。"""
    return c2 * (d - E) / np.maximum(1.0 - c2, 1e-300)


def score_of(crit, c2, d, E):
    """crit = 'A'(振幅 |c|²,第 38 项)或 'E'(删除代价)。"""
    return c2 if crit == "A" else del_score(c2, d, E)


def keep_top(score, n):
    """按分数从大到小取前 n 个的下标(稳定排序:并列时保持池中顺序,结果可复现,与第 38 项一致)。"""
    return np.argsort(-score, kind="stable")[:n]


def T1_of(S):
    E, _ = lowest_eig(project_H(S))
    return E - E_REF


# ====================================================================
# 三种构造
# ====================================================================
def iterate(S0, NS, crit):
    """一跳迭代:S ← 按判据取 top-NS of GS(S ∪ N(S)),到 S 不变或 N_ITER_MAX 轮。
    删除代价判据不保证收敛(可能在几个 S 之间循环),所以同时记下轨迹中 T₁ 最低的 S。"""
    S = list(S0)
    trace = [T1_of(S)]
    best_t, best_S = trace[0], S
    changed = None
    for _ in range(N_ITER_MAX):
        U = expand(S, 1)
        E, c2, d = gs_info(project_H(U))
        S_new = [U[i] for i in keep_top(score_of(crit, c2, d, E), NS)]
        changed = len(set(S_new) - set(S))
        S = S_new
        trace.append(T1_of(S))
        if trace[-1] < best_t:
            best_t, best_S = trace[-1], S
        if changed == 0:
            break
    return S, trace, changed, best_S


def prune(pool, H_full, NS, crit):
    """在大池上逐批删减并重新对角化(考虑删除后其余振幅的弛豫)。
    批大小:池 > 2NS 时每批保留 70%(不低于 2NS);之后每批删 5%·NS,接近 NS 时步子小、近似更准。"""
    idx = np.arange(len(pool))
    n_step = 0
    while len(idx) > NS:
        n = len(idx)
        Hs = H_full[idx][:, idx]
        E, c2, d = gs_info(Hs)
        keep = max(2 * NS, int(0.7 * n)) if n > 2 * NS else max(NS, n - max(1, int(0.05 * NS)))
        idx = idx[np.sort(keep_top(score_of(crit, c2, d, E), keep))]
        n_step += 1
    return [pool[i] for i in idx], n_step


# ====================================================================
# 成分统计
# ====================================================================
class Ref:
    """真基态代理(U₆ 精确基态)与每个构型的属性;池外构型现场补算。"""

    def __init__(self, pool, c2_true, d_pool, E_true, dist):
        self.c2 = dict(zip(pool, c2_true))
        self.d = dict(zip(pool, d_pool))
        self.E = E_true
        self.dist = dist
        self.n_missing = 0

    def attrs(self, S):
        """返回 (c_true 的 |c|², H_jj − E_true, 激发深度, 离 S₀ 跳数) 四个数组;池外构型 |c|² 记 0、跳数记 H_MAX+1。"""
        c2, dE, dep, hop = [], [], [], []
        for s in S:
            if s in self.d:
                c2.append(self.c2[s]); dE.append(self.d[s] - self.E)
            else:
                self.n_missing += 1
                c2.append(0.0); dE.append(H_act_on(s).get(s, 0.0) - self.E)
            dep.append(excitation_depth(s))
            hop.append(self.dist.get(s, H_MAX + 1))
        return np.array(c2), np.array(dE), np.array(dep), np.array(hop)


def hist_line(vals, keys):
    vals = np.asarray(vals)
    return " ".join(f"{int((vals == k).sum()):>5}" for k in keys)


def report(NS, subs, ref):
    """打印六个子空间的 T₁ 与成分;返回存盘用的字典。"""
    att = {m: ref.attrs(subs[m]["S"]) for m in METHODS}
    max_dep = max(int(a[2].max()) for a in att.values())
    deps = list(range(max_dep + 1))

    print(f"\n  {'子空间':<8} {'T₁':>11} {'/A_iter':>8} {'窗口外':>6} {'窗口外|c|²':>10} {'拆开的自旋伙伴':>14}")
    t_ref = subs["A_iter"]["T1"]
    for m in METHODS:
        S, (c2, dE, dep, hop) = subs[m]["S"], att[m]
        Sset = set(S)
        broken = sum(P_s(s) not in Sset for s in S)
        out = dep > K_WINDOW
        print(f"  {m:<8} {subs[m]['T1']:>11.4e} {subs[m]['T1'] / t_ref:>8.3f} {int(out.sum()):>6} "
              f"{c2[out].sum():>10.2e} {broken:>14}")

    print(f"\n  按激发深度的构型个数(窗口 ≤ {K_WINDOW}):")
    print(f"  {'深度':<8} " + " ".join(f"{k:>5}" for k in deps))
    for m in METHODS:
        print(f"  {m:<8} " + hist_line(att[m][2], deps))
    print(f"\n  按激发深度的 c_true |c|² 质量:")
    print(f"  {'深度':<8} " + " ".join(f"{k:>9}" for k in deps))
    for m in METHODS:
        c2, dep = att[m][0], att[m][2]
        print(f"  {m:<8} " + " ".join(f"{c2[dep == k].sum():>9.2e}" for k in deps))
    print(f"\n  按激发深度的 H_jj − E_true 中位数(该深度在本子空间中的构型):")
    print(f"  {'深度':<8} " + " ".join(f"{k:>7}" for k in deps))
    for m in METHODS:
        dE, dep = att[m][1], att[m][2]
        print(f"  {m:<8} " + " ".join(f"{np.median(dE[dep == k]):>7.2f}" if (dep == k).any() else f"{'—':>7}"
                                      for k in deps))
    max_hop = max(int(a[3].max()) for a in att.values())
    hops = list(range(max_hop + 1))
    print(f"\n  离 S₀ 的跳数分布(> {H_MAX} 表示不在 U₆ 中):")
    print(f"  {'跳数':<8} " + " ".join(f"{k:>5}" for k in hops))
    for m in METHODS:
        print(f"  {m:<8} " + hist_line(att[m][3], hops))

    # 差集:能量判据多收进 / 挤掉的构型
    for a, e in (("A_iter", "E_iter"), ("A_pool", "E_prune")):
        Sa, Se = set(subs[a]["S"]), set(subs[e]["S"])
        gained = [s for s in subs[e]["S"] if s not in Sa]
        lost = [s for s in subs[a]["S"] if s not in Se]
        print(f"\n  差集 {e} vs {a}:多收进 {len(gained)} 个,挤掉 {len(lost)} 个")
        for name, grp in (("多收进", gained), ("挤掉", lost)):
            if not grp:
                continue
            c2, dE, dep, _ = ref.attrs(grp)
            print(f"    {name}:深度分布 " + "  ".join(f"{k}:{int((dep == k).sum())}" for k in sorted(set(dep))) +
                  f";H_jj − E_true 中位 {np.median(dE):.2f}(范围 {dE.min():.2f}–{dE.max():.2f});"
                  f"c_true |c|² 中位 {np.median(c2):.2e},总和 {c2.sum():.2e}")

    rec = {}
    for m in METHODS:
        c2, dE, dep, hop = att[m]
        rec.update({f"NS{NS}_{m}_bits": _intlist_to_bits(subs[m]["S"]), f"NS{NS}_{m}_T1": subs[m]["T1"],
                    f"NS{NS}_{m}_c2true": c2, f"NS{NS}_{m}_dE": dE, f"NS{NS}_{m}_depth": dep, f"NS{NS}_{m}_hop": hop})
        if "trace" in subs[m]:
            rec[f"NS{NS}_{m}_trace"] = np.array(subs[m]["trace"])
    return rec


# ====================================================================
# 自检 ①:删除代价公式 vs 真实删除
# ====================================================================
def self_check(S0):
    U = expand(S0, 1)
    H = project_H(U)
    E, c2, d = gs_info(H)
    sc = del_score(c2, d, E)
    rng = np.random.default_rng(0)
    cand = np.where(c2 > 1e-8)[0]
    picks = list(keep_top(sc, 3)) + list(rng.choice(cand, 2, replace=False))
    print(f"  自检 ①(U₁,|U₁| = {len(U)}):ΔE_j 公式(未弛豫)vs 真实 E(U₁∖j) − E_U(弛豫后,应 ≤ 公式)")
    for j in picks:
        mask = np.ones(len(U), bool); mask[j] = False
        E_j, _ = lowest_eig(H[mask][:, mask])
        print(f"    j = {j:>6}  |c|² {c2[j]:.3e}  H_jj − E {d[j] - E:7.3f}  公式 {sc[j]:.4e}  真实 {E_j - E:.4e}"
              f"  比值 {(E_j - E) / sc[j]:.4f}")


# ====================================================================
# 主程序
# ====================================================================
def measure(NS):
    t0 = time.perf_counter()
    S0 = ini_config(NS)
    print(f"\n{'=' * 78}\nNS = {NS}    T₁(S₀) = {T1_of(S0):.4e}   (S₀ = 窗口 k = {K_WINDOW} 的 top-NS)")
    self_check(S0)

    subs = {}
    for crit in ("A", "E"):
        S, trace, changed, best_S = iterate(S0, NS, crit)
        conv = "收敛" if changed == 0 else f"未收敛(末轮仍换 {changed} 个)"
        pts = ", ".join(f"{x:.3e}" for x in trace)
        print(f"  {crit}_iter:{len(trace) - 1} 轮{conv};T₁ 轨迹 {pts}")
        if changed != 0 and min(trace) < trace[-1]:
            print(f"    未收敛:末轮 {trace[-1]:.4e},轨迹最低 {min(trace):.4e}(下表用末轮)")
        subs[f"{crit}_iter"] = {"S": S, "T1": trace[-1], "trace": trace}
    print(f"  一跳迭代用时 {time.perf_counter() - t0:.1f} s")

    t1 = time.perf_counter()
    pool, dist = bfs_shells(S0)
    H_full = project_H(pool)
    E_true, c2_true, d_pool = gs_info(H_full)
    print(f"  U₆:|U| = {len(pool)},跳数到 {max(dist.values())},池天花板 E_true − E_REF = {E_true - E_REF:.3e};"
          f"min(H_jj − E_true) = {np.min(d_pool - E_true):.3f}(自检 ②,应 > 0);建池 + 对角化 {time.perf_counter() - t1:.1f} s")
    for crit in ("A", "E"):
        S = [pool[i] for i in np.sort(keep_top(score_of(crit, c2_true, d_pool, E_true), NS))]
        subs[f"{crit}_pool"] = {"S": S, "T1": T1_of(S)}
    for crit in ("A", "E"):
        t2 = time.perf_counter()
        S, n_step = prune(pool, H_full, NS, crit)
        subs[f"{crit}_prune"] = {"S": S, "T1": T1_of(S)}
        print(f"  {crit}_prune:{n_step} 批,用时 {time.perf_counter() - t2:.1f} s")

    ref = Ref(pool, c2_true, d_pool, E_true, dist)
    rec = report(NS, subs, ref)
    if ref.n_missing:
        print(f"  (注意:有 {ref.n_missing} 个构型不在 U₆ 中,|c|² 记 0)")
    rec[f"NS{NS}_E_true"] = E_true
    rec[f"NS{NS}_pool_size"] = len(pool)
    print(f"\n  NS = {NS} 用时 {time.perf_counter() - t0:.1f} s")
    return rec


def out_path(commit):
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", f"energy_select_{commit}")
    if os.path.exists(base + ".npz"):                        # 不覆盖已有结果
        base += time.strftime("_%Y%m%d-%H%M%S")
    return base + ".npz"


if __name__ == "__main__":
    t_all = time.perf_counter()
    commit = git_commit_tag()
    print(f"energy_select.py  commit = {commit}  NS = {NS_LIST}")
    print(f"论文 Fig.2(a) 绝对误差参考:256 → 1.29e-4,512 → 3.86e-5,1024 → 1.29e-5")
    rec = {"commit": commit, "E_REF": E_REF, "K_WINDOW": K_WINDOW, "NS_LIST": np.array(NS_LIST)}
    for NS in NS_LIST:
        rec.update(measure(NS))
    path = out_path(commit)
    np.savez(path, **rec)
    print(f"\n记录已保存:{path}\n总用时 {time.perf_counter() - t_all:.1f} s")
