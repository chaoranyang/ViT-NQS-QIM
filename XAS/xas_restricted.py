"""
xas_restricted.py —— Fig. 4 阶段 2:用 ED 精确基态检验"受限激发空间"的 X 射线吸收谱

算什么(论文式 (6)(7)(S10)(S11)):
    φ_0 = c†_{α,0}|ψ_GS>                       core 电子跃迁到杂质 spin-orbital α
    φ_m = c†_{β,l} c_{β,l'} φ_0                cluster 内挪动一次电子;l, l' ∈ cluster,β 取遍 4 个 spin-orbital
    O_mm' = <φ_m|φ_m'>,H_mm' = <φ_m|H'|φ_m'>,H' = H − U_c·N_imp
    I_α(ω) = −(1/π) Im [ O ((ω + E0 + iΓ) O − H)^{-1} O ]_00
  完整的末态空间有 731808 维,这里只用最多 145 个基矢张成的小空间去近似它。

cluster 的读法(依据论文 Fig. S2 的示意图,推测):L_exc 每加 1,每个 spin-orbital 多纳入示意图的一列。
    L_exc = 0:{imp};1:{imp, b};2:再加 v1, d1;3:再加 v2, d2(Nb = 5 时已是整个体系)
  编号是 NO 几何里的 site_no:imp = 0, b = 1, v1 = 2, v2 = 3, d1 = 4, d2 = 5。

与论文比较时,我们的谱统一乘 1/2(阶段 1 查明的整体因子,来源未知),不逐面板拟合。
npz 里存的谱都没有乘 1/2。

Nb 只数浴格点,Nb = 5,每个 spin-orbital 共 6 个格点(论文图注写成 6,是把杂质也数进去了)。

运行:VS Code 里直接点运行。先自检,全部通过后才与论文比较;需要 figures/ 里的
paper_fig4_digitized.npz(论文曲线)和 xas_ed_Nb6.npz(阶段 1 的 ED 谱,旧文件名,实为 Nb = 5)。
输出:figures/xas_restricted_Nb5.npz / .png 与 xas_restricted_Nb5_diagL0.png(已存在时加时间后缀,不覆盖)。
"""

import itertools
import os
import time

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import diags

from xas_ed import (GAMMA, J, MU, NB, NO_ORB, OMEGA, ROOT, T, U, UC, V, Sector, add_electron, apply_ops,
                    build_H, chain_h1, find_peaks, free_path, lanczos, lorentz_sum, lowest, n_imp_diag,
                    no_h1, report, spectrum_cf)

FIG = os.path.join(ROOT, "figures")
EPS = 1e-10                                  # 正交化阈值(相对 O 的最大本征值);论文没提,由我们定
SCALE = 0.5                                  # 与论文比较时的整体因子(阶段 1 查明,来源未知)
NL = (NB + 1) // 2                           # 与 hyperpara.NL 相同:v_j = 1 + j,d_j = NL + j
CLUSTERS = {0: [0], 1: [0, 1]}
for _L in (2, 3):
    CLUSTERS[_L] = CLUSTERS[_L - 1] + [_L, NL + _L - 1]      # 价带链、导带链各加一格
ALPHAS = [(m, sg) for m in range(NO_ORB) for sg in (0, 1)]


# ====================================================================
# 基矢与矩阵
# ====================================================================
def apply_to(fin, ops, vec):
    """粒子数守恒的算符串作用在末态扇区的向量上(结果仍在同一扇区)。"""
    i, s, sg = apply_ops(fin.states, ops)
    out = np.zeros(fin.dim)
    out[fin.find(s)] = sg * vec[i]           # 一个算符串不会把两个构型送到同一个构型,直接赋值即可
    return out


def single_hop_basis(fin, phi):
    """
    式 (7) 的全部基矢(cluster = 整个体系,1 + 4·6² = 145 个),作为列排成矩阵 Φ。
    更小的 cluster 只是挑出其中一部分列,所以只需构造一次。
    labels[k] = (l, l'),φ_0 记为 (-1, -1)。
    """
    labels, cols = [(-1, -1)], [phi]
    for m, sg in ALPHAS:
        for l in range(fin.nsite):
            for lp in range(fin.nsite):
                cols.append(apply_to(fin, [(+1, fin.bit(m, sg, l)), (-1, fin.bit(m, sg, lp))], phi))
                labels.append((l, lp))
    return np.array(labels), np.column_stack(cols)


def gram(Hp, Phi):
    """式 (S11):O = Φ^T Φ,H = Φ^T H' Φ。振幅全为实数;H'Φ 每次算 32 列,兼顾内存和速度。"""
    O = Phi.T @ Phi
    H = np.hstack([Phi.T @ (Hp @ Phi[:, k:k + 32]) for k in range(0, Phi.shape[1], 32)])
    return O, (H + H.T) / 2


def pick(labels, cluster):
    """cluster 对应的列编号:φ_0,以及 l、l' 都在 cluster 内的跃迁。"""
    inside = np.isin(labels, cluster).all(axis=1)
    inside[0] = True
    return np.where(inside)[0]


def solve(O, H, E0, eps=EPS):
    """
    在非正交、可能线性相关的基里解谱(式 (S10) 的等价形式)。
      1. 对角化 O,丢掉本征值 < eps·max 的方向:它们对应线性相关的组合,不含新的态;
      2. 剩下的方向归一化成正交基 X,H' 变成普通矩阵 X^T H X,对角化得到末态能量;
      3. φ_0 在各末态上的分量平方就是峰重。
    返回 (峰位 ω_n = E'_n − E0, 峰重, 保留的维数)。
    """
    o, W = np.linalg.eigh(O)
    keep = o > eps * o[-1]
    X = W[:, keep] / np.sqrt(o[keep])
    e, C = np.linalg.eigh(X.T @ H @ X)
    b = C.T @ (X.T @ O[:, 0])
    return e - E0, b ** 2, int(keep.sum())


def full_impurity_basis(fin, phi):
    """
    【附加诊断,不是式 (7)】L_exc = 0 时把杂质上的空间补完整:所有保持 (N↑, N↓) 的杂质算符作用在 φ_0 上。
    做法:先把 φ_0 投影到杂质的每一种占据方式,再允许每种自旋的电子在两个杂质轨道之间换位置。
    式 (7) 只有 4 维,分不清杂质的多重态(spin-flip / pair-hopping 把不同占据方式混在一起)。
    """
    imp = [fin.bit(m, sg, 0) for m, sg in ALPHAS]
    occ = np.stack([(fin.states >> b) & 1 for b in imp], axis=1)
    cols = [phi]
    for conf in itertools.product((0, 1), repeat=4):
        v = np.where((occ == conf).all(axis=1), phi, 0.0)
        if not v.any():
            continue
        n = dict(zip(ALPHAS, conf))
        moves = []                            # 每种自旋:不动,或把唯一的电子换到另一个轨道
        for sg in (0, 1):
            opt = [[]]
            if n[0, sg] != n[1, sg]:
                src = 0 if n[0, sg] else 1
                opt.append([(+1, fin.bit(1 - src, sg, 0)), (-1, fin.bit(src, sg, 0))])
            moves.append(opt)
        for a in moves[0]:
            for b in moves[1]:
                cols.append(apply_to(fin, a + b, v) if a + b else v)
    return np.column_stack(cols)


# ====================================================================
# 一个几何、一个 α 的全部计算
# ====================================================================
class Problem:
    """某个几何(单粒子矩阵 h1)下的 ED 基态。"""

    def __init__(self, h1):
        self.h1 = h1
        half = NO_ORB * (NB + 1) // 2
        self.sec = Sector(NO_ORB, NB + 1, half, half)
        w, v = lowest(build_H(self.sec, h1, U, J))
        self.E0, self.psi = float(w[0]), v[:, 0]

    def final(self, m, sg):
        """末态扇区、φ_0、H' = H − U_c N_imp。"""
        fin, phi = add_electron(self.sec, self.psi, m, sg)
        return fin, phi, (build_H(fin, self.h1, U, J) - diags(UC * n_imp_diag(fin))).tocsr()


def spec(poles, weights):
    return lorentz_sum(poles, weights, OMEGA, GAMMA)


# ====================================================================
# 自检
# ====================================================================
def selftest(no, chain):
    """四条自检(激发谱全景 §3)加一条求解器检查;返回 NO 几何、4 个 α 的 (O, H, labels)。"""
    print("== 自检 ==")
    ed = np.load(os.path.join(FIG, "xas_ed_Nb6.npz"))
    report("0 基态能量", abs(no.E0 - ed["E0"]) < 1e-9 and abs(chain.E0 - ed["E0"]) < 1e-9,
           f"NO {no.E0:.10f},chain {chain.E0:.10f},阶段 1 {float(ed['E0']):.10f}")

    data, extra = {}, {}
    for m, sg in ALPHAS:
        fin, phi, Hp = no.final(m, sg)
        if (m, sg) == (0, 1):
            # ② 基矢换成 Krylov 向量:K 个 H'^k φ0 张成的空间 = K 步 Lanczos 的空间,谱必须相同。
            #    这一步不用 T 算符,单独检验 O、H 和正交化。先平移、缩放 H'(张成的空间不变),
            #    并把阈值降到 1e-14,因为 H'^k φ0 随 k 增大很快变得几乎平行。
            a, b, n2 = lanczos(Hp, phi, 8)
            errs = {}
            for K in (2, 4, 6):
                q = [phi]
                for _ in range(K - 1):
                    v = Hp @ q[-1] - a[0] * q[-1]
                    q.append(v / np.linalg.norm(v))
                p, w, _ = solve(*gram(Hp, np.column_stack(q)), no.E0, eps=1e-14)
                errs[K] = np.abs(spec(p, w) - spectrum_cf(a[:K], b[:K - 1], n2, OMEGA, no.E0, GAMMA)).max()
            report("② Krylov 基 = 连分式", max(errs.values()) < 1e-6,
                   ",".join(f"K = {K}:{e:.1e}" for K, e in errs.items()))
            # 附加诊断要用的 O、H,趁 H' 还在内存里一起算好
            extra["O"], extra["H"] = gram(Hp, full_impurity_basis(fin, phi))
        labels, Phi = single_hop_basis(fin, phi)
        data[m, sg] = (*gram(Hp, Phi), labels)
        del Phi

    # ① 求和规则:总峰重 = |φ0|² = 1 − <n_α> = 0.5
    bad = 0.0
    for (O, H, lab) in data.values():
        for L, c in CLUSTERS.items():
            k = pick(lab, c)
            bad = max(bad, abs(solve(O[np.ix_(k, k)], H[np.ix_(k, k)], no.E0)[1].sum() - 0.5))
    report("① 求和规则", bad < 1e-8, f"4 个 α × 4 个 L_exc,|Σ|b_n|² − 0.5| 最大 {bad:.1e}")

    # ③ 4 个 α 等价(自旋、轨道对称)
    bad = {}
    for L, c in CLUSTERS.items():
        s = [spec(*solve(O[np.ix_(k, k)], H[np.ix_(k, k)], no.E0)[:2])
             for O, H, lab in data.values() for k in [pick(lab, c)]]
        bad[L] = max(np.abs(x - s[0]).max() for x in s)
    report("③ 4 个 α 的谱相同", max(bad.values()) < 1e-6, ",".join(f"L={L}:{e:.1e}" for L, e in bad.items()))

    # ④ L_exc = 3 覆盖整个体系,结果与单粒子基的选择无关:链几何与 NO 几何必须一致。
    #    顺便看 L_exc = 0(只含杂质算符,也应一致)和 1、2(依赖基,应当不同)。
    fin, phi, Hp = chain.final(0, 1)
    labels, Phi = single_hop_basis(fin, phi)
    Oc, Hc = gram(Hp, Phi)
    del Phi
    O, H, lab = data[0, 1]
    diff = {}
    for L, c in CLUSTERS.items():
        k = pick(lab, c)
        diff[L] = np.abs(spec(*solve(O[np.ix_(k, k)], H[np.ix_(k, k)], no.E0)[:2])
                         - spec(*solve(Oc[np.ix_(k, k)], Hc[np.ix_(k, k)], chain.E0)[:2])).max()
    report("④ L_exc = 0、3 与单粒子基无关", max(diff[0], diff[3]) < 1e-6,
           ",".join(f"L={L}:{e:.1e}" for L, e in diff.items()) + "(1、2 本来就依赖基)")

    # ⑤ 不做正交化,直接按式 (S10) 逐个 ω 解线性方程组(最小二乘处理零空间)
    k = pick(lab, CLUSTERS[2])
    Ok, Hk = O[np.ix_(k, k)], H[np.ix_(k, k)]
    om = OMEGA[::50]
    direct = [-(Ok[0] @ np.linalg.lstsq((w + no.E0 + 1j * GAMMA) * Ok - Hk, Ok[:, 0], rcond=1e-10)[0]).imag / np.pi
              for w in om]
    p, w, _ = solve(Ok, Hk, no.E0)
    err = np.abs(np.array(direct) - lorentz_sum(p, w, om, GAMMA)).max()
    report("⑤ 直接解 (S10) = 正交化后求和", err < 1e-6, f"L_exc = 2,最大差 {err:.1e}")
    return data[0, 1], extra


# ====================================================================
# 与论文比较、出图
# ====================================================================
def compare(xy, poles, weights):
    """我们的谱(×1/2)与一条论文曲线在论文的数据点上比较;返回 (rms, 最大差, 我们的主峰, 论文主峰)。"""
    x, y = xy.T
    d = SCALE * lorentz_sum(poles, weights, x, GAMMA) - y
    I = SCALE * spec(poles, weights)
    i, j = I.argmax(), y.argmax()
    return np.sqrt(np.mean(d ** 2)), np.abs(d).max(), (OMEGA[i], I[i]), (x[j], y[j])


def paper_centroid(xy):
    """
    论文曲线的重心 Σw·ω / Σw。曲线只在有限窗口里有数据,Lorentzian 的尾巴又很长,不能直接积分;
    先用密网格上的非负 Lorentzian(宽度固定为 Γ,总权重 0.25)拟合,再算重心。
    【推导】只要受限空间含有 φ_0,Σ w_n E'_n = <φ_0|H'|φ_0> 严格成立,与空间怎么选无关,
    所以重心是一个不依赖 cluster 读法的判据。用 ED 参考线试过,这个做法的误差约 0.015。
    """
    x, y = xy.T
    g = np.arange(-7.5, 1.5, 0.01)
    A = (GAMMA / np.pi) / ((x[:, None] - g) ** 2 + GAMMA ** 2)
    w, _ = nnls(np.vstack([A, 30 * np.ones(len(g))]), np.r_[y, 30 * 0.25])
    return w @ g / w.sum()


def style(ax, top):
    ax.set(xlim=(-6.5, -1.0), ylim=(0, top), xlabel=r"$\omega/D$")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#666666")


C_ED, C_PAPER, C_OURS = "#b9b9b9", "#257de0", "#f47230"


def draw(paper, ed, res, npz_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ied = SCALE * lorentz_sum(ed["poles"], ed["weights"], OMEGA, GAMMA)

    fig, axs = plt.subplots(1, 4, figsize=(14, 4.0), sharey=True)
    for L, ax in enumerate(axs):
        style(ax, 0.45)
        ax.plot(OMEGA, Ied, color=C_ED, lw=5, alpha=0.7, label="ED, full space (this work)")
        ax.plot(*paper["abcd"[L] + "_vit"].T, color=C_PAPER, lw=2.4, label="paper, restricted space (ViT ground state)")
        ax.plot(OMEGA, SCALE * spec(*res[L][:2]), color=C_OURS, lw=1.6, ls=(0, (4, 1.6)),
                label="this work, restricted space (ED ground state)")
        ax.set_title(rf"({'abcd'[L]})  $L_\mathrm{{exc}}={L}$", loc="left", fontsize=11)
    axs[0].set_ylabel(r"$I^{\mathrm{XAS}}(\omega)$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.text(0.5, 0.012, r"Two-orbital, half filling, $N_b=5$ bath sites per spin-orbital. Both spectra of this work are "
             r"multiplied by one common factor 1/2 (origin unknown); no per-panel fitting.",
             ha="center", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.045, 1, 0.92))
    out = free_path(os.path.splitext(npz_path)[0] + ".png")
    fig.savefig(out, dpi=170)
    print("已保存", out)


def draw_diag(paper, res0, diag):
    """附加诊断单独一张图:论文 (a)、式 (7) 的 4 维空间、补全的杂质空间。"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.4))
    style(ax, 0.45)
    ax.plot(*paper["a_vit"].T, color=C_PAPER, lw=2.4, label="paper Fig. 4(a)")
    ax.plot(OMEGA, SCALE * spec(*res0[:2]), color=C_OURS, lw=1.6, ls=(0, (4, 1.6)), label=f"Eq. (7), {res0[2]} states")
    ax.plot(OMEGA, SCALE * spec(*diag[:2]), color="#00b894", lw=1.8, ls=":",
            label=f"diagnostic: complete impurity space, {diag[2]} states")
    ax.set_ylabel(r"$I^{\mathrm{XAS}}(\omega)$")
    ax.set_title(r"$L_\mathrm{exc}=0$, $N_b=5$; this work × 1/2", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = free_path(os.path.join(FIG, "xas_restricted_Nb5_diagL0.png"))
    fig.savefig(out, dpi=170)
    print("已保存", out)


def show_poles(p, w, n=8):
    top = np.sort(np.argsort(w)[::-1][:n])
    return [(round(float(p[i]), 3), round(float(SCALE * w[i]), 4)) for i in top]


def main():
    t0 = time.time()
    h_no, h_chain = no_h1(NO_ORB, NB, MU, T, V, U, J), chain_h1(NB, MU, T, V)
    print(f"== Nb = {NB}, U = {U}, J = {J}, U_c = {UC}, Γ = {GAMMA}, μ = {MU};cluster:{CLUSTERS} ==")
    no, chain = Problem(h_no), Problem(h_chain)
    (O, H, lab), extra = selftest(no, chain)
    print(f"自检全部通过,用时 {time.time() - t0:.0f} s")

    paper = np.load(os.path.join(FIG, "paper_fig4_digitized.npz"))
    ed = np.load(os.path.join(FIG, "xas_ed_Nb6.npz"))
    res, save = {}, {}
    print("\n== 与论文 (a)–(d) 的受限空间曲线比较(我们的谱 × 1/2) ==")
    for L, c in CLUSTERS.items():
        k = pick(lab, c)
        Ok, Hk = O[np.ix_(k, k)], H[np.ix_(k, k)]
        res[L] = p, w, dim = solve(Ok, Hk, no.E0)
        rms, mx, ours, theirs = compare(paper["abcd"[L] + "_vit"], p, w)
        print(f"L_exc = {L}:基矢 {len(k)} 个,独立 {dim} 个;rms {rms:.4f},最大差 {mx:.4f};"
              f"主峰 我们 ({ours[0]:.3f}, {ours[1]:.4f}),论文 ({theirs[0]:.3f}, {theirs[1]:.4f})")
        print("   局部极大 我们:", [(round(x, 2), round(y, 3)) for x, y in find_peaks(OMEGA, SCALE * spec(p, w))])
        print("   局部极大 论文:", [(round(x, 2), round(y, 3)) for x, y in find_peaks(*paper["abcd"[L] + "_vit"].T)])
        print("   权重最大的极点(×1/2):", show_poles(p, w))
        dIed = np.abs(SCALE * (spec(p, w) - lorentz_sum(ed["poles"], ed["weights"], OMEGA, GAMMA))).max()
        sens = []
        for eps in (1e-8, 1e-12, 1e-14):
            q = solve(Ok, Hk, no.E0, eps)
            sens.append(f"ε = {eps:.0e}:{q[2]} 维,谱变化 {SCALE * np.abs(spec(*q[:2]) - spec(p, w)).max():.1e}")
        print(f"   与 ED 的最大差 {dIed:.4f};阈值敏感性 " + ";".join(sens))
        print(f"   重心:我们 {p @ w / w.sum():.3f},论文 {paper_centroid(paper['abcd'[L] + '_vit']):.3f}"
              f"(ED {ed['poles'] @ ed['weights'] / ed['weights'].sum():.3f},论文 ED 参考线 {paper_centroid(paper['a_ref']):.3f})")
        save[f"poles_L{L}"], save[f"weights_L{L}"], save[f"I_L{L}"] = p, w, spec(p, w)

    print("\n== 附加诊断:L_exc = 0,杂质空间补完整(不是式 (7),不替换主结果) ==")
    diag = solve(extra["O"], extra["H"], no.E0)
    rms, mx, ours, theirs = compare(paper["a_vit"], *diag[:2])
    print(f"独立基矢 {diag[2]} 个;rms {rms:.4f},最大差 {mx:.4f};主峰 我们 ({ours[0]:.3f}, {ours[1]:.4f}),"
          f"论文 ({theirs[0]:.3f}, {theirs[1]:.4f})")
    print("   权重最大的极点(×1/2):", show_poles(*diag[:2], n=12))

    out = free_path(os.path.join(FIG, "xas_restricted_Nb5.npz"))
    np.savez(out, omega=OMEGA, E0=no.E0, Nb=NB, U=U, J=J, Uc=UC, Gamma=GAMMA, mu=MU, eps=EPS, O=O, H=H, labels=lab,
             diag_poles=diag[0], diag_weights=diag[1], diag_O=extra["O"], diag_H=extra["H"], **save)
    print("已保存", out)
    draw(paper, ed, res, out)
    draw_diag(paper, res[0], diag)
    print(f"总用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
