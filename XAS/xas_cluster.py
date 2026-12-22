"""
xas_cluster.py —— Fig. 4 阶段 2b:"cluster 内精确求解、cluster 外冻结"这个读法(推测,不是论文式 (7) 的字面)

为什么要试:阶段 2(xas_restricted.py)按式 (7) 字面算的四条谱都对不上论文;论文 (a) 的重心说明它的
H' 里没有杂质与浴之间的 hopping,而且 (a) 的峰就是孤立杂质的多重态。

算什么:
    I(ω) = −(1/π) Im <φ0| [ω + E0 + iΓ − (H'_C + c_L)]^{-1} |φ0>,φ0 = c†_{α,0}|ψ_GS>
    H'_C = 杂质的 μ、Kanamori 相互作用、−U_c·N_imp + 两端都在 cluster 内的单粒子项
           (cluster 内允许任意多电子激发;跨 cluster 边界的 hopping 去掉)
    c_L  = cluster 外的能量,冻结成常数。两种算法都不拟合:
        c1 = <ψ|H_out|ψ>                     H_out = 两端都在 cluster 外的单粒子项
        c2 = 4·Σ_{v 不在 cluster 内} h_vv     cluster 外的价带链全满、导带链全空(Fig. S2 画的就是满圈和空圈)
    常数只让整条谱平移,所以每个 L_exc 只需算一次 Lanczos。

谱统一乘 1/2 后与论文比较(阶段 1 查明的整体因子),不逐面板拟合;npz 里存的极点权重没有乘 1/2。
运行:VS Code 里直接点运行。需要 figures/ 里的 paper_fig4_digitized.npz 和 xas_ed_Nb6.npz(旧文件名,实为 Nb = 5)。
输出:figures/xas_cluster_Nb5.npz / .png(已存在时加时间后缀,不覆盖)。
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import diags

from xas_ed import (GAMMA, J, MU, NB, NO_ORB, OMEGA, T, U, UC, V, Sector, add_electron, build_H, find_peaks,
                    free_path, lanczos, lorentz_sum, n_imp_diag, no_h1, report)
from xas_restricted import (ALPHAS, C_ED, C_OURS, C_PAPER, CLUSTERS, FIG, SCALE, Problem, compare, paper_centroid,
                            show_poles, spec, style)

N_STEPS = 200


def split_h1(h1, cluster):
    """把单粒子矩阵拆成:两端都在 cluster 内、两端都在外、跨边界。三者之和 = h1。"""
    inside = np.isin(np.arange(len(h1)), cluster)
    h_in = h1 * np.outer(inside, inside)
    h_out = h1 * np.outer(~inside, ~inside)
    return h_in, h_out, h1 - h_in - h_out


def poles_from_lanczos(Hc, phi, n):
    """从 φ0 出发 Lanczos,三对角矩阵的本征值 = 末态能量,首分量平方 × |φ0|² = 峰重。"""
    a, b, norm2 = lanczos(Hc, phi, n)
    e, c = np.linalg.eigh(np.diag(a) + np.diag(b, 1) + np.diag(b, -1))
    return e, norm2 * c[0] ** 2, len(a)


def solve_cluster(P, fin, phi, L):
    """一个 L_exc:返回末态能量(不含常数)、峰重、两种常数,以及自检要用的量。"""
    h_in, h_out, _ = split_h1(P.h1, CLUSTERS[L])
    Hc = (build_H(fin, h_in, U, J) - diags(UC * n_imp_diag(fin))).tocsr()
    e, w, n = poles_from_lanczos(Hc, phi, N_STEPS)
    e2, w2, _ = poles_from_lanczos(Hc, phi, N_STEPS * 2 // 3)
    conv = np.abs(spec(e - P.E0, w) - spec(e2 - P.E0, w2)).max()       # 步数收敛误差
    c1 = float(P.psi @ (build_H(P.sec, h_out, 0.0, 0.0) @ P.psi)) if h_out.any() else 0.0
    c2 = 4 * sum(h_out[l, l] for l in range(2, 2 + (NB - 1) // 2))     # site 2, 3 = 价带链 v1, v2
    return dict(e=e, w=w, n=n, conv=conv, c1=c1, c2=float(c2), mean=float(phi @ (Hc @ phi)) / float(phi @ phi))


def exact_by_env(P, fin, phi, L):
    """
    独立检验(不用 Lanczos,也不在完整末态空间里算):H'_C 只动 cluster 里的电子,环境构型 e 不变,
    所以 φ0 = Σ_e |c_e>|e>,谱 = 各个 e 的谱之和,每个只需对角化 cluster 的小矩阵。
    把 cluster 的算符挪到环境算符前面要换序,费米子符号 = 每个 cluster 电子前面的环境电子数的奇偶。
    """
    cl = CLUSTERS[L]
    cb = [fin.bit(m, sg, l) for m, sg in ALPHAS for l in cl]           # 从低位到高位
    cmask = sum(1 << b for b in cb)
    env = fin.states & ~cmask
    small = np.zeros_like(fin.states)
    parity = np.zeros_like(fin.states)
    for k, b in enumerate(cb):
        n = (fin.states >> b) & 1
        small |= n << k
        parity += n * np.bitwise_count(env & ((1 << b) - 1))
    amp = phi * (1.0 - 2.0 * (parity % 2))
    env_id = np.unique(env, return_inverse=True)[1]
    ns, h_in = len(cl), P.h1[np.ix_(cl, cl)]
    es, ws = [], []
    for nu in range(2 * ns + 1):
        for nd in range(2 * ns + 1):
            sub = Sector(NO_ORB, ns, nu, nd)
            pos = np.minimum(np.searchsorted(sub.states, small), sub.dim - 1)
            hit = sub.states[pos] == small
            if not np.any(amp[hit]):
                continue
            C = np.zeros((sub.dim, env_id.max() + 1))
            C[pos[hit], env_id[hit]] = amp[hit]
            e, v = np.linalg.eigh(build_H(sub, h_in, U, J).toarray() - np.diag(UC * n_imp_diag(sub)))
            es.append(e)
            ws.append(((v.T @ C) ** 2).sum(axis=1))
    return np.concatenate(es), np.concatenate(ws)


def selftest(P, fin, phi, res, ed):
    print("== 自检 ==")
    report("① 求和规则", max(abs(r["w"].sum() - 0.5) for r in res.values()) < 1e-10,
           f"4 个 L_exc,最大偏差 {max(abs(r['w'].sum() - 0.5) for r in res.values()):.1e}")
    err = max(abs(r["e"] @ r["w"] / r["w"].sum() - r["mean"]) for r in res.values())
    report("② 重心 = <φ0|H'_C|φ0>/<φ0|φ0>", err < 1e-9, f"最大差 {err:.1e}")
    report("③ Lanczos 步数收敛", max(r["conv"] for r in res.values()) < 1e-3,
           ",".join(f"L={L}:{r['n']} 步 {r['conv']:.1e}" for L, r in res.items()))
    err = np.abs(spec(res[3]["e"] - P.E0, res[3]["w"]) - spec(ed["poles"], ed["weights"])).max()
    report("④ L_exc = 3 就是阶段 1 的 ED 谱", err < 1e-3 and res[3]["c1"] == res[3]["c2"] == 0, f"最大差 {err:.1e}")
    for L in (0, 1):
        e, w = exact_by_env(P, fin, phi, L)
        err = np.abs(spec(e - P.E0, w) - spec(res[L]["e"] - P.E0, res[L]["w"])).max()
        report(f"⑤ L_exc = {L}:按环境构型分块全对角化 = Lanczos", err < 1e-8, f"最大差 {err:.1e}")


def draw(paper, ed, res, E0, npz_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.0), sharey=True)
    for L, ax in enumerate(axs):
        r = res[L]
        style(ax, 0.34)
        ax.plot(OMEGA, SCALE * spec(ed["poles"], ed["weights"]), color=C_ED, lw=5, alpha=0.7,
                label="ED, full space (this work)")
        ax.plot(*paper["abcd"[L] + "_vit"].T, color=C_PAPER, lw=2.4, label="paper, restricted space")
        ax.plot(OMEGA, SCALE * spec(r["e"] + r["c1"] - E0, r["w"]), color="#00b894", lw=1.4, ls=":",
                label="this work, outside energy c1 (expectation value)")
        ax.plot(OMEGA, SCALE * spec(r["e"] + r["c2"] - E0, r["w"]), color=C_OURS, lw=1.6, ls=(0, (4, 1.6)),
                label="this work, outside energy c2 (filled / empty)")
        ax.set_title(rf"({'abcd'[L]})  $L_\mathrm{{exc}}={L}$", loc="left", fontsize=11)
    axs[0].set_ylabel(r"$I^{\mathrm{XAS}}(\omega)$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.text(0.5, 0.012, r"Two-orbital, half filling, $N_b=5$ bath sites per spin-orbital. Cluster solved exactly, hopping "
             r"across its boundary dropped (our reading, not Eq. 7). All spectra of this work × 1/2; no fitting.",
             ha="center", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.045, 1, 0.92))
    out = free_path(os.path.splitext(npz_path)[0] + ".png")
    fig.savefig(out, dpi=170)
    print("已保存", out)


def main():
    t0 = time.time()
    paper = np.load(os.path.join(FIG, "paper_fig4_digitized.npz"))
    ed = np.load(os.path.join(FIG, "xas_ed_Nb6.npz"))
    P = Problem(no_h1(NO_ORB, NB, MU, T, V, U, J))
    fin, phi = add_electron(P.sec, P.psi, 0, 1)             # 4 个 α 等价(阶段 2 自检 ③),只算 (m = 0, ↑)
    print(f"== Nb = {NB},E0 = {P.E0:.10f},基态用时 {time.time() - t0:.0f} s ==")
    with ThreadPoolExecutor(4) as ex:                       # 4 个 L_exc 互相独立,同时算
        res = dict(zip(CLUSTERS, ex.map(lambda L: solve_cluster(P, fin, phi, L), CLUSTERS)))
    selftest(P, fin, phi, res, ed)
    print(f"自检全部通过,用时 {time.time() - t0:.0f} s")

    print("\n== 与论文 (a)–(d) 比较(我们的谱 × 1/2) ==")
    save = {}
    for L, r in res.items():
        xy = paper["abcd"[L] + "_vit"]
        print(f"L_exc = {L}:论文重心 {paper_centroid(xy):.3f}")
        for name in ("c1", "c2"):
            p = r["e"] + r[name] - P.E0
            rms, mx, ours, theirs = compare(xy, p, r["w"])
            print(f"   {name} = {r[name]:.4f}:rms {rms:.4f},最大差 {mx:.4f};主峰 我们 ({ours[0]:.3f}, {ours[1]:.4f}),"
                  f"论文 ({theirs[0]:.3f}, {theirs[1]:.4f});重心 {p @ r['w'] / r['w'].sum():.3f}")
        print("   局部极大 我们(c2):", [(round(x, 2), round(y, 3)) for x, y in find_peaks(OMEGA, SCALE * spec(p, r["w"]))])
        print("   局部极大 论文:    ", [(round(x, 2), round(y, 3)) for x, y in find_peaks(*xy.T)])
        print("   权重最大的极点(c2,×1/2):", show_poles(p, r["w"]))
        save.update({f"energies_L{L}": r["e"], f"weights_L{L}": r["w"], f"c1_L{L}": r["c1"], f"c2_L{L}": r["c2"]})
    out = free_path(os.path.join(FIG, "xas_cluster_Nb5.npz"))
    np.savez(out, omega=OMEGA, E0=P.E0, Nb=NB, U=U, J=J, Uc=UC, Gamma=GAMMA, mu=MU, **save)
    print("已保存", out)
    draw(paper, ed, res, P.E0, out)
    print(f"总用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
