"""
xas_from_state.py —— 只用子空间 S 上的振幅算 X 射线吸收谱(阶段 3;阶段 4、5 接 ViT 时也用它)

输入:一张表(构型的 0/1 占据 + 振幅)、单粒子矩阵、L_exc。不需要完整的 Hilbert 空间。
读法与 xas_cluster.py 相同(阶段 2b,推测,不是论文式 (7) 的字面):cluster 内精确求解,跨边界 hopping 去掉,
cluster 外冻结成常数 c2 = 4·Σ_{v 不在 cluster 内} h_vv(价带链全满、导带链全空)。

怎么算:
    1. φ = c†_{α,0} ψ_S,直接在表上做;
    2. 每个构型拆成 (cluster 内 c, cluster 外 e),按 e 分组:φ = Σ_e |c_e>|e>;
    3. H'_C 只动 cluster 里的电子,不同的 e 互不干涉,所以 I = Σ_e <c_e| G |c_e>,只需在 cluster 的小空间里算。

阶段 3 的问题:ED 基态只保留概率最大的 N_s 个构型,谱会变多少?与不截断的谱比较,并对照严格上界
    |ΔI| ≤ (‖φ‖ + ‖φ_S‖)·‖ψ_S − ψ‖ / (πΓ)      (展宽使 ‖G‖ ≤ 1/Γ;推导见 holistic/XAS笔记/Fig4_阶段3.md)

运行:VS Code 里直接点运行。需要 figures/ 里的 xas_cluster_Nb5.npz(不截断的谱)和 paper_fig4_digitized.npz。
输出:figures/xas_from_state_Nb5.npz / .png(已存在时加时间后缀,不覆盖)。
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import diags

from xas_ed import (GAMMA, J, MU, NB, NO_ORB, OMEGA, T, U, UC, V, Sector, build_H, free_path, lanczos, n_imp_diag,
                    no_h1, report)
from xas_restricted import ALPHAS, FIG, SCALE, Problem, compare, spec

NS_LIST = (256, 512, 1024, 2048)
L_LIST = (0, 1, 2, 3)
N_STEPS = 200
DENSE_MAX = 1000                             # cluster 扇区不超过这个维数就直接全对角化


# ====================================================================
# 通用部分:由表算谱。occ 的形状 (构型数, 4, nsite),第二维 = 2m + σ,JW 顺序 = 先块后格点(与 ham_NO 相同)
# ====================================================================
def cluster_sites(L, nsite):
    """cluster 的 site_no,升序。v_j = 1 + j,d_j = NL + j,NL = nsite/2;对任意 Nb 都适用。"""
    NL = nsite // 2
    return [0] if L == 0 else sorted([0, 1] + [1 + j for j in range(1, L)] + [NL + j for j in range(1, L)])


def frozen_energy(h1, L):
    """c2:cluster 外的价带链(site 2 … NL)全满、导带链全空的能量,4 个 spin-orbital 相同。"""
    nsite = len(h1)
    out = [l for l in range(2, nsite // 2 + 1) if l not in cluster_sites(L, nsite)]
    return 4.0 * sum(h1[l, l] for l in out)


def add_electron_table(occ, amp, m, sigma):
    """φ = c†_{α,0} ψ:只留杂质 α 为空的构型,填上电子;符号 = 前面各块电子总数的奇偶(杂质是块内第一位)。"""
    k = 2 * m + sigma
    keep = ~occ[:, k, 0]
    new = occ[keep].copy()
    sign = 1.0 - 2.0 * (new[:, :k].sum(axis=(1, 2)) % 2)
    new[:, k, 0] = True
    return new, amp[keep] * sign


class ClusterH:
    """H'_C 在各个 (N↑, N↓) 扇区的矩阵。只与 cluster 有关,与基态无关,所以算一次就存下来反复用。"""

    def __init__(self, h1, L):
        self.cl = cluster_sites(L, len(h1))
        self.h_in = h1[np.ix_(self.cl, self.cl)]
        self.cache, self.lock = {}, threading.Lock()

    def sector(self, nu, nd):
        with self.lock:
            if (nu, nd) not in self.cache:
                sub = Sector(NO_ORB, len(self.cl), nu, nd)
                Hc = (build_H(sub, self.h_in, U, J) - diags(UC * n_imp_diag(sub))).tocsr()
                self.cache[nu, nd] = sub, Hc, (np.linalg.eigh(Hc.toarray()) if sub.dim <= DENSE_MAX else None)
            return self.cache[nu, nd]


class Columns:
    """把 H 同时作用在 r 个列向量上,对外表现为一个长向量上的矩阵,这样可以直接用 xas_ed.lanczos。"""

    def __init__(self, H, r):
        self.H, self.r = H, r

    def __matmul__(self, q):
        return (self.H @ q.reshape(-1, self.r)).ravel()


def compress(C):
    """
    谱只依赖 C·C^T(列 = 不同的环境构型 e)。换成列数最少、C·C^T 相同的矩阵,减少 Lanczos 的工作量。
    """
    if C.shape[1] == 1:
        return C
    if C.shape[0] < C.shape[1]:
        lam, W = np.linalg.eigh(C @ C.T)
        X = W * np.sqrt(np.clip(lam, 0, None))
    else:
        lam, W = np.linalg.eigh(C.T @ C)
        X = C @ W
    return X[:, lam > 1e-15 * lam[-1]]


def spectrum_from_table(occ, amp, HC, m, sigma):
    """返回 (末态能量, 峰重);能量不含常数 c2 和 E0。"""
    occ, amp = add_electron_table(occ, amp, m, sigma)
    n_sites = occ.shape[2]
    inside = np.zeros(n_sites, bool)
    inside[HC.cl] = True

    # ---- 拆成 cluster 与环境;把 cluster 的算符挪到环境算符前面,每越过一个环境电子乘一次 −1 ----
    env = (occ & ~inside).reshape(len(occ), -1)
    clu = occ[:, :, HC.cl].reshape(len(occ), -1)                  # 顺序 = Sector 的位号顺序
    before = np.cumsum(env, axis=1) - env                        # 每个位置之前的环境电子数
    parity = (before.reshape(occ.shape)[:, :, HC.cl].reshape(len(occ), -1) * clu).sum(axis=1)
    amp = amp * (1.0 - 2.0 * (parity % 2))
    code = clu @ (1 << np.arange(clu.shape[1], dtype=np.int64))  # cluster 构型的整数编号(L_exc = 4 时 32 位)
    packed = np.ascontiguousarray(np.packbits(env, axis=1))      # 环境构型按字节打包,位数不受 64 位限制
    env_id = np.unique(packed.view(f"V{packed.shape[1]}").ravel(), return_inverse=True)[1]
    spin = occ[:, :, HC.cl].sum(axis=2)
    nup, ndn = spin[:, 1] + spin[:, 3], spin[:, 0] + spin[:, 2]

    es, ws = [], []
    for nu, nd in np.unique(np.stack([nup, ndn], axis=1), axis=0):
        hit = (nup == nu) & (ndn == nd)
        sub, Hc, dense = HC.sector(int(nu), int(nd))
        cols, e_col = np.unique(env_id[hit], return_inverse=True)
        rows, r_idx = np.unique(sub.find(code[hit]), return_inverse=True)
        C = np.zeros((len(rows), len(cols)), dtype=amp.dtype)
        C[r_idx, e_col] = amp[hit]
        if np.iscomplexobj(C):
            # ViT 的振幅是复数。H'_C 实对称,所以 G 对称,c = a + ib 时交叉项相消:c†Gc = aᵀGa + bᵀGb,
            # 实部、虚部各当一列即可;整体相位自动消掉。
            C = np.hstack([C.real, C.imag])
        C = compress(C)
        if dense is not None:
            e, W = dense
            w = ((W[rows].T @ C) ** 2).sum(axis=1)
        else:
            X = np.zeros((sub.dim, C.shape[1]))
            X[rows] = C
            a, b, n2 = lanczos(Columns(Hc, C.shape[1]), X.ravel(), N_STEPS)
            e, c = np.linalg.eigh(np.diag(a) + np.diag(b, 1) + np.diag(b, -1))
            w = n2 * c[0] ** 2
        es.append(e)
        ws.append(w)
    return np.concatenate(es), np.concatenate(ws)


# ====================================================================
# 阶段 3:截断测试
# ====================================================================
def table(sec, idx):
    """位串 → 0/1 占据表。"""
    bits = np.arange(4 * sec.nsite)
    return ((sec.states[idx][:, None] >> bits) & 1).astype(bool).reshape(-1, 4, sec.nsite)


def pad_to_nb39(occ, amp, h1):
    """
    自检用:把 6 格点的块嵌进 Nb = 39 的 40 格点布局(共 160 位),多出来的价带格点填满、导带格点空着,能级取 0。
    物理上只是乘了一个不参与的填满壳层,谱必须不变。费米子符号:多出的电子排到最前面,原来的电子各越过它们一次。
    """
    big, NL = 40, 20
    pos = np.array([0, 1, 2, 3, NL + 1, NL + 2])                  # imp, b, v1, v2, d1, d2 的新位置
    extra = np.zeros((4, big), bool)
    extra[:, 4:NL + 1] = True
    new = np.zeros((len(occ), 4, big), bool)
    new[:, :, pos] = occ
    before = (np.cumsum(extra.ravel()) - extra.ravel()).reshape(4, big)
    parity = (new * before).sum(axis=(1, 2))
    h = np.zeros((big, big))
    h[np.ix_(pos, pos)] = h1
    return new | extra, amp * (1.0 - 2.0 * (parity % 2)), h


def draw(eps_bound, diff, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(NS_LIST, [SCALE * eps_bound[n] for n in NS_LIST], color="#666666", lw=1.6, ls="--", label="rigorous upper bound")
    for L, c, mk in zip(L_LIST, ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e"), "osD^"):      # L_exc 有大小顺序,用同一色相由浅到深
        ax.plot(NS_LIST, [diff[n, L] for n in NS_LIST], color=c, lw=2, marker=mk, ms=7, label=rf"$L_\mathrm{{exc}}={L}$")
    ax.set(xscale="log", yscale="log", xlabel=r"configurations kept, $N_s$",
           ylabel=r"max $|\Delta I(\omega)|$ (after × 1/2)", xticks=NS_LIST, xticklabels=[str(n) for n in NS_LIST])
    ax.minorticks_off()
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(r"Spectrum error from truncating the ED ground state, $N_b=5$", loc="left", fontsize=11)
    fig.tight_layout()
    out = free_path(os.path.splitext(path)[0] + ".png")
    fig.savefig(out, dpi=170)
    print("已保存", out)


def main():
    t0 = time.time()
    ref = np.load(os.path.join(FIG, "xas_cluster_Nb5.npz"))
    paper = np.load(os.path.join(FIG, "paper_fig4_digitized.npz"))
    P = Problem(no_h1(NO_ORB, NB, MU, T, V, U, J))
    E0, psi = P.E0, P.psi
    HC = {L: ClusterH(P.h1, L) for L in L_LIST}
    shift = {L: frozen_energy(P.h1, L) - E0 for L in L_LIST}
    base = {L: spec(ref[f"energies_L{L}"] + shift[L], ref[f"weights_L{L}"]) for L in L_LIST}
    H = build_H(P.sec, P.h1, U, J).tocsr()
    prob = psi ** 2
    order = np.argsort(-prob, kind="stable")

    states, bound, E_S = {}, {}, {}
    for n in NS_LIST:
        idx = np.sort(order[:n])
        v = psi[idx] / np.sqrt(prob[idx].sum())
        d = np.sqrt(2 - 2 * np.sqrt(prob[idx].sum()))             # ‖ψ_S − ψ‖
        bound[n] = (2 * np.sqrt(0.5) + d) * d / (np.pi * GAMMA)
        E_S[n] = float(v @ (H[idx][:, idx] @ v))
        states[n] = table(P.sec, idx), v
    full = table(P.sec, np.arange(P.sec.dim)), psi
    print(f"== Nb = {NB},E0 = {E0:.10f},准备用时 {time.time() - t0:.0f} s ==")

    # ---- 所有要算的谱一起排队,4 个线程同时算(Lanczos 主要花在稀疏矩阵乘法上) ----
    # L_exc = 3 的扇区有 731808 维,四个 α 只在 N_s = 2048 时都算;其余 L_exc 全算
    jobs = [("full", L, 0, 1) for L in L_LIST]
    jobs += [(n, L, m, sg) for n in NS_LIST for L in L_LIST for m, sg in ALPHAS
             if (m, sg) == (0, 1) or L < 3 or n == 2048]
    jobs.sort(key=lambda j: -j[1])
    run = lambda j: spectrum_from_table(*(full if j[0] == "full" else states[j[0]]), HC[j[1]], j[2], j[3])
    with ThreadPoolExecutor(4) as ex:
        raw = dict(zip(jobs, ex.map(run, jobs)))
    I = {j: spec(e + shift[j[1]], w) for j, (e, w) in raw.items()}

    print("== 自检 ==")
    err = {L: np.abs(I["full", L, 0, 1] - base[L]).max() for L in L_LIST}
    report("① 输入完整基态 = 阶段 2b 的谱", max(err.values()) < 1e-7, ",".join(f"L={L}:{e:.1e}" for L, e in err.items()))
    bad = max(abs(w.sum() - (states[j[0]][1] ** 2)[~states[j[0]][0][:, 2 * j[2] + j[3], 0]].sum())
              for j, (e, w) in raw.items() if j[0] != "full")
    report("② 求和规则 Σw = 1 − <n_α>_S", bad < 1e-10, f"{len(jobs) - 4} 条谱,最大偏差 {bad:.1e}")
    diff = {(n, L): SCALE * np.abs(I[n, L, 0, 1] - base[L]).max() for n in NS_LIST for L in L_LIST}
    worst = max(SCALE * np.abs(I[j] - base[j[1]]).max() / (SCALE * bound[j[0]]) for j in jobs if j[0] != "full")
    report("③ 所有误差 ≤ 严格上界", worst <= 1, f"误差 / 上界 最大 {worst:.3f}")
    err = []
    for L in (0, 1, 2):
        occ, amp, h = pad_to_nb39(*states[2048], P.h1)
        e, w = spectrum_from_table(occ, amp, ClusterH(h, L), 1, 1)          # α = (1, ↑):前面的块里有很多电子,符号检验更严
        err.append(np.abs(spec(e + frozen_energy(h, L) - E0, w) - I[2048, L, 1, 1]).max())
    report("④ 嵌进 160 位(Nb = 39 的布局)谱不变", max(err) < 1e-9, f"L_exc = 0–2,最大差 {max(err):.1e}")
    sym = {n: SCALE * max(np.abs(I[n, L, *a] - I[n, L, 0, 1]).max() for L in L_LIST for a in ALPHAS if (n, L, *a) in I)
           for n in NS_LIST}
    report("⑤ 4 个 α 的差别 ≤ 2 × 上界", all(sym[n] <= 2 * SCALE * bound[n] for n in NS_LIST),
           ",".join(f"{n}:{s:.1e}" for n, s in sym.items()))
    phase = np.exp(0.7j)
    err = [np.abs(spec(e + shift[L], w) - I[2048, L, 0, 1]).max() for L in (0, 1, 2)
           for e, w in [spectrum_from_table(states[2048][0], states[2048][1] * phase, HC[L], 0, 1)]]
    report("⑥ 振幅乘整体相位(复数输入)谱不变", max(err) < 1e-10, f"L_exc = 0–2,最大差 {max(err):.1e}")
    print(f"自检全部通过,用时 {time.time() - t0:.0f} s")

    print("\n== 截断误差(谱 × 1/2,与不截断的谱比较) ==")
    save = {}
    for n in NS_LIST:
        print(f"N_s = {n}:严格上界 {SCALE * bound[n]:.4f};改用 E_S 时整条谱平移 {E0 - E_S[n]:+.5f} D")
        for L in L_LIST:
            e, w = raw[n, L, 0, 1]
            a, b = I[n, L, 0, 1], base[L]
            r1 = compare(paper["abcd"[L] + "_vit"], e + shift[L], w)[0]
            r0 = compare(paper["abcd"[L] + "_vit"], ref[f"energies_L{L}"] + shift[L], ref[f"weights_L{L}"])[0]
            print(f"   L_exc = {L}:最大差 {diff[n, L]:.2e};主峰移动 {OMEGA[a.argmax()] - OMEGA[b.argmax()]:+.3f} D,"
                  f"高度变化 {a.max() / b.max() - 1:+.2e};与论文的 rms {r0:.5f} → {r1:.5f}")
            save[f"I_Ns{n}_L{L}"] = a
    ok = all(diff[2048, L] <= 0.003 for L in L_LIST)
    print(f"\nN_s = 2048 最大差 {max(diff[2048, L] for L in L_LIST):.2e}(判据 ≤ 0.003):{'通过' if ok else '不通过'}")
    out = free_path(os.path.join(FIG, "xas_from_state_Nb5.npz"))
    np.savez(out, omega=OMEGA, E0=E0, Ns=NS_LIST, L_exc=L_LIST, bound=[bound[n] for n in NS_LIST],
             E_S=[E_S[n] for n in NS_LIST], max_diff_half=[[diff[n, L] for L in L_LIST] for n in NS_LIST], **save)
    print("已保存", out)
    draw(bound, diff, out)
    print(f"总用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
