"""
xas_nb39.py —— Fig. 4 阶段 5:双轨道 Nb = 39 的 X 射线吸收谱,与论文 (e)–(h)(L_exc = 1、2、3、4)比较

读法与阶段 2b 相同(推测,不是论文式 (7) 的字面):cluster 内精确求解,跨边界 hopping 去掉,外面冻结成常数 c2。

与 xas_from_state.py 的区别只在怎样乘 H'_C。L_exc = 4 时最大扇区有 1.47e8 维,存不下稀疏矩阵,所以:
    把 cluster 构型写成 (↑ 半边, ↓ 半边),ψ 变成一个矩阵 ψ[↑, ↓],于是
        H'_C = T↑⊗1 + 1⊗T↓ + J·X⊗X + 对角项
    T  :一种自旋内部的全部能量(hopping、能级、−U_c N_imp、同自旋的 (U−3J) n₁n₂);
    X  = c†_{1,0}c_{2,0} + h.c.(同自旋电子在两个杂质轨道之间跳)。spin-flip 与 pair-hopping 合起来正好是 J·X↑X↓:
         −J c†_{1↑}c_{1↓}c†_{2↓}c_{2↑} = +J (c†_{1↑}c_{2↑})(c†_{2↓}c_{1↓}),+J c†_{1↑}c†_{1↓}c_{2↓}c_{2↑} = +J (c†_{1↑}c_{2↑})(c†_{1↓}c_{2↓});
    对角项:U n_{m↑}n_{m↓} + (U−2J) n_{m↑}n_{m'↓}。
    每个半边最多 12870 维,矩阵都很小;一次 H·ψ 只要几次"小稀疏矩阵 × 大稠密矩阵"。
环境构型不同的部分互不干涉,各是一个列向量;先用 SVD 合并,再丢掉权重极小的列。丢掉的总权重 w 带来的误差不超过 w/(πΓ),会打印。

运行:VS Code 里直接点运行,处理 logs/ 里最新的 model=xas2nb39 训练结果;也可以给出文件:
    python XAS/xas_nb39.py logs/train_NS2048_seed0_xxxxxxx-xas2nb39.npz
文件也可以是选态 CI 的结果(键 S、c、E),用来区分"基态不准"与"读法不对"。加参数 selftest 只跑自检;加 one 只算一个杂质 spin-orbital
(默认 4 个取平均;选态 CI 的 4 条谱只差 1e-6,算一条就够)。
输出:figures/xas_vit_Nb39.npz / .png(已存在时加时间后缀,不覆盖)。
"""

import glob
import itertools
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["QIM_MODEL"] = "xas2nb39"                    # 必须在 import hyperpara 之前
os.environ.setdefault("JAX_PLATFORMS", "cpu")           # 只前向 2048 个构型,CPU 足够,不与训练抢显存
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "impurity"), os.path.join(ROOT, "ground_state")]

import numpy as np
import scipy.sparse as sp

from xas_ed import GAMMA, J, MU, NO_ORB, OMEGA, T, U, UC, V, free_path, lanczos, no_h1, report
from xas_from_state import ClusterH, add_electron_table, cluster_sites, frozen_energy, spectrum_from_table
from xas_restricted import ALPHAS, C_ED, C_OURS, C_PAPER, FIG, SCALE, compare, spec, style

NB39, L_LIST = 39, (1, 2, 3, 4)
N_STEPS = 200
N_THREADS = 6
BIG = 2e7                                               # 超过这个维数用 float32,并允许丢掉更多的小列
DROP_SMALL, DROP_BIG = 1e-5, 1e-3                       # 允许丢掉的权重(占 |φ|² 的比例)


# ====================================================================
# cluster 哈密顿量:H·ψ 不存大矩阵
# ====================================================================
class Half:
    """一种自旋的半边空间:No 个轨道 × ns 个格点里放 n 个电子,位号 = 格点 + m·ns。"""

    def __init__(self, h_in, n):
        ns = len(h_in)
        self.states = np.sort(np.array([sum(1 << b for b in c) for c in itertools.combinations(range(NO_ORB * ns), n)], np.int64))
        self.n_imp = [((self.states >> (m * ns)) & 1).astype(float) for m in range(NO_ORB)]
        hop = lambda i, j: self._hop(i, j)
        Tm = sum(h_in[i, j] * hop(i + m * ns, j + m * ns) for m in range(NO_ORB) for i in range(ns) for j in range(ns)
                 if abs(h_in[i, j]) > 1e-12)
        n1, n2 = self.n_imp
        self.T = (Tm + sp.diags((U - 3 * J) * n1 * n2 - UC * (n1 + n2))).tocsr()
        self.X = (hop(0, ns) + hop(ns, 0)).tocsr()

    def _hop(self, i, j):
        """c†_i c_j 的矩阵,含 Jordan-Wigner 符号。"""
        st, one = self.states, np.int64(1)
        ok = ((st >> j) & 1) == 1
        if i != j:
            ok &= ((st >> i) & 1) == 0
        k = np.nonzero(ok)[0]
        s = st[k]
        par = np.bitwise_count(s & ((one << j) - 1)).astype(int)
        s = s ^ (one << j)
        par += np.bitwise_count(s & ((one << i) - 1))
        s = s | (one << i)
        return sp.csr_matrix((1.0 - 2.0 * (par % 2), (np.searchsorted(st, s), k)), shape=(len(st),) * 2)


class FactorH:
    """H'_C 在一个 (N↑, N↓) 扇区里的作用;支持 @,所以能直接交给 xas_ed.lanczos。"""

    def __init__(self, up, dn, pool):
        self.up, self.dn, self.pool = up, dn, pool
        self.shape = (len(up.states), len(dn.states))
        self.dim = self.shape[0] * self.shape[1]
        self.dtype = np.float32 if self.dim > BIG else np.float64
        cast = lambda M: M.astype(self.dtype)
        self.Tu, self.Xu, self.Td, self.Xd = cast(up.T), cast(up.X), cast(dn.T), cast(dn.X)
        a, b = up.n_imp
        self.Du = np.stack([U * a + (U - 2 * J) * b, U * b + (U - 2 * J) * a], 1).astype(self.dtype)
        self.Dd = np.stack(dn.n_imp).astype(self.dtype)

    def __matmul__(self, q):
        p = q.reshape(self.shape)
        out = np.empty_like(p)
        cut = np.linspace(0, self.shape[0], 4 * N_THREADS + 1).astype(int) if self.dim > 1e5 else [0, self.shape[0]]

        def block(k):                                   # 按 ↑ 的编号分块并行,各块写不同的行,互不冲突
            r = slice(cut[k], cut[k + 1])
            out[r] = (self.Tu[r] @ p + (self.Td @ p[r].T).T + J * (self.Xd @ (self.Xu[r] @ p).T).T
                      + (self.Du[r] @ self.Dd) * p[r])
        if len(cut) == 2:
            block(0)
        else:
            list(self.pool.map(block, range(len(cut) - 1)))
        return out.ravel()


class Cluster:
    """一个 L_exc 的 cluster;半边空间和扇区只与 cluster 有关,存下来反复用。"""

    def __init__(self, h1, L):
        self.cl = cluster_sites(L, len(h1))
        self.h_in = h1[np.ix_(self.cl, self.cl)]
        self.halves, self.sectors, self.pool = {}, {}, ThreadPoolExecutor(N_THREADS)

    def sector(self, nu, nd):
        for n in (nu, nd):
            if n not in self.halves:
                self.halves[n] = Half(self.h_in, n)
        if (nu, nd) not in self.sectors:
            self.sectors[nu, nd] = FactorH(self.halves[nu], self.halves[nd], self.pool)
        return self.sectors[nu, nd]


# ====================================================================
# 由表算谱
# ====================================================================
def spectrum(occ, amp, C, m, sigma, n_steps=N_STEPS, drop=None):
    """
    返回 (末态能量, 峰重, 信息);能量不含 c2 和 E0。
    信息 = 丢掉的权重、Lanczos 向量数、Lanczos 步数不够造成的最大误差(200 步与 133 步之差)。
    """
    occ, amp = add_electron_table(occ, amp, m, sigma)
    n, ns = len(occ), len(C.cl)
    inside = np.zeros(occ.shape[2], bool)
    inside[C.cl] = True
    env = (occ & ~inside).reshape(n, -1)
    clu = occ[:, :, C.cl]                                         # (n, 4, ns),第二维 2m + σ

    # ---- 费米子符号 ① cluster 的算符挪到环境算符前面 ----
    before = (np.cumsum(env, axis=1) - env).reshape(occ.shape)[:, :, C.cl]
    par = (before * clu).sum(axis=(1, 2))
    # ---- 符号 ② 顺序从 (1↓,1↑,2↓,2↑) 换成 (1↑,2↑,1↓,2↓),↑ 与 ↓ 才能分成两个独立的半边 ----
    d1, u1, d2, u2 = clu.sum(axis=2).T
    par = par + u1 * d1 + u2 * (d1 + d2)
    amp = amp * (1.0 - 2.0 * (par % 2))

    w2 = 1 << np.arange(2 * ns, dtype=np.int64)
    code_u = np.concatenate([clu[:, 1], clu[:, 3]], axis=1) @ w2
    code_d = np.concatenate([clu[:, 0], clu[:, 2]], axis=1) @ w2
    packed = np.ascontiguousarray(np.packbits(env, axis=1))
    env_id = np.unique(packed.view(f"V{packed.shape[1]}").ravel(), return_inverse=True)[1]
    nu, nd = u1 + u2, d1 + d2
    norm2 = float(np.sum(np.abs(amp) ** 2))

    jobs = []                                                     # (扇区, 行号, 列向量, 权重)
    for a, b in np.unique(np.stack([nu, nd], 1), axis=0):
        hit = (nu == a) & (nd == b)
        S = C.sector(int(a), int(b))
        i = np.searchsorted(S.up.states, code_u[hit]) * S.shape[1] + np.searchsorted(S.dn.states, code_d[hit])
        rows, r = np.unique(i, return_inverse=True)
        e = np.unique(env_id[hit], return_inverse=True)[1]
        M = np.zeros((len(rows), e.max() + 1), amp.dtype)
        M[r, e] = amp[hit]
        if np.iscomplexobj(M):                                    # H 实对称 ⇒ 实部、虚部各当一列(与 xas_from_state 相同)
            M = np.hstack([M.real, M.imag])
        W, s, _ = np.linalg.svd(M, full_matrices=False)           # 谱只依赖 M·Mᵀ,左奇异向量就是合并后的列
        jobs += [(S, rows, W[:, k] * s[k], s[k] ** 2) for k in range(len(s))]
    # ---- 从最小的列开始丢,直到丢掉的总权重到上限 ----
    jobs.sort(key=lambda x: x[3])
    lost = np.cumsum([x[3] for x in jobs]) / norm2
    if drop is None:
        drop = DROP_BIG if max(x[0].dim for x in jobs) > BIG else DROP_SMALL
    n_drop = int(np.searchsorted(lost, drop))
    es, ws, short = [], [], 0.0
    for S, rows, col, _ in jobs[n_drop:][::-1]:
        v = np.zeros(S.dim, S.dtype)
        v[rows] = col
        a, b, n2 = lanczos(S, v, n_steps)
        pair = []
        for k in (len(a), max(1, 2 * len(a) // 3)):
            e, c = np.linalg.eigh(np.diag(a[:k]) + np.diag(b[:k - 1], 1) + np.diag(b[:k - 1], -1))
            pair.append((e, n2 * c[0] ** 2))
        x = np.linspace(pair[0][0].min() - 1, pair[0][0].max() + 1, 1500)
        if len(a) < n_steps:                                      # Krylov 空间提前封闭 = 已经精确,没有步数误差
            es.append(pair[0][0])
            ws.append(pair[0][1])
            continue
        short += np.abs(np.subtract(*[(GAMMA / np.pi / ((x[:, None] - e) ** 2 + GAMMA ** 2)) @ w for e, w in pair])).max()
        es.append(pair[0][0])
        ws.append(pair[0][1])
    info = dict(lost=float(lost[n_drop - 1] * norm2) if n_drop else 0.0, cols=len(jobs) - n_drop, short=short)
    return np.concatenate(es), np.concatenate(ws), info


# ====================================================================
# 读入基态
# ====================================================================
def load_state(path):
    """返回 (占据表 (N, 4, 40), 归一化振幅, E0, 训练记录的 E_S 或 None)。"""
    z = np.load(path, allow_pickle=False)
    if "snap_S" not in z.files:                                   # 选态 CI
        return z["S"].reshape(-1, 4, NB39 + 1), z["c"] / np.linalg.norm(z["c"]), float(z["E"]), None
    from sym_check import bits_to_ints, logpsi_fn
    assert str(z["model"]) == "xas2nb39", f"{path} 不是双轨道 Nb = 39 的结果"
    bits = z["snap_S"][-1]                                        # 末轮快照与 snap_theta[-1] 配对
    lp = logpsi_fn(z["snap_theta"][-1])(bits_to_ints(bits))
    amp = np.exp(lp - lp.real.max())
    t = int(z["snap_iter"][-1])
    E = float(z["E"][t])
    return bits.astype(bool).reshape(len(bits), 4, NB39 + 1), amp / np.linalg.norm(amp), E, E - float(z["T3"][t])   # T₃ = E_θ − E_S


def rayleigh(occ, amp):
    """用训练代码的 H 重算 S 内的能量,检查 S、θ、位序是否配对。"""
    from diag_split import build_H
    from sym_check import bits_to_ints
    H = build_H(bits_to_ints(occ.reshape(len(occ), -1).astype(np.uint8)))
    return float(np.real(amp.conj() @ (H @ amp)))


# ====================================================================
# 自检与主程序
# ====================================================================
def selftest(h1, occ, amp):
    """① 新写法与 xas_from_state(稀疏矩阵)比较;② float32 与 float64 比较。用传入的 Nb = 39 基态。"""
    ok = True
    for L in (1, 2):
        C, H = Cluster(h1, L), ClusterH(h1, L)
        d = 0.0
        for m, sg in ALPHAS:
            e, w, _ = spectrum(occ, amp, C, m, sg, drop=1e-7)      # 核对算法本身,几乎不丢列
            e2, w2 = spectrum_from_table(occ, amp, H, m, sg)
            x = np.linspace(min(e.min(), e2.min()) - 1, max(e.max(), e2.max()) + 1, 1500)
            lor = lambda e, w: (GAMMA / np.pi / ((x[:, None] - e) ** 2 + GAMMA ** 2)) @ w
            d = max(d, np.abs(lor(e, w) - lor(e2, w2)).max())
        ok &= bool(d < 1e-6)
        report(f"L_exc = {L}:与 xas_from_state 的谱一致(4 个 α)", d < 1e-6, f"最大差 {d:.1e}")
    # L_exc = 3 只核对算符本身:同一个随机向量,两种写法的 <v|H^k|v>
    C, H = Cluster(h1, 3), ClusterH(h1, 3)
    S, (sub, Hs, _) = C.sector(7, 6), H.sector(7, 6)
    ns, mask = 6, (1 << 6) - 1
    s = sub.states
    blk = [(s >> (k * ns)) & mask for k in range(4)]
    cnt = [np.bitwise_count(b).astype(int) for b in blk]
    sign = 1.0 - 2.0 * ((cnt[1] * cnt[0] + cnt[3] * (cnt[0] + cnt[2])) % 2)
    pos = np.searchsorted(S.up.states, blk[1] | blk[3] << ns) * S.shape[1] + np.searchsorted(S.dn.states, blk[0] | blk[2] << ns)
    v = np.random.default_rng(0).standard_normal(sub.dim)
    x = np.zeros(S.dim)
    x[pos] = sign * v
    err = np.abs((S @ x)[pos] * sign - Hs @ v).max()
    ok &= bool(err < 1e-10)
    report("L_exc = 3:H·ψ 与稀疏矩阵逐元素一致", err < 1e-10, f"最大差 {err:.1e}")
    y = FactorH(S.up, S.dn, S.pool)
    y.dtype = np.float32
    for k in ("Tu", "Xu", "Td", "Xd", "Du", "Dd"):
        setattr(y, k, getattr(S, k).astype(np.float32))
    v0 = np.zeros(S.dim)
    v0[:50] = np.random.default_rng(1).standard_normal(50)
    out = []
    for A, f in ((S, np.float64), (y, np.float32)):
        a, b, n2 = lanczos(A, v0.astype(f), N_STEPS)
        e, c = np.linalg.eigh(np.diag(a) + np.diag(b, 1) + np.diag(b, -1))
        g = np.linspace(e.min() - 1, e.max() + 1, 1500)
        out.append((g, e, n2 * c[0] ** 2 / n2))
    g = out[0][0]
    d = np.abs(np.subtract(*[(GAMMA / np.pi / ((g[:, None] - e) ** 2 + GAMMA ** 2)) @ w for _, e, w in out])).max()
    ok &= bool(d < 1e-4)
    report("float32 与 float64 的谱一致(单位峰重)", d < 1e-4, f"最大差 {d:.1e}")
    return ok


def draw(paper, res, npz_path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.0), sharey=True)
    for L, ax in zip(L_LIST, axs):
        p = "efgh"[L - 1]
        style(ax, 0.34)
        ax.plot(*paper[p + "_ref"].T, color=C_ED, lw=5, alpha=0.7, label="paper, MPS")
        ax.plot(*paper[p + "_vit"].T, color=C_PAPER, lw=2.4, label="paper, ViT")
        ax.plot(OMEGA, SCALE * res[L], color=C_OURS, lw=1.6, ls=(0, (4, 1.6)), label=label)
        ax.set_title(rf"({p})  $L_\mathrm{{exc}}={L}$", loc="left", fontsize=11)
    axs[0].set_ylabel(r"$I^{\mathrm{XAS}}(\omega)$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.012, r"Two-orbital, half filling, $N_b=39$ bath sites per spin-orbital. Cluster solved exactly, hopping "
             r"across its boundary dropped (our reading, not Eq. 7). Spectra of this work × 1/2; no fitting.",
             ha="center", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.045, 1, 0.92))
    out = free_path(os.path.splitext(npz_path)[0] + ".png")
    fig.savefig(out, dpi=170)
    print("已保存", out)


def main():
    args = [a for a in sys.argv[1:] if a not in ("selftest", "one")]
    alphas = ALPHAS[1:2] if "one" in sys.argv else ALPHAS
    only_test = "selftest" in sys.argv
    files = args or sorted(glob.glob(os.path.join(ROOT, "logs", "train_NS2048_seed*-xas2nb39.npz")), key=os.path.getmtime)
    assert files, "logs/ 里没有 model=xas2nb39、N_s = 2048 的训练结果"
    path = files[-1]
    h1 = no_h1(NO_ORB, NB39, MU, T, V, U, J)
    occ, amp, E0, E_S = load_state(path)
    is_vit = E_S is not None
    print(f"== {os.path.basename(path)}:{len(occ)} 个构型,E0 = {E0:.8f} ==")
    if is_vit:
        E = rayleigh(occ, amp)
        report("快照振幅重算 E_S = 训练记录", abs(E - E_S) < 1e-7, f"差 {abs(E - E_S):.1e}")
    order = np.argsort(-np.abs(amp))[:2048]
    assert selftest(h1, occ[order], amp[order]), "自检没有通过,不与论文比较"
    if only_test:
        return
    paper = np.load(os.path.join(FIG, "paper_fig4_digitized.npz"))
    res, save = {}, {}
    out = free_path(os.path.join(FIG, ("xas_vit_Nb39" if is_vit else "xas_ci_Nb39") + ".npz"))
    for L in L_LIST:
        t0, C, c2 = time.time(), Cluster(h1, L), frozen_energy(h1, L)
        runs = [spectrum(occ, amp, C, m, sg) for m, sg in alphas]
        I = np.array([spec(e + c2 - E0, w) for e, w, _ in runs])
        e = np.concatenate([r[0] for r in runs]) + c2 - E0
        w = np.concatenate([r[1] for r in runs]) / len(alphas)     # 对杂质 spin-orbital 平均
        res[L] = I.mean(axis=0)
        rms, big, us, them = compare(paper["efgh"[L - 1] + "_vit"], e, w)
        mps = compare(paper["efgh"[L - 1] + "_ref"], e, w)
        lost, short = max(r[2]["lost"] for r in runs), max(r[2]["short"] for r in runs)
        print(f"  L_exc = {L}:主峰 {us[0]:.3f} / {us[1]:.3f}(论文 ViT {them[0]:.3f} / {them[1]:.3f});与论文 ViT 的 rms {rms:.4f}、最大差 {big:.4f};"
              f"与 MPS 的 rms {mps[0]:.4f};4 个 α 最大差 {SCALE * np.ptp(I, axis=0).max():.1e}\n"
              f"      误差估计(×1/2):丢列 ≤ {SCALE * lost / (np.pi * GAMMA):.1e},Lanczos 步数 ≤ {SCALE * short:.1e};"
              f"列数 {[r[2]['cols'] for r in runs]};用时 {time.time() - t0:.0f} s", flush=True)
        save.update({f"I_L{L}": res[L], f"I_alpha_L{L}": I, f"poles_L{L}": e, f"weights_L{L}": w})
        np.savez(out, omega=OMEGA, E0=E0, source=os.path.basename(path), **save)      # 每算完一个面板就存,L_exc = 4 很慢
        C.pool.shutdown()
        del C
    print("已保存", out, "(谱未乘 1/2)")
    draw(paper, res, out, "this work, ViT" if is_vit else "this work, selected CI")


if __name__ == "__main__":
    main()
