"""
xas_ed.py —— Fig. 4 步骤 1:小体系 X 射线吸收谱(XAS)的 ED 基准

算什么(论文式 (4)(5)(6)):
    H   = 双轨道 Anderson 杂质模型 + Kanamori 相互作用(式 (S1));
    H'  = H − U_c·N_imp          吸收后 core 电子离开,core hole 把杂质能级压低 U_c;
    φ0  = c†_{α,0}|ψ_GS>         core 电子跃迁到杂质 spin-orbital α;
    I_α(ω) = −(1/π) Im <φ0| (ω + E0 + iΓ − H')^{-1} |φ0>
           = Σ_n |<n|φ0>|² · (Γ/π) / [(ω + E0 − E'_n)² + Γ²]
  谱是一组 Lorentzian:峰位 = 末态能量 − 基态能量,峰重 = 末态与 φ0 的重叠。

怎么算:
    1. 按 (N↑, N↓) 扇区枚举构型,H 写成稀疏矩阵,eigsh 求基态;
    2. c†_{α,0} 作用到基态,进入多一个电子的扇区;
    3. 从 φ0 出发对 H' 做 Lanczos,把 H' 变成三对角矩阵,Green's function 就是一个连分式。

与其他代码的关系:
    - 参数在本文件里显式给出,不读 hyperpara,不影响任何训练;
    - 哈密顿量直接按 (S1) 的算符串重新实现(不调用 ham_NO),自检时再与 ham_NO 逐元比较,
      两份独立代码互相印证;
    - 位号约定与 ham_NO 相同:bit = l + (2m+σ)(Nb+1),σ = 0 为 ↓、1 为 ↑,l = 0 是杂质;
      JW 顺序 = 位号顺序。
    - Nb 只数浴格点:Nb = 5,每个 spin-orbital 共 6 个格点(论文图注写 Nb = 6,是把杂质也数进去的笔误)。

运行:VS Code 里直接点运行(先自检,再算目标体系并出图;约 1.5 分钟)。
输出:figures/xas_ed_Nb5.npz / .png(已存在时自动加时间后缀,不覆盖)。
      2026-12-22 的结果存成了旧文件名 xas_ed_Nb6.npz,内容就是 Nb = 5,xas_restricted.py 读的是它。
"""

import itertools
import os
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # 仓库根目录(figures/ 在这里)
sys.path.insert(0, os.path.join(ROOT, "impurity"))                      # 参数、哈密顿量、NO 变换等公共物理模块在 impurity/

# ============ Fig. 4 参数(能量单位 D = 1) ============
NO_ORB = 2
NB = 5                                   # 浴格点数(不含杂质)
T = V = 0.5                              # 半椭圆浴,D = 2t
U = 1.6                                  # 论文:U = 1.60D
J = 0.25 * U                             # 论文:J = 0.25U
UC = 1.25 * U                            # 论文:U_c = 1.25U
GAMMA = 0.10 * U                         # 论文:Γ = 0.10U
MU = -(3 * U - 5 * J) / 2                # 论文只写 half-filled;由粒子–空穴对称推出,= −1.4D
OMEGA = np.linspace(-6.5, -1.0, 1101)    # 频率网格,步长 0.005,远小于 Γ
N_LANCZOS = 300


# ====================================================================
# 构型空间与算符
# ====================================================================
class Sector:
    """固定 (N↑, N↓) 的全部构型。states 升序排列,用二分查找由位串找编号。"""

    def __init__(self, No, nsite, Nup, Ndn):
        self.No, self.nsite, self.Nup, self.Ndn = No, nsite, Nup, Ndn

        def half(sigma, n):
            bits = [l + (2 * m + sigma) * nsite for m in range(No) for l in range(nsite)]
            return np.array([sum(1 << b for b in c) for c in itertools.combinations(bits, n)],
                            dtype=np.int64)

        up, dn = half(1, Nup), half(0, Ndn)
        self.states = np.sort((up[:, None] | dn[None, :]).ravel())
        self.dim = len(self.states)

    def bit(self, m, sigma, l):
        return l + (2 * m + sigma) * self.nsite

    def find(self, s):
        i = np.searchsorted(self.states, s)
        assert np.all(self.states[i] == s), "构型不在目标扇区"
        return i


def apply_ops(states, ops):
    """
    把算符串作用到一批构型上。ops 按书写顺序给出(最左边的算符排在最前),从右往左作用;
    元素为 (+1, bit) 表示 c†,(−1, bit) 表示 c。
    返回 (没有被湮灭的构型编号, 新位串, 费米子符号)。
    符号 = 每个算符作用时,当前构型中排在该位之前的电子数的奇偶(Jordan-Wigner)。
    """
    idx = np.arange(len(states))
    s = states.copy()
    parity = np.zeros(len(states), dtype=np.int64)
    for kind, b in reversed(ops):
        occ = (s >> b) & 1
        keep = occ == (0 if kind > 0 else 1)     # c† 要求空位,c 要求有电子
        idx, s, parity = idx[keep], s[keep], parity[keep]
        parity = parity + np.bitwise_count(s & ((1 << b) - 1))
        s = s ^ (1 << b)
    return idx, s, 1.0 - 2.0 * (parity % 2)


def op_matrix_vec(sec_in, sec_out, ops, psi):
    """算符串作用在 sec_in 中的向量 psi 上,结果写在 sec_out 的基里。"""
    i, s, sg = apply_ops(sec_in.states, ops)
    out = np.zeros(sec_out.dim)
    np.add.at(out, sec_out.find(s), sg * psi[i])
    return out


def n_imp_diag(sec):
    """每个构型的杂质总占据 N_imp。"""
    return sum(((sec.states >> sec.bit(m, sg, 0)) & 1).astype(float)
               for m in range(sec.No) for sg in (0, 1))


def build_H(sec, h1, U, J):
    """
    式 (S1) 的稀疏矩阵。h1 是单个 spin-orbital 块的单粒子矩阵(所有块相同,杂质能级 μ 在 h1[0,0]);
    链几何或 NO 几何只体现在 h1 上,四体项总是作用在 l = 0 的杂质轨道。
    """
    s, No = sec.states, sec.No
    n = lambda m, sg, l: ((s >> sec.bit(m, sg, l)) & 1).astype(float)

    # ---- 对角项:单粒子能级 + 密度-密度相互作用 ----
    d = np.zeros(sec.dim)
    for m in range(No):
        for sg in (0, 1):
            for l in range(sec.nsite):
                if h1[l, l] != 0:
                    d += h1[l, l] * n(m, sg, l)
        d += U * n(m, 1, 0) * n(m, 0, 0)
        for mp in range(No):
            if mp != m:
                d += (U - 2 * J) * n(m, 1, 0) * n(mp, 0, 0)
            if mp > m:
                d += (U - 3 * J) * sum(n(m, sg, 0) * n(mp, sg, 0) for sg in (0, 1))

    # ---- 非对角项:列出全部算符串 ----
    terms = []
    for m in range(No):
        for sg in (0, 1):
            for i in range(sec.nsite):
                for j in range(sec.nsite):
                    if i != j and abs(h1[i, j]) > 1e-12:
                        terms.append((h1[i, j], [(+1, sec.bit(m, sg, i)), (-1, sec.bit(m, sg, j))]))
    if J != 0:
        for m in range(No):
            for mp in range(No):
                if m == mp:
                    continue
                mu_, md = sec.bit(m, 1, 0), sec.bit(m, 0, 0)
                pu, pd = sec.bit(mp, 1, 0), sec.bit(mp, 0, 0)
                terms.append((-J, [(+1, mu_), (-1, md), (+1, pd), (-1, pu)]))   # spin-flip
                terms.append((+J, [(+1, mu_), (+1, md), (-1, pd), (-1, pu)]))   # pair-hopping

    rows, cols, vals = [], [], []
    for c, ops in terms:
        i, sp, sg = apply_ops(s, ops)
        rows.append(sec.find(sp)); cols.append(i); vals.append(c * sg)
    H = diags(d).tocsr()
    if rows:
        H = H + coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(sec.dim, sec.dim)).tocsr()
    return H


def lowest(H, k=1):
    """最低 k 个本征对;小矩阵用全对角化。"""
    if H.shape[0] <= 500:
        w, v = np.linalg.eigh(H.toarray())
        return w[:k], v[:, :k]
    v0 = np.random.default_rng(0).normal(size=H.shape[0])     # 固定起始向量,结果可复现
    w, v = eigsh(H, k=k, which="SA", v0=v0, tol=1e-12)
    o = np.argsort(w)
    return w[o], v[:, o]


# ====================================================================
# 单粒子矩阵
# ====================================================================
def chain_h1(Nb, mu, t, V):
    """链几何:杂质(能级 μ)—V—浴1—t—浴2—…"""
    h = np.zeros((Nb + 1, Nb + 1))
    h[0, 0] = mu
    for l in range(Nb):
        h[l, l + 1] = h[l + 1, l] = V if l == 0 else t
    return h


def no_h1(No, Nb, mu, t, V, U, J):
    """NO 几何:直接用项目的 NO_hf(HF 参考态 → NO 变换 → 扣回 HF 平移)。"""
    from NO_hf import no_geometry
    g = no_geometry(No, Nb, mu, t, V, U, J, verbose=False)
    assert g["converged"], "HF 没有收敛"
    return g["h_NO"]


# ====================================================================
# 谱函数
# ====================================================================
def lanczos(H, phi, m):
    """从 phi 出发的 Lanczos,返回三对角系数 a, b 与 |phi|²。"""
    norm2 = float(phi @ phi)
    q, q_old, beta = phi / np.sqrt(norm2), np.zeros_like(phi), 0.0
    a, b = [], []
    for _ in range(min(m, len(phi))):
        w = H @ q - beta * q_old
        al = float(q @ w)
        w -= al * q
        a.append(al)
        beta = float(np.linalg.norm(w))
        if beta < 1e-10:                 # Krylov 空间已封闭
            break
        b.append(beta)
        q_old, q = q, w / beta
    return np.array(a), np.array(b[:len(a) - 1]), norm2


def spectrum_cf(a, b, norm2, omega, E0, gamma):
    """连分式:<φ0|(z−H')^{-1}|φ0> = |φ0|² / (z − a0 − b0²/(z − a1 − …))。"""
    z = omega + E0 + 1j * gamma
    g = np.zeros_like(z)
    for k in range(len(a) - 1, -1, -1):
        g = 1.0 / (z - a[k] - (b[k] ** 2 * g if k < len(b) else 0.0))
    return -(norm2 * g).imag / np.pi


def lorentz_sum(poles, weights, omega, gamma):
    """Σ_n w_n · (Γ/π) / [(ω − p_n)² + Γ²]"""
    return ((gamma / np.pi) / ((omega[:, None] - poles[None, :]) ** 2 + gamma ** 2)) @ weights


def add_electron(sec, psi, m, sigma):
    """φ0 = c†_{(m,σ),0}|ψ>,返回 (末态扇区, φ0)。"""
    out = Sector(sec.No, sec.nsite, sec.Nup + (sigma == 1), sec.Ndn + (sigma == 0))
    return out, op_matrix_vec(sec, out, [(+1, sec.bit(m, sigma, 0))], psi)


def xas(sec, psi, E0, h1, U, J, Uc, gamma, omega, m=0, sigma=1, n_lanczos=N_LANCZOS):
    """完整的 I_α(ω),α = (m, σ)。返回字典(谱、Lanczos 系数、φ0 等,供自检用)。"""
    fin, phi = add_electron(sec, psi, m, sigma)
    Hp = build_H(fin, h1, U, J) - diags(Uc * n_imp_diag(fin))     # H' = H − U_c N_imp
    a, b, norm2 = lanczos(Hp, phi, n_lanczos)
    I = spectrum_cf(a, b, norm2, omega, E0, gamma)
    half = max(1, len(a) * 2 // 3)       # 只用前 2/3 步再算一次,差值 = Lanczos 步数的收敛误差
    I2 = spectrum_cf(a[:half], b[:half - 1], norm2, omega, E0, gamma)
    return dict(I=I, a=a, b=b, norm2=norm2, conv=float(np.abs(I - I2).max()),
                fin=fin, phi=phi, Hp=Hp)


def total_spin(sec, psi):
    """<S²>。Sz = 0 时 <S²> = |S⁺ψ|²,S⁺ = Σ c†_{m↑,l} c_{m↓,l}(各块基变换相同,NO 基里也成立)。"""
    assert sec.Nup == sec.Ndn
    out = Sector(sec.No, sec.nsite, sec.Nup + 1, sec.Ndn - 1)
    v = np.zeros(out.dim)
    for m in range(sec.No):
        for l in range(sec.nsite):
            v += op_matrix_vec(sec, out, [(+1, sec.bit(m, 1, l)), (-1, sec.bit(m, 0, l))], psi)
    return float(v @ v)


# ====================================================================
# 自检
# ====================================================================
def report(name, ok, detail):
    print(f"  [{'通过' if ok else '失败'}] {name}:{detail}")
    assert ok, f"自检失败:{name}"


def selftest():
    print("== 自检 ==")
    # 1. 单轨道黄金值(Nb = 3,U = 2,μ = −1)
    sec = Sector(1, 4, 2, 2)
    E = lowest(build_H(sec, chain_h1(3, -1.0, 0.5, 0.5), 2.0, 0.0))[0][0]
    report("1 单轨道黄金值", abs(E + 2.8737262729) < 1e-9, f"E = {E:.10f}")

    # 2. 孤立杂质的多重态:检验 spin-flip / pair-hopping 的符号
    def levels(N):
        out = []
        for nu in range(3):
            if 0 <= N - nu <= 2:
                out += list(np.linalg.eigvalsh(
                    build_H(Sector(2, 1, nu, N - nu), np.zeros((1, 1)), U, J).toarray()))
        return np.sort(out)
    d2, d3 = levels(2), levels(3)
    want2 = np.array([U - 3 * J] * 3 + [U - J] * 2 + [U + J])
    report("2 杂质多重态", np.allclose(d2, want2) and np.allclose(d3, [3 * U - 5 * J] * 4),
           f"d² = {np.round(d2, 6)},d³ = {np.round(d3, 6)}")

    # 3. 与修复后的 ham_NO 逐元比较(No = 2, Nb = 5, 扇区 (2,2))
    import hyperpara                                  # 只在本进程内改写参数,不动文件
    hyperpara.physics = hyperpara.Physics(No=2, Nb=5, t=T, U=U, J=J, V=V, mu=MU)
    hyperpara.L, hyperpara.Np, hyperpara.NL = 24, 8, 3
    import ham_NO
    h1 = no_h1(2, 5, MU, T, V, U, J)
    sec = Sector(2, 6, 2, 2)
    H = build_H(sec, h1, U, J).toarray()
    H2 = np.zeros_like(H)
    pos = {int(s): i for i, s in enumerate(sec.states)}
    for a, s in enumerate(pos):
        for sp, c in ham_NO.H_act_on(s).items():
            H2[pos[sp], a] += c
    err = np.abs(H - H2).max()
    report("3 与 ham_NO 逐元一致", err < 1e-12, f"最大差 {err:.1e}(维数 {sec.dim})")

    # 4. 连分式 vs 全对角化 + 求和规则(No = 2, Nb = 3, 链几何)
    h1 = chain_h1(3, MU, T, V)
    sec = Sector(2, 4, 4, 4)
    w, v = lowest(build_H(sec, h1, U, J))
    r = xas(sec, v[:, 0], w[0], h1, U, J, UC, GAMMA, OMEGA)
    e, c = np.linalg.eigh(r["Hp"].toarray())
    wt = (c.T @ r["phi"]) ** 2
    err = np.abs(r["I"] - lorentz_sum(e - w[0], wt, OMEGA, GAMMA)).max()
    report("4 连分式 = 全对角化", err < 1e-9, f"最大差 {err:.1e}(末态 {r['fin'].dim} 维)")
    n_a = float(v[:, 0] ** 2 @ ((sec.states >> sec.bit(0, 1, 0)) & 1))
    report("5 求和规则", abs(wt.sum() - (1 - n_a)) < 1e-10,
           f"总权重 {wt.sum():.10f},1 − <n_α> = {1 - n_a:.10f}")

    # 6. 无相互作用极限:与单粒子解析式比较(检验 c† 的符号和整个出谱流程)
    om = np.linspace(-3, 3, 601)
    h1 = chain_h1(3, 0.0, T, V)
    w, v = lowest(build_H(sec, h1, 0.0, 0.0))
    eps, u = np.linalg.eigh(h1)
    ref = lorentz_sum(eps[eps > 0], u[0, eps > 0] ** 2, om, GAMMA)
    err = max(np.abs(xas(sec, v[:, 0], w[0], h1, 0.0, 0.0, 0.0, GAMMA, om, m, sg)["I"] - ref).max()
              for m in range(2) for sg in (0, 1))
    report("6 无相互作用解析式", err < 1e-9, f"四个 α 的最大差 {err:.1e}")


# ====================================================================
# 目标体系
# ====================================================================
def free_path(path):
    """文件已存在就加时间后缀,避免覆盖旧结果。"""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    return f"{root}_{time.strftime('%m%d-%H%M%S')}{ext}"


def find_peaks(x, y):
    k = np.where((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:]))[0] + 1
    return [(float(x[i]), float(y[i])) for i in k]


def main():
    print(f"== 目标体系:No = {NO_ORB}, Nb = {NB}, U = {U}, J = {J}, U_c = {UC}, "
          f"Γ = {GAMMA}, μ = {MU} ==")
    nsite, half = NB + 1, NO_ORB * (NB + 1) // 2
    h_chain = chain_h1(NB, MU, T, V)
    h_no = no_h1(NO_ORB, NB, MU, T, V, U, J)

    # ---- 基态扇区:与相邻的电子数、Sz 扇区比较,确认基态在 (6,6) 且唯一 ----
    print("各扇区最低能量(链几何):")
    for nu, nd in [(half, half), (half + 1, half - 1), (half, half - 1), (half + 1, half)]:
        E = lowest(build_H(Sector(NO_ORB, nsite, nu, nd), h_chain, U, J))[0][0]
        print(f"   (N↑,N↓) = ({nu},{nd}):E = {E:.10f}")

    spectra = {}
    for name, h1 in (("chain", h_chain), ("NO", h_no)):
        t0 = time.time()
        sec = Sector(NO_ORB, nsite, half, half)
        w, v = lowest(build_H(sec, h1, U, J), k=2)
        psi = v[:, 0]
        print(f"[{name}] 维数 {sec.dim}:E0 = {w[0]:.10f},扇区内能隙 = {w[1] - w[0]:.6f},"
              f"<S²> = {total_spin(sec, psi):.2e},<N_imp> = {psi ** 2 @ n_imp_diag(sec):.8f}")
        alphas = [(m, sg) for m in range(NO_ORB) for sg in (0, 1)] if name == "NO" else [(0, 1)]
        for m, sg in alphas:
            r = xas(sec, psi, w[0], h1, U, J, UC, GAMMA, OMEGA, m, sg)
            spectra[name, m, sg] = r["I"]
            print(f"   α = (m={m}, {'↑' if sg else '↓'}):总权重 {r['norm2']:.8f},"
                  f"Lanczos {len(r['a'])} 步,步数收敛误差 {r['conv']:.1e}")
            if (m, sg) == (0, 1):
                E0, a, b, norm2 = w[0], r["a"], r["b"], r["norm2"]
        print(f"   用时 {time.time() - t0:.0f} s")

    I = spectra["NO", 0, 1]
    print(f"chain 与 NO 的谱最大差:{np.abs(I - spectra['chain', 0, 1]).max():.1e}")
    print(f"四个 α 之间最大差:{max(np.abs(I - s).max() for k, s in spectra.items() if k[0] == 'NO'):.1e}")
    print("局部极大(ω/D, I·D):", [(round(x, 3), round(y, 4)) for x, y in find_peaks(OMEGA, I)])

    # ---- 展宽前的主要末态:三对角矩阵的本征值 = 峰位,首分量平方 = 峰重 ----
    e, c = np.linalg.eigh(np.diag(a) + np.diag(b, 1) + np.diag(b, -1))
    p, wt = e - E0, norm2 * c[0] ** 2
    top = np.sort(np.argsort(wt)[::-1][:8])
    print("权重最大的 8 个末态(ω_n/D, 权重):", [(round(float(p[i]), 3), round(float(wt[i]), 4)) for i in top])

    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    out = free_path(os.path.join(ROOT, "figures", "xas_ed_Nb5.npz"))
    np.savez(out, omega=OMEGA, I=I, E0=E0, poles=p, weights=wt, No=NO_ORB, Nb_code=NB,
             U=U, J=J, Uc=UC, Gamma=GAMMA, mu=MU)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(OMEGA, I, lw=2, label="ED (this work)")
    ax.vlines(p, 0, wt, color="0.6", lw=1, label="pole weights (no broadening)")
    ax.set(xlabel=r"$\omega/D$", ylabel=r"$I_\alpha(\omega)\cdot D$", xlim=(OMEGA[0], OMEGA[-1]),
           title=r"XAS, two-orbital half-filled, $N_b=5$ bath sites")
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.splitext(out)[0] + ".png", dpi=160)
    print("已保存", out)


if __name__ == "__main__":
    selftest()
    main()
