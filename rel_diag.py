# rel_diag.py —— 只读离线分析(第 64 项):rel_diag 核对,交接文档 64- 第 6.2 / 7.5 节
# 问题:论文第 0 轮 rel ≈ 0.18–0.20(与 NS 无关)。若第 0 轮的网络"|ψ|² 分布已是物理形状、相位随机",
#       E ≈ Σ_s p(s) H_ss(随机相位下交叉项平均为 0)。算这个数,并给出几种对照态的能量。
# 运行:JAX_PLATFORMS=cpu python rel_diag.py(约 10 s,只用 CPU,不读写训练结果;输出只打印)
import sys, time
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from config import ini_config, project_H, lowest_eig
from reach_offline import bfs_shells, E_REF

def rel(E): return (E - E_REF) / abs(E_REF)

t0 = time.perf_counter()
S0_big = ini_config(1024)
pool, dist = bfs_shells(S0_big)                 # 第 38 / 53 项的 U₆ 池
H = project_H(pool).tocsr()
E_true, c = lowest_eig(H)
c = np.real_if_close(c); c = c / np.linalg.norm(c)
d = np.asarray(H.diagonal()).real
order = np.argsort(-np.abs(c)**2)
print(f'|U6| = {len(pool)}, E_true − E_REF = {E_true - E_REF:.3e}(rel {rel(E_true):.2e}),用时 {time.perf_counter()-t0:.0f} s')
print(f'前 6 个 |c|²: {np.round((np.abs(c)**2)[order[:6]], 4)}  对角能 H_ss − E_REF: {np.round(d[order[:6]] - E_REF, 3)}')
rng = np.random.default_rng(0)

def energies(idx, w, label):
    """idx: 池内下标;w: 振幅模(未归一化)。返回 对角平均 / 去符号 / 随机相位分布 / 带精确符号。"""
    w = w / np.linalg.norm(w)
    Hs = H[idx][:, idx]
    E_diag = float(np.sum(w**2 * d[idx]))
    E_abs = float(w @ (Hs @ w))                 # 全部取正实振幅
    Es = []
    for _ in range(300):                        # 随机相位(复数,均匀分布)
        psi = w * np.exp(2j*np.pi*rng.random(len(idx)))
        Es.append(float(np.real(np.vdot(psi, Hs @ psi))))
    Es = np.array(Es)
    sgn = np.sign(c[idx]); psi = w*sgn
    E_sgn = float(psi @ (Hs @ psi))             # 振幅模 w + 精确符号
    print(f'  {label:34s} 对角平均 {rel(E_diag):.3f} | 随机相位 中位 {rel(np.median(Es)):.3f} '
          f'[10%–90%: {rel(np.quantile(Es,.1)):.3f}–{rel(np.quantile(Es,.9)):.3f}] | 去符号 {rel(E_abs):+.3f} | 精确符号 {rel(E_sgn):.2e}')

for NS in (256, 512, 1024):
    print(f'\nNS = {NS}(rel,论文第 0 轮 0.18–0.20)')
    top = order[:NS]
    energies(top, np.abs(c[top]), '精确 top-NS,|ψ| = |c|')
    # 窗口 S₀ 上:权重用真基态 |c|(物理分布)与均匀权重(平坦的随机网络极限)
    S0 = ini_config(NS); pos = {s: i for i, s in enumerate(pool)}
    i0 = np.array([pos[s] for s in S0 if s in pos])
    energies(i0, np.abs(c[i0]) + 1e-300, '窗口 S₀,|ψ| = |c|(物理分布)')
    energies(i0, np.ones(len(i0)), '窗口 S₀,均匀 |ψ|(平坦网络)')
print(f'\n总用时 {time.perf_counter()-t0:.0f} s')
