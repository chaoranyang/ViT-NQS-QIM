"""
xas_vit.py —— Fig. 4 阶段 4:用训练好的 ViT 基态算双轨道 Nb = 5 的谱,与 ED、论文 (a)–(d) 比较

流程:
    1. 读 logs/ 里 model=xas2nb5 的训练结果,取末轮快照:S_{t+1} 和配对的参数 θ_t(θ_t 正是截断出 S_{t+1} 的那组参数);
    2. ViT 前向得到 S 上的复振幅 ψ(s) = exp[logψ(s)],在 S 上归一化;
    3. 交给 xas_from_state.spectrum_from_table 算谱。读法是阶段 2b 的(cluster 内精确求解、外面冻结;推测,不是式 (7) 的字面);
    4. 4 个杂质 spin-orbital α 都算,主图用平均值,并报告它们之间的最大差(ViT 可能轻微破坏对称性)。
谱的能量零点 E0 用训练得到的 E_θ(末轮)。它含 leak,不是变分能量。

运行:VS Code 里直接点运行,处理 logs/ 里 N_s = 2048 的全部种子;也可以给出文件:
    python XAS/xas_vit.py logs/train_NS2048_seed0_xxxxxxx-xas2nb5.npz ...
输出:figures/xas_vit_Nb5.npz / .png(已存在时加时间后缀,不覆盖)。
"""

import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

os.environ["QIM_MODEL"] = "xas2nb5"                      # 必须在 import hyperpara 之前
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")           # 下面用 4 个线程同时算不同的谱,每个线程的矩阵运算就不再抢满全部核
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "impurity"), os.path.join(ROOT, "ground_state")]

import numpy as np

from xas_ed import J, MU, NB, NO_ORB, OMEGA, T, U, V, build_H, free_path, no_h1, report
from xas_from_state import ClusterH, L_LIST, frozen_energy, spectrum_from_table
from xas_restricted import ALPHAS, C_ED, C_OURS, C_PAPER, FIG, SCALE, Problem, compare, spec, style
from hyperpara import E_REF
from sym_check import bits_to_ints, logpsi_fn


def load_state(path):
    """返回 (占据表 (N_s, 4, nsite), 归一化复振幅, 训练能量 E_θ, 训练时记录的末轮 E_S)。"""
    z = np.load(path, allow_pickle=False)
    assert abs(float(z["E_REF"]) - E_REF) < 1e-9, f"{path} 不是双轨道 Nb = 5 的结果"
    bits = z["snap_S"][-1]                                # 第 b 列 = 第 b 个物理位 = site + (2m+σ)(Nb+1)
    lp = logpsi_fn(z["snap_theta"][-1])(bits_to_ints(bits))
    amp = np.exp(lp - lp.real.max())                      # 先减最大值再取指数,避免溢出
    t = int(z["snap_iter"][-1])
    E = E_REF + float(z["rel_err"][t]) * abs(E_REF)
    E_S = E_REF + float(z["T1"][t] + z["T2"][t])           # 恒等式 T₁ + T₂ = E_S − E_REF
    return bits.astype(bool).reshape(len(bits), 4, NB + 1), amp / np.linalg.norm(amp), E, E_S


def draw(paper, ed, curves, npz_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.0), sharey=True)
    for L, ax in enumerate(axs):
        style(ax, 0.34)
        ax.plot(OMEGA, SCALE * spec(ed["poles"], ed["weights"]), color=C_ED, lw=5, alpha=0.7, label="ED, full space (this work)")
        ax.plot(*paper["abcd"[L] + "_vit"].T, color=C_PAPER, lw=2.4, label="paper, ViT")
        for i, c in enumerate(curves):
            ax.plot(OMEGA, SCALE * c[L], color=C_OURS, lw=1.6, ls=(0, (4, 1.6)),
                    label=f"this work, ViT ({len(curves)} seed{'s' * (len(curves) > 1)})" if i == 0 else None)
        ax.set_title(rf"({'abcd'[L]})  $L_\mathrm{{exc}}={L}$", loc="left", fontsize=11)
    axs[0].set_ylabel(r"$I^{\mathrm{XAS}}(\omega)$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.012, r"Two-orbital, half filling, $N_b=5$ bath sites per spin-orbital. Cluster solved exactly, hopping "
             r"across its boundary dropped (our reading, not Eq. 7). All spectra of this work × 1/2; no fitting.",
             ha="center", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.045, 1, 0.92))
    out = free_path(os.path.splitext(npz_path)[0] + ".png")
    fig.savefig(out, dpi=170)
    print("已保存", out)


def main():
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "logs", "train_NS2048_seed*-xas2nb5.npz")))
    assert files, "logs/ 里没有 model=xas2nb5、N_s = 2048 的训练结果"
    paper = np.load(os.path.join(FIG, "paper_fig4_digitized.npz"))
    ed = np.load(os.path.join(FIG, "xas_ed_Nb6.npz"))                 # 阶段 1 的 ED 谱(文件名里的 6 是旧写法,实为 Nb = 5)
    ref = np.load(os.path.join(FIG, "xas_cluster_Nb5.npz"))           # 阶段 2b:同一读法、ED 基态
    P = Problem(no_h1(NO_ORB, NB, MU, T, V, U, J))                     # 只用来算 ViT 与精确基态的重叠
    H = build_H(P.sec, P.h1, U, J).tocsr()
    HC = {L: ClusterH(P.h1, L) for L in L_LIST}
    c2 = {L: frozen_energy(P.h1, L) for L in L_LIST}
    base = {L: spec(ref[f"energies_L{L}"] + c2[L] - P.E0, ref[f"weights_L{L}"]) for L in L_LIST}
    curves, save = [], {}
    for k, path in enumerate(files):
        occ, amp, E, E_S = load_state(path)
        code = occ.reshape(len(occ), -1) @ (1 << np.arange(occ[0].size, dtype=np.int64))
        idx = P.sec.find(code)
        fid = abs(P.psi[idx] @ amp)
        E_check = float(np.real(amp.conj() @ (H[idx][:, idx] @ amp)))
        print(f"\n== {os.path.basename(path)}\n   E_θ = {E:.8f}(rel {(E - E_REF) / abs(E_REF):+.2e});|<ED|ViT>| = 1 − {1 - fid:.2e} ==")
        # 用谱代码自己的 H 和快照振幅重算 S 内的 Rayleigh 商,应等于训练代码记录的 E_S。
        # θ 与 S 配错、位序或 JW 符号不一致,这里都会对不上。
        report("快照振幅重算 E_S = 训练记录", abs(E_check - E_S) < 1e-7, f"差 {abs(E_check - E_S):.1e}")
        jobs = [(L, m, sg) for L in L_LIST[::-1] for m, sg in ALPHAS]        # 最慢的 L_exc = 3 先算
        with ThreadPoolExecutor(4) as ex:
            spectra = dict(zip(jobs, ex.map(lambda j: spectrum_from_table(occ, amp, HC[j[0]], *j[1:]), jobs)))
        res = {}
        for L in L_LIST:
            raw = [spectra[L, m, sg] for m, sg in ALPHAS]
            I = np.array([spec(e + c2[L] - E, w) for e, w in raw])
            e, w = np.concatenate([r[0] for r in raw]) + c2[L] - E, np.concatenate([r[1] for r in raw]) / 4      # 4 个 α 平均
            res[L] = I.mean(axis=0)
            rms, big, us, them = compare(paper["abcd"[L] + "_vit"], e, w)
            print(f"   L_exc = {L}:与 ED 基态同读法的谱最大差 {SCALE * np.abs(res[L] - base[L]).max():.2e};4 个 α 最大差 "
                  f"{SCALE * np.ptp(I, axis=0).max():.1e};主峰 {us[0]:.3f} / {us[1]:.3f}(论文 {them[0]:.3f} / {them[1]:.3f});与论文 rms {rms:.4f}")
            save[f"I_run{k}_L{L}"], save[f"I_alpha_run{k}_L{L}"] = res[L], I
        save[f"E_run{k}"], save[f"fid_run{k}"] = E, fid
        curves.append(res)
    out = free_path(os.path.join(FIG, "xas_vit_Nb5.npz"))
    np.savez(out, omega=OMEGA, files=[os.path.basename(f) for f in files], **save)
    print("\n已保存", out, "(谱未乘 1/2)")
    draw(paper, ed, curves, out)


if __name__ == "__main__":
    main()
