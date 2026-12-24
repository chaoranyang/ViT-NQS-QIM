"""
plot_fig4.py —— Fig. 4 总图:把 (a)–(h) 八个面板画在一张图上(上排 Nb = 5,下排 Nb = 39)

只读已经算好的数据,不重算谱:
    figures/xas_vit_Nb5.npz            双轨道 Nb = 5 的 ViT 谱,L_exc = 0–3(xas_vit.py)
    figures/xas_vit_Nb39.npz           双轨道 Nb = 39 的 ViT 谱,L_exc = 1–4(xas_nb39.py)
    figures/paper_fig4_digitized.npz   论文曲线的数字化结果(灰线:(a)–(d) 为 ED,(e)–(h) 为 MPS)
我们的谱统一乘 1/2(与论文比较时的整体因子,来源未知),不逐面板拟合。
rms 在论文的数据点上算:论文的点很稀,反过来对论文曲线插值会在陡坡处引入假的误差。

运行:VS Code 里直接点运行,几秒。
输出:figures/fig4_all.png / .pdf(已存在时加时间后缀,不覆盖)。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from xas_ed import free_path
from xas_restricted import C_ED, C_OURS, C_PAPER, FIG, SCALE, style

load = lambda name: np.load(os.path.join(FIG, name))
paper, z5, z39 = load("paper_fig4_digitized.npz"), load("xas_vit_Nb5.npz"), load("xas_vit_Nb39.npz")
assert len(z5["files"]) == 1, "Nb = 5 的文件里不止一个种子,这里只画第一个,请先确认要画哪个"

# 每个面板:(字母, L_exc, 横轴, 我们的谱)
rows = [("$N_b=5$", [("abcd"[L], L, z5["omega"], z5[f"I_run0_L{L}"]) for L in range(4)]),
        ("$N_b=39$", [("efgh"[L - 1], L, z39["omega"], z39[f"I_L{L}"]) for L in range(1, 5)])]

fig, axs = plt.subplots(2, 4, figsize=(14, 7.2), sharex=True, sharey=True)
for (name, panels), row in zip(rows, axs):
    for (p, L, w, I), ax in zip(panels, row):
        style(ax, 0.34)
        ax.plot(*paper[p + "_ref"].T, color=C_ED, lw=5, alpha=0.7, label="paper, reference: ED in (a)–(d), MPS in (e)–(h)")
        ax.plot(*paper[p + "_vit"].T, color=C_PAPER, lw=2.4, label="paper, ViT")
        ax.plot(w, SCALE * I, color=C_OURS, lw=1.6, ls=(0, (4, 1.6)), label="this work, ViT")
        ax.set_title(rf"({p})  {name},  $L_\mathrm{{exc}}={L}$", loc="left", fontsize=11)
        x, y = paper[p + "_vit"].T
        d = np.interp(x, w, SCALE * I) - y               # 我们的网格间隔 0.005,远小于线宽,插值误差可忽略
        print(f"({p}) L_exc = {L}:与论文 ViT 的 rms {np.sqrt(np.mean(d ** 2)):.4f},最大差 {np.abs(d).max():.4f}")
    row[0].set_ylabel(r"$I^{\mathrm{XAS}}(\omega)$")
for ax in axs[0]:
    ax.set_xlabel("")                                    # 上下两行共用横轴,只在下面一行写

fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=10)
fig.text(0.5, 0.012, r"Two-orbital model, half filling; $N_b$ = bath sites per spin-orbital; $N_s=2048$, one seed each. Cluster solved "
         "exactly, hopping across its boundary dropped (our reading, not Eq. 7).\n"
         "Spectra of this work × 1/2; no fitting.", ha="center", fontsize=9, color="#666666")
fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=1.6)
for ext in (".png", ".pdf"):
    out = free_path(os.path.join(FIG, "fig4_all" + ext))
    fig.savefig(out, dpi=170)
    print("已保存", out)
