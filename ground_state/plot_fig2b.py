"""
plot_fig2b.py —— 复现论文 Fig. 2(b)(链几何 VMC):相对误差随迭代 + 末 200 轮平均横线 + 论文横线

论文 Fig. 2(b)(arXiv:2408.13050):逐轮 Δε = (E_ViT − E_DMRG)/|E_DMRG|,对数纵轴,每个 N_s 一条噪声曲线;
    横线 = 末 200 轮 VMC 能量的平均。论文横线(12-09 从 300 dpi 渲染图按像素读取,±5%):
    256 / 512 / 1024 / 2048 = 5.1e-3 / 3.6e-4 / 3.7e-5 / 3.8e-6。
数据来源:vmc_chain.py 写出的 logs/vmc_NS{NS}_seed{SEED}_{commit}[-hopNeg].npz。

图(两栏,同一纵轴):
    左:逐轮 |Δε|(细线,半透明;E < E_REF 的轮次取绝对值,终端报告轮数)。
    右:21 轮滑动中位数(去掉 MC 噪声后看趋势)。
    两栏都画:本 run 末 200 轮平均的横线(实线,第 800–1000 轮)与论文横线(虚线)。
    颜色 = N_s(与 plot_fig2a.py 相同、仿论文配色);线型 = 跃迁符号(实线 hop = −1,点划线 hop = +1)+ seed。
颜色:本征基 CG 的 run 按 N_s 上色;NetKet 原生 CG 的参照 run(12-09 第一批,停在第 440 轮)画灰色。
使用:
    python plot_fig2b.py                     画 logs/ 下全部 vmc_*.npz
    python plot_fig2b.py a.npz b.npz ...     只画给定文件
    python plot_fig2b.py ... out=figures/xxx.png   指定输出文件(已存在时加时间戳,不覆盖)
    输出 figures/fig2b_{最新 npz 的 commit}.png,并在终端打印读数表。
图中文字用英文(matplotlib 缺中文字体),注释用中文。
"""
import os
import sys
import glob
import re
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NS_COLOR = {256: "#5B8FD0", 512: "#E8B84A", 1024: "#45A99A", 2048: "#9A86C2"}   # 与 plot_fig2a.py 相同
PAPER_PLATEAU = {256: 5.1e-3, 512: 3.6e-4, 1024: 3.7e-5, 2048: 3.8e-6}
HOP_STYLE = {-1: "-", 1: "-."}
TAIL = 200
WIN = 21

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 脚本在 ground_state/ 下,logs/ 与 figures/ 在上一级(仓库根目录)
out_arg = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("out=")]
files = [a for a in sys.argv[1:] if not a.startswith("out=")] or \
    sorted(glob.glob(os.path.join(here, "logs", "vmc_*.npz")), key=os.path.getmtime)
if not files:
    sys.exit("logs/ 下没有 vmc_*.npz")

runs = []
for f in files:
    d = np.load(f, allow_pickle=True)
    rel_abs = np.asarray(d["rel"])
    E = np.asarray(d["E"])
    n_done = int(np.sum(np.isfinite(E)))
    E_REF = float(d["E_REF"])
    hop = int(d["hop"]) if "hop" in d.files else 1
    solver = str(d["solver"]) if "solver" in d.files else "nk"    # 12-09 起默认 eig(本征基 CG);旧文件是 NetKet 原生 CG
    runs.append(dict(f=f, NS=int(d["NS"]), seed=int(d["seed"]), hop=hop, E=E[:n_done], rel=rel_abs[:n_done],
                     E_REF=E_REF, commit=str(d["commit"]), solver=solver))


def running_median(y, w):
    """滑动中位数(窗口 w,两端用可用的点);只用来看趋势,不进任何读数。"""
    h = w // 2
    return np.array([np.median(y[max(0, i - h):i + h + 1]) for i in range(len(y))])


fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True, constrained_layout=True)
for ax, smooth in zip(axes, (False, True)):
    for r in runs:
        col = NS_COLOR.get(r["NS"], "black") if r["solver"] == "eig" else "#888888"   # 原生 CG 的参照 run 画灰色
        it = np.arange(len(r["rel"]))
        y = running_median(r["rel"], WIN) if smooth else r["rel"]
        lab = f"$N_s$={r['NS']}, hop={r['hop']:+d}, seed {r['seed']}, {r['solver']}CG"
        ax.semilogy(it, y, HOP_STYLE.get(r["hop"], "--"), color=col,
                    lw=1.0 if smooth else 0.6, alpha=1.0 if smooth else 0.55, label=lab)
        if len(r["E"]) >= TAIL:
            pl = abs(np.mean(r["E"][-TAIL:]) - r["E_REF"]) / abs(r["E_REF"])
            ax.hlines(pl, len(r["E"]) - TAIL, len(r["E"]), color=col, lw=2.0, linestyles=HOP_STYLE.get(r["hop"], "--"))
    for NS in sorted({r["NS"] for r in runs}):
        if NS in PAPER_PLATEAU:
            ax.hlines(PAPER_PLATEAU[NS], 800, 1000, color=NS_COLOR.get(NS, "black"), lw=1.2, linestyles=(0, (3, 2)))
            ax.text(1005, PAPER_PLATEAU[NS], f"paper {NS}", fontsize=7, va="center", color="#444444")
    ax.set_xlim(0, 1080)
    ax.set_ylim(1e-7, 2.0)
    ax.set_xlabel("iteration")
    ax.grid(True, which="major", color="#dddddd", lw=0.5)
    ax.set_title("running median (21 it.)" if smooth else r"per-iteration $|\Delta\varepsilon|$", fontsize=9)
axes[0].set_ylabel(r"$|\Delta\varepsilon| = |E - E_{\rm DMRG}|/|E_{\rm DMRG}|$")
# 图例放到右栏左下角:滑动中位数曲线都在 1e-5 以上,下面是空白;放左栏右上会压住 256 的曲线
h, l = axes[0].get_legend_handles_labels()
axes[1].legend(h, l, fontsize=7, loc="lower left", frameon=False)
axes[0].text(0.02, 0.02, "thick: our last-200 mean;  dashed: paper Fig. 2(b) plateau (pixel-read)",
             transform=axes[0].transAxes, ha="left", va="bottom", fontsize=6, color="#666666")

tag = runs[-1]["commit"]
os.makedirs(os.path.join(here, "figures"), exist_ok=True)
out = out_arg[0] if out_arg else os.path.join(here, "figures", f"fig2b_{tag}.png")
if os.path.exists(out):
    out = out[:-4] + time.strftime("_%Y%m%d-%H%M%S") + ".png"
fig.savefig(out, dpi=200)
print(f"图:{out}")

print(f"\n{'文件':58s} {'NS':>5s} {'求解':>4s} {'hop':>4s} {'轮数':>5s} {'rel(0)':>9s} {'rel(100)':>9s} {'中位(300)':>10s} "
      f"{'末200平均':>10s} {'论文':>8s} {'比值':>6s} {'E<E_REF':>8s}")
for r in runs:
    n = len(r["E"])
    med300 = np.median(r["rel"][280:321]) if n > 320 else np.nan
    pl = abs(np.mean(r["E"][-TAIL:]) - r["E_REF"]) / abs(r["E_REF"]) if n >= TAIL else np.nan
    ref = PAPER_PLATEAU.get(r["NS"], np.nan)
    neg = int(np.sum(r["E"] < r["E_REF"]))
    print(f"{os.path.basename(r['f']):58s} {r['NS']:5d} {r['solver']:>4s} {r['hop']:+4d} {n:5d} {r['rel'][0]:9.3e} "
          f"{(r['rel'][100] if n > 100 else np.nan):9.3e} {med300:10.3e} {pl:10.3e} {ref:8.1e} {pl / ref:6.2f} {neg:8d}")
