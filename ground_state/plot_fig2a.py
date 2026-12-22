"""
plot_fig2a.py —— 复现论文 Fig. 2(a):主图(相对误差随迭代)+ 子图(构型概率分布,观察"简并");
                 另存一张误差分解图(T₁ / T₂ / T₃ 随迭代),并在终端打印"收敛行为"对照表。

论文 Fig. 2(a)(arXiv:2408.13050):
    主图:Δε = (E_ViT − E_DMRG)/|E_DMRG| 随 iteration 变化,对数纵轴,每个 N_s 一条曲线;
    子图:优化后基态的构型概率 P_θ(s),按大小排序后对名次 s 作图(双对数坐标),
          论文用的是 N_s = 2048 的结果。概率按名次呈"台阶"状:若干构型概率相等(简并),
          例如池内精确基态 |c|² 的前四名为 0.3786, 0.3786, 0.1067, 0.1067,其后为四个一组。

数据来源:main_training.py 写出的 logs/train_NS{NS}_seed{SEED}_{commit}{后缀}.npz(由 diag_split.py 保存)
    后缀是读法 / 调度 / 续训等覆盖项的文件名标记,如 -iPosSpin、-schedGeoLam、-res800(第 66 项起本脚本能识别)。
    主图用 rel_err(带符号:E < E_REF 时为负,这里取绝对值画在对数坐标上,终端会提示出现的轮数);
    子图用 p_last(网络的 P_θ(s),从大到小排序)与 c2_last(S 内精确基态的 |c_S|²,作对照)。
    误差分解图用逐轮的 T1 / T2 / T3(绝对误差,除以 |E_REF| 换成相对误差)。

论文曲线(第 67 项起):主图上用同色半透明粗线叠加论文 Fig. 2(a) 的原始曲线。
    论文 PDF 第 4 页是矢量图,用系统自带的 pdftocairo 导出 SVG,按线条颜色取出各 N_s 的折线,
    再按坐标轴标定换算成 (iteration, Δε)(方法与标定见交接文档 43-45 第 10.1 节,顶点分辨率约 1.5%)。
    第一次运行时提取并缓存到 figures/paper_fig2a_digitized.npz,之后直接读缓存。
    提取失败(没有 pdftocairo 或 PDF)时退回到只画论文末值的点线。

使用方法(VS Code 里直接点运行即可;要改画哪些文件,改下面"画图设置"里的几个变量):
    默认:自动找 logs/ 下最近一次实验(按 npz 修改时间最新的那个文件的 commit + 后缀)的全部 npz,
          同一 N_s 用同一颜色,不同 seed 用不同线型;子图取最大 N_s、seed 编号最小的那个文件。
    输出:figures/fig2a_{commit}{后缀}.png 与 figures/fig2a_{commit}{后缀}_split.png
          (同时在终端打印各曲线的末轮读数、收敛行为对照表与子图的前几名概率)

图中文字全部用英文(避免 matplotlib 中文缺字),代码注释用中文。
"""

import os
import glob
import re
import shutil
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")                 # 不弹窗口,直接存 png(WSL 下最稳妥);在 VS Code 里打开 png 查看
import matplotlib.pyplot as plt

# ====================================================================
# 画图设置(按需修改)
# ====================================================================
FILES = []            # 指定要画的 npz 路径列表;空列表 = 自动选择(见 COMMIT / TAG)
import sys
if len(sys.argv) > 1:  # 第 88 项起:命令行给出的 npz 路径优先(runner 只画跑满的 run,排除发散后换 seed 留下的残缺文件)
    FILES = sys.argv[1:]
COMMIT = None         # 自动选择时只画这个 commit 的文件(如 "12f8121");None = 最近一次实验的 commit
TAG = None            # 自动选择时只画这个后缀的文件(如 "-iPosSpin";"" = 无后缀);None = 跟随最近一次实验
INSET_FILE = None     # 子图用哪个 npz;None = 自动(最大 N_s、seed 编号最小)
SHOW_EXACT_IN_INSET = True    # 子图里是否同时画 S 内精确基态的 |c_S|²(灰色,作对照)
SHOW_PAPER_CURVES = True      # 主图里是否叠加论文原始曲线(失败时退回到论文末值点线)
SHOW_PAPER_2048 = False       # 是否也叠加论文的 N_s = 2048 曲线

E_REF = -25.761016092729                                       # 与 main_training.py 一致(Nb = 39,DMRG)
PAPER_FINAL = {256: 5e-6, 512: 1.5e-6, 1024: 5e-7}            # 论文 Fig. 2(a) 末值(相对误差)
NS_COLOR = {256: "#5B8FD0", 512: "#E8B84A", 1024: "#45A99A", 2048: "#9A86C2"}   # 仿论文配色
SEED_STYLE = ["-", "--", ":", "-."]                             # seed 0, 1, 2, 3 的线型
CHECK_ITERS = (50, 100, 200, 300, 500, 700, 999)                # 收敛行为对照表的轮次

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 脚本在 ground_state/ 下,logs/ 与 figures/ 在上一级(仓库根目录)
LOG_DIR = os.path.join(HERE, "logs")
FIG_DIR = os.path.join(HERE, "figures")
PAPER_PDF = os.path.join(HERE, "2408.13050v1主论文.pdf")
PAPER_CACHE = os.path.join(FIG_DIR, "paper_fig2a_digitized.npz")
# 文件名:train_NS{NS}_seed{SEED}_{commit}[-dirty][后缀...][_时间戳].npz
#   后缀是若干个以 "-字母" 开头的标记(-iPosSpin、-schedGeoLam、-res800、-lam0.01 …)
NAME_RE = re.compile(r"train_NS(\d+)_seed(\d+)_([0-9a-f]{7,}(?:-dirty)?)((?:-[A-Za-z][A-Za-z0-9.]*)*)"
                     r"(?:_\d{8}-\d{6})?\.npz$")


# ====================================================================
# 1. 选择文件
# ====================================================================
def select_files():
    """返回 [(path, NS, seed, commit, tag), ...],按 (NS, seed) 排序。"""
    if FILES:
        paths = list(FILES)
    else:
        paths = glob.glob(os.path.join(LOG_DIR, "train_NS*_seed*_*.npz"))
        if not paths:
            raise FileNotFoundError("logs/ 下没有 train_NS*_seed*_*.npz,请先运行 main_training.py")
    runs = []
    for p in paths:
        m = NAME_RE.search(os.path.basename(p))
        if m is None:
            print(f"跳过无法识别文件名的文件:{p}")
            continue
        if not FILES and "-xas2" in os.path.basename(p):
            continue                       # Fig. 4 的双轨道结果不画进 Fig. 2(a)
        runs.append((p, int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)))
    if not FILES:
        latest = max(runs, key=lambda r: os.path.getmtime(r[0]))   # 最近一次实验 = 修改时间最新的文件
        commit = latest[3] if COMMIT is None else COMMIT
        tag = latest[4] if TAG is None else TAG
        runs = [r for r in runs if r[3] == commit and r[4] == tag]
    runs.sort(key=lambda r: (r[1], r[2]))
    return runs


# ====================================================================
# 2. 论文曲线:从 PDF 矢量图提取(交接文档 43-45 第 10.1 节的方法)
# ====================================================================
_PAPER_RGB = {256: (56.08, 70.59, 86.27), 512: (100.0, 86.67, 55.69),
              1024: (43.92, 80.39, 74.51), 2048: (67.45, 60.00, 82.35)}   # 各曲线的 stroke 颜色(%)
_X0, _X1 = 84.58, 168.25              # 第 0 / 1000 轮的页面横坐标(pt)
_Y_TOP, _PT_PER_DEC = 58.68, 17.26    # 10⁰ 的页面纵坐标(pt)、每个数量级的 pt 数


def _digitize_svg(svg_text):
    """从第 4 页的 SVG 里取出 Fig. 2(a) 主图的各条曲线 → {NS: (iteration, Δε)}。

    每条曲线是一条 <path>(M x y L x y …),坐标先经过它自己的 transform 矩阵
    matrix(a, b, c, d, e, f) 换算到页面坐标:X = a·x + c·y + e,Y = b·x + d·y + f。
    同色的 path 有好几条(图例、Fig. 2(b)、插图),只取起点在第 0 轮(X ≈ 84.58 pt)、顶点最多的那条。
    """
    out = {}
    tags = re.findall(r"<path[^>]*>", svg_text)
    for NS, rgb in _PAPER_RGB.items():
        best = None
        for t in tags:
            c = re.search(r'stroke="rgb\(([\d.]+)%, ?([\d.]+)%, ?([\d.]+)%\)"', t)
            if not c or max(abs(float(c.group(i + 1)) - rgb[i]) for i in range(3)) > 0.1:
                continue
            dm = re.search(r' d="([^"]*)"', t)
            if dm is None or re.search(r"[CQAZcqaz]", dm.group(1)):   # 只处理纯折线
                continue
            tr = re.search(r"matrix\(([^)]*)\)", t)
            a, b, cc, dd, e, f = (map(float, tr.group(1).replace(",", " ").split()) if tr
                                  else (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))
            nums = np.array(re.findall(r"[-\d.]+", dm.group(1)), dtype=float)
            if nums.size < 4 or nums.size % 2:
                continue
            xy = nums.reshape(-1, 2)
            X = a * xy[:, 0] + cc * xy[:, 1] + e
            Y = b * xy[:, 0] + dd * xy[:, 1] + f
            if abs(X[0] - _X0) > 1.0:          # 不是从第 0 轮开始的,不是主图曲线
                continue
            if best is None or len(X) > len(best[0]):
                best = (X, Y)
        if best is not None:
            X, Y = best
            out[NS] = ((X - _X0) / (_X1 - _X0) * 1000.0, 10.0 ** (-(Y - _Y_TOP) / _PT_PER_DEC))
    return out


def load_paper_curves():
    """读缓存;没有缓存时用 pdftocairo 从 PDF 提取并写缓存。失败返回 {}。"""
    if os.path.exists(PAPER_CACHE):
        d = np.load(PAPER_CACHE)
        return {int(k[3:]): (d[k][0], d[k][1]) for k in d.files if k.startswith("NS_")}
    if shutil.which("pdftocairo") is None or not os.path.exists(PAPER_PDF):
        print("论文曲线:找不到 pdftocairo 或论文 PDF,改画论文末值点线")
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        svg = os.path.join(tmp, "p4.svg")
        r = subprocess.run(["pdftocairo", "-svg", "-f", "4", "-l", "4", PAPER_PDF, svg],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(svg):
            print(f"论文曲线:pdftocairo 失败({r.stderr.strip()[:200]}),改画论文末值点线")
            return {}
        with open(svg, encoding="utf-8", errors="replace") as fh:
            curves = _digitize_svg(fh.read())
    if not curves:
        print("论文曲线:SVG 里没找到 Fig. 2(a) 的曲线,改画论文末值点线")
        return {}
    os.makedirs(FIG_DIR, exist_ok=True)
    np.savez(PAPER_CACHE, **{f"NS_{NS}": np.vstack(v) for NS, v in curves.items()})
    print(f"论文曲线:已从 PDF 提取 {sorted(curves)} 并缓存到 {PAPER_CACHE}")
    return curves


def paper_at(curve, k):
    """论文曲线在第 k 轮的值(按 log Δε 线性插值;顶点间是直线段,误差 < 1.5%)。"""
    it, rel = curve
    return float(10 ** np.interp(k, it, np.log10(rel)))


# ====================================================================
# 3. 主程序
# ====================================================================
def main():
    runs = select_files()
    if not runs:
        raise FileNotFoundError("没有符合 COMMIT / TAG 的 npz")
    keys = sorted({r[3] + r[4] for r in runs})
    tag = "_".join(keys)
    print(f"画图文件({len(runs)} 个,commit + 后缀 = {', '.join(keys)}):")
    paper = load_paper_curves() if SHOW_PAPER_CURVES else {}

    fig, ax = plt.subplots(figsize=(6.0, 4.6))

    # ---- 论文原始曲线(在底层,半透明粗线)----
    NS_here = sorted({r[1] for r in runs})
    for NS, (it_p, rel_p) in sorted(paper.items()):
        if NS in NS_here or (NS == 2048 and SHOW_PAPER_2048):
            ax.semilogy(it_p, rel_p, "-", color=NS_COLOR.get(NS, "black"), lw=3.0, alpha=0.35,
                        label=f"paper $N_s$ = {NS}")

    # ---- 主图:|Δε| 随 iteration ----
    data = {}
    for path, NS, seed, commit, sfx in runs:
        d = np.load(path)
        n = int(d["n_done"])
        it = d["iters"][:n]
        rel = np.asarray(d["rel_err"][:n], dtype=float)
        y = np.abs(rel)
        ok = np.isfinite(y) & (y > 0)             # 对数坐标只能画正的有限值
        color = NS_COLOR.get(NS, "black")
        ax.semilogy(it[ok], y[ok], SEED_STYLE[seed % len(SEED_STYLE)], color=color, lw=1.1,
                    label=f"$N_s$ = {NS}, seed {seed}")
        n_neg = int(np.sum(rel[np.isfinite(rel)] < 0))
        tail = y[ok][-50:] if ok.any() else np.array([np.nan])
        data[(NS, seed)] = (d, n, it, y, float(np.median(tail)))
        print(f"  N_s={NS:5d} seed {seed}:{n} 轮,末轮 |Δε| = {y[n - 1]:.3e},"
              f"最后 50 轮中位数 {np.median(tail):.3e}"
              + (f";有 {n_neg} 轮 E < E_REF(取绝对值作图)" if n_neg else "")
              + ("" if n == len(d["iters"]) else "  【未跑完】"))

    if not paper:                                 # 退回:论文末值同色细点线
        for NS in NS_here:
            if NS in PAPER_FINAL:
                ax.axhline(PAPER_FINAL[NS], color=NS_COLOR.get(NS, "black"), lw=0.8, ls=(0, (1, 2)),
                           alpha=0.9)

    ax.set_xlim(0, 1000)
    ax.set_ylim(1e-7, 1e0)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$\Delta\varepsilon$")
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, va="top")
    ax.legend(loc="upper right", fontsize=6.5, frameon=False)
    ax.text(0.99, 0.02, ("thick translucent: paper Fig. 2(a)" if paper else "dotted: paper final values"),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="gray")

    # ---- 子图:P_θ(s) 对名次 s(双对数)----
    inset_path = INSET_FILE
    if inset_path is None:
        cands = [r for r in runs if "p_last" in np.load(r[0]).files]
        if cands:
            NS_max = max(r[1] for r in cands)
            inset_path = min((r for r in cands if r[1] == NS_max), key=lambda r: r[2])[0]
    # 子图位置:放在 iteration ≈ 330–730、Δε ≈ 1e-4 ~ 2e-2 的区域(这里曲线通常已降到 1e-4 以下,不被遮挡)
    axin = ax.inset_axes([0.33, 0.40, 0.40, 0.36])
    if inset_path is None:
        axin.text(0.5, 0.5, "no $P_\\theta(s)$ data\n(npz without p_last)", ha="center", va="center",
                  fontsize=7, transform=axin.transAxes)
        axin.set_xticks([]); axin.set_yticks([])
        print("子图:所选文件都没有 p_last(旧版 npz),子图留空")
    else:
        d = np.load(inset_path)
        m = NAME_RE.search(os.path.basename(inset_path))
        NS_in = int(m.group(1))
        p = np.asarray(d["p_last"])
        s = np.arange(1, len(p) + 1)
        if SHOW_EXACT_IN_INSET and "c2_last" in d.files:
            axin.loglog(s, d["c2_last"], color="gray", lw=0.8, alpha=0.7, label="exact in $S$")
        axin.loglog(s, p, ".", ms=2.5, color=NS_COLOR.get(NS_in, "black"),
                    label=f"$N_s$={NS_in}")
        axin.set_xlabel(r"$s$", fontsize=7, labelpad=1)
        axin.set_ylabel(r"$\mathcal{P}_\theta(s)$", fontsize=7, labelpad=1)
        axin.tick_params(labelsize=6, length=2)
        axin.set_ylim(max(p[p > 0].min() * 0.3, 1e-12), 1.5)
        axin.legend(fontsize=5, frameon=False, loc="lower left")
        k = min(12, len(p))
        print(f"子图:{os.path.basename(inset_path)},第 {int(d['p_last_iter'])} 轮的 P_θ(s) 前 {k} 名:")
        print("  网络 P_θ :", np.array2string(p[:k], precision=4, max_line_width=200))
        if "c2_last" in d.files:
            print("  精确|c_S|²:", np.array2string(np.asarray(d["c2_last"][:k]), precision=4,
                                                 max_line_width=200))

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, f"fig2a_{tag}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"已保存:{out}")

    # ---- 收敛行为对照表(用户关心的三个行为:早期下降、约 300 轮变平、按 N_s 分层)----
    #   每格是该轮前后 11 轮的 |Δε| 中位数(压掉逐轮抖动);论文值取自数字化曲线
    print("\n收敛行为对照(|Δε|,我们取 ±5 轮中位数;论文取数字化曲线):")
    print(f"{'':22s}" + "".join(f"{k:>10d}" for k in CHECK_ITERS) + f"{'第300/末':>10s}")
    paper_done = set()
    for (NS, seed), (d, n, it, y, med) in sorted(data.items()):
        vals = []
        for k in CHECK_ITERS:
            w = y[max(0, k - 5):min(n, k + 6)]
            vals.append(float(np.median(w)) if k < n and w.size else np.nan)
        print(f"{'N_s=' + str(NS) + ' seed ' + str(seed):22s}" + "".join(f"{v:10.2e}" for v in vals)
              + f"{vals[CHECK_ITERS.index(300)] / med:10.2f}")
        if NS in paper and NS not in paper_done:     # 论文行每个 N_s 只打印一次
            paper_done.add(NS)
            pv = [paper_at(paper[NS], k) for k in CHECK_ITERS]
            print(f"{'  paper':22s}" + "".join(f"{v:10.2e}" for v in pv)
                  + f"{pv[CHECK_ITERS.index(300)] / pv[-1]:10.2f}")
    # 分层:相邻 N_s 末 50 轮中位数之比(每个 N_s 取 seed 最小的 run)
    first = {}
    for (NS, seed), v in sorted(data.items()):
        first.setdefault(NS, v[4])
    ns_sorted = sorted(first)
    if len(ns_sorted) > 1:
        ours = " / ".join(f"{first[a] / first[b]:.2f}×" for a, b in zip(ns_sorted, ns_sorted[1:]))
        msg = f"分层(相邻 N_s 末 50 轮中位数之比,{'/'.join(map(str, ns_sorted))}):我们 {ours}"
        if all(n_ in paper for n_ in ns_sorted):
            pp = {n_: paper_at(paper[n_], 999) for n_ in ns_sorted}
            msg += ";论文 " + " / ".join(f"{pp[a] / pp[b]:.2f}×" for a, b in zip(ns_sorted, ns_sorted[1:]))
        print(msg)

    # ---- 误差分解图:T₁ / T₂ / T₃ 随迭代(相对误差;T₃ 通常为负,画 |T₃| 用虚线)----
    ns_list = sorted({NS for NS, _ in data})
    fig2, axes = plt.subplots(1, len(ns_list), figsize=(3.4 * len(ns_list), 3.2), sharey=True,
                              squeeze=False)
    for j, NS in enumerate(ns_list):
        a2 = axes[0, j]
        seeds = sorted(s_ for N_, s_ in data if N_ == NS)
        d, n, it, y, _ = data[(NS, seeds[0])]         # 每个 N_s 画 seed 最小的那条
        a2.semilogy(it, y, color="black", lw=1.0, label=r"$|\Delta\varepsilon|$")
        for key, col, lab in (("T1", "#C0504D", r"$T_1$ subspace"), ("T2", "#4F81BD", r"$T_2$ fit"),
                              ("T3", "#9BBB59", r"$T_3$ leak")):
            if key not in d.files:
                continue
            v = np.asarray(d[key][:n], dtype=float) / abs(E_REF)
            # 大 N_s 时误差分解不是每轮都算(1024 每 5 轮一次,其余轮为 NaN):只取有值的轮,线才连得起来
            fin = np.isfinite(v)
            itv, v = it[fin], v[fin]
            pos, neg = np.where(v > 0, v, np.nan), np.where(v < 0, -v, np.nan)
            a2.semilogy(itv, pos, "-", color=col, lw=0.9, label=lab)
            a2.semilogy(itv, neg, "--", color=col, lw=0.9)
        if NS in paper:
            a2.semilogy(*paper[NS], "-", color=NS_COLOR.get(NS, "gray"), lw=3.0, alpha=0.35, label="paper")
        a2.set_xlim(0, 1000)
        a2.set_ylim(1e-8, 1e-1)
        a2.set_title(f"$N_s$ = {NS}, seed {seeds[0]}", fontsize=9)
        a2.set_xlabel("iteration")
        if j == 0:
            a2.set_ylabel("relative error")
            a2.legend(fontsize=6, frameon=False, loc="upper right")
    fig2.text(0.99, 0.01, "dashed: negative part (|value|)", ha="right", va="bottom", fontsize=6, color="gray")
    fig2.tight_layout()
    out2 = os.path.join(FIG_DIR, f"fig2a_{tag}_split.png")
    fig2.savefig(out2, dpi=200)
    print(f"已保存:{out2}")


if __name__ == "__main__":
    main()
