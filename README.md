# Vision Transformer 神经量子态用于量子杂质模型

[![JAX](https://img.shields.io/badge/JAX-Framework-blue?logo=jax)](https://github.com/google/jax)
[![Status](https://img.shields.io/badge/status-incomplete-orange)]()
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

复现 arXiv:2408.13050（*Vision Transformer Neural Quantum States for Impurity Models*）的 Fig. 2 与 Fig. 4：

- **Fig. 2**（基态能量）：单轨道 Anderson 杂质模型（$N_b = 39$，natural orbital 表示），复数参数 ViT，子空间扩展 + SR。
- **Fig. 4**（X 射线吸收谱）：双轨道半满杂质模型（Kanamori 相互作用），先用同样的方法训练 ViT 基态，再由它计算谱。

$N_b$ 是每个 spin-orbital 的浴格点数，不含杂质。

## 当前状态

**Fig. 2(b)**（链几何、常规 VMC）：$N_s$ = 256 / 512 / 1024 的末 200 轮能量平均与论文之比为 1.41 / 1.30 / 0.96。

![Fig. 2(b) 设置的结果](docs/fig2b_vmc.png)

Fig. 2(b) 设置的结果（seed 0）。网络、SR 与调度和 Fig. 2(a) 相同，采样器、算符与 SR 驱动用 NetKet 3.22.3。
细线为逐轮值（含 MC 噪声），粗线为末 200 轮能量平均，虚线为论文 Fig. 2(b) 的平台（按像素读取，约 ±5%）。

**Fig. 2(a)**（NO 表示、子空间扩展）：按论文写明的设置可以稳定收敛，末值为论文的 0.80 / 1.78 / 2.85 倍；
但没有论文的定性行为（约第 300 轮进入平台、平台随 $N_s$ 分层）。

![按论文写明的设置得到的 Fig. 2(a)](docs/fig2a_literal.png)

按论文写明的设置得到的 Fig. 2(a)（256 seed 0、512 seed 1、1024 seed 0）。实线为我们的结果，同色虚线为论文曲线（从论文矢量图提取）。
512 和 1024 在第 300 轮后仍缓慢下降，三条曲线没有明显分层。
子图：第 999 轮子空间 $S$ 上的概率分布 $\mathcal{P}_\theta(s)$ 按名次排列，黑点为论文插图（$N_s = 2048$），灰线为精确基态。
前 100 名三者重合，差别在尾部。

**Fig. 4**（X 射线吸收谱）：八个面板都与论文的 ViT 曲线重合，均方根差（rms）≤ 0.005，没有逐面板拟合。

![Fig. 4 (a)–(h) 的结果](docs/fig4_all.png)

上排 $N_b = 5$，下排 $N_b = 39$；从左到右 cluster 的大小 $L_\mathrm{exc}$ 递增。橙虚线为我们的结果，蓝线为论文的 ViT 曲线，
灰线为论文的参考谱（上排 ED，下排 MPS）。论文曲线由图数字化得到。$L_\mathrm{exc}$ 增大时，谱逐步收敛到参考谱。

| $N_b = 5$ | (a) | (b) | (c) | (d) | $N_b = 39$ | (e) | (f) | (g) | (h) |
|---|---|---|---|---|---|---|---|---|---|
| $L_\mathrm{exc}$ | 0 | 1 | 2 | 3 | | 1 | 2 | 3 | 4 |
| rms（与论文 ViT） | 0.0021 | 0.0014 | 0.0003 | 0.0030 | | 0.0047 | 0.0013 | 0.0014 | 0.0019 |

- 基态：$N_l = 1$、$d = 32$、$N_s = 2048$、1000 步（论文写明的设置）。能量相对误差 $N_b = 5$ 为 4.7e-5（参考值为 ED），
  $N_b = 39$ 为 4.5e-5（参考值为选态 CI 外推）。每个体系只有一个 seed 的结果；$N_b = 39$ 的 seed 0 在第 42 轮发散，图中为 seed 1。
- 谱的算法与论文式 (7) 的字面不同：按字面构造受限激发空间，得到的谱与论文 (a)–(d) 不符。这里在 cluster 内精确求解末态哈密顿量，
  去掉跨越 cluster 边界的 hopping，cluster 外冻结成常数。这个做法由论文曲线推断，论文没有写明。
- 我们的谱统一乘 1/2 后与论文比较，这个因子的来源未知。
- (e) 在主峰高度、$\omega/D \approx -4.2$ 和 $-3.6$ 到 $-2.8$ 处有小的系统性偏差，原因未明。

## 环境

Python 3.12，双精度（`jax_enable_x64`）。本机使用的版本：

| 包 | 版本 | 用途 |
|---|---|---|
| jax / jaxlib | 0.11.0 | 全部 |
| flax（`nnx`） | 0.12.8 | 网络 |
| optax | 0.2.8 | 调度、线搜索 |
| numpy / scipy | 2.4.6 / 1.18.0 | 哈密顿量、ED |
| netket | 3.22.3 | **只用于 Fig. 2(b)**（采样器、算符、SR 驱动）；Fig. 2(a) 不依赖 NetKet |

## 目录与核心文件

脚本分三个文件夹；`ground_state/` 和 `XAS/` 的脚本在开头把 `impurity/` 加进 `sys.path`，再直接 `import`。
输出写到根目录的 `logs/`、`figures/`。

**`impurity/`**：公共物理模块，与求解方法无关

| 文件 | 内容 |
|---|---|
| `hyperpara.py` | 物理参数（单轨道与两个双轨道模型）、网络结构、训练调度（全部取论文写明的值） |
| `ham_NO.py`、`NO_hf.py` | NO 表示的哈密顿量（平均场密度矩阵定义 NO，Lanczos 建链）与非零矩阵元 |
| `ham_chain.py` | 链几何的哈密顿量（Fig. 2(b)） |
| `ed_reference.py`、`golden_check.py` | 小体系 ED 基准、NO 基检验 |

**`ground_state/`**：基态（Fig. 2，以及 Fig. 4 用的双轨道基态）

| 文件 | 内容 |
|---|---|
| `main_training.py` | 主程序：子空间扩展 → 截断 → SR，逐轮记录；Fig. 2(a) 与 Fig. 4 的基态都用它训练 |
| `vit_complex.py` | 复数参数 ViT（patch 嵌入、Pre-LN、多头注意力、FFN、输出 $\sum\log\cosh$）；单独运行为自检 |
| `config.py` | 初始子空间、构型到图片的编码 |
| `sr_jvp.py` | 局部能量、力、QGT（JVP 实现）与 SR 求解，λ / lr 调度 |
| `diag_split.py` | 误差分解诊断（被主程序调用）；单独运行为自检 |
| `vmc_chain.py` | Fig. 2(b)：NetKet 采样 + 我们的 ViT |
| `plot_fig2a.py`、`plot_fig2b.py` | 画 Fig. 2(a)、2(b) |
| `check_precision.py` | 双精度检查 |

**`XAS/`**：X 射线吸收谱（Fig. 4）

| 文件 | 内容 |
|---|---|
| `xas_ed.py` | 小体系（$N_b = 5$）的 ED 基态与完整空间的谱，作为基准 |
| `xas_restricted.py` | 按论文式 (7) 字面构造受限激发空间的谱（ED 基态）；与论文 (a)–(d) 不符，保留作对照 |
| `xas_cluster.py` | 现在采用的算法：cluster 内精确求解、外面冻结（ED 基态，$N_b = 5$） |
| `xas_from_state.py` | 同一算法，只需要子空间 $S$ 上的构型和振幅；单独运行为 $N_s$ 截断测试 |
| `xas_vit.py` | 由 ViT 基态算 $N_b = 5$ 的谱，(a)–(d) |
| `xas_nb39.py` | 由 ViT 基态算 $N_b = 39$ 的谱，(e)–(h)；大扇区不存矩阵 |
| `plot_fig4.py` | 用已算好的谱画 (a)–(h) 总图 |

`ground_state/` 的其余脚本是排查过程中的离线诊断（QGT 谱、对称性、可达性、监督拟合等），不参与训练。
`调试日志.md` 记录了每一项改动与实验的结果。

## 运行

所有命令在仓库根目录执行。**不加任何开关即论文写明的设置**；命令行里 `key=value` 形式的开关都是排查用的，默认关闭。

**Fig. 2(a)**（参数依次为 seed、步数、$N_s$）：

```bash
python ground_state/main_training.py 0 1000 256
python ground_state/main_training.py 1 1000 512
python ground_state/main_training.py 0 1000 1024
```

- 输出 `logs/train_NS{Ns}_seed{seed}_{commit}.log / .npz`（同名已存在时加时间戳，不覆盖）。
- `python ground_state/plot_fig2a.py` 画图。叠加论文曲线时会从根目录的论文 PDF（`2408.13050v1主论文.pdf`）提取矢量曲线；找不到 PDF 时自动退回到只画论文末值。

**Fig. 2(b)**：

```bash
python ground_state/vmc_chain.py 0 1000 1024 hop=-1
```

- `hop=-1` 把全部跃迁取负（等价于规范变换 $c_i \to (-1)^i c_i$，谱不变）；只是让第 0 轮的随机网络落在论文图框内，详见文件头。
- 输出 `logs/vmc_NS{Ns}_seed{seed}_{commit}*.log / .npz`；`python ground_state/plot_fig2b.py` 画图。

**Fig. 4**（先训练双轨道基态，再算谱，最后画图）：

```bash
python ground_state/main_training.py 0 1000 2048 model=xas2nb5
python ground_state/main_training.py 1 1000 2048 model=xas2nb39
python XAS/xas_ed.py
python XAS/xas_cluster.py
python XAS/xas_vit.py
python XAS/xas_nb39.py
python XAS/plot_fig4.py
```

- 两次训练在 4 GB 显存的笔记本显卡上分别约 5 小时和 8 小时；`xas_nb39.py` 约 45 分钟，几乎全花在 $L_\mathrm{exc} = 4$（最大扇区 1.47e8 维，不存矩阵）。
- `xas_ed.py`、`xas_cluster.py` 提供 `xas_vit.py` 要用的 ED 基态和对照谱。`xas_ed.py` 输出 `figures/xas_ed_Nb5.npz`，而后面的脚本读旧文件名 `xas_ed_Nb6.npz`，需要先复制一份改名。
- 与论文比较需要数字化曲线 `figures/paper_fig4_digitized.npz`，它没有随仓库提供。

**自检**：`python ground_state/vit_complex.py`、`python ground_state/diag_split.py`、`python impurity/golden_check.py`。

## 读数约定

- $\mathrm{rel} = |E - E_{\mathrm{REF}}| / |E_{\mathrm{REF}}|$，$E_{\mathrm{REF}} = -25.761016092729$（单轨道 $N_b = 39$，DMRG，单独计算）。
  双轨道的参考值：$N_b = 5$ 为 $-8.6387976877$（ED）；$N_b = 39$ 为 $-51.88506$（选态 CI 外推，单独计算，不确定度约 1e-5）。
- log 中的 `E` 是论文 Eq. (S7) 的估计量：外层对截断后的子空间 $S$ 求和（按 $|\psi|^2$ 在 $S$ 内归一化），
  局部能量含 $S$ 外的邻居构型。
