"""
calib.py —— 作者初始化下的前向体检(只前向、不训练、不调任何参数)

目的:
    vit_complex.py 已换成作者给出的初始化(线性层 normal(0.01),注意力 xavier_uniform,
    见其文件头第 7 条),不再有 INIT_SCALE 可扫。训练前只需确认:在这个固定的初始化下,
    第 0 轮的网络输出是否健康、数值是否安全。对几个种子各做一次前向,逐项报告。

前向的构型批次按主训练一轮的流程构造(体检的是**未经预训练**的随机初始化网络):
    S0 = ini_config()(活性窗口 top-NS,见 config.py)  →  扩展 Se = S0 ∪ N(S0)  →  前向
    →  按 |ψ|² 截断 top-NS 得 S1  →  补邻(S1 中新构型的、不在 Se 里的邻居)  →  在 S1 上算 E_loc 与能量。
    注意:main_training.py 现在先预训练(pre_training.py)再正式训练,所以这里的 E₀ / rel₀
    不再等于正式训练 iter 0 的读数;它反映的是预训练开始前网络的状态(子空间大小取 train.NS)。

报告的量(每个种子一行):
    spread       = max(Re logψ) − min(Re logψ),在 Se 上取。初始概率分布的动态范围:
                   太小 → 近均匀、截断几乎随机;太大 → 单峰化、E_loc 被指数放大。
                   经验参考(旧初始化,日志第 23 项及第 5 节):INIT_SCALE 0.5 时 2.87,
                   训练中的工作区约 6.7~13.3;只作参考,不作判据。
    max|Im logψ| = 相位幅度(Se 上)。
    max|z|@GELU  = 全纯 GELU 收到的最大输入模长。复数 erf 的 Taylor 级数(N=30)
                   在 |z| ≳ 4 时失效(见 vit_complex._erf_complex),**超过 4 即不可用**。
    pmax         = Se 上归一化概率的最大值(与主训练 iter 行的 pmax 同义)。
    N_eff        = 1/Σ_{s∈S1} p(s)²,p 在 S1 上归一化(与 [SR] 行的 N_eff 同义)。
                   接近 NS 说明分布均匀;接近 1 说明单峰(危险)。
    保留         = |S0 ∩ S1|:第 0 轮截断后留下的 S0 构型数。
    E₀, rel₀     = 第 0 轮能量 Re Σ_{s∈S1} p(s) E_loc(s) 及 |E₀ − E_REF|/|E_REF|。
                   论文 Fig. 2(a) 起点 rel₀ ≈ 0.2;rel₀ 只是"初始排序质量"的粗代理,
                   历史上它不预测最终精度,仅作记录。
    finite       = Se 与补邻构型的 logψ 是否全部有限。

    LN1 输入尺度 = LN1 输入每个 token 的 √mean|y − μ|²(在 Se 上取中位数)。LN 对输入整体缩放不变,
                   所以 embed、pos 的 QGT 刚度 ∝ 1/(这个尺度)²(交接文档 53- 第 7.7 节);同时打印 √ε 作比较。
    块刚度       = 第 0 轮(S1、p 与上面相同)各参数块的平均刚度 tr(S_b)/n_b = Σ_{k∈b} S_kk / n_b,
                   S = O_flatᵀ O_flat 与 sr_jvp 同一套定义(第 50 项的量,那里在第 300 轮快照上算)。
                   只在命令行给出 blocks=1 时计算(要对 S1 求雅可比)。

运行方式:
    python calib.py            种子 0、1、2(VS Code 点运行即此)
    python calib.py 5 6        指定种子
    python calib.py 0 1 2 ns=1024 blocks=1 embed=lecun
                               key=value:ns = 子空间大小(默认 hyperpara 的 train.NS);blocks=1 打印第 0 轮块刚度;
                               其余键(embed / ff / pos / ln / final_ln / pos_spin)为初始化 / 归一化读法覆盖
                               (第 56、65、66 项,见 vit_complex.py)
"""

import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)          # 与训练脚本一致:全局 float64
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
from flax import nnx

import os, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
import vit_complex                                  # 注意:下面会 monkeypatch 它的 GELU
from hyperpara import net, train, physics, Np, NL
from config import ini_config, encode_NO
from ham_NO import get_conn
from sr_jvp import compute_eloc

E_REF = -25.761016092729        # 与 main_training.py 一致(Nb = 39,DMRG)
# key=value 参数:先取出本脚本自己的 ns、blocks,其余交给 vit_complex 作读法覆盖(第 56 项)
_pos_argv, _over = vit_complex.parse_init_overrides(sys.argv[1:])
NS = int(_over.pop("ns", train.NS))
DO_BLOCKS = int(_over.pop("blocks", 0)) != 0
INIT_CFG = vit_complex.set_init_cfg(**_over)
SEEDS = [int(a) for a in _pos_argv] if _pos_argv else [0, 1, 2]
GELU_LIMIT = 4.0                # erf 级数的安全上限(GELU 输入 |z|)

# --------------------------------------------------------------------
# 第 1 步:构造与主训练第 0 轮相同的构型批次(与种子无关,只做一次)
# --------------------------------------------------------------------
S0 = ini_config(NS)
Se_set = set(S0)
for s in S0:
    Se_set.update(get_conn(s))
Se_list = sorted(Se_set)                            # 与主循环相同的排序 → 相同的下标
Se_idx = {v: i for i, v in enumerate(Se_list)}
x_se = jnp.asarray(encode_NO(Se_list))              # (N_se, Np, NL) 0/1 图片
N_se = len(Se_list)
print(f"NS={NS}, |S0|={len(S0)}, |Se|={N_se}, 网络 d={net.d}, h={net.h}, Nl={net.Nl}")
print(f"初始化读法:{INIT_CFG}" + ("(默认)" if not _over else f"(覆盖 {_over},文件名后缀 {vit_complex.init_cfg_tag()!r})"))

# --------------------------------------------------------------------
# 第 2 步:给 holomorphic_gelu 装"探针",记录每次调用收到的 max|z|
#   这里直接调用 model(x),没有 jax.jit 包裹,每层立即执行,探针能拿到真实数值;
#   ComplexTransformerBlock 通过模块级名字查找 holomorphic_gelu,替换后即被调用。
#   探针只读不改,前向结果与训练时的 jit 前向相同。
# --------------------------------------------------------------------
_orig_gelu = vit_complex.holomorphic_gelu
_zmax = []


def _tracked_gelu(z):
    _zmax.append(float(jnp.max(jnp.abs(z))))
    return _orig_gelu(z)


vit_complex.holomorphic_gelu = _tracked_gelu


_B = physics.Nb + 1                 # 每个自旋块的位数


def _P_s(v):
    """自旋翻转:低 B 位(σ=0 块)与高 B 位(σ=1 块)互换(与 sym_check.P_s 相同)。"""
    return ((v & ((1 << _B) - 1)) << _B) | (v >> _B)


# --------------------------------------------------------------------
# 第 3 步:对一个种子重现主训练第 0 轮的 (1)~(6) 步并统计
# --------------------------------------------------------------------
def checkup(seed):
    _zmax.clear()
    model = vit_complex.ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL,
                               rngs=nnx.Rngs(seed))      # 与 main_training.py 相同的构造

    # (2.5) LN1 输入尺度:y = embed(x) + pos,每个 token 的 √mean|y − μ|²(与 ComplexLayerNorm 的方差同定义)
    pos0 = model.pos_embed_re[...] + 1j * model.pos_embed_im[...]
    if model.pos_spin:                                   # 第 66 项:↑↓ 共用时 (2, d) 展开成 (4, d)
        pos0 = jnp.concatenate([pos0, pos0], axis=0)
    y0 = model.embed(x_se) + pos0
    yc = y0 - jnp.mean(y0, axis=-1, keepdims=True)
    ln1_scale = float(np.median(np.sqrt(np.asarray(jnp.mean(jnp.abs(yc) ** 2, axis=-1)))))

    # (3) 前向 + 按实部平移(整体重标度,不改概率与振幅比)
    lp_raw = np.asarray(model(x_se))                     # (N_se,) 复数 logψ
    finite = bool(np.all(np.isfinite(lp_raw)))
    spread = float(np.ptp(lp_raw.real))
    max_im = float(np.abs(lp_raw.imag).max())
    shift_c = lp_raw.real.max()
    lp_se = lp_raw - shift_c

    # (4) 截断:Se 中 |ψ|² 最大的 NS 个 → S1
    prob = np.exp(2.0 * lp_se.real)
    prob /= prob.sum()
    top_idx = np.argsort(-prob)[:NS]
    S1 = [Se_list[i] for i in top_idx]

    # (4.5) 自旋翻转对称(第 66 项):P_s 在图片上是 token 行置换 (0,1) ↔ (2,3)
    #   asym = Se 上 max|logψ(P_s s) − logψ(s)|(精确基态为 0;pos_spin=1 时应到机器精度)
    #   缺伴 = S1 中自旋伙伴 P_s(s) 不在 S1 的构型数(不计 P_s(s) = s;与 sym_check.py 同口径)
    lp_flip = np.asarray(model(x_se[:, jnp.array([2, 3, 0, 1]), :]))
    asym = float(np.max(np.abs(lp_flip - lp_raw)))
    S1_set = set(S1)
    n_unpaired = sum(1 for v in S1 if _P_s(v) != v and _P_s(v) not in S1_set)
    pmax = float(prob[top_idx[0]])
    kept = len(set(S0) & set(S1))

    # (5) 补邻:S1 中新构型的邻居若不在 Se 中,补算其振幅(共用同一平移常数 shift_c)
    extra_set = set()
    for s in set(S1) - set(S0):
        extra_set.update(get_conn(s))
    extra_list = sorted(extra_set - Se_set)
    if extra_list:
        lp_e = np.asarray(model(jnp.asarray(encode_NO(extra_list)))) - shift_c
        finite = finite and bool(np.all(np.isfinite(lp_e)))
        lp_all = np.concatenate([lp_se, lp_e])
    else:
        lp_all = lp_se
    idx_all = dict(Se_idx)
    for k, v in enumerate(extra_list):
        idx_all[v] = N_se + k

    # (6) S1 上的能量:p 在 S1 上归一化,E_loc 对 s 的全部邻居求和(与 sr_update 同源)
    p = np.exp(2.0 * lp_all[top_idx].real)
    p /= p.sum()
    E0 = float(np.real(np.sum(p * compute_eloc(S1, idx_all, lp_all))))
    rel0 = abs(E0 - E_REF) / abs(E_REF)
    n_eff = float(1.0 / np.sum(p ** 2))
    max_z = max(_zmax) if _zmax else float("nan")

    # (7) 可选:第 0 轮块刚度 tr(S_b)/n_b(O_flat 的构造与 sr_jvp 第 3–4 步、qgt_spectrum.analyze 相同)
    stiff = None
    if DO_BLOCKS:
        from sr_jvp import SrOps
        from qgt_spectrum import param_blocks
        # 雅可比在 jax.jit 里求:探针里的 float(...) 不能作用于 jit 追踪中的抽象值,先换回原 GELU
        vit_complex.holomorphic_gelu = _orig_gelu
        ops = SrOps(model)
        O = np.asarray(ops.o_batch(ops.params_vec, jnp.asarray(encode_NO(S1))))   # (NS, 2, P)
        vit_complex.holomorphic_gelu = _tracked_gelu
        mu = np.tensordot(p, O, axes=([0], [0]))
        O_flat = ((O - mu[None]) * np.sqrt(p)[:, None, None]).transpose(1, 0, 2).reshape(2 * NS, -1)
        Skk = np.sum(O_flat ** 2, axis=0)                # S 的对角元
        stiff = {b: float(np.mean(Skk[idx])) for b, idx in param_blocks(model).items()}

    return dict(seed=seed, spread=spread, max_im=max_im, max_z=max_z, pmax=pmax,
                n_eff=n_eff, kept=kept, n_extra=len(extra_list), E0=E0, rel0=rel0,
                finite=finite, ln1_scale=ln1_scale, stiff=stiff, asym=asym, n_unpaired=n_unpaired)


print(f"\n{'seed':>4}  {'spread':>8}  {'max|Im logψ|':>12}  {'max|z|@GELU':>11}  "
      f"{'pmax':>9}  {'N_eff':>7}  {'保留':>7}  {'补邻':>5}  {'E0':>15}  {'rel0':>9}  {'LN1输入':>8}  finite")
results = []
for seed in SEEDS:
    r = checkup(seed)
    results.append(r)
    print(f"{r['seed']:4d}  {r['spread']:8.3f}  {r['max_im']:12.3f}  {r['max_z']:11.3f}  "
          f"{r['pmax']:9.3e}  {r['n_eff']:7.1f}  {r['kept']:3d}/{NS:<3d}  {r['n_extra']:5d}  "
          f"{r['E0']:15.10f}  {r['rel0']:9.3e}  {r['ln1_scale']:8.2e}  {r['finite']}")

# --------------------------------------------------------------------
# 第 4 步:安全性判定(只有数值安全是硬判据;spread / rel0 只作参考)
# --------------------------------------------------------------------
print()
bad = False
for r in results:
    if not r["finite"]:
        print(f"⚠ seed {r['seed']}: logψ 出现 inf/nan")
        bad = True
    if not r["max_z"] < GELU_LIMIT:
        print(f"⚠ seed {r['seed']}: GELU 输入 max|z| = {r['max_z']:.3f} ≥ {GELU_LIMIT},erf 级数不可信")
        bad = True
if not bad:
    print(f"✓ 所有种子 logψ 有限,GELU 输入 max|z| < {GELU_LIMIT}(erf 级数安全)")
print("自旋翻转(第 66 项):" + ";".join(
    f"seed {r['seed']} max|logψ(P_s s) − logψ(s)| = {r['asym']:.1e}、S1 缺伴 {r['n_unpaired']}" for r in results))
_eps = 1e-6 if INIT_CFG["ln"] == "flax" else 1e-5
_scales = ", ".join(f"{r['ln1_scale']:.2e}" for r in results)
print(f"LN1 输入尺度中位数(各种子):{_scales};√ε = {np.sqrt(_eps):.1e}(尺度接近 √ε 时 LN 不再严格缩放不变)")
if DO_BLOCKS:
    names = list(results[0]["stiff"].keys())
    print("\n第 0 轮块刚度 tr(S_b)/n_b(各种子;第 50 项第 300 轮基线:embed/b 3.0e3、pos 8.4e2、embed/W 1.5e2、"
          "注意力 W 约 1、FF W 约 1e-3、LN2 约 6e-6)")
    print(f"{'块':24s}" + "".join(f"{'seed ' + str(r['seed']):>12s}" for r in results))
    for b in names:
        print(f"{b:24s}" + "".join(f"{r['stiff'][b]:12.3e}" for r in results))

# --------------------------------------------------------------------
# 附:ComplexDense 实部/虚部拆分存储 与 直接复数矩阵乘法 的等价性检查
#   用 xavier 初始化(权重不过小,检查才有意义);偏置为零,同样参与比较
# --------------------------------------------------------------------
din, dout = 8, 6
layer = vit_complex.ComplexDense(din, dout, kernel_init=vit_complex.ATTN_INIT, rngs=nnx.Rngs(0))
W = layer.W_re[...] + 1j * layer.W_im[...]
b = layer.b_re[...] + 1j * layer.b_im[...]
xc = jax.random.normal(jax.random.PRNGKey(1), (5, din)) \
   + 1j * jax.random.normal(jax.random.PRNGKey(2), (5, din))
err = float(np.max(np.abs(np.asarray(layer(xc)) - np.asarray(xc @ W + b))))
print(f"ComplexDense 拆分存储 vs 复数矩阵乘法:最大差 {err:.1e}(期望 0)")
