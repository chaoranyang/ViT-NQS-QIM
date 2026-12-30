"""
vit_complex.py —— 复数版 ViT 神经量子态前向传播

    输入图片 x (M, Np, NL)  实 0/1 构型图片
      → 复数线性嵌入Embedding, 每个 patch(长度 NL 的 0/1 向量)经线性投影映射到 d 维
      → + 复数位置编码Positional encoding，加上可学习的位置编码向量PE (Np, d)
      → Nl 层复数 Transformer 块(多头注意力 + FFN,每块的Pre-LayerNorm,跳连接skip connection)
      → log[cosh(·)] 复数非线性
    输出: 对最后一层 (M, Np, d) 复数表示的每个元素施加 log[cosh(·)],再对 patch 与特征两维求和
          → log ψ(s)   (M,) 复数(未归一化,训练脚本里需手动归一化)

关键设计决策:
    1. 【复数参数的存储】所有可训练参数是复数,但以"实部/虚部两个实数数组"nnx.Param 存储,前向时组装成复数(W = W_re + 1j*W_im)。
       原因:整条前向并非全纯——破坏全纯性的是复数 LayerNorm 的 |·|² 方差;去均值、
       复数 softmax(默认写法,含 max Re 平移)、log_cosh 的符号分支都不破坏全纯性;JAX 对"实数 → 复数"的函数只按实数意义求导,
       直接把复数参数交给优化器会得到共轭 Wirtinger 梯度,而不是实数偏导。
       实数存储后,梯度是普通实数偏导,S 矩阵、CG 全在实数域,干净可靠。
    
    2. 【softmax】注意力分数保持复数,不取实部。分母怎么归一化论文没有写,默认写法是我们的读法:
           s_ij = (q_i · k_j)/√d_k                (复数)
           α_ij = exp(s_ij) / Σ_j' exp(s_ij')     (复数权重)
           A_i  = Σ_j α_ij v_j                    (复数)
       权重的模决定"关注多少",相位决定"如何相干叠加",注意力因此能表达干涉效应。
       数值稳定只平移实部: s ← s − max_j(Re s_ij),等价于给该行所有 exp 同乘一个正实常数
       e^{-c},分子分母同步缩放,α 及其相位完全不变;不能减去复数,否则会改变相位。
       默认写法的分母是复数求和,各项相位相反时会相消到接近 0,权重的模没有上限,训练可能因此发散;
       开关 softmax=abs 把分母换成恒正的 Σ|exp(s)|(见"读法开关",第 112 项)。

    3. 【复数 LayerNorm】分母用"模平方平均"(正实数),除法不改变相位;
       复数 γ 恢复尺度与相位。输出仍是复数,不会被"压平"成实数。

    4. 【GELU】全纯 GELU: 直接作用于复数,沿复平面解析延拓
           gelu(z) = z·Φ(z),  Φ(z) = (1 + erf(z/√2))/2,  ∂gelu/∂z̄ = 0
       不再像 reim 版那样把实部、虚部分开各过一次 GELU(那是非全纯映射)。
       JAX 的 lax.erf 不支持复数,故用 erf 的 Taylor 级数手写 _erf_complex(N=30);
       该级数是交错级数,|z| 大时中间项先增大再衰减,抵消损失和 N=30 的截断误差都急剧上升,
       因此要求 GELU 输入 |z| ≲ 4(erf 自变量为 z/√2)。LayerNorm 与 GELU 之间隔着 ff1,
       只能间接限制幅度,实际幅度由 calib.py 的 max|z|@GELU 监控。

    5. 【logcosh】用 NetKet 的分支选择公式(全纯、单值、不溢出):
       按 Re(z) 符号把 z 翻到 Re≥0 扇区,再用 z + log1p(exp(-2z)) - log2。

    6. 【输出头】最简读出:log_cosh 之前不做 patch 池化、不做输出 LayerNorm、不用双支路混合,
       也没有任何额外可学习参数;直接把最后一层的 (Np, d) 复数表示逐元素过 log[cosh],
       再对 patch 与特征feature两维求和,共 Np×d 个 log_cosh 项(而不是 Np×NL 个)。
       每个 log_cosh 项只作用于一个标量 y[p,f];patch 之间、特征之间的混合全部在 Transformer 块内完成。
       第 65 项起可用 final_ln = 1 在 log_cosh 前加一层收尾 LayerNorm(默认关闭,见"读法开关")。

    7. 【初始化】按作者配置(2026-11-13 确认 Q/K/V 合并与偏置为零):
           线性层(嵌入 embed、FFN 的 ff1/ff2): jax.nn.initializers.normal(stddev=0.01)
           注意力的 Q/K/V 投影与输出投影 WO:   nn.initializers.xavier_uniform()
       两者都直接在复数 dtype 上调用库函数生成复数矩阵,再拆成实部/虚部存储(第 1 条),
       因此复数统计与 Flax 复数参数完全一致:
           normal(0.01):   实部、虚部各为 N(0, 0.01²/2),E|W|² = 0.01² = 1e-4
           xavier_uniform: 在复平面圆盘内均匀分布,E|W|² = 2/(fan_in+fan_out)
                           Q/K/V 合成一个 (d, 3d) 矩阵 WQKV 一起初始化(作者确认):
                               E|W|² = 2/(d + 3d) = 1/(2d)(d=32 时 1/64)
                           输出投影 WO 单独为 (d, d):E|W|² = 2/(d + d) = 1/d(d=32 时 1/32)
       已确认:偏置全部置零。
       仍按推测实现的部分:
           - WQKV 按普通的二维 (d, 3d) 矩阵计算 fan(相当于 Flax 的 Dense(3d));
             若作者用多维 kernel 的 DenseGeneral,fan 的算法不同,方差也会不同;
           - 位置编码保持原实现:实部、虚部各 N(0, 0.02²/2);
           - LayerNorm 的 γ = 1、β = 0(Flax 默认)。
       第 56 项读法扫描:上面"linear layer"的范围、位置编码初值、LayerNorm 写法可由 INIT_CFG 切换
       (set_init_cfg / 命令行 key=value,见下方"初始化 / 归一化读法开关"),默认值即本条所述现状。
"""

import jax
import jax.numpy as jnp
from flax import nnx
# ====================================================================
# 权重初始化器(作者配置 2026-11-11,见文件头第 7 条)
#   jax.nn.initializers 与 flax 的 nn.initializers 是同一组函数。
# ====================================================================
LINEAR_INIT = jax.nn.initializers.normal(stddev=0.01)   # embed、ff1、ff2:E|W|² = 1e-4
ATTN_INIT = jax.nn.initializers.xavier_uniform()        # WQKV、WO:E|W|² = 2/(fan_in+fan_out)
# Flax nn.Dense 不写 kernel_init 时的默认值:variance_scaling(1, "fan_in", "truncated_normal"),
# 复数 dtype 下 E|W|² = 1/fan_in(JAX 对截断正态做了方差校正)。读法扫描 E1 / F1 用。
LECUN_INIT = jax.nn.initializers.lecun_normal()


# ====================================================================
# 初始化 / 归一化读法开关(第 56 项读法扫描,交接文档 53- 第 7.7、7.8 节)
# ====================================================================
# 作者邮件只写了"linear layer 用 normal(0.01),qkv 和 projection 用 xavier_uniform";
# "linear layer"指 embed、FFN 还是两者,位置编码初值,LayerNorm 写法都没有依据。
# 这些开关在**构造模型时**读取,所以必须在 ViTNQS(...) 之前用 set_init_cfg 设置。
# 默认值 = 第 33–55 项一直在用的现状,不设置时行为与之前逐位相同。
#   embed : "normal0.01"(现状) | "lecun"(Flax Dense 默认)    —— 嵌入层权重
#   ff    : "normal0.01"(现状) | "lecun"                       —— FFN 两层权重
#   pos   : 位置编码每个复数分量的标准差,E|pos|² = pos²(现状 0.02;0 = 零初始化)
#   ln    : "complex"(现状:复数 γ/β,ε = 1e-5) | "flax"(Flax nn.LayerNorm 默认:实数 γ/β,ε = 1e-6)
#   final_ln : 0(现状:最后一块之后直接 log_cosh) | 1(最后一块之后、log_cosh 之前再加一层 LayerNorm,
#              即 Pre-LN Transformer 的标准收尾 LN;写法、ε 跟随 ln 开关;第 65 项,交接文档 64- 第 9 节)
#   pos_spin : 0(现状:4 个 token 各有独立位置编码) | 1(↑↓ 共用:只有"电子行 / 空穴行"两个向量,
#              展开成 [p_e, p_h, p_e, p_h];网络从结构上精确满足自旋翻转对称 ψ(P_s s) = ψ(s);
#              第 66 项,交接文档 66- 第 2.5 节)
#   ln = "reim"  : L2,实部、虚部各自减均值、各自除以标准差,各一套实数 γ(初值 1)、β(初值 0),ε = 1e-5
#                  (complexPyTorch 的 "naive" 复数归一化;第 68 项,交接文档 66- 第 6.6 节)
#   ln = "reimh" : 同 reim,但 γ 初值 1/√2:Re、Im 各自单位方差时 E|out|² = 2,乘 1/√2 后回到 1,
#                  与 L0 / L3 的输出尺度一致(第 68 项:γ = 1 的第 0 级初始分布塌缩,见交接文档)
#   ln = "white" : L3,Trabelsi et al. "Deep Complex Networks" 的 2×2 白化:用 (Re, Im) 的 2×2 协方差 V
#                  做 V^{-1/2},再乘每个特征一个 2×2 实对称 Γ(初值 γ_rr = γ_ii = 1/√2, γ_ri = 0)加复数 β,
#                  ε = 1e-5 加在 V 的对角(第 69 项)
#   ln = "reonly": 只归一化实部(第 74 项,最后的绝望讨论.md 第 2.8 节提议 2):
#                  ŷ = (Re y − μ_r)/√(σ_r² + ε)·γ + β + i·Im y,虚部不减均值、不缩放、原样通过;
#                  γ、β 与 complex 相同(复数,初值 1、0,创建顺序相同 ⇒ θ 向量布局与默认一致),ε = 1e-5
#   ln_eps : 0(现状:ε 跟随 ln 写法,complex 为 1e-5) | 正数 = 所有 LayerNorm 的 ε 改成该值,γ/β 写法不变
#            (第 99 项:Flax nn.LayerNorm 默认 ε = 1e-6 的单变量检验;规格对照 E 节"LN ε = 1e-6,γ/β 仍为复数")
#   attn_bias : 0(现状) | 1(每个注意力头一个可学习的复数偏置矩阵 B (h, Np, Np),零初始化,
#               加在 softmax 之前的分数上:s_ij → s_ij + B_ij。论文没有这一项,属于我们的偏离;
#               第 70 项,交接文档 66- 第 6.2 节)
#   softmax : "complex"(现状:α = e^s / Σe^s) | "abs"(α = e^s / Σ|e^s| = softmax(Re s)·e^{i Im s})
#             论文只画了 softmax,没有写复数分数怎么归一化,两种都是我们的读法(第 112 项)。
#             数值作用:complex 的分母会相消到接近 0,|α| 无上限;abs 的分母恒正,|α| ≤ 1,相位(干涉)保留。
#             两者只差每个 (头, query) 的一个复数倍数 Σe^s / Σ|e^s|。参数与初始化完全相同。
INIT_CFG_DEFAULT = {"embed": "normal0.01", "ff": "normal0.01", "pos": 0.02, "ln": "complex", "final_ln": 0,
                    "pos_spin": 0, "attn_bias": 0, "ln_eps": 0.0, "softmax": "complex"}
INIT_CFG = dict(INIT_CFG_DEFAULT)
_KERNEL_INITS = {"normal0.01": LINEAR_INIT, "lecun": LECUN_INIT}
_LN_MODES = ("complex", "flax", "reim", "reimh", "white", "reonly")
_SOFTMAX_MODES = ("complex", "abs")


def set_init_cfg(**kw):
    """设置读法开关(只接受 INIT_CFG_DEFAULT 里的键;值做合法性检查)。返回当前完整配置的副本。"""
    for key, val in kw.items():
        assert key in INIT_CFG_DEFAULT, f"未知的初始化开关 {key!r},可选 {list(INIT_CFG_DEFAULT)}"
        if key in ("embed", "ff"):
            assert val in _KERNEL_INITS, f"{key} 只能是 {list(_KERNEL_INITS)},收到 {val!r}"
        elif key == "pos":
            val = float(val)
            assert val >= 0.0, f"pos 是标准差,不能为负,收到 {val}"
        elif key == "ln":
            assert val in _LN_MODES, f"ln 只能是 {_LN_MODES},收到 {val!r}"
        elif key == "final_ln":
            val = int(val)                      # 命令行传进来是字符串 "0" / "1"
            assert val in (0, 1), f"final_ln 只能是 0 或 1,收到 {val}"
        elif key == "pos_spin":
            val = int(val)                      # 命令行传进来是字符串 "0" / "1"
            assert val in (0, 1), f"pos_spin 只能是 0 或 1,收到 {val}"
        elif key == "attn_bias":
            val = int(val)
            assert val in (0, 1), f"attn_bias 只能是 0 或 1,收到 {val}"
        elif key == "ln_eps":
            val = float(val)                    # 0 = 跟随 ln 写法的默认 ε
            assert val >= 0.0, f"ln_eps 不能为负,收到 {val}"
        elif key == "softmax":
            assert val in _SOFTMAX_MODES, f"softmax 只能是 {_SOFTMAX_MODES},收到 {val!r}"
        INIT_CFG[key] = val
    return dict(INIT_CFG)


def reset_init_cfg():
    """恢复默认(同一进程里依次构造不同读法的模型时用,如 calib.py)。"""
    INIT_CFG.clear()
    INIT_CFG.update(INIT_CFG_DEFAULT)


def parse_init_overrides(argv):
    """把命令行里形如 key=value 的参数挑出来,其余按原顺序作为位置参数返回。

    例:["0", "301", "1024", "embed=lecun", "pos=0.45"] → (["0", "301", "1024"], {"embed": "lecun", "pos": "0.45"})
    这样各脚本已有的位置参数不受影响,初始化覆盖可以写在任意位置。
    """
    pos_args, over = [], {}
    for a in argv:
        if "=" in a and not a.startswith("-") and "/" not in a.split("=")[0]:
            key, val = a.split("=", 1)
            over[key] = val
        else:
            pos_args.append(a)
    return pos_args, over


def init_cfg_tag(cfg=None):
    """非默认项的文件名后缀,如 "-iEmbLecun-iPos0.45";全为默认时为空串(文件名与之前一致)。"""
    cfg = INIT_CFG if cfg is None else cfg
    tag = ""
    if cfg["embed"] != INIT_CFG_DEFAULT["embed"]:
        tag += "-iEmb" + cfg["embed"].capitalize()
    if cfg["ff"] != INIT_CFG_DEFAULT["ff"]:
        tag += "-iFf" + cfg["ff"].capitalize()
    if float(cfg["pos"]) != INIT_CFG_DEFAULT["pos"]:
        tag += f"-iPos{float(cfg['pos']):g}"
    if cfg["ln"] != INIT_CFG_DEFAULT["ln"]:
        tag += "-iLn" + cfg["ln"].capitalize()
    if int(cfg["final_ln"]) != INIT_CFG_DEFAULT["final_ln"]:
        tag += "-iFinLn"
    if int(cfg["pos_spin"]) != INIT_CFG_DEFAULT["pos_spin"]:
        tag += "-iPosSpin"
    if int(cfg["attn_bias"]) != INIT_CFG_DEFAULT["attn_bias"]:
        tag += "-iAttnB"
    if float(cfg.get("ln_eps", 0.0)) != INIT_CFG_DEFAULT["ln_eps"]:
        tag += f"-iLnEps{float(cfg['ln_eps']):g}"
    if cfg.get("softmax", "complex") != INIT_CFG_DEFAULT["softmax"]:
        tag += "-iSmax" + cfg["softmax"].capitalize()
    return tag


def init_cfg_to_str(cfg=None):
    """存进 npz 的字符串形式(JSON),供续训 / qgt_spectrum 读回。"""
    import json
    cfg = INIT_CFG if cfg is None else cfg
    return json.dumps({k: cfg[k] for k in INIT_CFG_DEFAULT}, sort_keys=True)


def init_cfg_from_npz(d):
    """从结果 npz 读回读法配置;第 56 项之前的文件没有该字段,视为默认(那时只有现状一种写法)。"""
    import json
    if "init_cfg" not in d.files:
        return dict(INIT_CFG_DEFAULT)
    cfg = json.loads(str(d["init_cfg"]))
    out = dict(INIT_CFG_DEFAULT)
    out.update(cfg)
    out["pos"] = float(out["pos"])
    out["final_ln"] = int(out["final_ln"])      # 第 65 项之前的文件没有该键,取默认 0
    out["pos_spin"] = int(out["pos_spin"])      # 第 66 项之前的文件没有该键,取默认 0
    out["attn_bias"] = int(out["attn_bias"])    # 第 70 项之前的文件没有该键,取默认 0
    out["ln_eps"] = float(out["ln_eps"])        # 第 99 项之前的文件没有该键,取默认 0(ε 跟随 ln 写法)
    # softmax 开关加入之前,abs 写法是外挂脚本换上去的,只记在 sched_mode 的后缀里;不认出来会用错前向
    old = str(d["sched_mode"]) if "softmax" not in cfg and "sched_mode" in d.files else ""
    if old.endswith("_phsoft"):
        out["softmax"] = "abs"
    assert not old.endswith("_softre"), "来源用的是 softmax(Re s),正式代码没有这种写法"
    return out


def complex_init_split(init_fn, key, shape):
    """用库初始化器直接生成复数矩阵,再拆成 (实部, 虚部) 两个实数数组。

    为什么不分别给实部、虚部各调用一次实数初始化器:
        那样 E|W|² 会变成实数情形的 2 倍(实部、虚部各贡献一份完整方差),
        与作者在 Flax 里用复数参数时的统计不一致。直接在复数 dtype 上调用,
        JAX 会把方差平分给实部和虚部,E|W|² 与实数情形的 E W² 相同。
    复数精度跟随 x64 开关:训练时(x64 开)为 complex128,本文件单独自检时为 complex64。
    """
    cdtype = jax.dtypes.canonicalize_dtype(jnp.complex128)
    W = init_fn(key, shape, cdtype)
    return jnp.real(W), jnp.imag(W)


# ====================================================================
# 基础模块 1:复数线性层 ComplexDense
# ====================================================================
class ComplexDense(nnx.Module):
    """
    复数线性层:y = x @ W + b。

    参数(实数存储):
        W_re, W_im : (din, dout) 权重实部/虚部
        b_re, b_im : (dout,)     偏置实部/虚部

    初始化:
        W 由 kernel_init 在复数 dtype 上生成后拆分(见 complex_init_split);
        调用方选择 LINEAR_INIT(线性层)或 ATTN_INIT(注意力投影)。
        b 全部置零(Flax 默认;作者未说明,属推测)。
    每层只消耗 1 个随机 key(旧版 W、b 实部虚部共 4 个),
    所以同一 SEED 下的参数抽签与旧版不同,新旧结果不能逐位对比。
    """
    def __init__(self, din, dout, *, kernel_init, rngs: nnx.Rngs):
        W_re, W_im = complex_init_split(kernel_init, rngs.params(), (din, dout))
        self.W_re = nnx.Param(W_re)
        self.W_im = nnx.Param(W_im)
        # 偏置零初始化:dtype 与权重的实部一致(x64 下为 float64)
        self.b_re = nnx.Param(jnp.zeros((dout,), dtype=W_re.dtype))
        self.b_im = nnx.Param(jnp.zeros((dout,), dtype=W_re.dtype))

    def __call__(self, x):
        # 输入 x:(..., din),实数(首层图片)或复数(后续层)
        # 组装复数权重:实数数组 + i*实数数组 → 复数(训练时 x64 开启为 complex128;本文件单独运行自检时未开 x64,为 complex64)
        W = self.W_re + 1j * self.W_im        # (din, dout) 复数
        b = self.b_re + 1j * self.b_im        # (dout,) 复数
        # 矩阵乘:JAX 中 实数 @ 复数 自动= 复数,故不用预先把图片也转成复数。复数 @ 复数 = 复数
        return x @ W + b                      # (..., dout) 复数


# ====================================================================
# 基础模块 2:复数 LayerNorm
# ====================================================================
class ComplexLayerNorm(nnx.Module):
    """
    复数 LayerNorm:

        μ   = mean(y)                     复数均值
        σ²  = mean(|y - μ|²)              实方差(模平方平均)
        ŷ   = (y - μ)/√(σ² + ε) · γ + β   除以正实数 → 相位不变

    关键:分母是正实数,不改变 y−μ 各分量的辐角;相位由复数 γ 恢复。
    所以输出仍是复数,不会被压平。
    初始化 γ = 1(实),β = 0,即仿射部分初始为恒等(归一化本身仍起作用,整层不是恒等变换)。
    """
    def __init__(self, d: int):    # ★:x64 下默认 float64
        # 写法由 INIT_CFG["ln"] 在构造时决定(第 56 项读法扫描):
        #   "complex"(现状):γ、β 为复数,ε = 1e-5;
        #   "flax":照 Flax nn.LayerNorm() 默认(param_dtype 不改时 γ、β 为实数,epsilon = 1e-6)。
        #           实数 γ 只能缩放、不能旋转相位,实数 β 只能平移实部;每层少 2d 个实参数。
        #           Flax 对复数输入的方差同样是 mean|y|² − |mean y|²,与这里的 mean|y − μ|² 数学上相同。
        self.mode = INIT_CFG["ln"]
        if self.mode in ("complex", "reonly"):
            # 创建顺序与第 56 项之前完全相同,保证旧快照的 θ 向量逐位对得上
            # (reonly 用同一套复数 γ、β,只改归一化方式,参数布局与默认逐位一致)
            self.gamma_re = nnx.Param(jnp.ones(d))     # γ 实部
            self.gamma_im = nnx.Param(jnp.zeros(d))    # γ 虚部
            self.beta_re = nnx.Param(jnp.zeros(d))     # β 实部
            self.beta_im = nnx.Param(jnp.zeros(d))     # β 虚部
            self.eps = 1e-5
        elif self.mode == "flax":
            self.gamma_re = nnx.Param(jnp.ones(d))     # γ(实数)
            self.beta_re = nnx.Param(jnp.zeros(d))     # β(实数)
            self.eps = 1e-6
        elif self.mode in ("reim", "reimh"):
            # L2:实部、虚部当成两个独立的实数 LayerNorm,参数数与 complex 相同(4d)
            g0 = 1.0 if self.mode == "reim" else 1.0 / jnp.sqrt(2.0)
            self.g_r = nnx.Param(jnp.full((d,), g0))   # 实部的 γ
            self.g_i = nnx.Param(jnp.full((d,), g0))   # 虚部的 γ
            self.b_r = nnx.Param(jnp.zeros(d))         # 实部的 β
            self.b_i = nnx.Param(jnp.zeros(d))         # 虚部的 β
            self.eps = 1e-5
        else:   # "white"
            # L3:Γ 为每个特征一个 2×2 实对称矩阵 [[γ_rr, γ_ri], [γ_ri, γ_ii]],共 3d 个;β 复数 2d 个
            # 初值 1/√2:白化后 Re、Im 各自单位方差,|ŷ|² 平均为 2,乘 1/√2 后 E|out|² = 1,与 L0 的输出尺度一致
            self.g_rr = nnx.Param(jnp.full((d,), 1.0 / jnp.sqrt(2.0)))
            self.g_ii = nnx.Param(jnp.full((d,), 1.0 / jnp.sqrt(2.0)))
            self.g_ri = nnx.Param(jnp.zeros(d))
            self.beta_re = nnx.Param(jnp.zeros(d))
            self.beta_im = nnx.Param(jnp.zeros(d))
            self.eps = 1e-5
        # 第 99 项:ln_eps > 0 时覆盖上面按写法定的 ε(γ/β 写法、参数布局不变 ⇒ θ 向量与默认逐位对得上)。
        # 作用:LN 增益 1/√(σ² + ε) 在输入方差 σ² 接近 ε 时被 ε 封顶;ε 越小,embed/pos 方向的刚度能长得越大。
        if float(INIT_CFG["ln_eps"]) > 0.0:
            self.eps = float(INIT_CFG["ln_eps"])

    def __call__(self, y):
        if self.mode in ("reim", "reimh"):
            return self._reim(y)
        if self.mode == "white":
            return self._white(y)
        if self.mode == "reonly":
            return self._reonly(y)
        # y: (M, Np, d) 复数
        mu = jnp.mean(y, axis=-1, keepdims=True)              # (M, Np, 1) 复数均值
        yc = y - mu                                            # 去均值,仍复数
        var = jnp.mean(jnp.abs(yc) ** 2, axis=-1, keepdims=True)  # (M, Np, 1) 实数方差
        yhat = yc / jnp.sqrt(var + self.eps)                  # 除以正实数:相位不变

        if self.mode == "complex":
            gamma = self.gamma_re + 1j * self.gamma_im        # (d,) 复数
            beta = self.beta_re + 1j * self.beta_im           # (d,) 复数
        else:
            gamma, beta = self.gamma_re, self.beta_re         # (d,) 实数,广播到复数 yhat 上
        return yhat * gamma + beta                            # (M, Np, d) 复数

    def _reonly(self, y):
        """第 74 项:只对实部做普通实数 LayerNorm,虚部原样通过,再乘复数 γ、加复数 β 的只作用于归一化后的实部:
            ŷ = (Re y − μ_r)/√(σ_r² + ε)·γ + β + i·Im y
        物理 / 数值作用:实部被拉到单位方差(与 L0 同档,|ŷ|² 平均约 1);虚部保持原尺度(初始约 0.02),
        所以嵌入 / 位置编码虚部的 1/σ_in 杠杆消失,输入侧一半参数的刚度降到与注意力同档。
        """
        u = y.real
        mu = jnp.mean(u, axis=-1, keepdims=True)                 # (M, Np, 1) 实部均值
        uc = u - mu
        var = jnp.mean(uc ** 2, axis=-1, keepdims=True)          # (M, Np, 1) 实部方差
        gamma = self.gamma_re + 1j * self.gamma_im               # (d,) 复数
        beta = self.beta_re + 1j * self.beta_im                  # (d,) 复数
        return uc / jnp.sqrt(var + self.eps) * gamma + beta + 1j * y.imag

    def _reim(self, y):
        """L2:Re、Im 各自做一次普通实数 LayerNorm(各自的均值、方差、γ、β),再拼回复数。

        与 L0 的区别:L0 只除一个正实数,保留每个特征的相位;这里实部、虚部被分别拉伸到单位方差,
        相位一般会改变(Re、Im 方差不同时)。
        """
        def ln_real(u, g, b):
            mu = jnp.mean(u, axis=-1, keepdims=True)             # (M, Np, 1) 实数
            uc = u - mu
            var = jnp.mean(uc ** 2, axis=-1, keepdims=True)      # (M, Np, 1) 实数
            return uc / jnp.sqrt(var + self.eps) * g + b
        return ln_real(y.real, self.g_r, self.b_r) + 1j * ln_real(y.imag, self.g_i, self.b_i)

    def _white(self, y):
        """L3:每个 token 在 d 个特征上算 (Re, Im) 的 2×2 协方差,做 V^{-1/2} 白化,再做 2×2 仿射。

            V = [[V_rr, V_ri], [V_ri, V_ii]] + ε·I,  s = √det V,  t = √(V_rr + V_ii + 2s)
            V^{-1/2} = 1/(s·t) · [[V_ii + s, −V_ri], [−V_ri, V_rr + s]]
        推导:2×2 正定矩阵的平方根 √V = (V + s·I)/t(Cayley–Hamilton);det(V + s·I) = s·t²,
        取逆即得上式。白化后 Re、Im 各自单位方差且互不相关。
        """
        mu = jnp.mean(y, axis=-1, keepdims=True)                 # (M, Np, 1) 复数均值
        yc = y - mu
        xr, xi = yc.real, yc.imag                                # (M, Np, d) 各实数
        Vrr = jnp.mean(xr * xr, axis=-1, keepdims=True) + self.eps   # (M, Np, 1)
        Vii = jnp.mean(xi * xi, axis=-1, keepdims=True) + self.eps
        Vri = jnp.mean(xr * xi, axis=-1, keepdims=True)
        s = jnp.sqrt(Vrr * Vii - Vri ** 2)                       # √det V(加 ε 后严格为正)
        t = jnp.sqrt(Vrr + Vii + 2.0 * s)
        inv = 1.0 / (s * t)
        wr = inv * ((Vii + s) * xr - Vri * xi)                   # 白化后的实部
        wi = inv * (-Vri * xr + (Vrr + s) * xi)                  # 白化后的虚部
        out_r = self.g_rr * wr + self.g_ri * wi + self.beta_re
        out_i = self.g_ri * wr + self.g_ii * wi + self.beta_im
        return out_r + 1j * out_i                                # (M, Np, d) 复数


# ====================================================================
# 基础模块 3:复数多头自注意力
# ====================================================================
class ComplexMultiHeadAttention(nnx.Module):
    """
    复数多头自注意力(论文图 1(c) 上半部分):

        [Q | K | V] = y @ WQKV                  一个 (d, 3d) 复数投影(含偏置),输出按列三等分
        s_ij = (q_i · k_j)/√dk                  复数分数:不取实部,k 不取共轭
        α_ij = exp(s_ij) / Σ_j' exp(s_ij')      复数 softmax,权重为复数(分母另有 softmax=abs 写法)
        A_i  = Σ_j α_ij v_j                     复数权重混合复数 value
        拼接 h 个头 → 输出投影 WO

    按论文 Fig.1(c) 字面的 q·kᵀ 实现(双线性,无厄米共轭)。
    """
    def __init__(self, d: int, h: int, *, rngs: nnx.Rngs, Np: int = None):
        assert d % h == 0, "隐藏维度 d 必须能被头数 h 整除"
        self.d = d
        self.h = h
        self.dk = d // h                          # 每个头的维度 = d/h(论文 √(d/h))

        # Q/K/V 合成一个 (d, 3d) 复数矩阵,一起做 xavier_uniform 初始化:
        #   fan_in = d,fan_out = 3d → E|W|² = 2/(d + 3d) = 1/(2d)
        #   (分成三个独立 (d,d) 矩阵时为 1/d,方差是这里的 2 倍,初始振幅地形更陡,见调试日志第 33、34 项)
        # 输出投影 WO 单独为 (d, d):E|W|² = 1/d。偏置全部置零。
        self.WQKV = ComplexDense(d, 3 * d, kernel_init=ATTN_INIT, rngs=rngs)
        self.WO = ComplexDense(d, d, kernel_init=ATTN_INIT, rngs=rngs)
        self.softmax = INIT_CFG["softmax"]        # 分母写法,构造时读取(见"读法开关")
        # 可选的注意力偏置(INIT_CFG["attn_bias"] = 1,第 70 项;论文没有,属于我们的偏离):
        #   每个头一个复数矩阵 B (h, Np, Np),零初始化 ⇒ 初始前向与默认逐位相同,也不消耗随机 key。
        #   作用:分数 s_ij 原本只能通过 q_i·k_j 依赖构型;B_ij 是不依赖构型、只依赖"哪个 token 看哪个 token"
        #   的直接参数,梯度 ∂logψ/∂B_ij 不经过 LN 的尺度不变杠杆,用来检验"注意力学得慢"是否是刚度问题。
        self.use_bias = bool(INIT_CFG["attn_bias"])
        if self.use_bias:
            assert Np is not None, "attn_bias=1 需要传入 token 数 Np"
            dt = jax.dtypes.canonicalize_dtype(jnp.float64)
            self.bias_re = nnx.Param(jnp.zeros((h, Np, Np), dtype=dt))
            self.bias_im = nnx.Param(jnp.zeros((h, Np, Np), dtype=dt))

    def __call__(self, y):
        # y: (M, Np, d) 复数
        M, Np, d = y.shape

        #   1. QKV 投影:一次矩阵乘得到 (M, Np, 3d),沿最后一维三等分为 q | k | v
        #      (前向数学与三个独立矩阵完全相同,区别只在初始化的方差)
        qkv = self.WQKV(y)                        # (M, Np, 3d) 复数
        q, k, v = jnp.split(qkv, 3, axis=-1)      # 各 (M, Np, d) 复数

        #   2. 拆成 h 个头:(M, Np, d) → (M, Np, h, dk) → (M, h, Np, dk)  
        q = q.reshape(M, Np, self.h, self.dk).transpose(0, 2, 1, 3)
        k = k.reshape(M, Np, self.h, self.dk).transpose(0, 2, 1, 3)
        v = v.reshape(M, Np, self.h, self.dk).transpose(0, 2, 1, 3)

        # ------------------------------------------------------------
        #   3. 复数 softmax: 分数保持复数,不取实部。默认写法(softmax=complex):
        #
        #       s_ij   = (q_i · k_j) / √d_k              (复数)
        #       α_ij   = exp(s_ij) / Σ_j' exp(s_ij')     (复数权重)
        #       A_i    = Σ_j α_ij v_j                     (复数)
        #
        # 与实数 softmax 的区别:
        #   实数版把分数投影成标量(取实部)后归一化,权重恒正、且总和为 1;
        #   复数版的权重是复数,它的模和相位都携带信息——模决定"关注多少",
        #   相位决定"如何相干叠加"。这让注意力可以表达干涉效应。
        #   分母怎么写论文没有说明;softmax=abs 时分母换成 Σ_j' |exp(s_ij')| = Σ_j' e^{Re s_ij'},
        #   恒正、不会相消,|α| ≤ 1,相位照样保留(第 112 项)。
        #
        # 数值稳定处理:
        #   exp 对复数会在实部很大时溢出。这里只平移实部的最大值,
        #   s → s − max_j(Re s_ij),等价于给第 i 行的所有 exp 同乘一个
        #   正实常数 e^{-c};分子分母同时缩放,α 完全不变(相位也不变)。
        #   注意:不能减去复数(那会改变相位,从而改变结果)。
        # ------------------------------------------------------------
        scores = jnp.einsum('bhnf,bhmf->bhnm', q, k) / jnp.sqrt(self.dk)  # (M,h,Np,Np) 复数
        if self.use_bias:
            scores = scores + (self.bias_re + 1j * self.bias_im)          # 广播到 M 维
        scores = scores - jnp.max(scores.real, axis=-1, keepdims=True)    # 仅平移实部
        e = jnp.exp(scores)                                              # 复数指数
        # abs:|e^s| 直接写成 e^{Re s},避免对 |·| 求导(在 0 处不可导)
        den = jnp.exp(scores.real) if self.softmax == "abs" else e
        attn = e / jnp.sum(den, axis=-1, keepdims=True)                  # 归一化(逐行)

        # 复数权重 × 复数 value → 复数输出
        out = jnp.einsum('bhnm,bhmf->bhnf', attn, v)

        #   4. 拼接 h 个头,恢复 (M, Np, d),再过输出投影
        out = out.transpose(0, 2, 1, 3).reshape(M, Np, d)
        out = self.WO(out)                        # (M, Np, d) 复数
        return out


# ====================================================================
# 基础模块 4:复数 GELU(全纯，直接作用在复数上)
# 注意：JAX 的 lax.erf 不支持复数（只接受浮点类型）！需要自己手写_erf_complex
# ====================================================================
def _erf_complex(z, N=30):
    """复数 erf 的 Taylor 级数实现(JAX 的 lax.erf 不支持复数)。

    erf(z) = (2/√π) Σ_{n≥0} (-1)^n z^(2n+1) / (n! (2n+1))

    项间递推(避免重复算阶乘):
        t_n / t_{n-1} = (-z²)/n · (2n-1)/(2n+1)

    数值说明(|w| 指本函数的自变量;holomorphic_gelu 传入 w = z/√2):
      - erf 是整函数,级数全局收敛;
      - 但实轴上是交错级数,中间项先增大再衰减:|w|=4 峰值项 ~1e5,|w|=6 峰值项 ~3e13;
      - N=30 的截断误差(实轴相对误差):|w|=2.83 时 ~5e-8,|w|=3 时 ~2e-6,|w|=4 时完全失效(>100);
      - 因此要求 GELU 输入 |z| ≲ 4(即 |w| ≲ 2.83);
      - calib.py 打印 max|z|@GELU、max|Im(logψ)| 与有限性,以此监控。
    """
    z2 = z * z
    term = z                      # n=0 项:z/(0!·1)
    s = z
    for n in range(1, N + 1):
        term = term * (-z2) / n * (2 * n - 1) / (2 * n + 1)
        s = s + term
    return (2.0 / jnp.sqrt(jnp.pi)) * s


def holomorphic_gelu(z):
    """GELU 直接作用于复数输入(全纯激活)

        gelu(z) = z · Φ(z),   Φ(z) = (1 + erf(z/√2)) / 2

    与已移除的 reim 版 GELU 的本质区别:
      - reim 版把复数拆成实部、虚部分别过 gelu,等价于 f(x)+i·f(y),
        这是一个非全纯映射(不满足 Cauchy-Riemann);
      - 本版沿复平面解析延拓,GELU 作为整函数的一部分保持全纯,
        ∂gelu/∂z̄ = 0。
    GELU 本身满足 ∂/∂z̄ = 0,但整网因 LayerNorm 的 |·|² 方差仍非全纯;
    sr_jvp.py 走实参数 [Re O, Im O] 的一般路径,没有利用全纯简化。
    """
    return z * (1.0 + _erf_complex(z / jnp.sqrt(2.0))) / 2.0


# ====================================================================
# 基础模块 5:复数 log[cosh](NetKet 分支选择公式)
# ====================================================================
def log_cosh(z):
    """
    复数 log(cosh(z)),数值稳定、全纯、单值(NetKet netket.nn.activation.log_cosh):

        sgn = ±1,按 Re(z) 符号选择
        z ← z·sgn,把 z 翻到 Re ≥ 0 扇区
        log cosh(z) = z + log1p(exp(-2z)) - log(2)

    性质:
        - exp(-2z) 的模 = exp(-2Re z) ≤ 1,永不溢出;
        - 两个分支在 Re(z)=0 处 exp(log cosh) 连续衔接;Im(log cosh) 可能相差 2π,
          不影响 ψ 及比值 ψ(s')/ψ(s);
        - 输出复数:实部控制振幅 log|ψ|(可正可负,打破正定性),
          虚部提供相位。
    """
    # signbit 返回布尔,转浮点 0/1;sgn = +1(Re≥0)或 -1(Re<0)
    sgn = 1.0 - 2.0 * jnp.signbit(z.real).astype(z.real.dtype)
    z = z * sgn
    return z + jnp.log1p(jnp.exp(-2.0 * z)) - jnp.log(2.0)


# ====================================================================
# 组合模块:复数 Transformer 块
# ====================================================================
class ComplexTransformerBlock(nnx.Module):
    """
    一个复数 Transformer 编码块(论文图 1(c) 整体):

        Pre-LN + 跳连接:
            y = y + MHA(LN1(y))
            y = y + FFN(LN2(y))

    FFN:两层复数全连接 d → 2d → d,中间 holomorphic_gelu(论文:隐藏维度 2d,GeLU)。
    FFN 两层属于"线性层",用 normal(0.01) 初始化(作者回复):初始时 FFN 支路幅度很小,
    块的输出主要由跳连接和注意力支路决定。
    """
    def __init__(self, d: int, h: int, *, rngs: nnx.Rngs, Np: int = None):
        self.ln1 = ComplexLayerNorm(d)                 # 注意力前的 Pre-LN
        self.ln2 = ComplexLayerNorm(d)                 # FFN 前的 Pre-LN
        self.attn = ComplexMultiHeadAttention(d, h, rngs=rngs, Np=Np)   # Np 只在 attn_bias=1 时用到
        # FFN 初始化由 INIT_CFG["ff"] 决定(默认 normal(0.01);"lecun" = Flax Dense 默认,第 56 项 F1)。
        # 两种初始化器各消耗 1 个随机 key,所以其余各层的抽签与默认读法逐位相同。
        ff_init = _KERNEL_INITS[INIT_CFG["ff"]]
        self.ff1 = ComplexDense(d, 2 * d, kernel_init=ff_init, rngs=rngs)   # FFN 第一层:放大到 2d
        self.ff2 = ComplexDense(2 * d, d, kernel_init=ff_init, rngs=rngs)   # FFN 第二层:缩回 d

    def __call__(self, y):
        # y: (M, Np, d) 复数
        # 子块 1:注意力 + 残差
        y = y + self.attn(self.ln1(y))                 # (M, Np, d)
        # 子块 2:FFN + 残差
        y = y + self.ff2(holomorphic_gelu(self.ff1(self.ln2(y))))   # (M, Np, d)
        return y




    
# ====================================================================
# 顶层模块:复数ViT-NQS
# ====================================================================
class ViTNQS(nnx.Module):
    """
    复数 ViT 波函数:输入构型图片,输出 log ψ(s) 是复数。

    超参数:
        d  : 隐藏维度
        h  : 注意力头数
        Nl : Transformer 层数
        Np : patch 数 = 4*No
        NL : 每条链长度 = (Nb+1)/2(每张图 Np*NL 个位)
    """
    def __init__(self, d: int, h: int, Nl: int, Np: int, NL: int, *, rngs: nnx.Rngs):
        #   1. 嵌入层:把每个 patch(长度 NL 的实数 0/1)投影成 d 维复数;
        #      属于"线性层",normal(0.01) 初始化,偏置置零
        #      初始化由 INIT_CFG["embed"] 决定(默认 normal(0.01);"lecun" 为第 56 项 E1 / E2)
        self.embed = ComplexDense(NL, d, kernel_init=_KERNEL_INITS[INIT_CFG["embed"]], rngs=rngs)

        #   2. 可学习位置编码:(Np, d) 也分成实部虚部，各半高斯,小方差
        #      作者未说明其初始化,默认保持原实现 E|pos|² = 0.02²(待问);INIT_CFG["pos"] 可改标准差。
        #      注意:嵌入输出幅度 ~0.01·√(占据数),与位置编码同量级,
        #      第一层 LayerNorm 会把两者之和重新归一化到 O(1)。
        #      LN 对输入整体缩放不变 ⇒ embed、pos 的 QGT 刚度 ∝ 1/(LN1 输入尺度)²(交接文档 53- 第 7.7 节),
        #      这正是读法扫描要改的量。pos = 0 时仍照常抽签再乘 0,保持随机流与默认读法对齐。
        pos_std = float(INIT_CFG["pos"])
        #      pos_spin = 1(第 66 项):↑↓ 两组 token 共用位置编码。图片行序是 [↑电子, ↑空穴, ↓电子, ↓空穴]
        #      (config.encode_NO:第 2α 行电子、2α+1 行空穴,α = 0 为 ↑),自旋翻转 P_s 恰为行置换
        #      (0,1) ↔ (2,3)。嵌入逐 token 共用、注意力对 token 置换等变、输出头对 token 求和,
        #      位置编码是网络中唯一的 P_s 破缺源(第 43 项);共用后 logψ(P_s s) = logψ(s) 对任何参数精确成立。
        #      只存 (Np/2, d):取默认读法同一次抽签的前 Np/2 行(= ↑ 两行),抽签次数不变 ⇒ 其余参数
        #      与默认逐位相同,↑ 两行的位置编码也与默认相同。只对单轨道(Np = 4)写好了行序。
        self.pos_spin = bool(INIT_CFG["pos_spin"])
        if self.pos_spin:
            assert Np == 4, f"pos_spin=1 只实现了单轨道(Np = 4)的行序,收到 Np = {Np}"
        n_pos = Np // 2 if self.pos_spin else Np
        k = rngs.params()
        self.pos_embed_re = nnx.Param(
            jax.random.normal(k, (Np, d))[:n_pos] * (pos_std / jnp.sqrt(2.0))
        )
        k = rngs.params()
        self.pos_embed_im = nnx.Param(
            jax.random.normal(k, (Np, d))[:n_pos] * (pos_std / jnp.sqrt(2.0))
        )

        #   3. Nl 层复数 Transformer 块(nnx.List 追踪子模块参数) 
        self.blocks = nnx.List(
            [ComplexTransformerBlock(d, h, rngs=rngs, Np=Np) for _ in range(Nl)]
        )

        #   4. 可选的收尾 LayerNorm(INIT_CFG["final_ln"] = 1 时才创建;第 65 项)
        #      标准 Pre-LN Transformer 在最后一块之后还有一层 LN(块内的 LN 只归一化子层的输入,
        #      残差流本身从不被归一化)。加上后 log_cosh 收到的每个 token 都是零均值、模平方平均为 1
        #      (再乘 γ、加 β),输出头的尺度不再随残差流幅度漂移。
        #      关闭时不创建这个属性:参数树、θ 向量、随机流都与之前逐位相同(LN 本身不抽随机数,
        #      所以打开时其余参数也逐位相同,只是 θ 多出 4d 个实参数)。
        self.use_final_ln = bool(INIT_CFG["final_ln"])
        if self.use_final_ln:
            self.final_ln = ComplexLayerNorm(d)


 
    def __call__(self, x):
        # x: (M, Np, NL) 实数 0/1 图片
        #   1. 嵌入:实数 @ 复数权重 = 复数  
        y = self.embed(x)                     # (M, Np, d) 复数

        #  2. 加位置编码:先组装成复数,再广播相加 
        pos = self.pos_embed_re + 1j * self.pos_embed_im   # (Np, d) 复数,组装在运行时
        if self.pos_spin:
            # (2, d) = [p_e, p_h] → (4, d) = [p_e, p_h, p_e, p_h]:↑、↓ 两组 token 拿到同样的位置编码
            pos = jnp.concatenate([pos, pos], axis=0)
        y = y + pos                                        # (M, Np, d) 复数

        #   3. 逐层 Transformer  
        for block in self.blocks:
            y = block(y)                      # (M, Np, d) 复数

        #   3.5 可选的收尾 LN(默认关闭)
        if self.use_final_ln:
            y = self.final_ln(y)              # (M, Np, d) 复数,每个 token 归一化

        #   4. 输出头:对全部 patch × feature 逐元 log[cosh],再求和
        logpsi = jnp.sum(log_cosh(y), axis=(1, 2))    # (M,) 复数,Np×d 项(当前 No=1, d=32 时为 128)
        return logpsi
        #ViT 输出的psi(s)往往未归一化！在训练脚本里要手动归一化

    

# ====================================================================
# 自检:构造模型、前向、参数统计、梯度验证
# ====================================================================
if __name__ == '__main__':
    No, Nb = 1, 7                     # 单轨道、7 个浴位(Nb 奇数)
    Np = 4 * No                       # patch 数
    NL = (Nb + 1) // 2                # 每链长度
    d, h, Nl = 32, 4, 1
    M = 8                             # 一批构型数

    # 构建模型(NNX 在构造函数里 eager 创建全部参数)
    rngs = nnx.Rngs(0)
    model = ViTNQS(d=d, h=h, Nl=Nl, Np=Np, NL=NL, rngs=rngs)

    # 随机 0/1 图片当输入
    key = jax.random.PRNGKey(1)
    x = jax.random.bernoulli(key, shape=(M, Np, NL)).astype(jnp.float32)

    logpsi = model(x)
    print(f"输入  x:      {x.shape}  {x.dtype}")
    print(f"输出  logpsi: {logpsi.shape}  {logpsi.dtype}")
    print(f"logpsi[0] = {logpsi[0]}")          # 应为复数(实部=log|ψ|,虚部=相位)

     #  参数统计:确认所有可训练参数都是实数存储  
    graphdef, state = nnx.split(model)
    leaves = jax.tree.leaves(state)
    nparams = sum(p.size for p in leaves)
    dtypes = {p.dtype for p in leaves}
    print(f"\n可训练参数总数(实数存储): {nparams}")
    print(f"参数 dtype 集合: {dtypes}")      #应只有float32
    # 防回归断言:任何叶子都必须是实数(复数只允许在前向里临时组装)
    for p in leaves:
        assert not jnp.iscomplexobj(p), f"发现复数存储的参数: dtype={p.dtype}"
    print("✓ 所有可训练参数均为实数存储,通过。")

    #   梯度验证:对实数参数求导,无全纯问题  
    def apply(state, x):
        return nnx.merge(graphdef, state)(x)

    def loss(state, x):
        return jnp.real(apply(state, x).sum())   # 损失取实部(标量)

    grads = nnx.grad(loss)(state, x)
    print(f"\n梯度结构一致: {jax.tree.structure(grads) == jax.tree.structure(state)}")

    # ------------------------------------------------------------------
    # 初始化自检 1:大矩阵上检验 complex_init_split 的复数统计
    #   (512,512) 共 26 万个元素,统计涨落 < 1%,容差取 3%
    #   normal(0.01):   E|W|² = 1e-4,实部方差 = 虚部方差 = 0.5e-4
    #   xavier_uniform: E|W|² = 2/(512+512),圆盘均匀分布 → max|W| ≤ 圆盘半径 √(2·E|W|²)
    # ------------------------------------------------------------------
    print("\n[初始化自检 1] 大矩阵 (512,512) 的复数统计")
    big = (512, 512)
    for name, init_fn, var_exp in [("normal(0.01)", LINEAR_INIT, 0.01 ** 2),
                                   ("xavier_uniform", ATTN_INIT, 2.0 / (512 + 512)),
                                   ("lecun_normal", LECUN_INIT, 1.0 / 512)]:   # 第 56 项:E|W|² = 1/fan_in
        Wr, Wi = complex_init_split(init_fn, jax.random.PRNGKey(7), big)
        var_abs = float(jnp.mean(Wr ** 2 + Wi ** 2))          # E|W|²
        ratio_ri = float(jnp.var(Wr) / jnp.var(Wi))           # 实部/虚部方差比,应 ≈ 1
        print(f"  {name:15s} E|W|²={var_abs:.4e}(期望 {var_exp:.4e})  "
              f"实/虚方差比={ratio_ri:.3f}  max|W|={float(jnp.max(jnp.sqrt(Wr**2 + Wi**2))):.4f}")
        assert abs(var_abs / var_exp - 1) < 0.03, f"{name} 的 E|W|² 偏离期望"
        assert abs(ratio_ri - 1) < 0.03, f"{name} 的实部、虚部方差不相等"
        if init_fn is ATTN_INIT:
            assert float(jnp.max(Wr ** 2 + Wi ** 2)) <= 2 * var_exp * (1 + 1e-5), "xavier 超出圆盘半径"
    print("  ✓ 三种初始化器的复数统计正确")

    # ------------------------------------------------------------------
    # 初始化自检 2:模型内每一层
    #   - 全部偏置为零;
    #   - 每层 E|W|² 与期望值之比(小矩阵涨落大,只做宽松检查 0.5~1.5,主要看打印):
    #       embed/ff1/ff2 → 1e-4;WQKV (d,3d) → 1/(2d);WO (d,d) → 1/d
    # ------------------------------------------------------------------
    print(f"\n[初始化自检 2] 模型各层(d={d},NL={NL})")
    layers = [("embed", model.embed, 0.01 ** 2)]
    for i, blk in enumerate(model.blocks):
        layers.append((f"block{i}.WQKV", blk.attn.WQKV, 1.0 / (2 * d)))
        layers.append((f"block{i}.WO", blk.attn.WO, 1.0 / d))
        layers.append((f"block{i}.ff1", blk.ff1, 0.01 ** 2))
        layers.append((f"block{i}.ff2", blk.ff2, 0.01 ** 2))
    for nm, lyr, var_exp in layers:
        var_abs = float(jnp.mean(lyr.W_re[...] ** 2 + lyr.W_im[...] ** 2))
        b_max = float(jnp.max(jnp.abs(lyr.b_re[...])) + jnp.max(jnp.abs(lyr.b_im[...])))
        print(f"  {nm:12s} 形状 {tuple(lyr.W_re.shape)}  E|W|²/期望 = {var_abs / var_exp:.3f}  max|b| = {b_max:.1e}")
        assert b_max == 0.0, f"{nm} 的偏置不为零"
        assert 0.5 < var_abs / var_exp < 1.5, f"{nm} 的 E|W|² 明显偏离期望"
    print("  ✓ 偏置全为零,各层权重方差与作者初始化一致")

    # ------------------------------------------------------------------
    # 初始化自检 3(第 56 项读法开关):
    #   ① 默认配置下参数与开关加入前逐位相同(用"构造两次 + 构造过其他读法后再构造"检验确定性与状态不残留);
    #   ② 每个读法只改它负责的那几块,其余参数逐位相同(随机流对齐);
    #   ③ 被改的块方差符合预期;ln=flax 少 2d×2×Nl 个参数;
    #   ④ ln=flax 与 complex 在 γ 实、β = 0 的初值下前向只差 ε(1e-5 vs 1e-6)。
    # ------------------------------------------------------------------
    print(f"\n[初始化自检 3] 读法开关(默认 {INIT_CFG_DEFAULT})")

    def build(**kw):
        reset_init_cfg()
        set_init_cfg(**kw)
        m = ViTNQS(d=d, h=h, Nl=Nl, Np=Np, NL=NL, rngs=nnx.Rngs(0))
        reset_init_cfg()
        return m

    def flat(m):
        """{参数路径(元组,如 ('blocks', 0, 'ff1', 'W_re')): 数组},用于逐块比较。"""
        _, st = nnx.split(m)
        out = {}
        for path, v in jax.tree_util.tree_flatten_with_path(st)[0]:
            key = tuple(getattr(q, "key", getattr(q, "idx", None)) for q in path)
            out[tuple(k for k in key if k is not None)] = np.asarray(v)
        return out

    def block_var(params, owner):
        """某一块(owner = 'embed' / 'ff1' / 'pos_embed' …)权重的 E|·|²(实部² + 虚部² 的平均)。"""
        re_ = [k for k in params if (owner in k) and k[-1] in ("W_re", "pos_embed_re")]
        im_ = [k for k in params if (owner in k) and k[-1] in ("W_im", "pos_embed_im")]
        if owner == "pos_embed":
            re_, im_ = [("pos_embed_re",)], [("pos_embed_im",)]
        return float(np.mean(params[re_[0]] ** 2 + params[im_[0]] ** 2))

    import numpy as np
    base = flat(build())
    _ = flat(build(embed="lecun"))   # 先构造一个别的读法,确认全局开关不残留
    again = flat(build())
    assert base.keys() == again.keys() and all(np.array_equal(base[k], again[k]) for k in base), "默认读法不确定或开关残留"
    print(f"  ✓ 默认读法可复现,参数块 {len(base)} 个、共 {sum(v.size for v in base.values())} 个实参数")

    # (覆盖, 允许改动的块的拥有者, [(拥有者, 期望 E|·|²)])
    cases = [
        (dict(embed="lecun"), {"embed"}, [("embed", 1.0 / NL)]),
        (dict(ff="lecun"), {"ff1", "ff2"}, [("ff1", 1.0 / d), ("ff2", 1.0 / (2 * d))]),
        (dict(pos=0.45), {"pos_embed_re", "pos_embed_im"}, [("pos_embed", 0.45 ** 2)]),
        (dict(pos=1.0), {"pos_embed_re", "pos_embed_im"}, [("pos_embed", 1.0)]),
        (dict(pos=0.0), {"pos_embed_re", "pos_embed_im"}, [("pos_embed", 0.0)]),
    ]
    for kw, owners, checks in cases:
        var = flat(build(**kw))
        assert var.keys() == base.keys(), f"{kw} 改变了参数结构"
        changed = sorted((k for k in base if not np.array_equal(base[k], var[k])), key=str)
        bad = [k for k in changed if not (owners & set(map(str, k)))]
        msg = f"  {str(kw):22s} 改动 {len(changed)} 个数组"
        for owner, v_exp in checks:
            v = block_var(var, owner)
            if v_exp == 0.0:
                assert v == 0.0, f"{kw}:{owner} 应全为零"
                msg += f";{owner} 全零 ✓"
            else:
                msg += f";{owner} E|·|²/期望 = {v / v_exp:.3f}"
                assert 0.5 < v / v_exp < 1.5, f"{kw}:{owner} 的方差偏离期望"
        print(msg)
        assert changed and not bad, f"{kw} 改动了不该动的块: {bad}"
    print("  ✓ 每个读法只改它负责的块,其余参数逐位相同(随机流对齐)")

    m_c, m_f = build(), build(ln="flax")
    n_c = sum(v.size for v in flat(m_c).values())
    n_f = sum(v.size for v in flat(m_f).values())
    assert n_c - n_f == 2 * d * 2 * Nl, f"ln=flax 应少 {2 * d * 2 * Nl} 个参数,实际少 {n_c - n_f}"
    lp_c, lp_f = m_c(x), m_f(x)
    dmax = float(jnp.max(jnp.abs(lp_c - lp_f)))
    # 把 complex 版的 ε 也改成 1e-6:γ 虚部 = β 虚部 = 0 的初值下两种写法应只差浮点舍入
    for blk in m_c.blocks:
        blk.ln1.eps = 1e-6
        blk.ln2.eps = 1e-6
    dsame = float(jnp.max(jnp.abs(m_c(x) - lp_f)))
    print(f"  ln=flax:参数少 {n_c - n_f} 个;与 complex 前向最大差 {dmax:.2e}(ε 1e-5 → 1e-6 的效应:"
          f"LN1 输入方差只有约 1e-4–1e-3,ε 不可忽略);两边 ε 都取 1e-6 时差 {dsame:.1e}")
    assert dsame < 1e-4, "同一 ε 下 ln=flax 与 complex 前向不一致"
    # final_ln = 1:原有参数逐位相同,只多出 final_ln 的 4d 个实参数;前向确实变了
    base_f = flat(build(final_ln=1))
    extra = sorted(set(base_f) - set(base), key=str)
    assert all(np.array_equal(base[k], base_f[k]) for k in base), "final_ln=1 改动了原有参数"
    assert all("final_ln" in k for k in extra) and sum(base_f[k].size for k in extra) == 4 * d, \
        f"final_ln=1 应只多出 4d 个参数,实际多出 {[(k, base_f[k].shape) for k in extra]}"
    dfin = float(jnp.max(jnp.abs(build(final_ln=1)(x) - build()(x))))
    print(f"  final_ln=1:原有参数逐位相同,多出 {len(extra)} 个数组共 {4 * d} 个实参数;与默认前向最大差 {dfin:.2e}")
    assert dfin > 1e-6, "final_ln=1 没有改变前向"
    # pos_spin = 1(第 66 项):只有位置编码变成 (Np/2, d),且等于默认的前 Np/2 行;其余参数逐位相同;
    #   网络对 P_s(交换 token (0,1) ↔ (2,3))严格对称,而默认网络不对称。
    if Np == 4:
        base_s = flat(build(pos_spin=1))
        assert base_s.keys() == base.keys(), "pos_spin=1 改变了参数块"
        for kk in base:
            if "pos_embed" in str(kk):
                assert base_s[kk].shape == (Np // 2, d) and np.array_equal(base_s[kk], base[kk][:Np // 2]), \
                    f"pos_spin=1 的 {kk} 应为默认的前 Np/2 行"
            else:
                assert np.array_equal(base_s[kk], base[kk]), f"pos_spin=1 改动了 {kk}"
        x_flip = x[:, jnp.array([2, 3, 0, 1]), :]           # P_s:交换 ↑、↓ 两组 token
        m_s, m_0 = build(pos_spin=1), build()
        asym_s = float(jnp.max(jnp.abs(m_s(x_flip) - m_s(x))))
        asym_0 = float(jnp.max(jnp.abs(m_0(x_flip) - m_0(x))))
        print(f"  pos_spin=1:只有位置编码变为 {(Np // 2, d)}(= 默认的前两行),其余逐位相同;"
              f"|logψ(P_s s) − logψ(s)| 最大 {asym_s:.1e}(默认网络 {asym_0:.1e})")
        assert asym_s < 1e-5 and asym_0 > 1e-4, "pos_spin=1 没有给出精确自旋翻转对称"
    # ln = reim / white(第 68、69 项):非 LN 参数逐位相同;LN 参数数分别为 4d、5d;前向有限;
    #   white 的输出在每个 token 上 (Re, Im) 协方差 = I/2(γ = 1/√2, β = 0 的初值)
    for mode, n_per_ln in (("reim", 4 * d), ("white", 5 * d)):
        pv = flat(build(ln=mode))
        non_ln_b = {k: v for k, v in base.items() if not any(str(q).startswith("ln") for q in k)}
        non_ln_v = {k: v for k, v in pv.items() if not any(str(q).startswith("ln") for q in k)}
        assert non_ln_b.keys() == non_ln_v.keys() and all(np.array_equal(non_ln_b[k], non_ln_v[k]) for k in non_ln_b), \
            f"ln={mode} 改动了 LN 以外的参数"
        n_ln = sum(v.size for k, v in pv.items() if any(str(q).startswith("ln") for q in k))
        assert n_ln == n_per_ln * 2 * Nl, f"ln={mode} 的 LN 参数数应为 {n_per_ln * 2 * Nl},实际 {n_ln}"
        m_v = build(ln=mode)
        lp_v = m_v(x)
        assert bool(jnp.all(jnp.isfinite(lp_v))), f"ln={mode} 前向出现非有限值"
        reset_init_cfg(); set_init_cfg(ln=mode)
        ln_t = ComplexLayerNorm(d)
        reset_init_cfg()
        yt = jax.random.normal(jax.random.PRNGKey(5), (3, Np, d)) \
            + 1j * (0.5 * jax.random.normal(jax.random.PRNGKey(6), (3, Np, d)))
        yt = yt + 0.3j * yt.real         # O(1) 尺度(ε 可忽略);Im 混入 Re ⇒ Re、Im 相关且方差不同,检验白化
        o = ln_t(yt)
        orr, oii = jnp.mean(o.real ** 2, -1), jnp.mean(o.imag ** 2, -1)
        ori = jnp.mean(o.real * o.imag, -1)
        msg = (f"  ln={mode}:LN 以外逐位相同,LN 参数 {n_ln} 个;与默认前向最大差 "
               f"{float(jnp.max(jnp.abs(lp_v - m_c(x)))):.2e};测试输入上输出 "
               f"<Re²> {float(orr.mean()):.3f}, <Im²> {float(oii.mean()):.3f}, <Re·Im> {float(ori.mean()):+.1e}")
        if mode == "white":
            assert float(jnp.max(jnp.abs(orr - 0.5))) < 1e-2 and float(jnp.max(jnp.abs(oii - 0.5))) < 1e-2 \
                and float(jnp.max(jnp.abs(ori))) < 1e-2, "white 输出协方差不是 I/2"
        else:
            assert float(jnp.max(jnp.abs(orr - 1))) < 1e-2 and float(jnp.max(jnp.abs(oii - 1))) < 1e-2, \
                "reim 输出的 Re、Im 方差不是 1"
        print(msg)
    # ln = reonly(第 74 项):全部参数(含 LN)与默认逐位相同;前向有限;测试输入上实部方差 1、虚部原样
    pr = flat(build(ln="reonly"))
    assert pr.keys() == base.keys() and all(np.array_equal(pr[k], base[k]) for k in base), "ln=reonly 改动了参数"
    m_r = build(ln="reonly"); lp_r = m_r(x)
    assert bool(jnp.all(jnp.isfinite(lp_r))), "ln=reonly 前向出现非有限值"
    reset_init_cfg(); set_init_cfg(ln="reonly"); ln_t = ComplexLayerNorm(d); reset_init_cfg()
    yt = jax.random.normal(jax.random.PRNGKey(5), (3, Np, d)) + 1j * (0.5 * jax.random.normal(jax.random.PRNGKey(6), (3, Np, d)))
    o = ln_t(yt)
    assert float(jnp.max(jnp.abs(jnp.var(o.real, -1) - 1))) < 1e-3 and bool(jnp.array_equal(o.imag, yt.imag)), \
        "reonly:实部方差应为 1、虚部应原样通过"
    print(f"  ln=reonly:参数与默认逐位相同;与默认前向最大差 {float(jnp.max(jnp.abs(lp_r - m_c(x)))):.2e};"
          f"测试输入上实部方差 {float(jnp.var(o.real, -1).mean()):.4f},虚部逐位原样")
    # attn_bias = 1(第 70 项):原有参数逐位相同,只多 2·h·Np²·Nl 个零参数;初始前向逐位相同;
    #   改动偏置后前向确实改变
    pb = flat(build(attn_bias=1))
    extra = sorted(set(pb) - set(base), key=str)
    assert all(np.array_equal(base[k], pb[k]) for k in base), "attn_bias=1 改动了原有参数"
    assert all("bias_re" in k or "bias_im" in k for k in extra) and \
        sum(pb[k].size for k in extra) == 2 * h * Np * Np * Nl and all(not pb[k].any() for k in extra), \
        f"attn_bias=1 应只多出 {2 * h * Np * Np * Nl} 个零参数"
    m_b = build(attn_bias=1)
    same = bool(jnp.array_equal(m_b(x), build()(x)))
    m_b.blocks[0].attn.bias_im.value = m_b.blocks[0].attn.bias_im.value.at[0, 0, 1].set(0.3)
    dchg = float(jnp.max(jnp.abs(m_b(x) - build()(x))))
    print(f"  attn_bias=1:原有参数逐位相同,多出 {len(extra)} 个零数组共 {2 * h * Np * Np * Nl} 个实参数;"
          f"初始前向与默认逐位相同 {same};改 B 后前向差 {dchg:.2e}")
    assert same and dchg > 1e-6, "attn_bias 的前向检查失败"
    # softmax = abs(第 112 项):参数逐位相同;单层输出 = 默认写法的权重乘 Σe^s / Σ|e^s| 后再混合 v;|权重| ≤ 1
    ps = flat(build(softmax="abs"))
    assert ps.keys() == base.keys() and all(np.array_equal(ps[k], base[k]) for k in base), "softmax=abs 改动了参数"
    att_c, att_a = build().blocks[0].attn, build(softmax="abs").blocks[0].attn
    yt = 3.0 * (jax.random.normal(jax.random.PRNGKey(5), (3, Np, d)) + 1j * jax.random.normal(jax.random.PRNGKey(6), (3, Np, d)))
    q, k_, v = (t.reshape(3, Np, h, d // h).transpose(0, 2, 1, 3) for t in jnp.split(att_c.WQKV(yt), 3, axis=-1))
    es = jnp.exp(jnp.einsum('bhnf,bhmf->bhnm', q, k_) / jnp.sqrt(d // h))
    r = jnp.sum(es, -1, keepdims=True) / jnp.sum(jnp.abs(es), -1, keepdims=True)
    ref = att_c.WO((r * jnp.einsum('bhnm,bhmf->bhnf', es / jnp.sum(es, -1, keepdims=True), v)).transpose(0, 2, 1, 3).reshape(3, Np, d))
    dref, ddef = float(jnp.max(jnp.abs(att_a(yt) - ref))), float(jnp.max(jnp.abs(att_a(yt) - att_c(yt))))
    eps = float(jnp.finfo(ref.real.dtype).eps)
    print(f"  softmax=abs:参数与默认逐位相同;单层输出与 (Σe^s/Σ|e^s|) × 默认权重 最大差 {dref:.1e},与默认写法最大差 {ddef:.1e}")
    assert dref < 1e4 * eps and ddef > 1e-3, "softmax=abs 的前向检查失败"
    print(f"  文件名后缀示例: {init_cfg_tag(dict(INIT_CFG_DEFAULT, embed='lecun', pos=0.45))!r}、"
          f"{init_cfg_tag(dict(INIT_CFG_DEFAULT, softmax='abs'))!r}、"
          f"{init_cfg_tag(dict(INIT_CFG_DEFAULT, ln='flax'))!r}、{init_cfg_tag(dict(INIT_CFG_DEFAULT, final_ln=1))!r}、"
          f"{init_cfg_tag(dict(INIT_CFG_DEFAULT, pos_spin=1))!r}、"
          f"{init_cfg_tag(dict(INIT_CFG_DEFAULT, ln='reim'))!r}、{init_cfg_tag(dict(INIT_CFG_DEFAULT, ln='white'))!r}、"
          f"{init_cfg_tag(dict(INIT_CFG_DEFAULT, attn_bias=1))!r}、"
          f"默认 {init_cfg_tag()!r}")
    print(f"  命令行解析示例: {parse_init_overrides(['0', '301', 'embed=lecun', 'logs/a=b.npz', 'pos=0.45'])}")
    print("  ✓ 读法开关自检通过")