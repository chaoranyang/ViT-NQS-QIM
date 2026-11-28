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
       复数 softmax(含 max Re 平移)、log_cosh 的符号分支都不破坏全纯性;JAX 对"实数 → 复数"的函数只按实数意义求导,
       直接把复数参数交给优化器会得到共轭 Wirtinger 梯度,而不是实数偏导。
       实数存储后,梯度是普通实数偏导,S 矩阵、CG 全在实数域,干净可靠。
    
    2. 【softmax】注意力分数保持复数,不取实部,归一化直接在复数域内完成:
           s_ij = (q_i · k_j)/√d_k                (复数)
           α_ij = exp(s_ij) / Σ_j' exp(s_ij')     (复数权重)
           A_i  = Σ_j α_ij v_j                    (复数)
       权重的模决定"关注多少",相位决定"如何相干叠加",注意力因此能表达干涉效应。
       数值稳定只平移实部: s ← s − max_j(Re s_ij),等价于给该行所有 exp 同乘一个正实常数
       e^{-c},分子分母同步缩放,α 及其相位完全不变;不能减去复数,否则会改变相位。

    3. 【复数输入的 LayerNorm】分母用"模平方平均"(正实数),除法不改变相位;
       γ、β 为实数(Flax LayerNorm 默认 param_dtype),只缩放模长、不附加相位。输出仍是复数,不会被"压平"成实数。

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
           - 位置编码:实部、虚部各 N(0, 0.01²/2),E|pos|² = 1e-4(旧版 0.02²,dirty 测试中);
           - LayerNorm 按 Flax 默认:γ、β 为实数,初值 γ = 1、β = 0,ε = 1e-6(第 3 条,调试日志第 40 项)。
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
    复数输入的 LayerNorm(按 Flax linen.LayerNorm 的默认写法):

        μ   = mean(y)                     复数均值
        σ²  = mean(|y - μ|²)              实方差(模平方平均;与 Flax 的 mean|y|² − |μ|² 数学上相同)
        ŷ   = (y - μ)/√(σ² + ε) · γ + β   γ、β 为实数,ε = 1e-6

    与旧版的区别(调试日志第 40 项):
        旧版 γ、β 为复数(各有实部虚部两组参数),ε = 1e-5;
        Flax 的 LayerNorm 默认 param_dtype = float32,即使输入是复数,γ、β 也是实数,ε 默认 1e-6。
        作者用 NetKet 3 + Flax,若直接调用 LayerNorm 而未特意改 param_dtype,就是本写法(推测,待作者确认)。
    数值/物理含义:
        - 分母是正实数,不改变 y−μ 各分量的辐角;γ 为实数时,LayerNorm 只能逐特征缩放模长、
          不能再给各特征附加相位,β 只能沿实轴平移。相位信息仍完整保留在 y 中,由后续注意力/FFN 的复数权重处理。
        - 每个 LayerNorm 的参数由 4d 个实数减为 2d 个(Nl = 1 时全网少 128 个参数)。
        - ε:初始化时 LayerNorm 输入的方差约 4e-4(主要来自位置编码),旧 ε = 1e-5 占其 2.5%,
          新 ε = 1e-6 占 0.25%,归一化更接近"严格除以标准差"。
    初始化 γ = 1,β = 0,即仿射部分初始为恒等(与旧版初值相同,所以初始前向只差在 ε)。
    """
    def __init__(self, d: int):    # ★:x64 下默认 float64
        self.gamma = nnx.Param(jnp.ones(d))        # γ:实数,逐特征缩放
        self.beta = nnx.Param(jnp.zeros(d))        # β:实数,逐特征平移(沿实轴)
        self.eps = 1e-6                            # Flax LayerNorm 默认值

    def __call__(self, y):
        # y: (M, Np, d) 复数
        mu = jnp.mean(y, axis=-1, keepdims=True)              # (M, Np, 1) 复数均值
        yc = y - mu                                            # 去均值,仍复数
        var = jnp.mean(jnp.abs(yc) ** 2, axis=-1, keepdims=True)  # (M, Np, 1) 实数方差
        yhat = yc / jnp.sqrt(var + self.eps)                  # 除以正实数:相位不变

        # 实数 γ、β 作用在复数 ŷ 上:实部虚部按同一比例缩放,β 只加在实部;输出仍为复数
        return yhat * self.gamma + self.beta                  # (M, Np, d) 复数


# ====================================================================
# 基础模块 3:复数多头自注意力
# ====================================================================
class ComplexMultiHeadAttention(nnx.Module):
    """
    复数多头自注意力(论文图 1(c) 上半部分):

        [Q | K | V] = y @ WQKV                  一个 (d, 3d) 复数投影(含偏置),输出按列三等分
        s_ij = (q_i · k_j)/√dk                  复数分数:不取实部,k 不取共轭
        α_ij = exp(s_ij) / Σ_j' exp(s_ij')      复数 softmax,权重为复数
        A_i  = Σ_j α_ij v_j                     复数权重混合复数 value
        拼接 h 个头 → 输出投影 WO

    按论文 Fig.1(c) 字面的 q·kᵀ 实现(双线性,无厄米共轭)。
    """
    def __init__(self, d: int, h: int, *, rngs: nnx.Rngs):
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
        #   3. 复数 softmax: 分数保持复数,不取实部;归一化在复数域内完成:
        #
        #       s_ij   = (q_i · k_j) / √d_k              (复数)
        #       α_ij   = exp(s_ij) / Σ_j' exp(s_ij')     (复数权重)
        #       A_i    = Σ_j α_ij v_j                     (复数)
        #
        # 与实数 softmax 的区别:
        #   实数版把分数投影成标量(取实部)后归一化,权重恒正、且总和为 1;
        #   复数版的权重是复数,它的模和相位都携带信息——模决定"关注多少",
        #   相位决定"如何相干叠加"。这让注意力可以表达干涉效应,
        #   也是让整个网络更接近全纯函数的关键一环(与全纯 GELU 配套)。
        #
        # 数值稳定处理:
        #   exp 对复数会在实部很大时溢出。这里只平移实部的最大值,
        #   s → s − max_j(Re s_ij),等价于给第 i 行的所有 exp 同乘一个
        #   正实常数 e^{-c};分子分母同时缩放,α 完全不变(相位也不变)。
        #   注意:不能减去复数(那会改变相位,从而改变结果)。
        # ------------------------------------------------------------
        scores = jnp.einsum('bhnf,bhmf->bhnm', q, k) / jnp.sqrt(self.dk)  # (M,h,Np,Np) 复数
        scores = scores - jnp.max(scores.real, axis=-1, keepdims=True)    # 仅平移实部
        e = jnp.exp(scores)                                              # 复数指数
        attn = e / jnp.sum(e, axis=-1, keepdims=True)                    # 复数归一化(逐行)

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
    def __init__(self, d: int, h: int, *, rngs: nnx.Rngs):
        self.ln1 = ComplexLayerNorm(d)                 # 注意力前的 Pre-LN
        self.ln2 = ComplexLayerNorm(d)                 # FFN 前的 Pre-LN
        self.attn = ComplexMultiHeadAttention(d, h, rngs=rngs)
        self.ff1 = ComplexDense(d, 2 * d, kernel_init=LINEAR_INIT, rngs=rngs)   # FFN 第一层:放大到 2d
        self.ff2 = ComplexDense(2 * d, d, kernel_init=LINEAR_INIT, rngs=rngs)   # FFN 第二层:缩回 d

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
        self.embed = ComplexDense(NL, d, kernel_init=LINEAR_INIT, rngs=rngs)

        #   2. 可学习位置编码:(Np, d) 也分成实部虚部，各半高斯
        #      作者未说明其初始化(待问)。现用复数 normal(0.01):E|pos|² = 1e-4,
        #      与作者给线性层的 normal(0.01) 同一标度(旧版 0.02,即原版 ViT 的写法,E|pos|² = 4e-4)。
        #      数值作用:一个点亮像素给嵌入贡献 W_embed[j,:],模长约 0.01·√d ≈ 0.057;
        #      旧版位置编码模长约 0.02·√d ≈ 0.11,是它的 2 倍,第一层 LayerNorm 的输入里
        #      位置编码占主导、构型信号被稀释;现在两者模长相当。
        #      仍用两个独立 key 分别抽实部、虚部(与旧版相同的抽签方式),
        #      所以同一 SEED 下其余各层参数与旧版逐位相同,只有位置编码整体缩小一半。
        k = rngs.params()
        self.pos_embed_re = nnx.Param(
            jax.random.normal(k, (Np, d)) * (0.01 / jnp.sqrt(2.0))
        )
        k = rngs.params()
        self.pos_embed_im = nnx.Param(
            jax.random.normal(k, (Np, d)) * (0.01 / jnp.sqrt(2.0))
        )

        #   3. Nl 层复数 Transformer 块(nnx.List 追踪子模块参数) 
        self.blocks = nnx.List(
            [ComplexTransformerBlock(d, h, rngs=rngs) for _ in range(Nl)]
        )


 
    def __call__(self, x):
        # x: (M, Np, NL) 实数 0/1 图片
        #   1. 嵌入:实数 @ 复数权重 = 复数  
        y = self.embed(x)                     # (M, Np, d) 复数

        #  2. 加位置编码:先组装成复数,再广播相加 
        pos = self.pos_embed_re + 1j * self.pos_embed_im   # (Np, d) 复数,组装在运行时
        y = y + pos                                        # (M, Np, d) 复数

        #   3. 逐层 Transformer  
        for block in self.blocks:
            y = block(y)                      # (M, Np, d) 复数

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
                                   ("xavier_uniform", ATTN_INIT, 2.0 / (512 + 512))]:
        Wr, Wi = complex_init_split(init_fn, jax.random.PRNGKey(7), big)
        var_abs = float(jnp.mean(Wr ** 2 + Wi ** 2))          # E|W|²
        ratio_ri = float(jnp.var(Wr) / jnp.var(Wi))           # 实部/虚部方差比,应 ≈ 1
        print(f"  {name:15s} E|W|²={var_abs:.4e}(期望 {var_exp:.4e})  "
              f"实/虚方差比={ratio_ri:.3f}  max|W|={float(jnp.max(jnp.sqrt(Wr**2 + Wi**2))):.4f}")
        assert abs(var_abs / var_exp - 1) < 0.03, f"{name} 的 E|W|² 偏离期望"
        assert abs(ratio_ri - 1) < 0.03, f"{name} 的实部、虚部方差不相等"
        if init_fn is ATTN_INIT:
            assert float(jnp.max(Wr ** 2 + Wi ** 2)) <= 2 * var_exp * (1 + 1e-5), "xavier 超出圆盘半径"
    print("  ✓ 两种初始化器的复数统计正确")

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