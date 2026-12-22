"""
holo_ln_branch.py —— 全纯 LayerNorm 读法的 branch cut 体检(离线,只前向,不训练)

全纯 LN(作者若用 NetKet holomorphic=True,LN 必须写成这样,见交接文档 53- 第 7.10 节):
    μ  = mean(y)                 复数
    v  = mean((y − μ)²)          复数"方差"(不取共轭,全纯)
    ŷ  = (y − μ)/√(v + ε) · γ + β    √ 取主值,branch cut 在 v + ε 的负实轴
跨过 branch cut 时 √ 变号 ⇒ ŷ 整体变号 ⇒ logψ 在参数空间里不连续(梯度看不见的跳变)。

本脚本:在第 0 轮的构型批次 Se₀ = S₀ ∪ N(S₀) 上,用作者初始化(seed 0/1/2)把两层 LN 都换成全纯写法做前向,
统计每个 (构型, patch) 的 v:
  · arg(v + ε) 的分布,离 branch cut 的角距离 margin = π − |arg(v + ε)|;
  · |v| / mean|y − μ|²(复数方差相对模平方方差的大小;接近 0 表示 √ 附近奇异、ŷ 被放大);
  · 每个 patch 内 arg 在构型之间的散布(散布小 ⇒ 由位置编码主导,训练要把整个 patch 的 v 转过去才会跨 cut)。
另报全纯 LN 下 logψ 的 spread 与现行 LN 对比,看前向是否还正常。

用法(项目目录下,第 57 项补充):JAX_PLATFORMS=cpu python holo_ln_branch.py [seed ...]   约 1 min;NS 取 hyperpara 默认
"""
import os
import sys
sys.path.insert(0, os.getcwd())
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from flax import nnx

import os, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
from hyperpara import net, train, Np, NL
from config import ini_config, encode_NO
from ham_NO import get_conn
import vit_complex
from vit_complex import ViTNQS, ComplexLayerNorm

REC = []                                   # 记录 (层名, v(M,Np), 实方差(M,Np))
_orig_call = ComplexLayerNorm.__call__


def holo_call(self, y):
    """全纯 LN:方差不取共轭,复数开方取主值。γ、β 用法与现行 complex 写法相同。"""
    mu = jnp.mean(y, axis=-1, keepdims=True)
    yc = y - mu
    v = jnp.mean(yc ** 2, axis=-1, keepdims=True)                 # 复数
    var_r = jnp.mean(jnp.abs(yc) ** 2, axis=-1, keepdims=True)    # 现行写法的实方差,只作参照
    REC.append((np.asarray(v[..., 0] + self.eps), np.asarray(var_r[..., 0])))
    yhat = yc / jnp.sqrt(v + self.eps)
    gamma = self.gamma_re + 1j * self.gamma_im
    beta = self.beta_re + 1j * self.beta_im
    return yhat * gamma + beta


if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    S0 = ini_config(train.NS)
    Se = set(S0)
    for s in S0:
        Se.update(get_conn(s))
    x = jnp.asarray(encode_NO(sorted(Se)))
    print(f"NS = {train.NS}, |Se₀| = {x.shape[0]}, d = {net.d}, ε = 1e-5")
    for seed in seeds:
        model = ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(seed))
        ComplexLayerNorm.__call__ = _orig_call
        lp_ref = np.asarray(model(x))
        ComplexLayerNorm.__call__ = holo_call
        REC.clear()
        lp = np.asarray(model(x))
        ComplexLayerNorm.__call__ = _orig_call
        print(f"\n=== seed {seed} ===   logψ spread(Re):现行 LN {np.ptp(lp_ref.real):.2f},全纯 LN {np.ptp(lp.real):.2f};"
              f"  有限:{np.all(np.isfinite(lp))}")
        for name, (v, var_r) in zip(["LN1", "LN2"], REC):
            ang = np.angle(v)                                           # (M, Np)
            margin = np.pi - np.abs(ang)
            ratio = np.abs(v) / var_r
            print(f"  {name}:实方差中位 {np.median(var_r):.2e};|v|/实方差 中位 {np.median(ratio):.3f}、最小 {ratio.min():.2e}")
            print(f"       离 branch cut 的角距离 margin:最小 {margin.min():.3f} rad,"
                  f"< 0.1 rad 的 (构型,patch) 占 {np.mean(margin < 0.1):.4f},< 0.5 rad 占 {np.mean(margin < 0.5):.4f}")
            for pch in range(v.shape[1]):
                a = ang[:, pch]
                # 圆周散布:以圆均值为中心的角偏差
                cm = np.angle(np.mean(np.exp(1j * a)))
                dev = np.angle(np.exp(1j * (a - cm)))
                print(f"       patch {pch}:arg 圆均值 {cm:+.3f},构型间偏差 [{dev.min():+.3f}, {dev.max():+.3f}],"
                      f"margin 最小 {margin[:, pch].min():.3f},|v|/实方差 中位 {np.median(ratio[:, pch]):.3f}")
