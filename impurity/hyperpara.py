import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Physics:
    """物理模型超参数(Anderson 杂质模型 + 自然轨道链)"""

    No: int = 1          # 杂质轨道数
    Nb: int = 39         # 浴槽格点数
    t: float = 0.5      # 浴槽内部最近邻跃迁强度(hopping)
    U: float = 2.0      # 同轨道内 ↑↓ 之间的库仑排斥(Hubbard U)
    J: float = 0.0      # 洪德耦合(Hund's coupling)
    V: float = 0.5      # 杂质与第一个浴槽格点之间的杂化强度(hybridization)
    mu: float = -1.0     # 化学势(决定杂质轨道占据数)


@dataclass(frozen=True)
class Net:
    """ViT 神经网络结构超参数"""

    d: int = 32          # 隐藏维度 / 特征维度(embedding 后的宽度)
    h: int = 4           # 多头注意力的头数(要求 d 能被 h 整除)
    Nl: int = 1          # Transformer 编码块的层数


@dataclass(frozen=True)
class Train:
    """训练与子空间扩展超参数"""

    NS: int = 256        # 子空间保留的构型数(每轮截断后的大小)
    max_iter: int = 1000 # 总迭代轮数
    lr_init: float = 1e-1    # 初始学习率(线性衰减起点)
    lr_final: float = 1e-3   # 最终学习率(线性衰减终点)
    diag_shift_init: float = 1e-1   # SR 正则化对角位移的初始值
    diag_shift_final: float = 5e-5  # SR 正则化对角位移的最终值


# ====================================================================
# 模型表:一个名字 = 一套物理参数 + 参考能量
# ====================================================================
# 选择方式:环境变量 QIM_MODEL(本模块 import 时读取),不设时为 aim1,即 Fig. 2 的单轨道模型,与之前完全相同。
# main_training.py 的 model= 开关在 import 本模块之前写入它(做法同 JW_ORDER、NO_GAUGE)。
# 双轨道参数(论文 Fig. 4 图注):U = 1.6D,J = 0.25U;μ 由半满推出,= −(3U − 5J)/2 = −1.4D(XAS/xas_ed.py 已用 ED 核对)。
# E_REF 只用于打印相对误差和误差分解,不进入训练;没有参考能量时为 nan,相对误差也随之为 nan。
MODELS = {
    "aim1":     (Physics(), -25.761016092729),                                  # Fig. 2:单轨道 Nb = 39,DMRG
    "xas2nb5":  (Physics(No=2, Nb=5, U=1.6, J=0.4, mu=-1.4), -8.6387976877),     # Fig. 4(a)–(d):双轨道 Nb = 5,ED
    # Fig. 4(e)–(h):双轨道 Nb = 39。参考能量不是 DMRG,是选态 CI(N = 2048…65536,PT2)外推值,不确定度约 1e-5(rel 2e-7);
    # 严格变分上界为 −51.885006。来源见 holistic/XAS笔记/Fig4_阶段5.md §1。
    "xas2nb39": (Physics(No=2, Nb=39, U=1.6, J=0.4, mu=-1.4), -51.88506),
}
MODEL = os.environ.get("QIM_MODEL", "aim1") or "aim1"
assert MODEL in MODELS, f"QIM_MODEL 只能是 {tuple(MODELS)},收到 {MODEL!r}"

# 实例:其他文件 import 这三个
physics, E_REF = MODELS[MODEL]
net = Net()
train = Train()

#派生量:由上面自动算出,不要手改 
L = 2 * physics.No * (physics.Nb + 1)   # 总位长度 = 总自旋轨道数(2No) × 每链格点数(Nb+1)
Np = 4 * physics.No                     # ViT 的 patch 数(每个自旋轨道占 2 行,共 4No 行)
NL = (physics.Nb + 1) // 2              # 每条链的一半长度(图片的列数),即每个 patch 的长度