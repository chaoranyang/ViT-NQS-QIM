"""
main_training.py —— 子空间扩展 + ViT 前向 + 截断 + SR 更新的主训练循环

算法(论文 Eq. (3) 子空间扩展优化 + 作者确认的执行顺序):
    每轮迭代(函数 subspace_iteration,预训练与正式训练共用同一个函数):
        1. 扩展:  Sc = { s' : <s|H|s'> != 0, s ∈ S_t }
                  Se_t = S_t ∪ Sc(去重)
        2. 前向:  对 Se_t 全部构型一次性计算 logψ(s)
        3. 截断:  按 |ψ|² 取 Se_t 中最大的 NS 个构型 → S_{t+1}
        4. 补邻:  S_{t+1} ⊂ Se_t,但其邻居可能落在 Se_t 之外。
                  补算 N(S_{t+1}) 不属于 Se_t部分 的振幅,使
                  E_loc 求和精确闭合: Σ_{s'} 覆盖 s 的全部邻居。
                  S 稳定后该集合为空,零开销。
        5. SR:    求和域是截断后的新集合 S_{t+1}(在同一个 ψ 上计算
                  p / E_loc / f / S),解 (S+λI)δ=f 后更新 θ。

    截断依据:|ψ|² = exp(2·Re logψ),故只需按 logψ 的实部排序。

整体流程:
    0. 预训练(可选,默认关闭,命令行第 4 个参数 = 1 时开启;pre_training.py):
       在小子空间 NS_PRE 上用同一个 subspace_iteration 训练 N_PRE 轮,
       让网络先有"物理的形状",使正式训练第一次截断不再由随机网络决定(调试日志第 35 项)。
       第 40 项起默认关闭:关闭时正式训练直接从随机初始化的网络开始。
    1. 正式训练:子空间重新取 ini_config(NS),网络沿用(预训练后或随机初始化的)参数,lr/λ 调度从第 0 轮开始,
       跑 train.max_iter 轮。
    初始子空间 ini_config 为活性窗口小体系精确基态的 top-NS(见 config.py)。

误差分解诊断(只读,不改变训练的任何计算):
    正式训练每轮把 E_θ 拆成 T₁(子空间)、T₂(拟合+优化)、T₃(leak),由 diag_split.SplitDiagnostics 完成;
    公式、保存内容与文件位置见 diag_split.py 文件头。终端输出(含预训练段)同时写进 logs/ 下的 .log 文件,
    npz 只记录正式训练。
    另存嵌入矩阵 W_embed 的快照与"哪些像素列在 S 中被点亮过"(只读,验证交接文档 38-40 第 3.4 节的
    "深层嵌入行梯度为零"机制),npz 字段见 run_training 中 0.4 节的注释。

运行方式:
    python main_training.py              种子 0,无预训练,正式训练跑满 train.max_iter 轮(VS Code 点运行即此)
    python main_training.py 1            种子 1
    python main_training.py 0 30         种子 0,正式训练只跑前 30 轮(冒烟测试;lr/λ 调度仍按 train.max_iter)
    python main_training.py 0 1000 512   种子 0,跑满 1000 轮,正式训练子空间 NS = 512
                                         (第 3 个参数为 NS;不传则用 hyperpara 的 train.NS。参数按位置读取,
                                          要传 NS 时前两个参数也得写上;hyperpara.py 不改,工作区保持干净,log 不带 -dirty)
    python main_training.py 0 1000 1024 1
                                         第 4 个参数 = 1:先预训练(NS_PRE / N_PRE 见 pre_training.py)再正式训练;
                                         不传或 = 0:不预训练。开启预训练时结果文件名的 commit 后加 "-pre",
                                         与无预训练的同 seed 结果区分(plot_fig2a 会把它们当作不同组)
    python main_training.py 0 1000 1024 0 logs/train_NS1024_seed0_4e0d913-dirty.npz 300
                                         第 5、6 个参数:冻结 S 续训(第 46 项,T₂ 诊断)。
                                         从来源 npz 中 snap_iter == 300 的快照取 θ₃₀₀ 与 S₃₀₁,
                                         从第 300 轮起按原 lr/λ 调度跑到第 N_ITER−1 轮,但每轮不截断(S 固定为 S₃₀₁),
                                         其余(扩展、补邻、E_loc 含 leak、SR、误差分解)照旧。
                                         结果文件名 commit 后加 "-frz300";不能与预训练同时开启。
    python main_training.py 0 1000 1024 0 logs/train_NS1024_seed0_4e0d913-dirty.npz 300 0.01
                                         第 7 个参数:λ 整体缩放(第 51 项诊断,λ(t) = 0.01 × 论文调度),
                                         文件名再加 "-lam0.01";不给时为 1(论文调度)。
    python main_training.py 0 1000 1024 0 logs/train_NS1024_seed0_4e0d913-dirty.npz 300 0.01 in
                                         第 8 个参数:SR 力向量用的局部能量(第 52 项加入)。"full"(默认)= 含 leak 的读法;
                                         "in" = 只用 S 内部分,力为 E_S(严格 Rayleigh 商)的严格梯度,文件名再加 "-ein";
                                         此时读数(打印的 E / rel、npz 的 E / rel_err)也改用 E_S,E_θ 另存 npz 的 E_theta。
                                         12-10 起 "in" 可与可变 S 同用(无 leak 读法的复现检验),不必冻结:
    python main_training.py 0 1000 1024 0 - - 1 in gauge=G1
                                         第 5–7 个参数写 "- - 1" 占位(不冻结、λ 不缩放),S 照常扩展 / 截断。
    python main_training.py 0 600 1024 0 - - 1 grad
                                         第 8 个参数 "grad"(第 103 项,读法 C):力 = 含 leak 的 E_θ 的精确梯度
                                         (对 S 外邻居振幅也求导,一次 vjp);读数仍为 E_θ。文件名加 "-egrad";
                                         [SR] 行多打印 dC = ‖f_C − f_A‖/‖f_A‖、cosC;每 50 轮打印 [C自检]。
    python main_training.py 0 1000 1024 0 - - 0.01
                                         第 5、6 个参数写 "-" = 不冻结(正常协议,S 可变),只用第 7 个参数缩放 λ
                                         (第 54 项),文件名加 "-lam0.01"。
    python main_training.py 0 1000 1024 0 logs/train_NS1024_seed0_4e0d913-dirty.npz 300 0.01 full free
                                         第 9 个参数 "free":从快照的 θ₃₀₀、S₃₀₁ 续训,但 S 照常扩展 / 截断(不冻结,第 55 项),
                                         文件名用 "-res300" 代替 "-frz300";不给或 "frozen" 时同冻结模式。
    python main_training.py 0 301 1024 0 - - 1 full frozen embed=lecun
    python main_training.py 0 1000 1024 0 sched=geo_lam
                                         调度读法(第 58 项):sched=geo_lam 为 λ 几何插值、lr 线性;sched=geo 为两者都几何;
                                         不给时线性(论文字面)。文件名加 "-schedGeoLam" / "-schedGeo"。
    python main_training.py 0 1000 1024 0 sched=both200
                                         lr 与 λ 一起在前 200 轮线性降完、之后保持(第 112 项);另有 sched=wcos100、
                                         sched=rise50,含义见 sr_jvp._SCHED_JOINT 的注释。文件名加 "-sched_both200" 等。
    python main_training.py 0 1000 1024 0 sched=lrlin_wcns150 softmax=abs solver=cg_eig
                                         目前最稳的一套基态设置(第 112 项):lr 按论文 1000 轮线性,λ 第 0–150 轮 0.05 → 0.01、
                                         150–250 轮余弦降到 5e-3 / (NS/256)、之后保持;softmax=abs 把注意力分母换成 Σ|e^s|
                                         (恒正,不会相消),文件名加 "-iSmaxAbs"。三个 NS、三个 seed 都没有发散。
                                         λ 的写法、150 轮和分母写法都不是论文写明的。
    python main_training.py 0 1000 1024 0 sr_w=uniform
                                         SR 求和权重(第 73 项):S 矩阵与力向量对 S 等权(默认 sr_w=p 为 P_θ 加权);
                                         截断与能量读数不变。文件名加 "-srwUnif"。
    python main_training.py 0 1000 1024 0 reg=rel
                                         正则读法(第 79 项):reg=rel 解 (S + λ·diag S) x = f(引文 [10] 原式);
                                         reg=scale 为第 45 项的 NetKet diag_scale 读法;不给时 S + λI。文件名加 "-regRel" / "-regScale"。
    python main_training.py 0 1000 1024 0 s0=grow [s0_m=8]
                                         初始子空间(第 76 项):逐层外扩小系统(config.ini_config_grow),每个激发深度
                                         保底 s0_m 个(默认 NS // 128);默认 s0=window 为活性窗口 top-NS。文件名加 "-S0grow"。
    python main_training.py 0 1000 1024 0 jw=img
                                         JW 线性序(第 80 项):jw=img 块内 [imp, d, b, v](图片按行 reshape);
                                         img_mirror 最后一块 [b, v, imp, d];tree42 为 [42] Fig. 3 的 [d19..d1, imp, b, v];
                                         默认 site = [imp, b, v, d]。位串与图片不变,只改费米符号。
                                         文件名加 "-jwImg" / "-jwImgM" / "-jwT42",npz 记 jw_order。
    python main_training.py 0 1000 1024 0 gauge=G2
                                         NO 轨道规范(第 90 项):h_NO → D h_NO D(c_k → σ_k c_k,↑↓ 共用),谱与 |c|² 不变,
                                         只改基态振幅的符号图样。G1 = 两条链 σ_j = (−1)^{j+1}(链键全负);G2 = v 链 (−1)^j、
                                         d 链 (−1)^{j+1}(再翻 v1,离线对尾部最优);默认 G0 = 现行。文件名加 "-gG1" / "-gG2",
                                         npz 记 no_gauge。
    python main_training.py 0 1000 1024 0 force=1
                                         力向量系数(第 82 项):force=1 为 NetKet ≤ 3.11 对复参数的写法(= 论文 Eq. S5 字面,
                                         等价于 lr 整体减半);默认 force=2 与 NetKet ≥ 3.12 一致。文件名加 "-f1",npz 记 force_coef。
    python main_training.py 0 1000 1024 0 lamT=200
                                         λ 调度长度(第 84 项):λ 在前 200 轮线性 0.1 → 5e-5、之后保持(optax transition_steps=200),
                                         lr 仍 1000 轮线性;只与 sched=linear 合用。文件名加 "-lamT200",npz 记 lam_T(默认 −1)。
    python main_training.py 0 1000 1024 0 lamb=0.9
                                         λ 按引文 [10] 原式(第 85 项):λ(t) = max(0.1·bᵗ, 5e-5),b = 0.9 时第 72 轮落地板;
                                         lr 仍 1000 轮线性;不能与 lamT 同给。文件名加 "-lamb0.9",npz 记 lam_b(默认 −1)。
    python main_training.py 0 1000 1024 0 lamT=200 lamcap=0.05
                                         【工程演示,拟合,非论文协议】(第 86 项):lamT 的直线上每步相对降幅封顶 κ = 5%,
                                         第 0–180 轮同 lamT=200,之后每步 ×0.95,第 284 轮落到 5e-5 后保持;lr 不变。
                                         只与 lamT 合用。文件名加 "-lamT200-cap0.05",npz 记 lam_cap(默认 −1)。
    python main_training.py 0 1000 1024 0 mu=0.9
                                         【工程演示,非论文协议】(第 88 项):SR 改为 SPRING,(S + λI)x_t = f + λμ·x_{t−1},
                                         λ、lr 仍按论文字面调度;[SR] 行多打印 mom、cos。只与 reg=shift、CG 冷启动合用。
                                         文件名加 "-mu0.9",npz 记 spring_mu(默认 0)。
    python main_training.py 0 400 1024 0 - - 0.01 clip=0.05
                                         【工程演示,非论文协议】(第 95 项):SR 解出的 x 若 ‖x‖/‖θ‖ > 0.05 则整体缩到 0.05
                                         再更新;[SR] 行多打印 clip(缩放倍数)。文件名加 "-clip0.05",npz 记 clip_rel(默认 −1)。
    python main_training.py 0 500 1024 0 - - 1 in muramp=100,150,0.97
                                         【工程演示,非论文协议】(第 97 项):SPRING 延迟开启,第 100 轮前普通 SR,
                                         第 100–150 轮 μ 从 0 升到 0.97(1−μ 对数线性),之后保持;λ、lr 仍按字面调度。
                                         文件名加 "-mu0.97-ramp100-150",npz 记 spring_ramp(默认 [−1, −1, −1])。
    python main_training.py 0 500 1024 0 - - 1 in hb=0.9
                                         (第 96 项):SR 之后接 heavy-ball 动量(= optax.sgd(lr, momentum=0.9)),
                                         m ← 0.9m + x,θ ← θ − lr·m;[SR] 行多打印 hb_gain、hb_cos、‖m‖/‖θ‖。
                                         文件名加 "-hb0.9",npz 记 hb_mu(默认 −1)。
    python main_training.py 0 400 1024 0 - - 1 in lamdrop=100,150,0.01
                                         【工程演示,非论文协议】(第 95 项):λ 在第 100–150 轮对数线性降到 0.01 倍后保持,lr 不变。
                                         文件名加 "-drop100-150x0.01",npz 记 lam_drop(默认 [−1, −1, −1])。
    python main_training.py 0 600 1024 0 lamT=200 ls=15
                                         (第 102 项):SR 之后接 optax 回退式线搜索
                                         (= optax.chain(optax.sgd(lr), optax.scale_by_backtracking_linesearch(max_backtracking_steps=15)),
                                         默认参数照抄 optax 0.2.2):当前 S 上的能量升高时步长乘 0.8 再试,最多回退 15 次,
                                         下一轮起始步长 ×1.5(≤ 1)。[SR] 行多打印 ls_η、ls_n(✗ = 试满未满足)、ls_dE。
                                         只与普通 SR 合用(不给 clip / hb / mu,reg=shift),只用于从头训练。
                                         文件名加 "-ls15",npz 记 ls_steps(默认 −1)与逐轮 ls_eta、ls_ntry、ls_acc。
    python main_training.py 0 600 1024 0 lamT=100 solver=cg_eig
                                         求解器开关(12-16,基础设施):cg(默认)= 参数空间 jax cg;
                                         cg_eig = 同一个 jax cg(tol 1e-5、x0 = 0、maxiter = 10·P)换到 K = ÔÔᵀ 的本征基上跑,
                                         精确算术下与 cg 逐步相同,λ 小时快约 30 倍;exact = 精确解(只作对照)。
                                         不与 SPRING、CG 热启动、第 8 个参数 grad 合用。文件名加 "-solvEig" / "-solvExact",
                                         npz 记 solver。推导与验证见 holistic/笔记/求解器开关.md。
    python main_training.py 0 1000 2048 model=xas2nb5
                                         物理模型(Fig. 4 阶段 4):model=xas2nb5 为双轨道半满 Nb = 5(参考能量 = ED),
                                         xas2nb39 为双轨道 Nb = 39(参考能量为选态 CI 外推值);参数见 hyperpara.MODELS。
                                         不给时为 aim1(Fig. 2 的单轨道)。文件名加 "-xas2nb5" 等。
                                         形如 key=value 的参数(可写在任意位置,不占位置参数的序号):
                                         初始化 / 归一化读法覆盖(第 56 项读法扫描,交接文档 53- 第 7.8 节),
                                         键为 embed / ff(normal0.01 | lecun)、pos(位置编码标准差)、ln(complex | flax),
                                         默认即现状;非默认项在文件名末尾加后缀(如 "-iEmbLecun"、"-iPos0.45"、"-iLnFlax"),
                                         npz 记录 init_cfg。续训时必须给出与来源相同的覆盖(断言检查)。
"""

import sys
import os
# JW 线性序开关(第 80 项):jw=site(默认)/ img / img_mirror / tree42。
# ham_NO 在 import 时按环境变量 JW_ORDER 建 JW 掩码表,所以必须在 import config / ham_NO 之前写入。
# 不给 jw= 时显式写 "site",避免终端里残留的环境变量悄悄改变训练。
os.environ["JW_ORDER"] = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("jw=")), "site")
# NO 轨道规范开关(第 90 项):gauge=G0(默认,现行)/ G1 / G2。同 jw=,ham_NO 在 import 时按环境变量
# NO_GAUGE 把 h_NO 换成 D h_NO D,所以必须在 import 之前写入;不给时显式写 G0,避免残留的环境变量生效。
os.environ["NO_GAUGE"] = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("gauge=")), "G0")
# 物理模型开关(Fig. 4 阶段 4):model=aim1(默认,Fig. 2 的单轨道 Nb = 39)/ xas2nb5 / xas2nb39(双轨道)。
# hyperpara 在 import 时按环境变量 QIM_MODEL 选参数,所以同样必须在 import 之前写入;不给时显式写 aim1。
os.environ["QIM_MODEL"] = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("model=")), "aim1")
import numpy as np
import jax
# x64 与 sr_jvp.py 一致,且在创建任何 jax 数组之前开启
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
from flax import nnx
import time

import os, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
from hyperpara import physics, net, train, L, Np, NL, E_REF, MODEL   # E_REF 随模型(aim1:DMRG;xas2nb5:ED;xas2nb39:选态 CI 外推)
from config import ini_config, encode_NO, K_WINDOW   # 构型初始化(活性窗口)与图片编码
from config import _intlist_to_bits                  # 大整数构型 → (N, L) 位矩阵(只用于 S 快照存盘)
from config import ini_config_grow, default_grow_m   # 第 76 项:逐层外扩小系统的 S0(开关 s0=grow)
from ham_NO import get_conn as _get_conn_raw      # 邻居查询(扩展/补邻用)
#from ham_NO import H_act_on
from functools import lru_cache
from vit_complex import ViTNQS                    # 复数版 ViT
from sr_jvp import sr_update, SrOps, make_value_fn, make_vjp_fn   # 复数 SR 更新;make_value_fn 为第 102 项线搜索用;make_vjp_fn 为第 103 项读法 C 用
from func_timer import Timers
from diag_split import SplitDiagnostics, EU_EVERY # 误差分解诊断(只读);EU_EVERY 也用作 W_embed 快照间隔
from pre_training import pre_train, NS_PRE, N_PRE  # 预训练(小 NS 上的子空间扩展 + SR)

@lru_cache(maxsize=20000)  # 后期邻居变动小，命中缓存以加速
def get_conn(s):
    return tuple(_get_conn_raw(s))

No = physics.No
Nb = physics.Nb

# ====================================================================
# 运行参数(只属于主训练脚本,不是作者配置,故不放进 hyperpara.py)
# ====================================================================
# 初始化 / 归一化读法覆盖(第 56 项):先把命令行里的 key=value 挑出来交给 vit_complex,
# 再把剩下的参数按原来的位置读取。必须在构造任何 ViTNQS 之前完成(开关在构造时读取)。
# 不给任何 key=value 时 INIT_CFG 为默认值,训练与之前逐位相同。
import vit_complex as _vc
_pos_argv, _INIT_OVER = _vc.parse_init_overrides(sys.argv[1:])
sys.argv = [sys.argv[0]] + _pos_argv
# 调度读法覆盖(第 58 项):sched=linear / geo_lam / geo,不属于初始化开关,先取出来交给 sr_jvp。
# 不给时 SCHED_MODE = "linear",与之前逐位相同。
import sr_jvp as _sr_mod
SCHED_MODE = _INIT_OVER.pop("sched", "linear")
assert SCHED_MODE in _sr_mod._SCHED_MODES or _sr_mod.parse_joint_sched(SCHED_MODE) is not None, \
    f"sched 只能是 {_sr_mod._SCHED_MODES} 或 both<T> / wcos<N> / wcns<N>(N < 200)/ rise<N> / lrlin_<前几种之一>;wcos、wcns 后可加 t<总长>、p<指数>,收到 {SCHED_MODE!r}"
_sr_mod.SCHED_MODE = SCHED_MODE
# λ 调度长度覆盖(第 84 项):lamT=T 时 λ 在前 T 轮线性降到终值 5e-5、之后保持;lr 仍按 max_iter 轮线性。
# 不给时 LAM_T = None,与之前逐位相同。读法与依据见 sr_jvp.LAM_T 的注释。
_LAMT_ARG = _INIT_OVER.pop("lamT", None)
LAM_T = int(_LAMT_ARG) if _LAMT_ARG is not None else None
if LAM_T is not None:
    assert SCHED_MODE == "linear", f"lamT 只与 sched=linear(默认)合用,收到 sched={SCHED_MODE}"
    assert 0 < LAM_T < train.max_iter, f"lamT 须在 (0, {train.max_iter}) 内,收到 {LAM_T}"
    _sr_mod.LAM_T = LAM_T
# λ 按引文 [10] 原式覆盖(第 85 项):lamb=b 时 λ(t) = max(0.1·bᵗ, 5e-5),lr 不变;不给时 LAM_B = None,与之前逐位相同。
_LAMB_ARG = _INIT_OVER.pop("lamb", None)
LAM_B = float(_LAMB_ARG) if _LAMB_ARG is not None else None
if LAM_B is not None:
    assert SCHED_MODE == "linear", f"lamb 只与 sched=linear(默认)合用,收到 sched={SCHED_MODE}"
    assert LAM_T is None, "lamb 与 lamT 不能同时给"
    assert 0.0 < LAM_B < 1.0, f"lamb 须在 (0, 1) 内,收到 {LAM_B}"
    _sr_mod.LAM_B = LAM_B
# 第 112 项:lamend=ns(随 NS 变的终值,同 sched 的 wcnsN)或一个数,替换 lamb 的地板 5e-5;只与 lamb 合用。不给时与之前逐位相同。
LAM_END = _INIT_OVER.pop("lamend", None)
assert LAM_END is None or LAM_B is not None, "lamend 只与 lamb 合用"
_sr_mod.LAM_END = LAM_END
# 第 86 项【工程演示,拟合】:lamcap=κ 给 lamT 的直线加"每步相对降幅 ≤ κ"的封顶;不给时 LAM_CAP = None,与之前逐位相同。
_LAMCAP_ARG = _INIT_OVER.pop("lamcap", None)
LAM_CAP = float(_LAMCAP_ARG) if _LAMCAP_ARG is not None else None
if LAM_CAP is not None:
    assert LAM_T is not None, "lamcap 只与 lamT 合用(封顶加在 lamT 的直线上)"
    assert 0.0 < LAM_CAP < 1.0, f"lamcap 须在 (0, 1) 内,收到 {LAM_CAP}"
    _sr_mod.LAM_CAP = LAM_CAP
# SR 求和权重覆盖(第 73 项):sr_w=p(默认,论文 P_θ 加权)/ uniform(S 上等权,"S 当 MC 样本"的读法)。
# 不给时 SR_WEIGHT = "p",与之前逐位相同。
SR_WEIGHT = _INIT_OVER.pop("sr_w", "p")
assert SR_WEIGHT in _sr_mod._SR_WEIGHTS, f"sr_w 只能是 {_sr_mod._SR_WEIGHTS},收到 {SR_WEIGHT!r}"
_sr_mod.SR_WEIGHT = SR_WEIGHT
# 正则读法覆盖(第 79 项):reg=shift(默认,S + λI)/ scale(第 45 项,NetKet diag_scale + ε₂ 底)/
# rel(引文 [10] 原式 S + λ·diag S)。不给时 REG_MODE = "shift",与之前逐位相同。
# mix<c>(第 112 项):S + λ(t)·I + c·diag S,c 为常数,如 reg=mix1e-3(NetKet 的 diag_shift 与 diag_scale 同时用)。
REG_MODE = _INIT_OVER.pop("reg", "shift")
if REG_MODE.startswith("mix"):
    _sr_mod.DIAG_SCALE_FIXED = float(REG_MODE[3:])
    assert 0.0 < _sr_mod.DIAG_SCALE_FIXED < 1.0, f"mix 的系数须在 (0, 1) 内,收到 {REG_MODE!r}"
    REG_MODE = "mix"
assert REG_MODE in _sr_mod._REG_MODES, f"reg 只能是 {_sr_mod._REG_MODES},收到 {REG_MODE!r}"
_sr_mod.REG_MODE = REG_MODE
# 力向量系数覆盖(第 82 项):force=2(默认,NetKet ≥ 3.12)/ 1(NetKet ≤ 3.11 对复参数不乘 2,论文 Eq. S5 字面)。
# 不给时 FORCE_COEF = 2.0,与之前逐位相同。
FORCE_COEF = float(_INIT_OVER.pop("force", "2"))
assert FORCE_COEF in (1.0, 2.0), f"force 只能是 1 或 2,收到 {FORCE_COEF!r}"
_sr_mod.FORCE_COEF = FORCE_COEF
# 第 88 项【工程演示,非论文协议】:mu=μ 时 SR 改为 SPRING,(S + λI) x_t = f + λμ·x_{t−1};λ、lr 仍按论文字面调度。
# 不给时 SPRING_MU = 0,不进入新分支,与之前逐位相同。读法与依据见 sr_jvp.SPRING_MU 的注释。
_MU_ARG = _INIT_OVER.pop("mu", None)
SPRING_MU = float(_MU_ARG) if _MU_ARG is not None else 0.0
# 第 97 项【工程演示,非论文协议】:muramp=t0,t1,μ 时 SPRING 延迟开启,μ 在第 t0–t1 轮从 0 升到 μ(1−μ 对数线性),之后保持。
# 不给时 SPRING_RAMP = None,与之前逐位相同。读法与依据见 sr_jvp.SPRING_RAMP 的注释。
_RAMP_ARG = _INIT_OVER.pop("muramp", None)
SPRING_RAMP = None
if _RAMP_ARG is not None:
    assert _MU_ARG is None, "muramp 不与 mu 同给(muramp 自带 μ_max)"
    _r0, _r1, _rmu = _RAMP_ARG.split(",")
    SPRING_RAMP = (int(_r0), int(_r1), float(_rmu))
    assert 0 <= SPRING_RAMP[0] < SPRING_RAMP[1], f"muramp 须满足 0 ≤ t0 < t1,收到 {SPRING_RAMP}"
    SPRING_MU = SPRING_RAMP[2]
    _sr_mod.SPRING_RAMP = SPRING_RAMP
if SPRING_MU != 0.0:
    assert 0.0 < SPRING_MU < 1.0, f"mu 须在 (0, 1) 内,收到 {SPRING_MU}"
    assert REG_MODE == "shift", f"mu 只与 reg=shift(默认)合用,收到 reg={REG_MODE}"
    assert not _sr_mod.CG_WARM_START, "mu 只与 CG 冷启动合用(动量已在右端,热启动会重复计入)"
    _sr_mod.SPRING_MU = SPRING_MU
# 第 95 项【工程演示,非论文协议】:clip=c 时 SR 解出的 x 若 ‖x‖/‖θ‖ > c 则整体缩到 c(再乘 lr 更新);
# lamdrop=t0,t1,factor 时 λ 在第 t0–t1 轮对数线性降到 factor 倍、之后保持。不给时与之前逐位相同。
# 读法与依据见 sr_jvp.CLIP_REL / sr_jvp.LAM_DROP 的注释。
_CLIP_ARG = _INIT_OVER.pop("clip", None)
CLIP_REL = float(_CLIP_ARG) if _CLIP_ARG is not None else None
if CLIP_REL is not None:
    assert CLIP_REL > 0.0, f"clip 须为正数,收到 {CLIP_REL}"
    _sr_mod.CLIP_REL = CLIP_REL
# 第 96 项【隐藏设置检验】:hb=μ 时 SR 之后接 heavy-ball 动量(nk.optimizer.Momentum 默认 β = 0.9 = optax.sgd(momentum=μ)),
# m ← μ m + x,θ ← θ − lr·m。不给时 MOMENTUM_MU = None,与之前逐位相同。读法与依据见 sr_jvp.MOMENTUM_MU 的注释。
_HB_ARG = _INIT_OVER.pop("hb", None)
MOMENTUM_MU = float(_HB_ARG) if _HB_ARG is not None else None
if MOMENTUM_MU is not None:
    assert 0.0 < MOMENTUM_MU < 1.0, f"hb 须在 (0, 1) 内,收到 {MOMENTUM_MU}"
    assert SPRING_MU == 0.0, "hb 不与 mu(SPRING)同给"
    _sr_mod.MOMENTUM_MU = MOMENTUM_MU
_DROP_ARG = _INIT_OVER.pop("lamdrop", None)
LAM_DROP = None
if _DROP_ARG is not None:
    _t0, _t1, _fac = _DROP_ARG.split(",")
    LAM_DROP = (int(_t0), int(_t1), float(_fac))
    assert 0 <= LAM_DROP[0] < LAM_DROP[1] < train.max_iter, f"lamdrop 须满足 0 ≤ t0 < t1 < {train.max_iter},收到 {LAM_DROP}"
    assert 0.0 < LAM_DROP[2] < 1.0, f"lamdrop 的倍数须在 (0, 1) 内,收到 {LAM_DROP[2]}"
    assert SCHED_MODE == "linear" and LAM_T is None and LAM_B is None, "lamdrop 只与 sched=linear 合用,且不与 lamT / lamb 同给"
    _sr_mod.LAM_DROP = LAM_DROP
# 第 102 项【隐藏设置检验】:ls=K 时 SR 之后接 optax 回退式线搜索
# (optax.chain(optax.sgd(lr), optax.scale_by_backtracking_linesearch(max_backtracking_steps=K)),默认参数照抄 optax 0.2.2)。
# 只有当前 S 上的能量升高时才缩短步长;不给时 LS_STEPS = None,与之前逐位相同。读法与依据见 sr_jvp.LS_STEPS 的注释。
_LS_ARG = _INIT_OVER.pop("ls", None)
LS_STEPS = int(_LS_ARG) if _LS_ARG is not None else None
if LS_STEPS is not None:
    assert LS_STEPS >= 0, f"ls 须为非负整数,收到 {LS_STEPS}"
    assert CLIP_REL is None and MOMENTUM_MU is None and SPRING_MU == 0.0 and REG_MODE == "shift", \
        "ls 只与普通 SR 合用(reg=shift,不给 clip / hb / mu)"
    _sr_mod.LS_STEPS = LS_STEPS
# 求解器开关(12-16,基础设施):solver=cg(默认,参数空间 CG,与之前逐位相同)| cg_eig(同一个 jax cg 换到 K = ÔÔᵀ 的
# 本征基上跑,精确算术下逐步相同,快约 30 倍)| exact(精确解,只作对照)。推导与验证见 sr_jvp.SOLVER 的注释。
SOLVER = _INIT_OVER.pop("solver", "cg")
assert SOLVER in _sr_mod._SOLVERS, f"solver 可选 {_sr_mod._SOLVERS},收到 {SOLVER!r}"
if SOLVER != "cg":
    assert SPRING_MU == 0.0 and not _sr_mod.CG_WARM_START, "solver=cg_eig / exact 不与 SPRING、CG 热启动合用(右端须在行空间内)"
_sr_mod.SOLVER = SOLVER
# 第 104 项【隐藏设置检验】:lsl=K 时 λ 回退(调度值的整步在固定 S 上升能量就把 λ 乘 2 重解,最多 K 次;每轮从调度值重来)。
# 不给时 LSL_STEPS = None,与之前逐位相同。读法与依据见 sr_jvp.LSL_STEPS 的注释。
_LSL_ARG = _INIT_OVER.pop("lsl", None)
LSL_STEPS = int(_LSL_ARG) if _LSL_ARG is not None else None
if LSL_STEPS is not None:
    assert LSL_STEPS >= 0, f"lsl 须为非负整数,收到 {LSL_STEPS}"
    assert SOLVER != "cg", "lsl 需要 solver=cg_eig 或 exact(复用同一轮的本征分解)"
    assert LS_STEPS is None and CLIP_REL is None and MOMENTUM_MU is None and SPRING_MU == 0.0 and REG_MODE == "shift", \
        "lsl 只与普通 SR 合用(reg=shift,不给 ls / clip / hb / mu)"
    _sr_mod.LSL_STEPS = LSL_STEPS
# 逐轮换入追踪(第 63 项,只读诊断):trace=1 时每轮多打印一行 [换入],列出新进入 S 的构型(p 名次、激发深度、|E_loc|、
# 主邻居是否在 S 内)与 |E_loc| 最大的构型。只在 SR 更新之后另算一遍局部能量,不改变任何训练数值。
TRACE = _INIT_OVER.pop("trace", "0") not in ("0", "")
# 初始子空间构造(第 76 项):s0=window(默认,活性窗口 k = K_WINDOW 的 top-NS)/ grow(逐层外扩小系统,
# config.ini_config_grow,每个激发深度保底 s0_m 个,默认 NS // 128)。不给时与之前逐位相同。
S0_MODE = _INIT_OVER.pop("s0", "window")
assert S0_MODE in ("window", "grow"), f"s0 只能是 window / grow,收到 {S0_MODE!r}"
_S0_M_ARG = _INIT_OVER.pop("s0_m", None)
# JW 线性序(第 80 项):已在文件开头写进环境变量、由 ham_NO 在 import 时生效,这里只取出并核对。
_jw_arg = _INIT_OVER.pop("jw", "site")
import ham_NO as _ham_NO
JW_ORDER = _ham_NO.JW_ORDER
assert JW_ORDER == _jw_arg, f"ham_NO 的 JW 序 {JW_ORDER} 与命令行 jw={_jw_arg} 不一致"
# NO 轨道规范(第 90 项):同上,已在文件开头写进环境变量,这里取出并核对(必须在 set_init_cfg 之前 pop 掉)。
_gauge_arg = _INIT_OVER.pop("gauge", "G0")
NO_GAUGE = _ham_NO.GAUGE
assert NO_GAUGE == _gauge_arg, f"ham_NO 的轨道规范 {NO_GAUGE} 与命令行 gauge={_gauge_arg} 不一致"
# 物理模型(Fig. 4 阶段 4):同上,已在文件开头写进环境变量,这里取出并核对。
_model_arg = _INIT_OVER.pop("model", "aim1")
assert MODEL == _model_arg, f"hyperpara 的模型 {MODEL} 与命令行 model={_model_arg} 不一致"
assert MODEL == "aim1" or S0_MODE == "window", "s0=grow 只写了单轨道"
INIT_CFG = _vc.set_init_cfg(**_INIT_OVER)

# 网络初始化种子:可从命令行传入,不传则为 0(VS Code 点运行即种子 0)
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
# 实际运行轮数:可从命令行第 2 个参数传入,用于冒烟测试提前停止;
# lr / λ 的线性调度仍按 train.max_iter 计算,所以提前停止不改变前若干轮的轨迹
N_ITER = min(int(sys.argv[2]), train.max_iter) if len(sys.argv) > 2 else train.max_iter
# 正式训练的子空间大小:可从命令行第 3 个参数传入(如 512、1024),不传则用 hyperpara 的 train.NS。
# 论文 Fig. 2(a) 的三个 NS 是同一套配置下的三次运行,所以 NS 当作运行参数(和 SEED 一样),hyperpara.py 不改。
NS = int(sys.argv[3]) if len(sys.argv) > 3 else train.NS
_sr_mod.SCHED_NS = NS                         # 第 112 项 sched=wcns<N>:λ 终值随 NS 变,其他调度不用
NS_FROM_CLI = len(sys.argv) > 3            # 只用于打印配置时标注来源
# 第 76 项:外扩 S0 的每深度保底名额(依赖 NS,所以放在 NS 之后);window 模式记 -1
S0_M = ((int(_S0_M_ARG) if _S0_M_ARG is not None else default_grow_m(NS))
        if S0_MODE == "grow" else -1)
assert S0_MODE == "grow" or _S0_M_ARG is None, "s0_m 只能与 s0=grow 一起给"
# 是否预训练:命令行第 4 个参数,1 = 开启,不传或 0 = 关闭(第 40 项起默认关闭)。
# 做成开关而不是注释/取消注释,使"有预训练"与"无预训练"的对照能用同一份代码(同一个 commit)跑出来。
DO_PRETRAIN = (int(sys.argv[4]) != 0) if len(sys.argv) > 4 else False
# 冻结 S 续训(第 46 项):命令行第 5 个参数 = 来源 npz 路径,第 6 个 = 冻结起点轮数(必须是来源的快照轮)。
# 不给时 FREEZE_SRC = None,行为与之前完全一样(VS Code 点运行不受影响)。
# 第 5、6 个参数写 "-" 表示不冻结(第 54 项):参数按位置读取,不冻结时也要占位,才能传后面的 LAM_SCALE。
_NO_FREEZE = ("-", "none")
FREEZE_SRC = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] not in _NO_FREEZE else None
FREEZE_IT = int(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] not in _NO_FREEZE else None
# λ 整体缩放(第 51 项,诊断用):命令行第 7 个参数,λ(t) = LAM_SCALE × 论文调度;不给时为 1.0(论文调度)。
# 通过修改 sr_jvp.LAM_SCALE 生效(sr_update 每步读取该模块变量)。
LAM_SCALE = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
if LAM_SCALE != 1.0:
    import sr_jvp as _sr_mod
    _sr_mod.LAM_SCALE = LAM_SCALE
# 力向量的局部能量(第 52 项加入):命令行第 8 个参数 "full"(默认,含 leak)或 "in"(只用 S 内,E_S 的严格梯度)。
# 通过修改 sr_jvp.ELOC_MODE 生效。"in" 时读数改用 E_S(见 subspace_iteration 第 (7) 步与 diag_split 的 readout)。
# 12-10 去掉"in 必须冻结 S"的断言:用户把无 leak 定性为复现读法(论文 S6/S7 未写明 E_loc 内层求和范围),
# 要在论文的扩展 + 截断协议下原样检验它。第 34 项(旧初始化)S 可变时塌缩的前兆:N_eff → 1、spread(S) 逐轮上升、
# 补邻数与换入数暴涨;这些在 [SR] 行与主循环行照常打印,含 leak 的 E_loc、T₃、E_U 作为旁观量照算。
ELOC_MODE = sys.argv[8] if len(sys.argv) > 8 else "full"
# 第 103 项:"grad" = 力换成含 leak 的 E_θ 的精确梯度(读法 C),读数仍为 E_θ,文件名加 "-egrad"。
assert ELOC_MODE in ("full", "in", "grad"), f"第 8 个参数只能是 full、in 或 grad,收到 {ELOC_MODE!r}"
# 从快照续训但 S 照常扩展 / 截断(第 55 项):命令行第 9 个参数 "free"。
# 冻结模式原本把"载入快照"与"不截断"绑在一起;"free" 只保留前者,用于从训练过的 θ_t 出发检验
# 正常协议下的某个改动(如 λ × 0.01 从第 0 轮起会早期发散,第 54 项)。不给或 "frozen" 时行为不变。
RESUME_MODE = sys.argv[9] if len(sys.argv) > 9 else "frozen"
assert RESUME_MODE in ("frozen", "free"), f"第 9 个参数只能是 frozen 或 free,收到 {RESUME_MODE!r}"
RESUME_FREE = (RESUME_MODE == "free")
if RESUME_FREE:
    assert FREEZE_SRC is not None, "第 9 个参数 free 需要第 5、6 个参数给出来源快照"
if ELOC_MODE != "full":
    import sr_jvp as _sr_mod
    _sr_mod.ELOC_MODE = ELOC_MODE
# 求解器开关:读法 C 的 f_C 在行空间之外,样本空间解法不适用(sr_jvp.solve_rowspace 里还有运行时断言)
assert not (SOLVER != "cg" and ELOC_MODE == "grad"), "solver=cg_eig / exact 不与第 8 个参数 grad 合用"
if FREEZE_SRC is not None:
    assert FREEZE_IT is not None, "冻结模式需要第 6 个参数:冻结起点轮数(如 300)"
    assert not DO_PRETRAIN, "冻结模式从来源快照的参数出发,不能同时开启预训练(第 4 个参数须为 0)"

# ---- 只读诊断:哪些像素列在 SR 求和域 S 中被点亮过(交接文档 38-40 第 3.4 节)----
# 第 j 列在某轮 S_{t+1} 的任一构型、任一行出现 1,则 W_embed 第 j 行在该轮有非零梯度;
# 若某列在全部轮次都没亮过,O_k(s) ≡ 0 ⇒ SR 的力与 S 矩阵对应行恒为 0 ⇒ 该行严格停在初值。
# subspace_iteration 被预训练和正式训练共用,所以在这里累积能覆盖两段;run_training 在两段交界处取快照。
# LIT_COUNT[j] = 第 j 列被点亮的轮数;LIT_PMASS[j] = 各轮"含第 j 列为 1 的构型的 |ψ|² 归一化概率之和"的最大值
# (即 3.4.2 节 δ_j ∝ p_j/λ 中的 p_j 曾经达到的最大值)。
LIT_COUNT = np.zeros(NL, dtype=np.int64)
LIT_PMASS = np.zeros(NL)


# ====================================================================
# 一轮子空间扩展迭代(预训练与正式训练共用)
# ====================================================================
def subspace_iteration(model, S, NS_t, it, ops, timers, tag="iter", freeze=False):
    """
    执行一轮"扩展 → 前向 → 截断 → 补邻 → SR 更新",并打印本轮监控行。
    freeze=True(冻结 S 续训,第 46 项):跳过按 |ψ|² 的截断,S_next = S(SR 求和域固定);
    其余步骤不变。此时传入的 S 应恰为 NS_t 个构型。

    参数:
        model  : 当前网络
        S      : 本轮的子空间 S_t(大整数列表)
        NS_t   : 截断保留的构型数(预训练用 NS_PRE,正式训练用 NS)
        it     : 轮数(sr_update 据此计算 lr / λ 的线性调度)
        ops    : SrOps 预编译算子
        timers : 计时器
        tag    : 监控行的前缀("iter" 或 "预训练"),便于在 log 里区分两段
    返回:
        model_new  : SR 更新后的网络
        S_next     : 截断后的子空间 S_{t+1}(本轮 SR 的求和域)
        E          : E_θ(在 S_{t+1} 上、更新前的 θ 计算)
        info       : sr_update 返回的监控与诊断量
        Se_idx2    : 构型 → logpsi_all 下标(覆盖 Se ∪ 补邻,供诊断用)
        logpsi_all : Se ∪ 补邻 的 logψ(与 sr_update 用的是同一组,供诊断用)
    """
    # ---- (1) 扩展:收集 S 的一跳邻域 ----
    # 只关心"键"(构型本身),不存矩阵元;矩阵元在 SR 阶段临时计算。
    with timers.scope("expand"):
        Se_set = set(S)
        for s in S:
            Se_set.update(get_conn(s))

    # ---- (2) 定序 + 建索引 ----
    Se_list = sorted(Se_set)                  # 本轮唯一稳定索引
    Se_idx = {v: i for i, v in enumerate(Se_list)}   # 大 int -> 下标

    # ---- (3) 编码成图片 + 一次性前向 ----
    with timers.scope("encode"):
        bits_se = encode_NO(Se_list)          # (N_se, Np, NL) 0/1 图片

    x_jax = jnp.asarray(bits_se)

    with timers.scope("forward"):
        # pad 到 256 的倍数:固定前向批量形状,避免每轮 |Se| 变化触发反复重编译
        N_se = bits_se.shape[0]
        pad = (-N_se) % 256
        if pad:
            bits_se_pad = np.pad(bits_se, ((0, pad), (0, 0), (0, 0)))
        else:
            bits_se_pad = bits_se

        _, st_now = nnx.split(model)
        vec_now, _ = jax.flatten_util.ravel_pytree(st_now)
        logpsi_pad = ops.forward(vec_now, jnp.asarray(bits_se_pad))
        logpsi_raw = logpsi_pad[:N_se]        # 裁掉 pad 行,(N_se,) 复数 logψ

    # shift 之前记录原始展宽:发散预警指标,健康态 ≤ ~30
    raw_spread = float(jnp.max(jnp.real(logpsi_raw)) - jnp.min(jnp.real(logpsi_raw)))
    # 按实部平移(相位不动):整体重标度 ψ -> e^{-c} ψ,不改变概率与 ψ(s')/ψ(s) 比值。
    # 补算的邻居必须共用同一个平移常数 shift_c,否则 ψ(s')/ψ(s) 全部错位。
    shift_c = jnp.max(jnp.real(logpsi_raw))
    logpsi_se = logpsi_raw - shift_c

    # ---- (4) 截断:按 |ψ|² 取 Se 中前 NS_t 个 → 下一轮子空间 S_next ----
    # 截断用当前 θ 的波函数(与论文一致);S_next 即本轮 SR 的求和域。
    prob = np.asarray(jnp.exp(2.0 * jnp.real(logpsi_se)))   # 相对权重
    prob_norm = prob / prob.sum()                           # 归一化概率
    if freeze:
        # 冻结:不排序,S_next 就是传入的 S。S ⊂ Se 恒成立(Se = S ∪ N(S)),故每个构型都有下标。
        # top_idx 仍要给出(S_next 在 Se 中的行号),供下面取图片 x_Snext、取 p_S 等共用代码使用。
        # 构型顺序与 S 一致;E、SR 只依赖集合本身,与顺序无关。
        top_idx = np.asarray([Se_idx[s] for s in S])
        S_next = list(S)
    else:
        top_idx = np.argsort(-prob_norm)[:NS_t]
        S_next = [Se_list[i] for i in top_idx]

    # ---- (5) 补邻:S_next 的邻居中不属于 Se 的部分 ----
    # S_next ⊂ Se,但它的邻居可能落在 Se 之外，N(N(S))邻居的邻居。
    # 只有补齐这一小块,才能在 S_next 上精确计算 E_loc(s) = Σ_{s'} H_{ss'} ψ(s')/ψ(s)。
    # 截断换血时补邻尤其明显 → S 稳定后 extra_set ⊆ Se 恒成立 → extra_list 为空 → 本步零开销(不触发前向)。
    with timers.scope("extra"):
        # S_next里有来自S和N(S)的，只有来自N(S)的需要补充邻居，来自S的元素的邻居已经包含在Se
        new_cfgs = set(S_next) - set(S) # 在 S_next 里、但不在 S 里的元素
        extra_set = set()
        for s in new_cfgs:
            extra_set.update(get_conn(s))
        extra_list = sorted(extra_set - Se_set)
        n_extra = len(extra_list)

        if n_extra:
            bits_e = encode_NO(extra_list)
            pad_e = (-n_extra) % 256
            if pad_e:
                bits_e = np.pad(bits_e, ((0, pad_e), (0, 0), (0, 0)))
            # 与 Se 共用同一个平移常数 shift_c
            lp_e = np.asarray(
                ops.forward(vec_now, jnp.asarray(bits_e))[:n_extra]
            ) - shift_c
            logpsi_all = np.concatenate([np.asarray(logpsi_se), lp_e])
        else:
            logpsi_all = np.asarray(logpsi_se)

        # 合并查找表:Se 原有下标 + 新增邻居接在其后
        Se_idx2 = dict(Se_idx)
        for k, v in enumerate(extra_list):
            Se_idx2[v] = N_se + k

    # ---- (6) SR 参数更新:求和域 = 截断后的新集合 S_next ----
    # 与论文顺序一致:先扩展、后截断,再在新集合上计算
    # p / E_loc / f / S 并更新 θ(仍使用本轮前向得到的同一个 ψ)。
    x_Snext = x_jax[jnp.asarray(top_idx)]      # S_next 的图片 = Se_list[top_idx] 对应行

    # 第 102 项:线搜索用的 value_fn = 固定 S_next 上的能量(复用本轮已编码的图片,形状不变,不重新编译)。
    # 不开线搜索时传 None,sr_update 不进入新分支。
    value_fn = None
    if LS_STEPS is not None or LSL_STEPS is not None:     # 第 104 项 λ 回退用同一个 value_fn
        value_fn = make_value_fn(ops, bits_se_pad, N_se, bits_e if n_extra else None, n_extra,
                                 S_next, Se_idx2)

    # 第 103 项:读法 C 需要对 S ∪ R 的前向做 vjp,复用本轮已编码的 Se 图片与补邻图片(下标与 Se_idx2 一致)。
    # 不是 grad 时传 None,sr_update 不进入新分支。
    vjp_fn = None
    if ELOC_MODE == "grad":
        vjp_fn = make_vjp_fn(ops, bits_se_pad, N_se, bits_e if n_extra else None, n_extra)

    model, E, info = sr_update(model, S_next, Se_idx2, x_Snext, logpsi_all,
                               it, timers=timers, ops=ops, value_fn=value_fn, vjp_fn=vjp_fn)

    # ---- (6b) 只读诊断:本轮 S_next 中各像素列是否被点亮、点亮构型的概率质量(不影响训练)----
    # lit_mask[n, j] = 第 n 个构型的 4 行中第 j 列是否有 1;p_S 为 S_next 上归一化的 |ψ|²(SR 用的同一组权重)
    lit_mask = np.asarray(bits_se[top_idx]).any(axis=1)          # (NS_t, NL) bool
    p_S = prob[top_idx] / prob[top_idx].sum()
    LIT_COUNT[:] += lit_mask.any(axis=0)
    np.maximum(LIT_PMASS, p_S @ lit_mask, out=LIT_PMASS)

    # ---- (6c) 只读诊断:逐轮换入追踪(trace=1,第 63 项)----
    # 用 SR 同一组 logψ(logpsi_all,共用平移常数)重算 S_next 上的 E_loc,只读,不影响训练。
    if TRACE:
        _trace_entries(S, S_next, Se_idx2, logpsi_all, it)

    # ---- (7) 本轮监控:与 DMRG 参考能量 E_REF 对照 ----
    # E 已在 S_next 上求得;参数更新要到下一轮前向才生效。
    # 只打印主循环独有的量;λ / lr / N_eff / max|E_loc| / ‖δ‖/‖θ‖ / resid
    # 由 sr_jvp.py 的 [SR] 行输出,此处不再重复。
    # 读数:默认(full)为 E_θ(含 leak);ELOC_MODE = in 时为 E_S = ⟨ψ_S|H|ψ_S⟩/⟨ψ_S|ψ_S⟩,
    # 即损失本身(变分,≥ E_exact(S))。不改 E 本身:diag.step 仍需要 E_θ 来做 T₁+T₂+T₃ 恒等式检查。
    E_read = info["E_S"] if ELOC_MODE == "in" else E
    rel_err = abs(E_read - E_REF) / abs(E_REF)
    overlap = len(set(S) & set(S_next))       # 旧构型保留数
    max_prob = float(prob_norm[top_idx].max())   # 冻结时 top_idx 不按概率排序,取 max 与正常模式含义一致
    print(
        f"{tag} {it:4d}: "
        f"|Se|={N_se:6d}  "
        f"补邻={n_extra:5d}  "
        f"保留={overlap:3d}/{NS_t}  "
        f"pmax={max_prob:.3e}  "
        f"spread={raw_spread:5.1f}  "
        f"E={E_read:.10f}  "
        f"rel={rel_err:.3e}"
    )
    return model, S_next, E, info, Se_idx2, logpsi_all


def _trace_entries(S_old, S_next, Se_idx2, logpsi_all, it):
    """第 63 项诊断:打印本轮新进入 S 的构型与 |E_loc| 最大的构型(只读)。
    每个构型给出:p 名次(S_next 内按 |ψ|² 降序)、激发深度 d、|E_loc|、log10 p、
    主邻居(对 E_loc 贡献最大的 s' ≠ s)是否在 S_next 内、|ψ(s')/ψ(s)|。"""
    from config import excitation_depth
    from ham_NO import H_act_on
    lp = np.asarray(logpsi_all)
    lpS = np.array([lp[Se_idx2[s]] for s in S_next])
    pS = np.exp(2 * lpS.real); pS /= pS.sum()
    order = np.argsort(-pS); rank = np.empty(len(S_next), int); rank[order] = np.arange(1, len(S_next) + 1)
    pos = {s: a for a, s in enumerate(S_next)}

    def one(a):
        s = S_next[a]; i = Se_idx2[s]; acc = 0j; best = (0.0, None)
        for sp, c in H_act_on(s).items():
            t = c * np.exp(lp[Se_idx2[sp]] - lp[i]); acc += t
            if sp != s and abs(t) > best[0]:
                best = (abs(t), sp)
        sp = best[1]
        ratio = float(np.exp((lp[Se_idx2[sp]] - lp[i]).real))
        return (f"#{rank[a]} d{excitation_depth(s)} |E|={abs(acc):.1f} lgp={np.log10(pS[a]):.1f} "
                f"主邻{'内' if sp in pos else '外'}×{ratio:.1f}"), abs(acc)

    new = [pos[s] for s in set(S_next) - set(S_old)]
    n_out = len(set(S_old) - set(S_next))
    descr = [one(a) for a in sorted(new, key=lambda a: rank[a])]
    # |E_loc| 最大者:只在 |E_loc| 可能大的小振幅构型里找会漏,故对全部 S_next 计算(约等于一次 compute_eloc)
    allE = [one(a) for a in range(len(S_next))]
    amax = int(np.argmax([e for _, e in allE]))
    print(f"          [换入] 第 {it} 轮 新 {len(new)} / 出 {n_out}: " + ("; ".join(d for d, _ in descr) if descr else "—")
          + f" | max|E_loc|: {allE[amax][0]}{'(新)' if amax in new else ''}")


def embed_W(model):
    """嵌入层权重 W_embed = W_re + i W_im,形状 (NL, d):第 j 行 = 第 j 列像素(链深度 j)对应的 d 维向量。只读。"""
    return np.asarray(model.embed.W_re.value) + 1j * np.asarray(model.embed.W_im.value)


def param_vec(model):
    """全部网络参数展平成一维实数组(与 SrOps / sr_update 用同一种 nnx.split + ravel_pytree 顺序)。只读。
    离线恢复:用同一份 hyperpara 新建 ViTNQS,nnx.split + ravel_pytree 拿到 unravel,
    nnx.merge(graphdef, unravel(vec)) 即得到存盘时的网络(初始化 seed 无关,参数全部被覆盖)。"""
    _, st = nnx.split(model)
    vec, _ = jax.flatten_util.ravel_pytree(st)
    return np.asarray(vec)


def run_training():
    """预训练 + 正式训练(子空间展开 + 截断 + SR 参数更新)。"""

    start_time = time.perf_counter()
    # ---- 误差分解诊断器:放在最前面,此后的全部 print(含预训练段)同时写进 logs/ 下的 log 文件 ----
    # 开启预训练时文件名 commit 后加 "-pre",与同 seed 的无预训练结果区分
    # 冻结模式文件名加 "-frz{起点}",与同 seed 的正常训练区分(unique_base_path 另有防重名)
    # 续训但不冻结(第 9 个参数 free)用 "-res{起点}",与冻结的 "-frz{起点}" 区分
    name_tag = "-pre" if DO_PRETRAIN else (
        (f"-res{FREEZE_IT}" if RESUME_FREE else f"-frz{FREEZE_IT}") if FREEZE_SRC is not None else "")
    if MODEL != "aim1":
        name_tag = f"-{MODEL}" + name_tag     # Fig. 4 阶段 4:双轨道结果与 Fig. 2 的结果区分
    if LAM_SCALE != 1.0:
        name_tag += f"-lam{LAM_SCALE:g}"      # 如 "-frz300-lam0.01",与论文调度的结果区分
    if ELOC_MODE == "in":
        name_tag += "-ein"                    # 如 "-frz300-lam0.01-ein":力向量只用 S 内局部能量
    elif ELOC_MODE == "grad":
        name_tag += "-egrad"                  # 第 103 项:力 = 含 leak 的 E_θ 的精确梯度(读法 C)
    name_tag += _vc.init_cfg_tag()            # 非默认读法(第 56 项),如 "-iEmbLecun";默认时为空
    if SCHED_MODE != "linear":
        name_tag += {"geo_lam": "-schedGeoLam", "geo": "-schedGeo"}.get(SCHED_MODE, f"-sched_{SCHED_MODE}")   # 第 58、112 项:调度读法
    if LAM_T is not None:
        name_tag += f"-lamT{LAM_T}"           # 第 84 项:λ 只在前 LAM_T 轮内降完
    if LAM_CAP is not None:
        name_tag += f"-cap{LAM_CAP:g}"        # 第 86 项(工程演示):每步相对降幅封顶 κ
    if LAM_B is not None:
        name_tag += f"-lamb{LAM_B:g}"         # 第 85 项:λ = max(λ₀·bᵗ, λ_min)(引文 [10] 原式)
        name_tag += f"-end{LAM_END}" if LAM_END is not None else ""    # 第 112 项:λ 的地板
    if SR_WEIGHT != "p":
        name_tag += "-srwUnif"                # 第 73 项:SR 对 S 等权
    if REG_MODE != "shift":
        name_tag += {"scale": "-regScale", "rel": "-regRel", "mix": f"-regMix{_sr_mod.DIAG_SCALE_FIXED:g}"}[REG_MODE]   # 第 79 项:正则读法
    if TRACE:
        name_tag += "-trace"                  # 第 63 项:逐轮换入追踪(只读诊断)
    if S0_MODE == "grow":
        name_tag += "-S0grow" + ("" if S0_M == default_grow_m(NS) else f"m{S0_M}")   # 第 76 项:外扩 S0
    if JW_ORDER != "site":
        name_tag += {"img": "-jwImg", "img_mirror": "-jwImgM", "tree42": "-jwT42"}[JW_ORDER]   # 第 80 项:JW 序
    if NO_GAUGE != "G0":
        name_tag += f"-g{NO_GAUGE}"           # 第 90 项:NO 轨道规范
    if FORCE_COEF != 2.0:
        name_tag += "-f1"                     # 第 82 项:力向量系数 1(NetKet ≤ 3.11 写法)
    if SPRING_MU != 0.0:
        name_tag += f"-mu{SPRING_MU:g}"       # 第 88 项(工程演示):SPRING 动量 μ
    if SPRING_RAMP is not None:
        name_tag += f"-ramp{SPRING_RAMP[0]}-{SPRING_RAMP[1]}"   # 第 97 项(工程演示):SPRING 延迟开启的时间窗
    if LAM_DROP is not None:
        name_tag += f"-drop{LAM_DROP[0]}-{LAM_DROP[1]}x{LAM_DROP[2]:g}"   # 第 95 项(工程演示):λ 平滑降到 factor 倍
    if CLIP_REL is not None:
        name_tag += f"-clip{CLIP_REL:g}"      # 第 95 项(工程演示):步长截断 ‖x‖/‖θ‖ ≤ c
    if MOMENTUM_MU is not None:
        name_tag += f"-hb{MOMENTUM_MU:g}"     # 第 96 项:heavy-ball 动量 μ
    if LS_STEPS is not None:
        assert FREEZE_SRC is None, "ls 只用于从头训练(线搜索的 η 状态不随快照续训)"
        name_tag += f"-ls{LS_STEPS}"          # 第 102 项:optax 回退式线搜索,最多回退 K 次
    if LSL_STEPS is not None:
        assert FREEZE_SRC is None, "lsl 只用于从头训练"
        name_tag += f"-lsl{LSL_STEPS}"        # 第 104 项:λ 回退,最多 K 次
    if SOLVER != "cg":
        name_tag += {"cg_eig": "-solvEig", "exact": "-solvExact"}[SOLVER]   # 求解器开关(12-16)
    # readout:npz 的 E / rel_err 记哪个能量(scan_logs 读 rel_err)。in 模式记 E_S,E_θ 另存 E_theta。
    diag =SplitDiagnostics(NS, SEED, train.max_iter, N_ITER, E_REF, name_tag=name_tag,
                           readout=("E_S" if ELOC_MODE == "in" else "E_theta"))
    # ---- 本次运行生效的全部配置(写进 log 开头,便于事后核对,不必再靠 commit 号去查 hyperpara.py)----
    print(f"[配置] 模型:    {MODEL},E_REF = {E_REF:.10f}")
    print(f"[配置] physics: No={physics.No}, Nb={physics.Nb}, t={physics.t}, U={physics.U}, "
          f"J={physics.J}, V={physics.V}, mu={physics.mu}")
    print(f"[配置] net:     d={net.d}, h={net.h}, Nl={net.Nl}")
    print(f"[配置] 初始化:  embed={INIT_CFG['embed']}, ff={INIT_CFG['ff']}, pos 标准差={INIT_CFG['pos']:g}, "
          f"LN={INIT_CFG['ln']}, final_ln={INIT_CFG['final_ln']}, pos_spin={INIT_CFG['pos_spin']}, attn_bias={INIT_CFG['attn_bias']}, ln_eps={INIT_CFG['ln_eps']:g}(0 = 跟随写法), softmax={INIT_CFG['softmax']}" + ("(默认,作者配置 + 现状)" if not _INIT_OVER else f"(读法扫描覆盖 {_INIT_OVER})"))
    print(f"[配置] train:   NS={NS}({'命令行' if NS_FROM_CLI else 'hyperpara'}),max_iter={train.max_iter}, "
          f"lr {train.lr_init}→{train.lr_final}, λ {train.diag_shift_init}→{train.diag_shift_final}")
    pre_str = (f"预训练 开启(NS_PRE={NS_PRE}, N_PRE={N_PRE})" if DO_PRETRAIN
               else f"预训练 关闭(NS_PRE={NS_PRE}, N_PRE={N_PRE} 不生效)")
    print(f"[配置] 运行:    SEED={SEED}, N_ITER={N_ITER};{pre_str};窗口 K_WINDOW={K_WINDOW}")
    print(f"[配置] S0:      " + ("活性窗口 top-NS(默认)" if S0_MODE == "window"
                                 else f"逐层外扩小系统(s0=grow),每深度保底 m={S0_M}"))
    import ham_NO as _ham
    print(f"[配置] JW 序:   {_ham.JW_ORDER}" + ("(默认,块内 [imp, b, v, d] = 位串存储顺序)" if _ham.JW_ORDER == "site"
          else f"(第 80 项,块内 site_no 顺序 {_ham.jw_block_orders()[0][:3]}…;位串与图片不变,只改费米符号)"))
    print(f"[配置] 轨道规范: {_ham.GAUGE}" + ("(默认,NO_naive 的 eigh + Lanczos 约定,链键全为 +β)" if _ham.GAUGE == "G0"
          else f"(第 90 项,h_NO → D h_NO D,翻转的 site_no = {[k for k, s in enumerate(_ham.gauge_signs()) if s < 0]})"))
    import sr_jvp as _sr
    reg_str = {"shift": "S + λ·I(diag_shift=λ)",
               "scale": f"S + λ·diag(S) + {_sr.DIAG_SHIFT_FIXED}·I(diag_scale=λ)",
               "rel": "S + λ·diag(S)(纯相对正则,引文 [10] 原式,第 79 项)",
               "mix": f"S + λ·I + {_sr.DIAG_SCALE_FIXED:g}·diag(S)(第 112 项,后一项是我们加的)"}[_sr.REG_MODE]
    print(f"[配置] SR:      正则 {reg_str};CG {'热启动' if _sr.CG_WARM_START else '冷启动 x0=0'};"
          f"λ 缩放 LAM_SCALE = {_sr.LAM_SCALE:g}{'(论文调度)' if _sr.LAM_SCALE == 1.0 else '(诊断,偏离论文)'};"
          f"力向量 E_loc = {_sr.ELOC_MODE}{ {'full': '(含 leak,论文写法)', 'grad': '(第 103 项读法 C:含 leak 的 E_θ 的精确梯度,含 S 外邻居振幅的导数;读数 E_θ)'}.get(_sr.ELOC_MODE, '(只用 S 内 = 无 leak,E_S 严格梯度;读数 E / rel 为 E_S)')};"
          f"求和权重 {_sr.SR_WEIGHT}{'(P_θ 加权,论文 Eq. S6–S7)' if _sr.SR_WEIGHT == 'p' else '(S 上等权,读法检验,偏离论文文字)'}")
    print(f"[配置] 力向量:  系数 FORCE_COEF = {_sr.FORCE_COEF:g}"
          + ("(默认,NetKet ≥ 3.12 写法)" if _sr.FORCE_COEF == 2.0
             else "(第 82 项,NetKet ≤ 3.11 对复参数的写法 = 论文 Eq. S5 字面,等价于 lr 整体减半)"))
    if _sr.SPRING_MU > 0:   # 默认不打印,log 开头与之前一致
        print(f"[配置] SPRING:  μ = {_sr.SPRING_MU:g},(S + λI)x_t = f + λμ·x_{{t−1}}(第 88 项,工程演示,非论文协议;"
              f"持续方向 λ_eff → (1−μ)λ = {1 - _sr.SPRING_MU:g}λ)")
    if _sr.SPRING_RAMP is not None:
        print(f"[配置] SPRING 延迟开启: 第 {_sr.SPRING_RAMP[0]}–{_sr.SPRING_RAMP[1]} 轮 μ 从 0 升到 {_sr.SPRING_RAMP[2]:g}"
              f"(1−μ 对数线性;第 97 项,工程演示,非论文协议)"
              + "".join(f";第 {t} 轮 μ={_sr.spring_mu_at(t):.4f}" for t in (0, 100, 101, 125, 150, 300)))
    if _sr.CLIP_REL is not None:   # 默认不打印,log 开头与之前一致
        print(f"[配置] 步长截断: ‖x‖/‖θ‖ > {_sr.CLIP_REL:g} 时整体缩到 {_sr.CLIP_REL:g}(第 95 项,工程演示,非论文协议)")
    if _sr.SOLVER != "cg":   # 默认不打印,log 开头与之前一致
        print(f"[配置] 求解器: {_sr.SOLVER}(在 K = ÔÔᵀ 的本征基上解;"
              + ("同一个 jax cg,tol 1e-5、x0 = 0、maxiter = 10·P" if _sr.SOLVER == "cg_eig" else "精确解,只作对照")
              + ";见 holistic/笔记/求解器开关.md)")
    if _sr.LSL_STEPS is not None:   # 默认不打印,log 开头与之前一致
        print(f"[配置] λ 回退: 调度值整步在固定 S 上不满足 Armijo(slope_rtol={_sr.LS_SLOPE_RTOL:g})时 λ ×{_sr.LSL_FACTOR:g} 重解,"
              f"最多 {_sr.LSL_STEPS} 次;η 固定 1;每轮从调度值重来(第 104 项)")
    if _sr.LS_STEPS is not None:   # 默认不打印,log 开头与之前一致
        print(f"[配置] 线搜索: optax 回退式(Armijo),max_backtracking_steps={_sr.LS_STEPS},"
              f"decrease={_sr.LS_DECREASE:g},increase={_sr.LS_INCREASE:g},max_lr={_sr.LS_MAX_LR:g},"
              f"slope_rtol={_sr.LS_SLOPE_RTOL:g};判据看固定 S 上的 {'E_S' if ELOC_MODE == 'in' else 'E_θ'}(第 102 项)")
    if _sr.MOMENTUM_MU is not None:   # 默认不打印,log 开头与之前一致
        print(f"[配置] heavy-ball 动量: μ = {_sr.MOMENTUM_MU:g},m ← μm + x,θ ← θ − lr·m"
              f"(第 96 项;= optax.sgd(lr, momentum=μ),持续方向步长 ×{1 / (1 - _sr.MOMENTUM_MU):g})")
    if _sr.LAM_DROP is not None:
        print(f"[配置] λ 平滑下降: 第 {_sr.LAM_DROP[0]}–{_sr.LAM_DROP[1]} 轮对数线性降到 {_sr.LAM_DROP[2]:g} 倍后保持"
              f"(第 95 项,工程演示,非论文协议)"
              + "".join(f";第 {t} 轮 λ={_sr.schedule(t)[1] * _sr.LAM_SCALE:.2e}" for t in (0, 100, 125, 150, 300, 399)))
    print(f"[配置] 调度:    {_sr.SCHED_MODE}" + {"linear": "(lr、λ 都线性插值,默认)",
          "geo_lam": "(λ 几何插值、lr 线性,第 58 项读法)", "geo": "(lr、λ 都几何插值,第 58 项读法)"}.get(_sr.SCHED_MODE,
          "(lr 1000 轮线性,λ 提前走完后保持,第 112 项)" if _sr.SCHED_MODE.startswith("lrlin_") else "(lr、λ 一起提前走完后保持,第 112 项)")
          + (f";λ 只在前 {_sr.LAM_T} 轮线性降到终值、之后保持,lr 仍 {train.max_iter} 轮(第 84 项读法)"
             if _sr.LAM_T is not None else "")
          + (f";每步相对降幅封顶 κ = {_sr.LAM_CAP:g}、落到终值后保持(第 86 项,工程演示 / 拟合,非论文协议)"
             if _sr.LAM_CAP is not None else "")
          + (f";λ = max(λ₀·bᵗ, λ_min),b = {_sr.LAM_B:g}(引文 [10] 原式,第 85 项读法),lr 仍 {train.max_iter} 轮线性"
             if _sr.LAM_B is not None else "")
          + "".join(f";第 {t} 轮 lr={_sr.schedule(t)[0]:.2e} λ={_sr.schedule(t)[1]:.2e}"
                    for t in ((0, 25, 50, 75, 100, 150, 200, 300, train.max_iter - 1)
                              if _sr.LAM_B is not None or _sr.parse_joint_sched(_sr.SCHED_MODE) is not None
                              else (0, 300, 700, train.max_iter - 1) if _sr.LAM_T is None
                              else (0, 100, 150, 180, 190, 200, 220, 250, 270, 284, 300, 999) if _sr.LAM_CAP is not None
                              else (0, 100, _sr.LAM_T - 1, _sr.LAM_T, 300, 700, train.max_iter - 1))))
    if FREEZE_SRC is not None and RESUME_FREE:
        print(f"[配置] 续训:    来源 {FREEZE_SRC} 第 {FREEZE_IT} 轮快照(θ_{FREEZE_IT} 与 S_{FREEZE_IT + 1});"
              f"第 {FREEZE_IT}–{N_ITER - 1} 轮 S 照常扩展 / 截断(不冻结),lr/λ 按原调度")
    elif FREEZE_SRC is not None:
        print(f"[配置] 冻结 S:  来源 {FREEZE_SRC} 第 {FREEZE_IT} 轮快照(θ_{FREEZE_IT} 与 S_{FREEZE_IT + 1});"
              f"第 {FREEZE_IT}–{N_ITER - 1} 轮不截断,lr/λ 按原调度")

    # ---- 0. 初始化 ViT 模型 ----
    model = ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(SEED))

    # ---- 0.1 预编译算子容器(全程只建一次,消除逐轮 trace/编译)----
    # SrOps 构造函数只做 nnx.split + ravel;真正的 jit 编译在首次调用时发生。
    # 预训练与正式训练的 NS 不同,雅可比的批量形状不同,各编译一次。
    ops = SrOps(model)

    # ---- 0.15 冻结模式:从来源快照恢复 θ 与 S(第 46 项)----
    # 来源 npz 的 snap_theta[k] 是第 snap_iter[k] 轮 SR 更新之前的参数 θ_t,snap_S[k] 是用它截断出的 S_{t+1};
    # 两者配对后,第 t 轮的 E = E(θ_t, S_{t+1}) 应与来源 log 第 t 轮一致(自检)。
    # 网络先按 SEED 随机初始化只是为了拿到结构(graphdef);参数随后被快照整体覆盖。
    S_frozen = None
    start_it = 0
    if FREEZE_SRC is not None:
        from config import _bits_to_intlist
        src = np.load(FREEZE_SRC)
        assert int(src["SEED"]) == SEED, f"来源 SEED={int(src['SEED'])} 与命令行 SEED={SEED} 不一致"
        assert int(src["NS"]) == NS, f"来源 NS={int(src['NS'])} 与命令行 NS={NS} 不一致"
        src_cfg = _vc.init_cfg_from_npz(src)
        assert src_cfg == INIT_CFG, f"来源初始化读法 {src_cfg} 与本次 {INIT_CFG} 不一致(续训时要给出同样的 key=value)"
        # 第 80 项:续训必须与来源同一 JW 序(第 80 项之前的 npz 没有该字段,即 site 序)
        src_jw = str(src["jw_order"]) if "jw_order" in src.files else "site"
        assert src_jw == JW_ORDER, f"来源 JW 序 {src_jw} 与本次 {JW_ORDER} 不一致(续训时要给出同样的 jw=)"
        # 第 90 项:续训必须与来源同一轨道规范(第 90 项之前的 npz 没有该字段,即 G0)
        src_g = str(src["no_gauge"]) if "no_gauge" in src.files else "G0"
        assert src_g == NO_GAUGE, f"来源轨道规范 {src_g} 与本次 {NO_GAUGE} 不一致(续训时要给出同样的 gauge=)"
        # 第 82 项:续训必须与来源同一力向量系数(第 82 项之前的 npz 没有该字段,即 2.0)
        src_fc = float(src["force_coef"]) if "force_coef" in src.files else 2.0
        assert src_fc == FORCE_COEF, f"来源力向量系数 {src_fc:g} 与本次 {FORCE_COEF:g} 不一致(续训时要给出同样的 force=)"
        k_hit = np.where(src["snap_iter"] == FREEZE_IT)[0]
        assert k_hit.size == 1, f"来源快照轮为 {src['snap_iter'].tolist()},没有第 {FREEZE_IT} 轮"
        k = int(k_hit[0])
        theta_src = np.asarray(src["snap_theta"][k])
        assert theta_src.size == ops.P, f"来源参数个数 {theta_src.size} ≠ 当前网络 {ops.P}(网络结构不同)"
        model = nnx.merge(ops.graphdef, ops.unravel(jnp.asarray(theta_src)))
        S_frozen = _bits_to_intlist(src["snap_S"][k])
        assert len(set(S_frozen)) == NS, f"来源 S 有 {len(set(S_frozen))} 个不同构型,应为 {NS}"
        start_it = FREEZE_IT
        print(f"[冻结] 已载入第 {FREEZE_IT} 轮快照:|θ| = {np.linalg.norm(theta_src):.6f},|S| = {len(S_frozen)}")

    print(f"系统规模: L={L}, Np={Np}, NL={NL}")
    print(f"子空间大小 NS={NS}, 调度总轮数={train.max_iter}, 本次运行轮数={N_ITER}, SEED={SEED}\n")

    timers = Timers()

    # ---- 0.2 预训练:小子空间上的子空间扩展 + SR(细节见 pre_training.py)----
    # 一轮的具体做法由本文件的 subspace_iteration 完成,作为参数传入
    # (pre_training.py 不反过来 import 本文件,避免循环导入)。
    # 关闭时(默认,第 40 项起)正式训练直接从随机初始化的网络开始,
    # 第一次截断由未训练网络完成(相当于第 35 项的设置,但 S₀ 为窗口版)。
    Wemb_init = embed_W(model)                      # 训练前(随机初值)的 W_embed
    if DO_PRETRAIN:
        model = pre_train(model, ops, subspace_iteration, timers, E_REF)
    else:
        print("[预训练] 已关闭:正式训练从随机初始化的网络开始")
    # 预训练段的点亮记录单独留存(无预训练时为全 0),之后清零,只累积正式训练
    lit_count_pre, lit_pmass_pre = LIT_COUNT.copy(), LIT_PMASS.copy()
    LIT_COUNT[:] = 0
    LIT_PMASS[:] = 0.0
    # 正式训练重新开始:清空 CG 热启动(上一轮的解来自预训练的小子空间,不是正式训练的合理初值)
    # 关闭预训练时 last_delta 本来就是初始的零向量,这一行无副作用,保留
    ops.last_delta = np.zeros(ops.P)
    ops.hb_mom = np.zeros(ops.P)               # 第 96 项:动量从正式训练第 0 轮起从零开始积累(默认路径不使用)

    # ---- 0.4 只读诊断:W_embed 快照(验证交接文档 38-40 第 3.4 节,不影响训练)----
    # npz 字段(随 diag 的定期存盘一起写):
    #   Wemb_init   (NL, d) 复数  训练前(随机初值)
    #   Wemb_start  (NL, d) 复数  正式训练开始时(= 预训练后;无预训练时与 Wemb_init 相同)
    #   Wemb_hist   (K, NL, d)    正式训练第 it 轮 SR 更新之后的快照,it 见 Wemb_iter(每 EU_EVERY 轮 + 末轮)
    #   lit_count_pre / lit_pmass_pre  预训练段各列被点亮的轮数 / 点亮构型概率质量的最大值
    #   lit_count / lit_pmass          正式训练段同上
    # 读法:‖Wemb_hist[-1][j] − Wemb_init[j]‖ 按列号 j(= 链深度)画出;
    #       从没点亮过的列(lit_count_pre = lit_count = 0)应严格为 0。
    Wemb_start = embed_W(model)
    Wemb_hist, Wemb_iter = [], []
    LS_ETA, LS_NTRY, LS_ACC = [], [], []   # 第 102 项:逐轮线搜索记录(不开线搜索时为 1 / 0 / True)
    LSL_LAM, LSL_NTRY, LSL_ACC = [], [], []   # 第 104 项:逐轮 λ 回退记录(不开时为调度 λ / 0 / True)

    # ---- 0.5 只读诊断:子空间与全部参数的快照(第 43 项,不影响训练)----
    # 用途:① 离线检查自旋翻转对称(S 是否闭合、伙伴构型的 |ψ|² 是否相等,sym_check.py);
    #       ② 末轮参数 + S + CG 热启动向量,供"固定 S 续训"(T₂ 诊断)从训练终点原样接着跑。
    # npz 字段(与 W_embed 快照同一批轮次:每 EU_EVERY 轮 + 末轮):
    #   snap_S       (K, NS, L) uint8  第 it 轮截断得到的 S_{t+1} 的位矩阵(第 b 列 = 第 b 个物理位,同 index())
    #   snap_theta   (K, P)     float  第 it 轮开始时(SR 更新之前)的参数 θ_t:正是它在 Se 上排序截断出 S_{t+1}
    #   snap_iter    (K,)              对应的 it
    #   theta_final  (P,)              末轮 SR 更新之后的参数 θ_N(续训起点,和 snap_S[-1] 配对)
    #   cg_last_delta(P,)              末轮 CG 的解(续训时作 CG 热启动初值)
    # 大小:1024 时 K = 21,约 1.7 MB(S)+ 6 MB(θ),可以接受。
    snap_S, snap_theta, snap_iter = [], [], []

    def update_wemb_record(it, theta_pre=None, S_now=None):
        Wemb_hist.append(embed_W(model))
        Wemb_iter.append(it)
        snap_S.append(_intlist_to_bits(S_now))
        snap_theta.append(theta_pre)
        snap_iter.append(it)
        diag.extra_arrays = dict(
            Wemb_init=Wemb_init, Wemb_start=Wemb_start,
            Wemb_hist=np.stack(Wemb_hist), Wemb_iter=np.asarray(Wemb_iter),
            lit_count_pre=lit_count_pre, lit_pmass_pre=lit_pmass_pre,
            lit_count=LIT_COUNT.copy(), lit_pmass=LIT_PMASS.copy(),
            snap_S=np.stack(snap_S), snap_theta=np.stack(snap_theta),
            snap_iter=np.asarray(snap_iter),
            theta_final=param_vec(model), cg_last_delta=np.asarray(ops.last_delta).copy(),
            # 冻结模式的来源与起点(正常训练为空串 / −1)
            freeze_src=FREEZE_SRC or "", freeze_it=FREEZE_IT if FREEZE_IT is not None else -1,
            lam_scale=LAM_SCALE, eloc_mode=ELOC_MODE,   # 第 51、52 项的诊断开关
            resume_mode=RESUME_MODE,                    # 第 55 项:快照续训时 S 是否冻结
            model=MODEL,                                # Fig. 4 阶段 4:物理模型(aim1 = Fig. 2 单轨道)
            init_cfg=_vc.init_cfg_to_str(),             # 第 56 项:初始化 / 归一化读法(JSON)
            sched_mode=SCHED_MODE,                      # 第 58 项:调度读法
            lam_T=LAM_T if LAM_T is not None else -1,   # 第 84 项:λ 调度长度(−1 = 与 lr 同为 max_iter 轮)
            lam_end=str(LAM_END),                       # 第 112 项:lamb 的地板(None = 5e-5)
            lam_b=LAM_B if LAM_B is not None else -1.0, # 第 85 项:[10] 式 λ = max(λ₀·bᵗ, λ_min) 的 b(−1 = 不用)
            lam_cap=LAM_CAP if LAM_CAP is not None else -1.0,  # 第 86 项(工程演示):每步相对降幅封顶 κ(−1 = 不封顶)
            sr_weight=SR_WEIGHT,                        # 第 73 项:SR 求和权重
            reg_mode=REG_MODE,                          # 第 79 项:正则读法
            diag_scale=_sr_mod.DIAG_SCALE_FIXED,        # 第 112 项:reg=mix 的常数 c(0 = 不用)
            jw_order=JW_ORDER,                          # 第 80 项:JW 线性序(site = 第 80 项之前的全部 run)
            no_gauge=NO_GAUGE,                          # 第 90 项:NO 轨道规范(G0 = 第 90 项之前的全部 run)
            force_coef=FORCE_COEF,                      # 第 82 项:力向量系数(2.0 = 第 82 项之前的全部 run)
            spring_mu=SPRING_MU,                        # 第 88 项(工程演示):SPRING 动量 μ(0 = 普通 SR)
            spring_ramp=np.asarray(SPRING_RAMP if SPRING_RAMP is not None else (-1, -1, -1.0), dtype=float),  # 第 97 项:(t0, t1, μ_max)
            clip_rel=CLIP_REL if CLIP_REL is not None else -1.0,   # 第 95 项(工程演示):步长截断阈值(−1 = 不截断)
            hb_mu=MOMENTUM_MU if MOMENTUM_MU is not None else -1.0,   # 第 96 项:heavy-ball 动量 μ(−1 = 不用)
            lam_drop=np.asarray(LAM_DROP if LAM_DROP is not None else (-1, -1, -1.0), dtype=float),  # 第 95 项:(t0, t1, factor)
            s0_mode=S0_MODE, s0_m=S0_M,                 # 第 76 项:初始子空间构造(window 时 s0_m = -1)
            ls_steps=LS_STEPS if LS_STEPS is not None else -1,   # 第 102 项:线搜索最多回退次数(−1 = 不用)
            ls_eta=np.asarray(LS_ETA, dtype=float), ls_ntry=np.asarray(LS_NTRY, dtype=int),
            ls_acc=np.asarray(LS_ACC, dtype=bool),      # 第 102 项:逐轮接受的 η、试步次数、是否满足判据
            solver=SOLVER,                              # 求解器开关(12-16):cg = 之前的全部 run
            lsl_steps=LSL_STEPS if LSL_STEPS is not None else -1,   # 第 104 项:λ 回退最多次数(−1 = 不用)
            lsl_lam=np.asarray(LSL_LAM, dtype=float), lsl_ntry=np.asarray(LSL_NTRY, dtype=int),
            lsl_acc=np.asarray(LSL_ACC, dtype=bool))    # 第 104 项:逐轮接受的 λ、试步次数、是否满足判据

    # ---- 0.3 正式训练的初始子空间 ----
    # S 初始为 ini_config(NS):活性窗口小体系精确基态的 top-NS(见 config.py)。
    # 必须显式传 NS:不传时 config 会用 hyperpara 的 train.NS,命令行给的 NS 就不生效了。
    # 网络沿用预训练后的参数,第一次截断由预训练过的网络决定。
    # 冻结模式:S 直接取来源快照的 S_{t+1},此后每轮不变。
    # 第 76 项:s0=grow 时改用逐层外扩小系统(config.ini_config_grow,1024 约几秒到一分钟)。
    if S_frozen is not None:
        S = S_frozen
    elif S0_MODE == "grow":
        S = ini_config_grow(NS, S0_M)
    else:
        S = ini_config(NS)
    # ---- S0 体检:打印 S0 中构型对角能量 ⟨s|H|s⟩ 的 min/中位/max(不是 rel_err)----
    from ham_NO import H_act_on
    diags = sorted(H_act_on(s)[s] for s in S)
    print(f"\n正式训练 S0 体检: 对角能量 min/中位/max = "
          f"{diags[0]:.4f} / {diags[len(diags)//2]:.4f} / {diags[-1]:.4f}")

    # ---- 1. 正式训练主循环(lr / λ 调度从第 0 轮重新开始)----
    # 冻结模式从 start_it = FREEZE_IT 开始;it 是绝对轮数,lr/λ 调度与诊断记录的下标都按它取,
    # 所以与来源 run 逐轮对齐(之前各轮的记录保持 nan)。
    for it in range(start_it, N_ITER):
        # 快照轮:先记下 SR 更新之前的 θ_t(本轮截断用的就是它),见 0.5 节
        is_snap = (it % EU_EVERY == 0) or (it == N_ITER - 1)
        theta_pre = param_vec(model) if is_snap else None
        model, S_next, E, info, Se_idx2, logpsi_all = subspace_iteration(
            model, S, NS, it, ops, timers, tag="iter", freeze=(S_frozen is not None and not RESUME_FREE))
        LS_ETA.append(info["ls_eta"]); LS_NTRY.append(info["ls_ntry"]); LS_ACC.append(info["ls_acc"])
        LSL_LAM.append(info["lsl_lam"]); LSL_NTRY.append(info["lsl_ntry"]); LSL_ACC.append(info["lsl_acc"])

        # ---- 误差分解诊断(只读;所有量与 E 对应同一对 (θ_t, S_{t+1}),细节见 diag_split.py)----
        with timers.scope("diag"):
            diag.step(it, E, info, S_next, Se_idx2, logpsi_all, get_conn)

        S = S_next

        # W_embed 快照:每 EU_EVERY 轮 + 末轮(此时 model 已是本轮 SR 更新之后的参数)
        # 同时存 S_{t+1} 与 θ_t(0.5 节);theta_final / cg_last_delta 每次覆盖,末轮即为终点值
        if is_snap:
            update_wemb_record(it, theta_pre, S)

        if it % 100 == 0:
            timers.report(it=it)

    # ---- 训练结束:耗时(在 finish 之前打印,才能写进 log),误差分解汇总并存盘 ----
    elapsed = time.perf_counter() - start_time
    print(f"\n训练总耗时(含预训练): {int(elapsed // 3600)} 小时 {int((elapsed % 3600) // 60)} 分 "
          f"{elapsed % 60:.1f} 秒;最终子空间包含 {len(S)} 个构型")
    diag.finish()

    return S, model


if __name__ == "__main__":
    run_training()
