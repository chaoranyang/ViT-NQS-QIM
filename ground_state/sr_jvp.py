"""
sr_jvp.py —— 复数随机重构(SR)参数更新(NetKet QGTJacobianDense 路径)

算法(复数波函数 SR,实数参数):
    对截断后的子空间 S_next(= S_{t+1},由主循环传入)计算:
        E_loc(s) = Σ_{s'} <s|H|s'> · ψ(s')/ψ(s)          (复数)
        p(s)     = |ψ(s)|² / Σ_{s∈S}|ψ(s)|²              (实数概率)
        O_k(s)   = ∂ logψ(s) / ∂θ_k                      (复数,θ 为实数参数)
    组装量子几何张量与力向量:
        S_kk' = Re[ ⟨O_k* O_k'⟩ − ⟨O_k*⟩⟨O_k'⟩ ]         (实数对称半正定)
        E     = Re Σ_{s∈S} p(s) E_loc(s)
        f_k   = 2·Re[ ⟨(O_k − ⟨O_k⟩)* (E_loc − E)⟩ ]      (实数)
    解 (S + λI) x = f,更新:
        θ ← θ − η · x

能量分拆(误差分解诊断用,只读,不参与 SR 的任何计算):
    把 E_loc 的求和按 s' 是否属于 S 分成两部分(R = S 外的邻居):
        E_loc(s) = E_loc^in(s) + E_loc^out(s),   in: s' ∈ S,  out: s' ∈ R
    由 p(s) E_loc(s) = ψ*(s) Σ_{s'} H_{ss'} ψ(s') / ‖ψ_S‖²(因 |ψ(s)|²/ψ(s) = ψ*(s)):
        E_S = Σ_{s∈S} p E_loc^in  = ⟨ψ_S|H|ψ_S⟩ / ‖ψ_S‖²   S 内严格 Rayleigh 商;H 厄米 ⟹ 实数,且 ≥ E_exact(S)
        L   = Σ_{s∈S} p E_loc^out = ⟨ψ_S|H|ψ_R⟩ / ‖ψ_S‖²   leak 项;复数,实部可正可负
        E   = Re Σ p E_loc = E_S + Re L                     (恒等式,浮点舍入内成立)
    用途:主循环据此拆出 T₁ = E_exact(S) − E_REF、T₂ = E_S − E_exact(S)、T₃ = Re L。
    Im E_S 应 ≈ 0,可作正确性检查;Im L 一般不为 0,即上面力向量注释里的 Im⟨E_loc⟩ 来源。

与 NetKet 3(论文所用)的逐条对应:
    1. 雅可比物化:等价于 nkjax.jacobian(mode="complex", dense=True,
       center=True, _sqrt_rescale=True)——逐样本求 [Re O, Im O] 两行,
       pdf 加权中心化后乘 √p,存成 (2NS, P) 稠密矩阵。
       物化方式用"按样本 vmap 的逐样本 jacrev"(每样本输出仅 2 维),
       峰值内存 O(2NS·P) ≈ 75 MB @ NS=256,不会像整函数 jacrev 那样
       因 512 个余切把激活放大 512 倍而 OOM。
    2. 求解:jax.scipy.sparse.linalg.cg,默认容差(tol=1e-5,atol=0)
       + 每步冷启动 x0 = 0(第 44 项起,CG_WARM_START = False)。NetKet v3.6–3.22 的代码是
       x0 = self.x0 if self.solver_restart else None,默认 solver_restart=False ⇒ 冷启动
       (其 docstring 写反了;第 0–43 项照 docstring 用的是热启动)。
       matvec 用稠密 O:(S+λI)v = Oᵀ(O v) + λv —— 与 NetKet
       QGTJacobianDenseT.__matmul__ 的 mat_vec 逐项一致。
       每个 CG 迭代只是两次 (2NS×P) 稠密矩阵乘,毫秒级;
       上一版"每个 CG 迭代一次 jvp+vjp"的隐式写法是训练时间从
       4 分钟涨到 14 分钟的主因,本版予以修复。
    3. 正则化:NetKet 的一般形式 (S + ε₁·diag(S) + ε₂·I) x = f,由 REG_MODE 选读法:
       "shift"(默认;第 0–44 项及第 46 项起):ε₁ = 0,ε₂ = λ(t) ⇔ SR(diag_shift=λ)
       "scale"(第 45 项试过,1024 中位差 1.7 倍,不用):ε₁ = λ(t),ε₂ = 0.01 常数 ⇔ SR(diag_scale=λ),diag_shift 留默认
       "rel"  (第 79 项):ε₁ = λ(t),ε₂ = 0 ⇔ 引文 [10](Carleo & Troyer 2017)原式 S_kk′ + λ δ_kk′ S_kk。
              解法与 "scale" 相同(NetKet diag_scale 的 Jacobi 缩放,D_k = √S_kk),只是没有 ε₂ 底。
              为什么不直接 CG 解 (S + λ·diag S) x = f:S_kk 跨 12 个数量级,直接 CG 在 1024 第 150 轮快照上
              一次要 825 s(缩放后约 1 s);两者在 S 能看到的函数空间里只差 2.3%(离线比较,第 79 项笔记)。
              "死方向"必须排除:S_kk ≤ REL_DEAD_TOL × max S_kk 的参数不缩放、不更新(x_k = 0)。
              它们是严格的零方向被舍入污染:注意力 key 的偏置(softmax 对同一 query 的打分整体平移不变,
              导数严格为 0,数值上 S_kk/max ≈ 1e-35)和从未点亮的嵌入行(S_kk = 0)。
              正常参数的 S_kk/max ≥ 1e-12,中间空出 22 个数量级;不排除时 1/√S_kk 会把它们放大到 ‖x‖ ~ 1e15。
              "shift" 下这些方向的 x_k 也是 0(f_k = 0、冷启动),两种正则在这里一致。
       λ 线性调度 0.1 → 5×10⁻⁵(论文 Fig.2 设置;论文只写 "diagonal shift",读法见交接文档 43- 第 7 节)。
       "scale" 照 NetKet qgt_jacobian_common.rescale 实现:D_k = √(S_kk + ε₂/ε₁),
       雅可比列除以 D,CG 解 (ÔᵀÔ + ε₁ I) x̂ = D⁻¹f,再取 x = D⁻¹x̂;
       代回即 D⁻¹(S + ε₁D²)D⁻¹(Dx) = D⁻¹f ⇔ (S + ε₁S_kk + ε₂) x = f。
       CG 的 tol 作用在缩放后的方程上(相当于 Jacobi 预条件),与 NetKet 一致。
    4. 参数更新:θ ← θ − η·x,不做任何守卫/截断(NetKet 原样,病态只打印)。
    5. 全局 float64(NetKet 默认):exp 上溢线 ±709,E_loc 比值不裁剪。
"""

import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

import os, re, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
from hyperpara import train as train_cfg   # 学习率/对角位移调度参数

# CG 初值:False = 每步冷启动 x0 = 0(NetKet 默认的实际行为,第 44 项起);True = 用上一轮的解热启动(第 0–43 项)
CG_WARM_START = False
# 求解器(12-16,基础设施;推导与验证见 holistic/笔记/求解器开关.md):
#   "cg"     (默认):参数空间 jax cg(tol 1e-5、atol 0、x0 = 0),matvec = Ôᵀ(Ô v) + λv,与之前逐位相同。
#   "cg_eig" :同一个 jax cg、同样的 tol / x0 / maxiter(= 10·P,参数空间的默认值),换到 K = ÔÔᵀ 的本征基上跑。
#              依据:S = ÔᵀÔ 的秩 ≤ 2NS = 2048 ≪ P = 18688;冷启动且 f = c·Ôᵀy 在行空间内 ⇒ CG 的每个迭代向量
#              都在右奇异向量 v_i = Ôᵀu_i/σ_i 张成的子空间里,那里 (S + λ) 是对角的 diag(σ² + λ),
#              换的是正交基,内积与残差范数不变 ⇒ 精确算术下与参数空间 CG 逐步相同,只差舍入。
#              数值作用:每轮从约 7600 次 2048×18688 的 fp64 矩阵乘(λ = 5e-5 时约 30 s)变成一次 K 与一次
#              2048 维本征分解(CPU 约 1 s),与 λ 无关。
#   "exact"  :精确解 x = c·ÔᵀU diag(1/(σ² + λ)) Uᵀy(推出恒等式 (ÔᵀÔ + λ)⁻¹Ôᵀ = Ôᵀ(ÔÔᵀ + λ)⁻¹)。
#              不是论文的数值(论文用 CG tol 1e-5),只作对照与诊断。
#   后两者要求 f_solve = c·Ôᵀy(运行时断言,相对差 ≤ 1e-12),所以不能与 SPRING、读法 C("grad")、CG 热启动同用。
#   由 main_training.py 的命令行 solver=... 设置。
SOLVER = "cg"
_SOLVERS = ("cg", "cg_eig", "exact")

# 正则读法(见模块说明第 3 条):"shift" = SR(diag_shift=λ);"scale" = SR(diag_scale=λ) 且 diag_shift 留 NetKet 默认值;
# "rel" = 纯相对正则 S + λ·diag(S)(引文 [10] 原式,第 79 项)。由 main_training.py 的命令行覆盖 reg=... 设置。
# 物理作用("rel"):每个参数按它自己的刚度 S_kk 阻尼,有效步长 ∝ 1/(1+λ) 与参数尺度无关;
# 第 49、50 项中被各向同性 λ·I 压住的软方向(注意力,S_kk 比输入侧小 1e3–1e4 倍)不再被压住。
REG_MODE = "shift"
_REG_MODES = ("shift", "scale", "rel", "mix")
# "mix"(第 112 项):S + λ(t)·I + DIAG_SCALE_FIXED·diag(S),即 NetKet SR(diag_shift=λ(t), diag_scale=c),c 为常数。
#   物理作用:嵌入层与位置编码的 S_kk 比注意力大 1e2–1e4 倍,一步里的非线性也主要来自它们;c·S_kk 只重压这两块,
#   所以 λ(t) 降到 5e-5 时它们不会突然迈大步,注意力和 FFN 仍能放开。论文只写了 diag shift,这一项是我们加的。
#   由命令行 reg=mix<c> 设置(如 reg=mix1e-3)。
DIAG_SCALE_FIXED = 0.0
REL_DEAD_TOL = 1e-24                       # "rel" 的死方向判据:S_kk ≤ 1e-24 × max S_kk(见模块说明第 3 条)
DIAG_SHIFT_FIXED = 0.01                    # "scale" 时的常数 ε₂(NetKet SR 的 diag_shift 默认值)
# λ 整体缩放(第 51 项因果检验):λ(t) = LAM_SCALE × 论文调度。默认 1.0 = 论文调度,行为不变。
# 由 main_training.py 的命令行第 7 个参数设置;只作诊断用(偏离论文)。
# 物理作用:SR 在 QGT 本征值 σ² 的方向上有效步长 ∝ σ²/(σ² + λ),λ 缩小 → σ² < λ 的"迟钝"方向不再被压住。
LAM_SCALE = 1.0
# 力向量系数(第 82 项):f = FORCE_COEF · Σ p Re[(O − ⟨O⟩)*(E_loc − E)]。
#   2.0(默认,第 14 项起):与 NetKet ≥ 3.12.0 一致(PR #1785,2024-05-13 起实、复参数的梯度都乘 2);
#   1.0:NetKet ≤ 3.11.x 对复参数的写法(force_to_grad 对复参数是恒等映射,不乘 2),
#        也就是论文 Eq. S5、S7 字面上的 f = ⟨O*(E_loc − E)⟩。
# 数值作用:本网络全部参数都是复数(按实部、虚部成对存储),所以 1.0 严格等价于 lr 整体减半、λ 不变
#   (CG 是线性求解且 tol 为相对容差,解 x 精确地乘 0.5)。NetKet 3.12 changelog 原话:
#   "The learning rate needs to be halved to reproduce simulations made with previous versions of NetKet"。
# 由 main_training.py 的命令行覆盖 force=1|2 设置;默认 2.0 时 2.0 * x 与之前逐位相同。
FORCE_COEF = 2.0
# 调度读法(第 58 项):论文写 "linearly decreasing learning rate from 10⁻¹ to 10⁻³" 与
# "A linearly decreasing diagonal shift is applied for regularization [10], starting at 10⁻¹ and reducing to 5 × 10⁻⁵"。
#   "linear"  (默认,第 0–57 项):lr、λ 都按轮数线性插值;
#   "geo_lam" :λ 按几何(对数线性)插值 λ(t) = λ₀·(λ₁/λ₀)^{t/(T−1)},lr 仍线性。
#               依据是引用的 [10](Carleo & Troyer)用指数衰减;对数坐标上等比衰减是一条直线。
#               物理作用:端点不变,前期 λ 与线性几乎相同(第 100 轮为 0.52 倍,保稳定),
#               后期小得多(第 500 / 700 / 900 轮为 1/22、1/61、1/92),SR 在 σ² < λ 的慢方向上走得更快;
#   "geo"     :lr 与 λ 都按几何插值(同一措辞的一致读法)。
# 由 main_training.py 的命令行覆盖 sched=... 设置;默认 "linear" 时数值与之前逐位相同。
SCHED_MODE = "linear"
_SCHED_MODES = ("linear", "geo_lam", "geo")
# 第 112 项:lr 与 λ 在前几百轮内一起走完、之后保持终值。写法 sched=<名字><整数>,整数的含义因名字而异:
#   "bothT"  = optax.linear_schedule(0.1, 1e-3, T) 与 linear_schedule(0.1, 5e-5, T):lr、λ 同时在 T 轮线性降完;
#   "wcosN"  = optax.warmup_cosine_decay_schedule,warmup_steps = N、decay_steps = 400 − N(总长,含前 N 轮):
#              lr 0.1 → 0.05 → 0.01,λ 0.05 → 0.01 → 1e-4;前 N 轮线性,之后余弦。N 须 < 200,否则余弦段长度 ≤ 0;
#   "wcnsN"  = 同 wcosN,但 λ 的终值随子空间大小变:max(5e-3 / (NS/256), 5e-4),
#              256 / 512 / 1024 为 5e-3 / 2.5e-3 / 1.25e-3。NS 由 main_training.py 写入 SCHED_NS;
#   "riseN"  = 同一函数,总长 200 + N:lr 0 → 0.1 → 1e-3,λ 1e-6 → 1e-3 → 5e-5(先升后降的 warm up)。
#   "wcosN" / "wcnsN" 后可加 tT、pP(顺序固定,如 wcos50t350p3):T = 总长(默认 400),P = optax 的 exponent(默认 1)。
#              数值作用:余弦因子变成 c^P,P > 1 时 λ 早降、落地缓,对数坐标下没有那么陡的悬崖。
#   "lrlin_<λ写法>"(如 lrlin_wcns150):λ 取后一半写法的 λ,lr 换回论文的 max_iter 轮线性 0.1 → 1e-3。
#              数值作用:只让 λ 提前到终值,lr 仍有 1000 轮可用,后期不会过早冻住。
# 物理作用:软方向(σ² ≪ λ)的步长 ∝ lr/λ,刚方向(σ² ≫ λ)的步长 ∝ lr。两者一起降时 lr/λ 不会像
#   只降 λ(第 84 项)那样涨到约 1600,λ 落地时的冲击小得多;lr 落到终值后刚方向几乎冻住。
_SCHED_JOINT = {"both": None,
                "wcos": ((0.1, 0.05, 0.01), (0.05, 0.01, 1e-4)),
                "wcns": ((0.1, 0.05, 0.01), (0.05, 0.01, None)),      # None:终值由 SCHED_NS 决定
                "rise": ((0.0, 0.1, 1e-3), (1e-6, 1e-3, 5e-5))}
SCHED_NS = None          # 只有 "wcnsN" 用到


def parse_joint_sched(mode):
    """把 "both200" 之类拆成 (名字, 整数);不是第 112 项的写法时返回 None。
    "lrlin_wcns150" 返回 ("lrlin", "wcns150"):第二项是 λ 用的写法,由 _joint_schedule 再拆一次。
    带 t / p 后缀的 wcos、wcns 返回 (名字, (N, 总长, 指数))。"""
    if mode.startswith("lrlin_"):
        lam_mode = mode[len("lrlin_"):]
        ok = not lam_mode.startswith("lrlin_") and parse_joint_sched(lam_mode) is not None
        return ("lrlin", lam_mode) if ok else None
    m = re.fullmatch(r"(wcos|wcns)(\d+)(?:t(\d+))?(?:p(\d+))?", mode)
    if m and (m[3] or m[4]):
        n, total, power = int(m[2]), int(m[3] or 400), int(m[4] or 1)
        return (m[1], (n, total, power)) if 0 < 2 * n < total and power > 0 else None
    name, num = mode[:4], mode[4:]
    if name not in _SCHED_JOINT or not num.isdigit() or int(num) == 0:
        return None
    if name in ("wcos", "wcns") and int(num) >= 200:
        return None                      # 余弦段长度 400 − 2N ≤ 0,optax 会报错
    return name, int(num)


def _joint_schedule(name, n, it):
    """第 112 项的 (lr, λ)。逐式照抄 optax 的 linear_schedule / warmup_cosine_decay_schedule(exponent = 1)。"""
    if name == "lrlin":                  # lr:论文的 max_iter 轮线性;λ:n(如 "wcns150")那种写法的 λ
        lr = train_cfg.lr_init + (train_cfg.lr_final - train_cfg.lr_init) * it / (train_cfg.max_iter - 1)
        return lr, _joint_schedule(*parse_joint_sched(n), it)[1]
    if name == "both":
        prog = min(it / n, 1.0)
        return (train_cfg.lr_init + (train_cfg.lr_final - train_cfg.lr_init) * prog,
                train_cfg.diag_shift_init + (train_cfg.diag_shift_final - train_cfg.diag_shift_init) * prog)
    n, total, power = n if isinstance(n, tuple) else (n, 400, 1)
    n_cos = (total - 2 * n) if name in ("wcos", "wcns") else 200      # 余弦段轮数 = 总长 − 前 n 轮
    out = []
    for v0, v_peak, v_end in _SCHED_JOINT[name]:
        if v_end is None:
            v_end = max(5e-3 / (SCHED_NS / 256), 5e-4)
        if it < n:
            out.append(v0 + (v_peak - v0) * it / n)
        else:
            c = 0.5 * (1.0 + np.cos(np.pi * min(it - n, n_cos) / n_cos))
            out.append(v_end + (v_peak - v_end) * (c if power == 1 else c ** power))
    return tuple(out)
# λ 调度长度读法(第 84 项):原文 lr 一句写明步数 "optimized over 1000 steps with a linearly decreasing learning rate
# from 10⁻¹ to 10⁻³",λ 一句 "A linearly decreasing diagonal shift ... starting at 10⁻¹ and reducing to 5 × 10⁻⁵"
# 只给形状和端点、没给步数。NetKet 里 lr(优化器)与 λ(SR 的 diag_shift)是两个独立的调度对象,
# 各有自己的 transition_steps。
#   LAM_T = None(默认,第 0–83 项):λ 与 lr 同在 max_iter 轮内线性走完,数值与之前逐位相同;
#   LAM_T = T :λ 在前 T 轮线性降到终值,之后保持终值 5e-5;lr 不变。
#               = optax.linear_schedule(0.1, 5e-5, transition_steps=T) 的行为(进度 t/T,t ≥ T 时取 end_value)。
#               物理作用:前期 λ 仍大(力在刚方向上,大 λ 护住 S 外邻居振幅 / leak),约第 T 轮后
#               尾部构型方向(σ² ~ 1e-4)不再被 λ 压住(离线一阶估计见 holistic/笔记/第84项.md)。
# 只与 SCHED_MODE = "linear" 合用(main_training.py 中断言)。由命令行覆盖 lamT=T 设置。
LAM_T = None
# λ 按引文 [10] 原式的读法(第 85 项):Carleo & Troyer 附录 A 的 λ(p) = max(λ₀·bᵖ, λ_min)(典型 λ₀ = 100, b = 0.9,
# λ_min = 1e-4)。论文给的两个数正好是 λ₀("starting at 10⁻¹")与 λ_min("reducing to 5 × 10⁻⁵"),没给 b。
#   LAM_B = None(默认):不用此读法,数值与之前逐位相同;
#   LAM_B = b   :λ(t) = max(λ₀·bᵗ, λ_min),λ₀ = diag_shift_init、λ_min = diag_shift_final;lr 不变(仍 max_iter 轮线性)。
#                 物理作用:对数坐标下每步按固定比例 b 下降、到地板后保持,没有线性调度末端的悬崖(第 84 项的冲击来源)。
#                 b = 0.9 时第 72 轮落地板;b = 0.9627 ≈ (5e-4)^(1/200) 时第 200 轮落地板。
# 只与 SCHED_MODE = "linear" 合用,且不能与 LAM_T 同时给(main_training.py 中断言)。由命令行覆盖 lamb=b 设置。
LAM_B = None
# 第 112 项:LAM_B 的地板。None(默认)= 论文终值 diag_shift_final(5e-5),与之前逐位相同;
# "ns" = max(5e-3/(NS/256), 5e-4),与 "wcnsN" 的 λ 终值相同;也可给一个数。由命令行 lamend= 设置。
# 数值作用:λ 停在 1e-3 量级,一步不会因为 λ 太小而走进非线性区;注意力方向仍能较快收敛。
LAM_END = None


def lam_floor():
    if LAM_END is None:
        return train_cfg.diag_shift_final
    return max(5e-3 / (SCHED_NS / 256), 5e-4) if LAM_END == "ns" else float(LAM_END)
# 第 86 项【工程演示,拟合,非论文协议】:在 LAM_T 的直线上给"每步相对降幅"封顶 κ。
#   递推写法 λ_{t+1} = max(λ_t − Δ, (1 − κ)·λ_t, λ_end),Δ = (λ₀ − λ_end)/LAM_T;
#   闭式:λ_s = Δ/κ(直线的每步相对降幅 Δ/λ 恰好等于 κ 的那一点),t_s = (λ₀ − λ_s)/Δ;
#         t ≤ t_s 时沿直线,t > t_s 时 λ = max(λ_s·(1 − κ)^{t − t_s}, λ_end)。
#   物理作用:λ 跨过某方向的 σ² 时,该方向误差每步约衰减 lr·ε/2 ≈ 4%;λ 降得比这快,新解锁的方向来不及弛豫、
#   误差积压成一次大步长(第 84 项第 200 轮悬崖的 T₂ 过冲)。封顶让 λ 在对数坐标下以不超过 κ 的速率连续下降。
#   LAM_T = 200、κ = 0.05:第 0–180 轮与第 84 项逐轮相同,第 284 轮落到 5e-5 后保持(推导见 holistic/笔记/第86项.md)。
#   LAM_CAP = None(默认):不封顶,数值与之前逐位相同。只与 LAM_T 合用(main_training.py 中断言)。由命令行 lamcap=κ 设置。
LAM_CAP = None
# 第 88 项【工程演示,非论文协议】:SR 改为 SPRING(Goldshlager–Abrahamsen–Lin 2024),λ、lr 仍按论文字面调度。
#   (S + λI) x_t = f + λμ·x_{t−1},θ ← θ − lr·x_t;x_{t−1} 即 ops.last_delta(上一步的解,主循环开训前清零)。
#   物理作用:σ² ≪ λ 的方向上 x_t ≈ f/λ + μ x_{t−1};力方向持续不变 ⇒ x → f/((1−μ)λ),即 λ_eff = (1−μ)λ;
#   力逐步变号 ⇒ λ_eff → (1+μ)λ;刚方向(σ² ≫ λ)x ≈ S⁻¹f 不受影响。当前 S 的零空间分量每步 ×μ 衰减。
#   设想:前期力方向转得快 → 动量积累不起来 → 自动保持强阻尼(§1b 约束 1);后期力方向稳定 → 自动解锁(约束 2)。
#   离线依据:holistic/笔记/SPRING离线.md;设计与预测:holistic/笔记/第88项.md。
#   SPRING_MU = 0.0(默认):不进入新分支,数值与之前逐位相同。只与 REG_MODE = "shift"、CG 冷启动合用(main_training.py 中断言)。
#   由命令行 mu=μ 设置。
SPRING_MU = 0.0
# 第 97 项【工程演示,非论文协议】:SPRING 的 μ 按时间开启(延迟 SPRING)。
#   SPRING_RAMP = (t0, t1, μ_max):第 t ≤ t0 轮 μ = 0(普通 SR,前期与字面协议相同,满足 §1b 约束 1);
#   t0 < t < t1 时 1 − μ(t) = (1 − μ_max)^{(t − t0)/(t1 − t0)},即持续软方向的 λ_eff = (1−μ)λ 在对数坐标下匀速下降
#   (与 E4 的 λ 平滑下降同形);t ≥ t1 时 μ = μ_max。刚方向(σ² ≫ λ)的有效动量 μλ/(σ²+λ) ≈ 0,不振铃,
#   这是它与 heavy-ball(第 96 项)的本质区别。依据:holistic/笔记/第97项.md。
#   SPRING_RAMP = None(默认):μ 恒为 SPRING_MU,数值与之前逐位相同。由命令行 muramp=t0,t1,μ 设置(同时把 SPRING_MU 设为 μ_max)。
SPRING_RAMP = None


def spring_mu_at(it):
    """第 97 项:第 it 轮实际使用的 SPRING μ;SPRING_RAMP = None 时就是 SPRING_MU。"""
    if SPRING_RAMP is None:
        return SPRING_MU
    t0, t1, mu_max = SPRING_RAMP
    if it <= t0:
        return 0.0
    if it >= t1:
        return float(mu_max)
    return 1.0 - (1.0 - float(mu_max)) ** ((it - t0) / (t1 - t0))
# 第 95 项【工程演示,非论文协议】:参数更新步长截断(相当于 optax.chain(clip_by_global_norm, sgd(lr)))。
#   SR 解出 x 之后,若 ‖x‖ > CLIP_REL·‖θ‖,把 x 整体按比例缩到 CLIP_REL·‖θ‖,再做 θ ← θ − lr·x。
#   比较的量就是 [SR] 行一直打印的 ‖δ‖/‖θ‖(= ‖x‖/‖θ‖,未乘 lr),所以阈值可以直接对照历史 log:
#   B0(4e0d913 seed 0)前 20 轮 0.08 → 0.02,第 100 轮后 ≤ 2e-3;第 54 项(λ×0.01 从第 0 轮起)前 15 轮 0.47 → 0.11,
#   第 15 轮单步 16 后发散;第 72 项(第 150 轮起 λ×0.01)第 150 轮 0.02,其后 1e-3 – 6e-3。
#   物理作用:小 λ 下 ‖x‖ 主要来自软方向(x_k = f_k/(σ_k² + λ)),截断压掉的正是这些"不降 S 内能量、却改动 S 外振幅"
#   的大步;后期 ‖x‖/‖θ‖ 远低于阈值,截断不生效,小 λ 的加速保留。只缩放步长、不改方向。
#   CLIP_REL = None(默认):不截断,更新用的就是 delta 本身,数值与之前逐位相同。由命令行 clip=c 设置。
CLIP_REL = None
# 第 96 项【隐藏设置检验】:SR 之后接 heavy-ball 动量(= nk.optimizer.Momentum(lr, beta=μ) = optax.sgd(lr, momentum=μ))。
#   optax 的实际写法(optax.trace):m ← μ·m + x(没有 1−μ),θ ← θ − lr·m;m 在开训前清零,跨轮保留(S 换构型不影响它,
#   它是参数空间里的向量)。NetKet 3.22.3 的 Momentum 注释写的是 m' = βm + (1−β)G(不放大步长),与实现不符。
#   物理作用:给参数加"惯性"。方向持续的分量累积到 x/(1−μ)(μ = 0.9 时 10 倍),来回翻转的分量相消。
#   与第 88 项 SPRING 的区别:SPRING 只在 σ ≪ λ 的软方向保留惯性,heavy-ball 对刚方向也保留。
#   若同时给 CLIP_REL,截断作用在 m 上(optax.chain(trace(μ), clip, scale(−lr)) 的顺序)。
#   MOMENTUM_MU = None(默认):不进入新分支,数值与之前逐位相同。由命令行 hb=μ 设置。
MOMENTUM_MU = None
# 第 95 项【工程演示,非论文协议】:λ 在两轮之间对数线性地降到 factor 倍,之后保持(lamdrop=t0,t1,factor)。
#   λ(t) = 线性调度 × g(t),g = 1(t ≤ t0),g = factor^{(t − t0)/(t1 − t0)}(t0 < t < t1),g = factor(t ≥ t1);lr 不变。
#   物理作用:同第 72 项(第 150 轮起 λ×0.01)的"前期大 λ 护住、后期解锁",但用 50 轮平滑下降代替一步突降,
#   避免二次模型在刚解锁的软方向上一步越出可信域(第 72 项的 10–30 倍冲高)。
#   LAM_DROP = None(默认):不进入新分支,数值与之前逐位相同。只与 SCHED_MODE = "linear" 且不用 LAM_T / LAM_B 时合用。
LAM_DROP = None
# 第 102 项【隐藏设置检验】:SR 之后接 optax 的回退式线搜索(Armijo backtracking)。
#   作者可能的写法:optax.chain(optax.sgd(lr), optax.scale_by_backtracking_linesearch(max_backtracking_steps=K)),
#   update(x, state, params, value=E, grad=x, value_fn=当前 S 上的能量)。optax 0.2.0(2024-03-06)起就有,论文 v1 为 2024-08-23。
#   下面逐式照抄作者那个时期的 optax 0.2.2 / 0.2.3 源码(两版逻辑相同,默认值也照抄):
#     u = −lr·x(sgd 的输出);slope = ⟨u, x⟩ = −lr‖x‖²(参数向量是实数);
#     起始猜测 η = min(LS_INCREASE · 上一轮接受的 η, LS_MAX_LR),init 时上一轮 η = 1;
#     第 k 次(k = 0…K):k > 0 时 η ← LS_DECREASE·η;E_new = value_fn(θ + η·u);
#     violation = E_new − E₀ − η·LS_SLOPE_RTOL·slope(NaN 记 inf),≤ 0 即接受;
#     K + 1 次都不满足时照样用最后一个 η(optax 不拒绝这一步)。θ ← θ + η·u。
#   物理作用:只有"这一步让当前 S 上的能量升高"时才缩短步长。前期能量一路下降,几乎不触发;
#   T_λ 末端 λ 骤降时,软方向主导的一步在固定 S 上能量就升 33 倍(悬崖步长扫描 case A),于是被缩短。
#   缩短之后每轮按 LS_INCREASE 倍恢复,相当于由能量自己决定的截断,不用事先选阈值。
#   E₀ 与读数同一口径:ELOC_MODE = "full" 用 E_θ,"in" 用 E_S。S 在线搜索期间固定(value_fn 只看当前 S)。
#   LS_STEPS = None(默认):不进入新分支,数值与之前逐位相同。由命令行 ls=K 设置。
LS_STEPS = None
LS_DECREASE = 0.8       # optax decrease_factor
LS_INCREASE = 1.5       # optax increase_factor
LS_MAX_LR = 1.0         # optax max_learning_rate(η ≤ 1:实际步长不超过论文写的 lr(t))
LS_SLOPE_RTOL = 1e-4    # optax slope_rtol(atol = rtol = 0)
# 第 104 项【隐藏设置检验,重开"自适应 λ(LM 式)"】:λ 回退(12-16 用户批准)。
#   每轮先用调度值 λ_sched(t)、η = 1 试整步 θ − lr·x(λ);判据与第 102 项相同(固定 S 上
#   E_new ≤ E₀ + LS_SLOPE_RTOL·slope,slope = −lr‖x‖²,NaN 记违反);不满足就 λ ← LSL_FACTOR·λ 重解再试,
#   最多 LSL_STEPS 次回退;都不满足时照样用最后一次(同 optax 不拒绝)。下一轮重新从调度值开始(不继承)。
#   物理作用:与缩 η(第 102 项)不同,抬 λ 只压 σ² ≲ λ 的软分量,刚方向仍走满步。悬崖那一步(第 84 项第 200 轮)
#   缩 η 最好只降 0.4%,λ 抬到 1.6e-3 降 21%(悬崖步长扫描_A_λ.out)。从小往大试、第一个通过就停 ⇒ 取能降能量的最小 λ。
#   只与 SOLVER = cg_eig / exact 合用(同一轮本征分解复用,每次回退只多一次对角 CG + 一次能量)。
#   LSL_STEPS = None(默认):不进入新分支,数值与之前逐位相同。由命令行 lsl=K 设置。
LSL_STEPS = None
LSL_FACTOR = 2.0


def lam_drop_factor(it):
    """第 95 项:λ 的额外倍数 g(it)(见 LAM_DROP 的注释);LAM_DROP = None 时恒为 1。"""
    if LAM_DROP is None:
        return 1.0
    t0, t1, fac = LAM_DROP
    if it <= t0:
        return 1.0
    if it >= t1:
        return float(fac)
    return float(fac) ** ((it - t0) / (t1 - t0))


def schedule(it):
    """返回第 it 轮的 (lr, λ)(λ 尚未乘 LAM_SCALE)。按 SCHED_MODE 选线性或几何插值,端点都是论文值。"""
    joint = parse_joint_sched(SCHED_MODE)
    if joint is not None:                # 第 112 项:lr、λ 一起提前走完
        return _joint_schedule(*joint, it)
    progress = it / max(train_cfg.max_iter - 1, 1)
    lr_lin = train_cfg.lr_init + (train_cfg.lr_final - train_cfg.lr_init) * progress
    lam_lin = train_cfg.diag_shift_init + (train_cfg.diag_shift_final - train_cfg.diag_shift_init) * progress
    lr_geo = train_cfg.lr_init * (train_cfg.lr_final / train_cfg.lr_init) ** progress
    lam_geo = train_cfg.diag_shift_init * (train_cfg.diag_shift_final / train_cfg.diag_shift_init) ** progress
    if SCHED_MODE == "linear":
        if LAM_T is not None:
            # 第 84 项:λ 用自己的进度 t/T(optax 约定,第 T 轮恰好到终值),之后钉在终值;lr 不受影响
            prog_lam = min(it / LAM_T, 1.0)
            lam_lin = train_cfg.diag_shift_init + (train_cfg.diag_shift_final - train_cfg.diag_shift_init) * prog_lam
            if LAM_CAP is not None:
                # 第 86 项:直线的每步相对降幅超过 κ 之后改为每步 ×(1 − κ),直到终值(闭式见模块常量 LAM_CAP 的注释)
                l0, l1 = train_cfg.diag_shift_init, train_cfg.diag_shift_final
                dlam = (l0 - l1) / LAM_T                 # 直线每步降多少
                lam_s = dlam / LAM_CAP                   # 直线的相对降幅 dlam/λ 恰为 κ 的那一点
                t_s = (l0 - lam_s) / dlam                # 对应轮次(实数)
                if it > t_s:
                    lam_lin = max(lam_s * (1.0 - LAM_CAP) ** (it - t_s), l1)
        if LAM_B is not None:
            # 第 85 项:引文 [10] 原式 λ = max(λ₀·bᵗ, λ_min);lr 不受影响
            lam_lin = max(train_cfg.diag_shift_init * LAM_B ** it, lam_floor())
        if LAM_DROP is not None:
            # 第 95 项:线性调度之上再乘 g(it),第 t0–t1 轮对数线性降到 factor 倍;lr 不受影响
            lam_lin = lam_lin * lam_drop_factor(it)
        return lr_lin, lam_lin
    if SCHED_MODE == "geo_lam":
        return lr_lin, lam_geo
    if SCHED_MODE == "geo":
        return lr_geo, lam_geo
    raise ValueError(f"未知的 SCHED_MODE {SCHED_MODE!r},可选 {_SCHED_MODES}")
# SR 力向量用哪种局部能量(第 52 项诊断开关):
#   "full" = 论文 Eq. S3 写法,E_loc 含 S 外邻居(leak),力 = E_θ = E_S + Re L 的"梯度"(默认,行为不变);
#   "in"   = 只用 S 内部分,z = E_loc_in − E_S,力 f = 2 O_flatᵀ y_in 是 S 内严格 Rayleigh 商 E_S 的严格梯度
#            (第 34 项用中心差分验证过这一写法)。物理作用:把 leak 从损失里拿掉,SR 追的就是 T₂ 本身。
# 12-10 起可与可变 S 同用(无 leak 读法的复现检验;第 34 项在旧初始化下 S 可变时塌缩,见调试日志)。
# 与第 34 项(commit 1097e5c)的 compute_eloc_S 相比:同一 θ、同一 S 下 E_loc_in 是同一组项、同一累加顺序,
# 所以力、QGT、截断逐位相同;区别只是这里仍补邻并算含 leak 的 E_loc,作旁观诊断(T₃、E_U)。
# E_θ、T₁/T₂/T₃ 等诊断量照旧计算,只有力向量 f 改变;本函数返回的 E 仍是 E_θ,
# 读数换成 E_S 由 main_training.py / diag_split.py 完成。由 main_training.py 的命令行第 8 个参数设置。
#   "grad" = 第 103 项(读法 C):力 = 含 leak 的 E_θ 的精确梯度 ∂E_θ/∂θ(对论文第 3 页 "minimizing E_θ" 照字面求导;
#            NetKet use_covariance=False 的结果)。与 "full"(S7 字面 = A)的差别只在 leak 项:
#            E_θ 的分子含 ψ_S* H_SR ψ_R,C 对 S 外邻居 R 的振幅也求导(要用 R 上的 ∂logψ),A 不求。
#            无 leak 时三种写法相同。读数仍为 E_θ。推导与离线检验见 holistic/笔记/读法C离线.md、第103项.md。
ELOC_MODE = "full"
VJP_CH = 1024     # "grad" 时对前向做 vjp 的固定块行数(固定形状 ⇒ 只编译一次)
# SR 求和权重(第 73 项读法检验;交接文档 66- 第 7.8 节、最后的绝望讨论.md 第 2.10 节):
#   "p"       (默认,论文补充材料 Eq. S6–S7):S 矩阵、力向量都按 P_θ(s) = |ψ|²/Σ_S|ψ|² 加权,
#             相当于 NetKet FullSumState 把求和域限制在 S 上;
#   "uniform" :把 S 的 NS 个构型当作 NetKet MCState 的"样本",S 矩阵与力向量对 S 等权(w = 1/NS)。
#             力 f = 2 Re⟨(O − ⟨O⟩_w)*(E_loc − E_w)⟩_w,E_w = Re mean_S E_loc(含 leak);
#             它是"S 上 E_loc 等权平均"的梯度,不是 E_θ 的梯度,驻点不同。
#             物理作用:尾部 / 边界构型 p ~ 1e-5,等权后权重 1/NS ~ 1e-3,对应方向的 QGT 本征值放大约 100 倍,
#             不再被 λ 压住。截断仍按 |ψ_θ|²,能量读数 E(= E_θ)仍按 P_θ 加权,与论文口径一致。
# 由 main_training.py 的命令行覆盖 sr_w=uniform 设置;默认 "p" 时数值与之前逐位相同。
SR_WEIGHT = "p"
_SR_WEIGHTS = ("p", "uniform")
from ham_NO import H_act_on               # 矩阵元与邻居查询(CPU 侧)


# ====================================================================
# 第 1 部分:预编译微分算子容器 SrOps
# ====================================================================
JAC_ONE_SHOT = 1024      # 雅可比一次算完的最大 NS
JAC_CHUNK = 512          # 超过时每批的构型数


class SrOps:
    """
    预编译微分算子容器。

    公开算子都是在 __init__ 里创建的"闭包式普通函数 + jax.jit":
    闭包捕获 graphdef、unravel 等静态量;调用时只传纯数组,
    没有 self,避免 self 被 jit 当作数组参数 trace。
    """

    def __init__(self, model):
        graphdef, state = nnx.split(model)
        params_vec, unravel = jax.flatten_util.ravel_pytree(state)

        self.graphdef = graphdef
        self.unravel = unravel
        self.params_vec = params_vec
        self.P = int(params_vec.size)      # 实数参数总数

        # 上一轮 CG 的解:CG_WARM_START = True 时作下一轮初值;冷启动时只用于存盘(npz 的 cg_last_delta)
        self.last_delta = np.zeros(self.P)
        # 第 96 项 heavy-ball 动量向量 m(MOMENTUM_MU = None 时不使用)
        self.hb_mom = np.zeros(self.P)
        # 第 102 项线搜索的状态:上一轮接受的 η(= optax init_fn 的 learning_rate = 1.0;LS_STEPS = None 时不使用)
        self.ls_eta = 1.0

        # ---- 内层普通函数(静态闭包)----
        def _forward(vec, x):
            # vec: (P,) 实数参数;x: (M, Np, NL) 实数 0/1 图片
            m = nnx.merge(graphdef, unravel(vec))
            return m(x)                   # (M,) 复数 logψ

        self._forward = _forward

        # ---- jitted 算子 ----
        self.forward = jax.jit(_forward)          # 主循环前向复用

        def _sample_jac(vec, xi):
            # 单个样本的 [Re logψ, Im logψ] 对参数的两行雅可比:
            # jacrev 输出 (2, P)。每样本输出仅 2 维,反向内存安全。
            def _f(v):
                y = nnx.merge(graphdef, unravel(v))(xi[None])[0]   # 标量复数
                return jnp.stack([jnp.real(y), jnp.imag(y)])       # (2,)
            return jax.jacrev(_f)(vec)          # (2, P)

        # 按样本 vmap:(NS, 2, P)。等效于 NetKet 的 vmap_chunked(jacobian)。
        self.o_batch = jax.jit(jax.vmap(_sample_jac, in_axes=(None, 0)))
        # NS 超过 JAC_ONE_SHOT 时分批算:NS = 2048 一次算完要 1.29 GB 的连续显存,4 GB 的显卡放不下。
        # 各样本的雅可比互相独立,分批只影响显存;NS ≤ 1024 走原路径,Fig. 2 的结果逐位不变。
        def _jacobian(vec, x):
            if x.shape[0] <= JAC_ONE_SHOT:
                return np.asarray(self.o_batch(vec, x))
            return np.concatenate([np.asarray(self.o_batch(vec, x[i:i + JAC_CHUNK]))
                                   for i in range(0, x.shape[0], JAC_CHUNK)])
        self.jacobian = _jacobian

        def _cg_solve(O, f, lam, x0):
            # NetKet 同款:jax cg 默认容差(tol=1e-5,atol=0)+ x0 由调用方给(默认冷启动 0)。
            # matvec 用稠密 O:与 QGTJacobianDenseT.__matmul__ 一致。
            def matvec(v):
                return O.T @ (O @ v) + lam * v
            delta, info = jax.scipy.sparse.linalg.cg(matvec, f, x0=x0)
            # 当前 JAX(0.11.0)的 cg 返回的 info 恒为 None(占位),不报告收敛状态;判断 CG 质量要看 resid
            return delta, info
        self.cg_solve = jax.jit(_cg_solve)

        # SOLVER = "cg_eig":同一个 jax cg 在 K = ÔÔᵀ 本征基上的对角系统 diag(σ² + λ) a = b 上跑。
        # tol / atol / x0 用 jax 默认(1e-5 / 0 / 0,与上面 _cg_solve 相同);maxiter 由调用方给 10·P
        # (参数空间里 jax 的默认值;这里向量只有 2NS 维,不给就会变成 10·2NS,与参数空间不同)。
        # 数值作用:matvec 变成逐元乘,每次迭代 O(2NS);输入放在 CPU 设备上,jit 随输入在 CPU 上跑,
        # 省掉每次迭代的 GPU 核函数启动开销。
        def _cg_diag(d, b, maxiter):
            a, _ = jax.scipy.sparse.linalg.cg(lambda v: d * v, b, maxiter=maxiter)
            return a
        self.cg_diag = jax.jit(_cg_diag, static_argnums=2)
        self.cpu = jax.devices("cpu")[0]

        # 第 103 项(ELOC_MODE = "grad"):对一块构型的前向 [Re logψ, Im logψ] 做 vjp,
        # 返回 Σ_j [ga_j ∂Re logψ_j/∂vec + gb_j ∂Im logψ_j/∂vec](长度 P)。
        # 数值作用:一次反向传播就得到"某个标量对 logψ 的梯度"传回参数,不必物化 S 外邻居的雅可比。
        def _vjp_chunk(vec, x, ga, gb):
            def _fwd_split(v):
                y = _forward(v, x)
                return jnp.real(y), jnp.imag(y)
            _, pull = jax.vjp(_fwd_split, vec)
            return pull((ga, gb))[0]
        self.vjp_chunk = jax.jit(_vjp_chunk)


# ====================================================================
# 第 2 部分:局部能量 E_loc(CPU 侧,Python 循环)
# ====================================================================
def compute_eloc_split(S, Se_idx, logpsi_se):
    """
    在同一次遍历中计算:
        E_loc(s)    = Σ_{s'}     <s|H|s'> · exp[logψ(s') − logψ(s)]   SR 用的完整局部能量
        E_loc_in(s) = Σ_{s'∈S}   <s|H|s'> · exp[logψ(s') − logψ(s)]   只对 S 内的 s' 求和(诊断用)
    并顺带收集 H 限制在 S 上的全部非零矩阵元(诊断用,供主循环拼 H_SS 求 E_exact(S))。

    - S 的邻居 s' 必在 Se_idx 内(主循环传入 Se ∪ 补邻),求和精确闭合;
    - 当前矩阵元为实数,<s|H|s'> = <s'|H|s>;若系数变复,需对 coeff 取共轭;
    - float64 下 exp 上溢线 ±709,不做任何裁剪(NetKet 原样,病态由上层打印)。
    - E_loc 的累加顺序与拆分前完全相同(acc 仍逐项累加全部 s'),
      E_loc_in 用独立的累加器 acc_in,因此 SR 用到的 E_loc 逐位不变,训练轨迹不受诊断影响。

    返回:
        E_loc    : (NS,) 复数
        E_loc_in : (NS,) 复数
        hss      : (rows, cols, vals) 三个列表,H_SS[rows[k], cols[k]] = vals[k],
                   行列下标是构型在 S 中的位置(0..NS−1);包含对角元
    """
    logpsi = np.asarray(logpsi_se, dtype=np.complex128)
    S_pos = {s: a for a, s in enumerate(S)}          # 构型 → 在 S 中的位置;用于判断 s' ∈ S

    E_loc = np.zeros(len(S), dtype=np.complex128)
    E_loc_in = np.zeros(len(S), dtype=np.complex128)
    rows, cols, vals = [], [], []
    for a, s in enumerate(S):
        i = Se_idx[s]
        acc = 0.0 + 0.0j                              # 全部 s' 的累加(SR 用,与原实现相同)
        acc_in = 0.0 + 0.0j                           # 仅 s' ∈ S 的累加(E_S 用)
        for sp, coeff in H_act_on(s).items():         # H_act_on(s) = {s': <s'|H|s>}
            j = Se_idx[sp]
            term = coeff * np.exp(logpsi[j] - logpsi[i])
            acc += term
            b = S_pos.get(sp)
            if b is not None:                         # s' 也在 S 内
                acc_in += term
                rows.append(b); cols.append(a); vals.append(coeff)   # H_SS[s', s] = <s'|H|s>
        E_loc[a] = acc
        E_loc_in[a] = acc_in
    return E_loc, E_loc_in, (rows, cols, vals)


def compute_eloc(S, Se_idx, logpsi_se):
    """
    只返回完整局部能量 E_loc(s) = Σ_{s'} <s|H|s'> · exp[logψ(s') − logψ(s)]。
    保留原接口,供 calib.py、diag_post.py 等只需要 E_loc 的脚本调用;
    计算本身由 compute_eloc_split 完成,结果与拆分前逐位相同。
    """
    E_loc, _, _ = compute_eloc_split(S, Se_idx, logpsi_se)
    return E_loc


# ====================================================================
# 第 3 部分:SR 更新主函数
# ====================================================================
def backtracking_linesearch(value_fn, vec, u, slope, E0, eta_prev):
    """
    第 102 项:optax 0.2.2 scale_by_backtracking_linesearch 的逐式翻版(默认参数见 LS_* 常量)。
      起始 η = min(LS_INCREASE·eta_prev, LS_MAX_LR);第 k 次(k = 0…LS_STEPS)k > 0 时 η ← LS_DECREASE·η;
      violation = value_fn(vec + η·u) − E0 − η·LS_SLOPE_RTOL·slope(NaN 记 inf),≤ 0 即接受;
      试满 LS_STEPS + 1 次仍不满足时照样返回最后一个 η(optax 不拒绝这一步)。
    返回 (η, 试步次数, 是否接受, 最后一次的 value)。
    """
    eta = min(LS_INCREASE * eta_prev, LS_MAX_LR)
    accepted, E_new, ntry = False, float("nan"), 0
    for k in range(LS_STEPS + 1):
        if k > 0:
            eta = LS_DECREASE * eta
        E_new = float(value_fn(vec + eta * u))
        ntry = k + 1
        violation = E_new - E0 - eta * LS_SLOPE_RTOL * slope
        if not np.isfinite(violation):
            violation = np.inf                        # optax:NaN 记为违反
        if violation <= 0.0:
            accepted = True
            break
    return eta, ntry, accepted, E_new


def make_value_fn(ops, bits_se_pad, N_se, bits_e_pad, n_extra, S, Se_idx):
    """
    第 102 项:构造线搜索用的 value_fn(vec) = 参数为 vec 时、固定子空间 S 上的能量(与读数同一口径)。

    逐步照抄主循环 subspace_iteration 第 (3)–(5) 步和 sr_update 第 1–2 步的算法,只把参数换成 vec:
      - Se 段(bits_se_pad,前 N_se 行有效)与补邻段(bits_e_pad,前 n_extra 行有效)用同一组参数前向,
        形状与主循环相同(都 pad 到 256 的倍数),不会触发重新编译;
      - 两段共用同一个平移常数(Se 段实部最大值),否则 ψ(s′)/ψ(s) 错位;
      - E_loc 用 compute_eloc_split(S, Se_idx, ·) 在 S 上精确求和;p 为 S 上归一化的 |ψ|²。
    返回 E_θ(ELOC_MODE = "full")或 E_S(ELOC_MODE = "in")。vec = 本轮参数时与 sr_update 的 E₀ 逐位相同。
    """
    S_rows = [Se_idx[s] for s in S]

    def value_fn(vec):
        logpsi_raw = ops.forward(jnp.asarray(vec), jnp.asarray(bits_se_pad))[:N_se]
        shift_c = jnp.max(jnp.real(logpsi_raw))
        logpsi_se = logpsi_raw - shift_c
        if n_extra:
            lp_e = np.asarray(ops.forward(jnp.asarray(vec), jnp.asarray(bits_e_pad))[:n_extra]) - shift_c
            logpsi_all = np.concatenate([np.asarray(logpsi_se), lp_e])
        else:
            logpsi_all = np.asarray(logpsi_se)
        E_loc, E_loc_in, _ = compute_eloc_split(S, Se_idx, logpsi_all)
        logpsi_S = np.asarray(logpsi_all, dtype=np.complex128)[S_rows]
        psi2 = np.exp(2.0 * np.real(logpsi_S))
        p = psi2 / psi2.sum()
        if ELOC_MODE == "in":
            return float(np.real(np.sum(p * E_loc_in)))
        return float(np.real(np.sum(p * E_loc)))

    return value_fn


# ====================================================================
# 第 103 项:读法 C(ELOC_MODE = "grad")——含 leak 的 E_θ 的精确梯度
# ====================================================================
def eloc_terms(S, Se_idx):
    """
    H 作用在 S 上的全部非零项,与 compute_eloc_split 同一循环:
        E_loc(S[a]) = Σ_k coef_k · ψ(col_k) / ψ(S[a]),row_k = a(S 中位置),col_k = logψ 数组下标(可在 S 外)。
    返回 (rows, cols, coefs, ins);ins_k = 1 表示 col_k 也在 S 内(自检时只取这些项 = E_S)。
    """
    S_pos = {s: a for a, s in enumerate(S)}
    rows, cols, coefs, ins = [], [], [], []
    for a, s in enumerate(S):
        for sp, coeff in H_act_on(s).items():       # 矩阵元为实数且对称,与 compute_eloc_split 相同
            rows.append(a)
            cols.append(Se_idx[sp])
            coefs.append(coeff)
            ins.append(sp in S_pos)
    return (np.asarray(rows), np.asarray(cols), np.asarray(coefs, dtype=np.float64),
            np.asarray(ins, dtype=bool))


def etheta_grad_ab(logpsi_all, S_rows, terms, in_only=False):
    """
    E_θ 对每个构型 logψ_j = a_j + i b_j 的解析梯度(推导见 holistic/笔记/第103项.md §1;
    holistic/脚本/C梯度玩具检验.py 与 jax.grad 对过,相对差 3e-16)。
        t_k = coef_k · ψ*(S[row_k]) ψ(col_k) / Z_S,  Z_S = Σ_{s∈S}|ψ_s|²,  E_θ = Re Σ_k t_k
        ∂E_θ/∂a_j = Re[Σ_{row=j} t_k + Σ_{col=j} t_k] − 2 p_j E_θ [j∈S]
        ∂E_θ/∂b_j = Im Σ_{row=j} t_k − Im Σ_{col=j} t_k
    in_only=True 时只用 col ∈ S 的项,得到 E_S 的梯度(自检:必须等于 "in" 模式的 f_in)。
    logψ 已整体平移(主循环的 shift_c):E_θ 对整体平移严格不变,梯度不受影响。
    用 numpy bincount 而不是 jax.grad:每轮项数在变,jax.grad 会每轮重新编译。
    返回 (ga, gb, E_t),ga / gb 与 logpsi_all 同长;E_t 为同一组项算出的能量(与 sr_update 的 E 在舍入内相同)。
    """
    rows, cols, coefs, ins = terms
    if in_only:
        rows, cols, coefs = rows[ins], cols[ins], coefs[ins]
    l = np.asarray(logpsi_all, dtype=np.complex128)
    N = l.size
    S_rows = np.asarray(S_rows)
    w = np.exp(2.0 * np.real(l[S_rows]))
    Z = w.sum()
    rowg = S_rows[rows]                                  # 行在 logψ 数组中的下标
    t = coefs * np.exp(np.conj(l[rowg]) + l[cols]) / Z   # (K,) 复数
    E_t = float(np.real(t.sum()))
    def _acc(idx):
        return (np.bincount(idx, weights=t.real, minlength=N)
                + 1j * np.bincount(idx, weights=t.imag, minlength=N))
    s_row, s_col = _acc(rowg), _acc(cols)
    p_full = np.zeros(N)
    p_full[S_rows] = w / Z
    ga = np.real(s_row + s_col) - 2.0 * p_full * E_t
    gb = np.imag(s_row) - np.imag(s_col)
    return ga, gb, E_t


def make_vjp_fn(ops, bits_se_pad, N_se, bits_e_pad, n_extra):
    """
    第 103 项:构造 vjp_fn(vec, ga, gb) = Σ_j [ga_j ∂a_j/∂vec + gb_j ∂b_j/∂vec],
    j 跑遍主循环的 logpsi_all(Se 段前 N_se 行 + 补邻段前 n_extra 行,与 Se_idx2 下标一致)。
    按 VJP_CH 行分块、末块补零行(补零行余切为 0,不贡献),块形状固定 ⇒ vjp 只编译一次。
    """
    parts = [np.asarray(bits_se_pad[:N_se])]
    if n_extra:
        parts.append(np.asarray(bits_e_pad[:n_extra]))
    x_all = np.concatenate(parts, axis=0)
    N = x_all.shape[0]

    def vjp_fn(vec, ga, gb):
        assert ga.shape[0] == N and gb.shape[0] == N
        g = np.zeros(int(vec.shape[0]))
        for s0 in range(0, N, VJP_CH):
            n = min(VJP_CH, N - s0)
            xc = np.zeros((VJP_CH,) + x_all.shape[1:], dtype=x_all.dtype)
            xc[:n] = x_all[s0:s0 + n]
            gac = np.zeros(VJP_CH); gac[:n] = ga[s0:s0 + n]
            gbc = np.zeros(VJP_CH); gbc[:n] = gb[s0:s0 + n]
            g += np.asarray(ops.vjp_chunk(vec, jnp.asarray(xc), jnp.asarray(gac), jnp.asarray(gbc)))
        return g

    return vjp_fn


def solve_rowspace(ops, O_solve, f_solve, y, coef, shift, mode, return_eig=False):
    """
    SOLVER = "cg_eig" / "exact":在 K = ÔÔᵀ 的本征基上解 (ÔᵀÔ + shift·I) x = f_solve(推导见模块常量 SOLVER 的注释、
    holistic/笔记/求解器开关.md)。返回 (x, rel_chk),rel_chk = ‖c·Ôᵀy − f_solve‖/‖f_solve‖(前提检查)。

    记 K = U diag(σ²) Uᵀ,v_i = Ôᵀu_i/σ_i(正交归一,(ÔᵀÔ + λ)v_i = (σ_i² + λ)v_i),g = Uᵀy:
      f 在 v_i 上的分量 b_i = v_iᵀf = c·σ_i·g_i;
      "exact" :x = Σ b_i/(σ_i² + λ)·v_i = ÔᵀU [c·g/(σ² + λ)];
      "cg_eig":对角系统 diag(σ² + λ) a = b 上跑与参数空间相同的 jax cg(x0 = 0,maxiter = 10·P),
                x = Σ a_i v_i = ÔᵀU (a/σ)。a_i 是 σ_i 乘一个多项式,逐分量除以 σ 不放大相对误差;σ_i = 0 的方向 b = a = 0,置 0。
    """
    assert not CG_WARM_START, f"SOLVER={mode} 只与 CG 冷启动合用(热启动的 x0 可在行空间外)"
    # 前提:f_solve 恰为 c·Ôᵀy(在 Ô 的行空间内)。SPRING 的 λμx_{t−1}、读法 C 的 f_C 都会破坏它
    f_chk = coef * (O_solve.T @ y)
    rel_chk = float(np.linalg.norm(f_chk - f_solve) / max(np.linalg.norm(f_solve), 1e-300))
    assert rel_chk <= 1e-12, f"SOLVER={mode} 需要 f = c·Ôᵀy(行空间内),实际相对差 {rel_chk:.1e}"
    eig = rowspace_eig(O_solve, y)
    x = rowspace_x(ops, O_solve, eig, coef, shift, mode)
    if return_eig:                                             # λ 回退要复用同一次本征分解
        return x, rel_chk, eig
    return x, rel_chk


def rowspace_eig(O_solve, y):
    """K = ÔÔᵀ 的本征分解与 g = Uᵀy。与 λ 无关:同一轮换 λ 重解(λ 回退)时复用,只需再跑 rowspace_x。"""
    import scipy.linalg
    K = O_solve @ O_solve.T                                    # (2NS, 2NS) 样本空间 Gram 矩阵
    s2, U = scipy.linalg.eigh(K, driver="evd")                 # 升序;舍入可使最小的几个略为负(真实值 ≥ 0)
    s2 = np.clip(s2, 0.0, None)
    return s2, U, U.T @ y


def rowspace_x(ops, O_solve, eig, coef, shift, mode):
    """给定 rowspace_eig 的结果,解 (ÔᵀÔ + shift·I) x = c·Ôᵀy(公式见 solve_rowspace)。"""
    s2, U, g = eig
    if mode == "exact":
        c = coef * g / (s2 + shift)
    elif mode == "cg_eig":
        sig = np.sqrt(s2)
        b = coef * sig * g                                     # f 在 v_i 上的分量
        d = s2 + shift                                         # 对角化后的 S + λ
        a = np.asarray(ops.cg_diag(jax.device_put(d, ops.cpu), jax.device_put(b, ops.cpu),
                                   10 * O_solve.shape[1]))     # maxiter = 10·P,同参数空间 jax cg 的默认值
        pos = sig > 0
        c = np.where(pos, a / np.where(pos, sig, 1.0), 0.0)
    else:
        raise ValueError(f"未知的 SOLVER {mode!r},可选 {_SOLVERS}")
    return O_solve.T @ (U @ c)


def sr_update(model, S, Se_idx, x_S, logpsi_se, it, timers=None, ops=None, value_fn=None, vjp_fn=None):
    """
    执行一步 SR 参数更新(NetKet 忠实路径:物化 O + 稠密 CG + 更新,无守卫)。

    参数:
        model    : nnx 模型(复数 ViT)
        S        : 截断后的 NS 个构型 S_next(SR 求和域)
        Se_idx   : 构型大整数 -> logpsi_se 下标的反查表(主循环传 Se_idx2,覆盖 Se ∪ 补邻)
        x_S      : (NS, Np, NL) S 中构型的 0/1 图片
        logpsi_se: (N_se + n_extra,) Se ∪ 补邻 的 logψ(主循环传 logpsi_all,共用同一 shift_c)
        it       : 迭代轮数(用于 λ、η 线性调度)
        timers   : Timers 实例,实际必传(函数体直接调用 timers.scope,默认 None 会报错)
        ops      : SrOps;None 时现场新建(CG 热启动清零,且需重新编译)

    返回 (model_new, E, info):
        E    : E_θ = Re Σ p E_loc(含 S 外振幅,不是严格 Rayleigh 商)
        info : 监控量 + 能量分拆诊断量(E_S、L、p、logψ_S、H_SS 矩阵元),见函数末尾
    """
    if ops is None:
        ops = SrOps(model)

    _, state_now = nnx.split(model)
    vec, _ = jax.flatten_util.ravel_pytree(state_now)
    P = vec.size
    NS_l = len(S)

    # ---- 1. 局部能量(同时得到 S 内部分 E_loc_in 与 H_SS 矩阵元,供诊断)----
    with timers.scope("eloc"):
        E_loc, E_loc_in, hss = compute_eloc_split(S, Se_idx, logpsi_se)

    # ---- 2. 概率权重与能量估计量 E(即 E_θ:E_loc 含 S 外振幅,不是严格 Rayleigh 商,可低于 E_exact(S))----
    with timers.scope("assemble"):
        logpsi_S = np.asarray(logpsi_se, dtype=np.complex128)[
            [Se_idx[s] for s in S]
        ]
        psi2 = np.exp(2.0 * np.real(logpsi_S))
        p = psi2 / psi2.sum()                     # (NS,) 归一化概率

        E = float(np.real(np.sum(p * E_loc)))

        # —— 诊断指标(不改变任何数学) ——
        w_se = np.exp(2.0 * np.real(np.asarray(logpsi_se)))
        mass_S = float(psi2.sum() / w_se.sum())          # S 占 Se ∪ 补邻 的概率质量
        var_eloc = float(np.sum(p * np.abs(E_loc - E) ** 2))  # 能量方差:精确 GS 处 → 0
        neff = 1.0 / float(np.sum(p**2))          # 有效状态数(分布偏斜度)
        max_eloc = float(np.max(np.abs(E_loc)))
        spread_S = float(-np.min(np.real(logpsi_S)))   # 主循环已 shift(max Re=0)
        n_bad_eloc = int(np.sum(~np.isfinite(E_loc)))

        # —— 能量分拆(误差分解诊断,只读;推导见文件头"能量分拆")——
        # E_S:S 内严格 Rayleigh 商,应为实数(虚部只来自浮点舍入,可作正确性检查)
        E_S_c = np.sum(p * E_loc_in)
        # L:leak 项 = S 外邻居 R 的贡献;E = E_S + Re L 在浮点舍入内成立
        L_c = np.sum(p * (E_loc - E_loc_in))
        E_S = float(np.real(E_S_c))
        E_S_imag = float(np.imag(E_S_c))
        L_re = float(np.real(L_c))
        L_im = float(np.imag(L_c))

    # ---- 3. 物化 O:逐样本 jacrev,一次 vmap ----
    with timers.scope("jacob"):
        O = ops.jacobian(vec, x_S)                # (NS, 2, P) float64;NS > 1024 时分批

    # ---- 4. 中心化 + √p 缩放(NetKet center=True, _sqrt_rescale=True)----
    with timers.scope("geom"):
        # SR 求和权重 w:默认 w = p(论文);SR_WEIGHT = "uniform" 时 w = 1/NS(见文件头 SR_WEIGHT 说明)。
        # 默认分支 w 就是 p 本身,下面的运算与之前逐位相同。
        if SR_WEIGHT == "p":
            w = p
        elif SR_WEIGHT == "uniform":
            assert ELOC_MODE == "full", "SR_WEIGHT = uniform 只与 ELOC_MODE = full 搭配"
            w = np.full(NS_l, 1.0 / NS_l)
        else:
            raise ValueError(f"未知的 SR_WEIGHT {SR_WEIGHT!r},可选 {_SR_WEIGHTS}")
        E_w = float(np.real(np.sum(w * E_loc)))  # w 加权的能量(默认时 = E;等权时只作记录和力向量中心)
        mu = np.tensordot(w, O, axes=([0], [0]))  # (2, P) 加权均值 ⟨O⟩_w
        O_c = O - mu[None, :, :]                  # 中心化
        O_s = O_c * np.sqrt(w)[:, None, None]     # √w 缩放
        # (NS, 2, P) 先 transpose 成 (2, NS, P) 再展平:行序变为
        # [Re₀..Re_{NS−1}, Im₀..Im_{NS−1}],与 y 的分块排列严格配对。
        # 直接 reshape 会得到交错序 [Re₀, Im₀, Re₁, Im₁, ...],
        # 与 y 错配导致 f 被洗牌——上一版的 bug 根源。
        O_flat = O_s.transpose(1, 0, 2).reshape(2 * NS_l, P)

        # 力向量:f = 2·O_flatᵀ · [√p⊙Re(E_loc−E); √p⊙Im(E_loc)],即 f_k = 2 Σ p Re[(O_k−⟨O_k⟩)*(E_loc−E)]
        # 系数 2:论文 Eq.S5 未写,来自 NetKet 的 log_pdf = 2·Re logψ(日志第 14 项)。
        # 与未中心化形式相差 2·Im⟨O_k⟩·Im⟨E_loc⟩:E 只取实部,S 上 ⟨E_loc⟩ 含 leak 时虚部不必为 0,交叉项不严格抵消。
        if ELOC_MODE == "in":
            # 第 52 项:只用 S 内局部能量 → f 为 E_S(严格 Rayleigh 商)的严格梯度,leak 不进入力向量。
            # Σ p E_loc_in = E_S 为实数(H 厄米),中心化交叉项 2·Im⟨O_k⟩·Im⟨E_loc_in⟩ 在舍入内为 0。
            z = E_loc_in - E_S
        elif SR_WEIGHT == "uniform":
            z = E_loc - E_w                       # 等权:以等权平均能量为中心
        else:
            z = E_loc - E
        y = np.concatenate([np.sqrt(w) * np.real(z), np.sqrt(w) * np.imag(z)])
        f = FORCE_COEF * (O_flat.T @ y)           # (P,);系数见模块常量 FORCE_COEF(默认 2.0,第 82 项可改 1.0)

    # ---- 4b. 第 103 项(ELOC_MODE = "grad"):力换成含 leak 的 E_θ 的精确梯度 f_C ----
    # 上面算出的 f 就是 A(= "full"),留作监控;f_C 与 A 的差只来自 leak 项对 S 外邻居振幅的导数。
    # f_C 可以落在 S 的雅可比行空间之外(f_⊥),CG 照常解 (S + λI)x = f_C,f_⊥ 部分只被 λ 阻尼(x_⊥ = f_⊥/λ)。
    gradC_chk = None
    if ELOC_MODE == "grad":
        assert vjp_fn is not None, "ELOC_MODE = grad 需要 vjp_fn,见 make_vjp_fn"
        assert SR_WEIGHT == "p" and FORCE_COEF == 2.0, "grad 只与 sr_w=p、FORCE_COEF = 2(梯度约定)合用"
        with timers.scope("gradC"):
            S_rows = np.asarray([Se_idx[s] for s in S])
            terms = eloc_terms(S, Se_idx)
            ga, gb, E_t = etheta_grad_ab(logpsi_se, S_rows, terms)
            f_C = vjp_fn(vec, ga, gb)
            f_A = f
            nA = max(float(np.linalg.norm(f_A)), 1e-300)
            dC = float(np.linalg.norm(f_C - f_A)) / nA
            cosC = float(np.dot(f_A, f_C) / max(nA * float(np.linalg.norm(f_C)), 1e-300))
            if it % 50 == 0:
                # 自检:同一路径对 E_S 求梯度,必须等于 "in" 模式的 f_in = 2 O_flatᵀ y_in(第 34/52 项验证过的写法);
                # 同时核对解析式的 E_t 与 sr_update 的 E。两者都在舍入内才说明 f_C 的实现与系数约定正确。
                ga_s, gb_s, ES_t = etheta_grad_ab(logpsi_se, S_rows, terms, in_only=True)
                g_S = vjp_fn(vec, ga_s, gb_s)
                z_in = E_loc_in - E_S
                y_in = np.concatenate([np.sqrt(w) * np.real(z_in), np.sqrt(w) * np.imag(z_in)])
                f_in = FORCE_COEF * (O_flat.T @ y_in)
                gradC_chk = (float(np.linalg.norm(g_S - f_in) / max(np.linalg.norm(f_in), 1e-300)),
                             abs(E_t - E), abs(ES_t - E_S))
            f = f_C

    f_norm = float(np.linalg.norm(f))             # 力向量范数:健康收敛时持续下降

    # ---- 5. 学习率与对角位移调度(论文:10⁻¹ → 10⁻³ 与 10⁻¹ → 5×10⁻⁵;插值方式见 SCHED_MODE,默认线性)----
    lr, lam = schedule(it)
    lam = lam * LAM_SCALE                     # 第 51 项诊断开关;默认 1.0 不改变数值

    # ---- 6. 解 (S + λI) x = f:稠密 matvec + 默认容差 + x0(默认冷启动,见 CG_WARM_START)----
    with timers.scope("cg"):
        # 冷启动 x0 = 0:Krylov 子空间从 f 出发,而 f = Oᵀ(2y) 在雅可比行空间内,
        # 所以解不含零空间分量;热启动时上一步解的零空间分量(残差仅 λ·n)会被 CG 原样继承,
        # 相当于在当前 S 看不见的方向上加动量(交接文档 43- 第 6 节)。
        x0 = jnp.asarray(ops.last_delta) if CG_WARM_START else jnp.zeros(ops.P)
        if REG_MODE == "scale":
            # 标度不变正则(NetKet diag_scale):ε₁ = λ(t) 按 S_kk 比例阻尼,ε₂ 为常数底。
            # 物理上:S_kk 小的参数(如只被小 p 构型点亮的深层嵌入行)不再被统一的 λ 压住,
            # 但 ε₂ = 0.01 在后段会成为主导阻尼(λ 降到 5e-5 时 ε₂/ε₁ = 200)。
            eps1 = lam
            D = np.sqrt(np.sum(O_flat ** 2, axis=0) + DIAG_SHIFT_FIXED / eps1)   # (P,),≥ √(ε₂/ε₁) ≥ 0.3
            O_solve = O_flat / D[None, :]          # 列归一化后的雅可比 Ô
            f_solve = f / D                        # D⁻¹ f
            x0 = x0 * D                            # NetKet:x0 也换到缩放坐标(冷启动时仍为 0)
            shift = eps1
        elif REG_MODE == "rel":
            # 纯相对正则(第 79 项,引文 [10]):解 (S + λ·diag S) x = f。
            # 做法同 "scale" 的 Jacobi 缩放,但 D_k = √S_kk(没有 ε₂ 底):
            # 列归一化后解 (ÔᵀÔ + λI) x̂ = D⁻¹f,x = D⁻¹x̂ ⇔ (S + λ·S_kk δ) x = f。
            # 数值作用:每个参数按自己的刚度阻尼,有效步长 ∝ 1/(1+λ),与参数尺度无关。
            Skk = np.sum(O_flat ** 2, axis=0)                  # (P,) S 的对角元
            dead = Skk <= REL_DEAD_TOL * Skk.max()             # 死方向:key 偏置(softmax 平移不变)、未点亮的嵌入行
            D = np.where(dead, 1.0, np.sqrt(np.where(dead, 1.0, Skk)))
            O_solve = O_flat / D[None, :]
            O_solve[:, dead] = 0.0                             # 死方向的列与力置零 ⇒ 冷启动 CG 给出 x_k = 0
            f_solve = f / D
            f_solve[dead] = 0.0
            x0 = x0 * D
            shift = lam
            n_dead = int(dead.sum())
        elif REG_MODE == "mix":
            # 换元 x̂ = D x,D_k = √(λ + c·S_kk):(S + D²) x = f ⇔ (ÔᵀÔ + 1·I) x̂ = D⁻¹f,Ô = O D⁻¹,所以 shift = 1
            D = np.sqrt(lam + DIAG_SCALE_FIXED * np.sum(O_flat ** 2, axis=0))    # (P,),≥ √λ > 0,没有死方向问题
            O_solve = O_flat / D[None, :]
            f_solve = f / D
            x0 = x0 * D
            shift = 1.0
        elif REG_MODE == "shift":
            D = None
            O_solve, f_solve, shift = O_flat, f, lam
            if SPRING_MU > 0:
                # 第 88 项 SPRING:右端加 λμ·x_{t−1}(见模块常量 SPRING_MU 的注释);左端矩阵与 CG 设置不变
                mu_t = spring_mu_at(it)               # 第 97 项:按时间开启时为 μ(t),否则就是 SPRING_MU
                spring_term = lam * mu_t * ops.last_delta
                f_solve = f + spring_term
        else:
            raise ValueError(f"未知的 REG_MODE {REG_MODE!r},可选 {_REG_MODES}")
        if SOLVER == "cg":
            x_hat, cg_info = ops.cg_solve(
                jnp.asarray(O_solve), jnp.asarray(f_solve), shift, x0
            )
        else:
            # 求解器开关(12-16):同一个方程在 2NS 维样本空间里解;y 与 f 的关系见 SOLVER 的注释。
            # "in" / "full" / 等权三种读法都是 f = FORCE_COEF·O_flatᵀy,"scale" / "rel" 换成 Ô 后同理。
            x_hat, _, eig_cache = solve_rowspace(ops, O_solve, f_solve, y, FORCE_COEF, shift, SOLVER,
                                                 return_eig=True)
            cg_info = None
        x_hat = np.asarray(x_hat)
        delta = x_hat / D if D is not None else x_hat     # 换回原参数坐标
        cg_info = int(np.asarray(cg_info)) if cg_info is not None else -1
        if SPRING_MU > 0:
            # 第 88 项监控(只打印,不改数值):mom = ‖λμ x_{t−1}‖/‖f‖(力方向持续时趋向 μ/(1−μ)),
            # cos = 相邻两步解的夹角余弦(动量是否在积累)
            spring_mom = float(np.linalg.norm(spring_term) / max(f_norm, 1e-30))
            spring_cos = float(np.dot(delta, ops.last_delta)
                               / max(np.linalg.norm(delta) * np.linalg.norm(ops.last_delta), 1e-300))
        prev_delta = ops.last_delta               # 第 96 项监控用:上一轮 CG 的解(只读,不改数值)
        ops.last_delta = delta.copy()

    # ---- 7. 监控:只打印,不拦截(NetKet 无守卫)----
    delta_ratio = float(np.linalg.norm(delta) / max(np.linalg.norm(vec), 1e-30))
    # CG 实际所解方程的相对残差("scale" 时为缩放后的方程;CG 的 tol 就作用在它上面;"rel" 时 shift 为 (P,) 向量,逐元乘)
    r = O_solve @ x_hat
    resid = float(np.linalg.norm(O_solve.T @ r + shift * x_hat - f_solve)
                  / max(np.linalg.norm(f_solve), 1e-30))
    n_bad_delta = int(np.sum(~np.isfinite(delta)))

    # ---- 7.5 第 95 项:步长截断(CLIP_REL = None 时 delta_step 就是 delta 本身,数值不变)----
    # 只缩放实际用于更新的步长;ops.last_delta、resid、打印的 ‖δ‖/‖θ‖ 仍是 CG 的原解,便于和历史 log 对照。
    # 第 96 项:heavy-ball 动量(MOMENTUM_MU = None 时 base 就是 delta,base_ratio 就是 delta_ratio,数值不变)
    base, base_ratio = delta, delta_ratio
    if MOMENTUM_MU is not None:
        ops.hb_mom = MOMENTUM_MU * ops.hb_mom + delta          # optax.trace:m ← μ m + x(无 1−μ)
        base = ops.hb_mom
        base_ratio = float(np.linalg.norm(base) / max(np.linalg.norm(vec), 1e-30))
        hb_gain = float(np.linalg.norm(base) / max(np.linalg.norm(delta), 1e-300))   # ‖m‖/‖x‖:动量放大了多少倍
        hb_cos = float(np.dot(delta, prev_delta)
                       / max(np.linalg.norm(delta) * np.linalg.norm(prev_delta), 1e-300))   # 相邻两步 SR 方向夹角
    clip_scale = 1.0
    delta_step = base
    if CLIP_REL is not None and np.isfinite(base_ratio) and base_ratio > CLIP_REL:
        clip_scale = CLIP_REL / base_ratio
        delta_step = base * clip_scale

    # ---- 7.6 第 102 项:optax 回退式线搜索(LS_STEPS = None 时不进入,第 8 步与之前逐位相同)----
    ls_eta, ls_ntry, ls_acc, ls_dE = 1.0, 0, True, float("nan")
    if LS_STEPS is not None:
        assert value_fn is not None, "LS_STEPS 需要 value_fn(当前 S 上的能量),见 make_value_fn"
        assert (CLIP_REL is None and MOMENTUM_MU is None and SPRING_MU == 0 and REG_MODE == "shift"), \
            "线搜索只与普通 SR(reg=shift,无 clip / hb / mu)合用"
        u = -lr * delta_step                          # optax.sgd 的输出
        E0 = E_S if ELOC_MODE == "in" else E          # 与读数同一口径(value_fn 在本轮参数处逐位等于它)
        slope = float(np.dot(u, delta_step))          # optax 0.2.2:tree_vdot(updates, grad),grad = x
        with timers.scope("linesearch"):
            ls_eta, ls_ntry, ls_acc, E_new = backtracking_linesearch(value_fn, vec, u, slope, E0, ops.ls_eta)
        ops.ls_eta = ls_eta                           # optax 不拒绝:不满足时也用最后一个 η
        ls_dE = E_new - E0

    # ---- 7.7 第 104 项:λ 回退(LSL_STEPS = None 时不进入,第 8 步与之前逐位相同)----
    lsl_lam, lsl_ntry, lsl_acc, lsl_dE, lsl_ratio = lam, 0, True, float("nan"), delta_ratio
    if LSL_STEPS is not None:
        assert value_fn is not None, "LSL_STEPS 需要 value_fn(当前 S 上的能量)"
        assert SOLVER != "cg" and LS_STEPS is None and CLIP_REL is None and MOMENTUM_MU is None \
            and SPRING_MU == 0 and REG_MODE == "shift", "λ 回退只与 solver=cg_eig/exact、reg=shift、无 ls/clip/hb/mu 合用"
        E0 = E_S if ELOC_MODE == "in" else E
        lam_try, x_try = lam, delta                    # 第 0 次:调度值 λ 的解(上面已解出)
        with timers.scope("lsl"):
            for k in range(LSL_STEPS + 1):
                if k > 0:
                    lam_try = LSL_FACTOR * lam_try
                    x_try = rowspace_x(ops, O_solve, eig_cache, FORCE_COEF, lam_try, SOLVER)
                u = -lr * x_try
                slope = float(np.dot(u, x_try))        # = −lr‖x‖²,与第 102 项 slope 同一定义(η = 1)
                E_new = float(value_fn(vec + u))
                lsl_ntry = k + 1
                violation = E_new - E0 - LS_SLOPE_RTOL * slope
                if not np.isfinite(violation):
                    violation = np.inf
                if violation <= 0.0:
                    break
            lsl_acc = bool(violation <= 0.0)
        lsl_lam, lsl_dE = lam_try, E_new - E0
        lsl_ratio = float(np.linalg.norm(x_try) / max(np.linalg.norm(vec), 1e-30))
        delta_step = x_try                             # 第 8 步按 θ − lr·delta_step 更新

    warn = []
    if n_bad_eloc:
        warn.append(f"E_loc非有限×{n_bad_eloc}")
    if n_bad_delta:
        warn.append(f"δ非有限×{n_bad_delta}")
    if resid > 1e-3:          # jax cg 默认 tol=1e-5,1e-3 才值得报警(1e-6 是误报)
        warn.append(f"CG残差大")
    if delta_ratio > 10.0:
        warn.append(f"‖δ‖/‖θ‖大")
    if cg_info > 0:
        warn.append("CG未收敛")
    flag = ("  ⚠ " + " | ".join(warn)) if warn else ""
    print(f"          [SR] λ={lam:.2e} lr={lr:.2e} N_eff={neff:.1f} "
          f"spread(S)={spread_S:.1f} max|E_loc|={max_eloc:.1f} "
          f"‖δ‖/‖θ‖={delta_ratio:.2e} resid={resid:.1e}{flag}"
          f"√Var={var_eloc**0.5:.1e} massS={mass_S:.3f} cg={cg_info}{flag}"
          + (f" E_w={E_w:.10f}" if SR_WEIGHT != "p" else "")    # 等权时另记等权平均能量;默认输出不变
          + (f" 死方向={n_dead}" if REG_MODE == "rel" else "")    # 第 79 项:被排除的零方向个数
          + (f" mom={spring_mom:.2e} cos={spring_cos:+.3f}" if SPRING_MU > 0 else "")    # 第 88 项:SPRING 动量监控
          + (f" μ(t)={mu_t:.4f}" if SPRING_RAMP is not None else "")   # 第 97 项:本轮实际 μ
          + (f" clip={clip_scale:.3e}" if CLIP_REL is not None else "")    # 第 95 项:步长缩放倍数(1 = 未截断)
          + (f" hb_gain={hb_gain:.2f} hb_cos={hb_cos:+.3f} ‖m‖/‖θ‖={base_ratio:.2e}"
             if MOMENTUM_MU is not None else "")   # 第 96 项:动量监控
          + (f" ls_η={ls_eta:.3e} ls_n={ls_ntry}{'' if ls_acc else '✗'} ls_dE={ls_dE:+.2e}"
             if LS_STEPS is not None else "")    # 第 102 项:接受的 η、试了几次(✗ = 试满未满足)、E_new − E₀
          + (f" lsl_λ={lsl_lam:.2e} lsl_n={lsl_ntry}{'' if lsl_acc else '✗'} lsl_dE={lsl_dE:+.2e} ‖x_acc‖/‖θ‖={lsl_ratio:.2e}"
             if LSL_STEPS is not None else "")   # 第 104 项:接受的 λ、试了几次(✗ = 试满未满足)、E_new − E₀、实际步长
          + (f" dC={dC:.3e} cosC={cosC:+.5f}" if ELOC_MODE == "grad" else ""))   # 第 103 项:‖f_C − f_A‖/‖f_A‖ 与夹角
    if gradC_chk is not None:
        print(f"          [C自检] ‖∂E_S − f_in‖/‖f_in‖ = {gradC_chk[0]:.1e};|E_t − E| = {gradC_chk[1]:.1e};"
              f"|E_S,t − E_S| = {gradC_chk[2]:.1e}")

    # ---- 8. 参数更新:θ ← θ − η·x(默认 NetKet 原样;第 95 项 clip 时 x 已按比例缩放)----
    if LS_STEPS is None:
        model_new = nnx.merge(ops.graphdef, ops.unravel(vec - lr * delta_step))
    else:
        # 第 102 项:θ ← θ + η·u,u = −lr·x(optax.apply_updates(params, η·u))
        model_new = nnx.merge(ops.graphdef, ops.unravel(vec + ls_eta * u))

    info = {
        "E": E,
        "lr": lr,
        "diag_shift": lam,
        "neff": neff,
        "max_eloc": max_eloc,
        "delta_ratio": delta_ratio,
        "clip_scale": clip_scale,  # 第 95 项:步长缩放倍数(默认恒为 1.0)
        "ls_eta": ls_eta,          # 第 102 项:线搜索接受的 η(默认恒为 1.0)
        "ls_ntry": ls_ntry,        # 第 102 项:试了几次(默认 0 = 未开线搜索)
        "ls_acc": ls_acc,          # 第 102 项:是否满足 Armijo 判据(试满未满足为 False)
        "ls_dE": ls_dE,
        "lsl_lam": lsl_lam,        # 第 104 项:λ 回退接受的 λ(默认 = 调度值)
        "lsl_ntry": lsl_ntry,      # 第 104 项:试了几次(默认 0)
        "lsl_acc": lsl_acc,        # 第 104 项:是否满足判据            # 第 102 项:最后一次试步的 E_new − E₀(默认 nan)
        "resid": resid,
        "n_bad_eloc": n_bad_eloc,
        "n_bad_delta": n_bad_delta,
        "mass_S": mass_S,          # 诊断:子空间覆盖度
        "var_eloc": var_eloc,      # 诊断:波函数质量(精确 GS 处 → 0)
        "f_norm": f_norm,          # 诊断:优化是否还在推进(grad 时为 ‖f_C‖)
        "dC": dC if ELOC_MODE == "grad" else float("nan"),       # 第 103 项:‖f_C − f_A‖/‖f_A‖
        "cosC": cosC if ELOC_MODE == "grad" else float("nan"),   # 第 103 项:f_C 与 f_A 夹角余弦
        "E_w": E_w,                # SR 权重下的能量(默认 = E;等权时 = Re mean_S E_loc)
        "cg_info": cg_info,        # 当前恒为 -1(cg 的 info 为 None),不反映收敛,见 resid
        # —— 能量分拆诊断量(全部对应本轮更新前的 θ 与本轮的 S,与 E 同一对)——
        "E_S": E_S,                # S 内严格 Rayleigh 商(实部)
        "E_S_imag": E_S_imag,      # E_S 的虚部,应 ≈ 0(正确性检查)
        "L_re": L_re,              # leak 实部 = T₃;E = E_S + L_re
        "L_im": L_im,              # leak 虚部(力向量中心化交叉项的来源)
        "p": p,                    # (NS,) S 内归一化概率,与 S 同序
        "logpsi_S": logpsi_S,      # (NS,) S 上的复数 logψ(已 shift),与 S 同序;供算保真度 F_S
        "hss": hss,                # H_SS 的 (rows, cols, vals),下标为 S 中位置;供求 E_exact(S)
    }
    return model_new, E, info