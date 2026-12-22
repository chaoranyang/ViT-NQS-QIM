"""
vmc_chain.py —— 论文 Fig. 2(b):链几何下的常规 VMC(NetKet 3.22.3 驱动,网络用我们的 ViT)

为什么用 NetKet(2026-12-09 用户批准的例外,见 CLAUDE.md):
    论文 Fig. 2(b) 是作者用 NetKet 跑的 VMC。采样器的设置(交换规则、链数、sweep、丢弃数)论文都没写,
    直接用 NetKet 的默认值,就不需要我们自己重写一个采样器(少一个藏 bug 的地方)。
    SR 与 2(a) 的 sr_update 已在 12-07 端到端对照中逐位一致(holistic/笔记/NetKet对照.md),
    所以 2(a) 与 2(b) 之间只差"估计量(MC 采样 vs S 内加权)"和"几何(链 vs NO)"。
    方案与判读:holistic/笔记/任务3_VMC方案.md。

组成(论文写明的 ✅,论文没写、取 NetKet 默认的 ○):
    ✅ 链几何 [42]:H = U n₀↑n₀↓ + µ(n₀↑ + n₀↓) + V Σσ (c†₀σ c₁σ + h.c.) + t Σσ Σ_{i=1}^{Nb−1} (c†iσ ci+1,σ + h.c.)
       V = t = 0.5(D = 2t = 1),U = 2D,µ = −D,Nb = 39(每个自旋 40 个格点),半满 N↑ = N↓ = 20。
       与 ham_chain.py 逐项相同(golden_check 已验证 ham_chain 与 ham_NO 的 ED 能量一致 ⇒ E_REF 相同)。
    ✅ 网络:ViT Nl = 1、d = 32、h = 4,作者初始化(vit_complex.py,与 2(a) 同一个网络、同一个 seed 约定)。
    ✅ SR:1000 步,lr 1e-1 → 1e-3 线性,λ 1e-1 → 5e-5 线性(optax.linear_schedule,第 0 轮起,999 步到终值,
       与 sr_jvp.schedule 相同);QGT 用稠密雅可比(与 12-07 对照相同),CG 默认 tol、冷启动(NetKet 默认)。
       线性求解默认用"本征基 CG"(12-09 用户批准,见下面第 2b 节与 holistic/笔记/任务3_VMC方案.md §9):
       与 NetKet 的 CG 是同一个算法、同一个停止判据,只是换到 Gram 矩阵的本征基里算,每轮耗时不再随 CG 迭代数增长。
       solver=nk 切回 NetKet 原生 CG(jax.scipy.sparse.linalg.cg,在 P 维参数空间迭代)。
    ○ JW 序:自旋块,每块 [imp, 1..39];NetKet 的模式下标 = 自旋块号·40 + 格点,与 ham_chain.index 相同。
    ○ 图片编码:每个自旋的 40 格链切成前半(0–19)和后半(20–39)两行 ⇒ (4, 20) 图片,
       与 config.encode_chain 相同;不做粒子-空穴翻转(链几何没有导带 / 价带之分)。
    ○ 采样器:MetropolisFermionHop(graph = 40 格开链,d_max = 1,两个自旋各一份):每个子步随机选一条同自旋
       近邻键,交换两端占据,按 |ψ′/ψ|² 接受;守恒 N↑、N↓。n_chains = 16、sweep_size = 80、
       每轮每条链丢弃 5 个、链跨轮延续,都是 NetKet 3.22.3 默认。
    ○ Ns = 每轮样本数(n_samples)。能量读数 = 每轮样本的 Re mean(E_loc);论文横线 = 末 200 轮平均。
    ○ 跃迁符号(开关 hop=±1,12-09 加):hop=+1(默认)= 论文 S1 式与 ham_chain 的字面写法 +V、+t;
       hop=−1 = 全部跃迁取负(−V、−t,凝聚态常用约定),等价于规范变换 c_i → (−1)^i c_i,谱与 E_REF 不变,
       只改变网络要学的符号结构。依据:随机初始网络在 +t 下第 0 轮 rel ≈ 1.5(在论文图框之外),
       −t 下 0.40–0.51,论文 Fig. 2(b) 第 0 轮 ≈ 0.25(holistic/脚本/任务3/vmc_符号与CG.py)。

参数存法:我们的 ViT 把每个复参数存成实部、虚部两个实数,这里整体压成一个实数向量 w 交给 NetKet
    (variables = {"params": {"w": w}})。这正是 12-07 对照里的"(a) 虚实分开"存法,NetKet 自动按
    "实参数、复输出"处理(QGT 的 complex 模式),力 ×2 与 sr_update 默认一致。

运行:
    python vmc_chain.py SEED N_ITER NS [hop=-1] [solver=eig|nk]   例:python vmc_chain.py 0 1000 1024 hop=-1
    VS Code 点运行 = seed 0、1000 轮、NS 取 hyperpara 的 train.NS(256)。
    输出:logs/vmc_NS{NS}_seed{SEED}_{commit}[-hopNeg][-eigCG].log / .npz(同名已存在时加时间戳,不覆盖)。
          -eigCG = 本征基 CG(默认);没有这个后缀的是 NetKet 原生 CG(solver=nk,以及 12-09 第一批的 hop=−1 run)。
    GPU 空闲时也可能 OOM:前面加 XLA_PYTHON_CLIENT_PREALLOCATE=false(工作手册第 5 节)。
"""

import os
import sys
import time

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)            # 与 2(a) 一致:全局 float64
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
import jax.flatten_util
import jax.scipy.sparse.linalg
from flax import nnx
import optax
import netket as nk

import os, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
import vit_complex
from hyperpara import physics, net, train, Np, NL, L
from sr_jvp import SrOps
from diag_split import git_commit_tag, _Tee

E_REF = -25.761016092729          # Nb = 39 的 DMRG 能量(与 main_training.py 一致;链几何与 NO 只差幺正变换)
PAPER_PLATEAU = {256: 5.1e-3, 512: 3.6e-4, 1024: 3.7e-5, 2048: 3.8e-6}   # Fig. 2(b) 横线(12-09 像素读数)

CHUNK_MAX = 256                   # chunk_size 上限:只限制显存(E_loc 前向、雅可比分块算),不改变数值(只改求和顺序)
SNAP_EVERY = 100                  # θ 快照间隔(与 2(a) 的 EU_EVERY 同量级)

assert physics.No == 1 and physics.J == 0.0, "本脚本按单轨道写(Fig. 2(b))"
N_SITE = physics.Nb + 1           # 每个自旋的格点数(杂质 + 浴)= 40
N_EL = N_SITE // 2                # 半满:每个自旋 20 个电子
assert L == 2 * N_SITE and 2 * NL == N_SITE


# --------------------------------------------------------------------
# 1. 希尔伯特空间与哈密顿量(链几何)
# --------------------------------------------------------------------
hi = nk.hilbert.SpinOrbitalFermions(N_SITE, s=1 / 2, n_fermions_per_spin=(N_EL, N_EL))


def mode(sigma, site):
    """模式下标 = 自旋块号·40 + 格点:与 ham_chain.index(0, sigma, site) 相同,也是 NetKet 自旋块排列的下标。"""
    return site + sigma * N_SITE


def build_hamiltonian(hop=+1):
    """
    链几何 H(FermionOperator2nd,项 ((i,1),(j,0)) = c†_i c_j;JW 符号由 NetKet 按模式下标顺序处理)。
    hop = +1:跃迁系数取正号,与 ham_chain.H_trans_rules 相同(coeff = V 或 t);
    hop = −1:全部跃迁取负(规范变换 c_i → (−1)^i c_i 的像,谱不变)。对角项(µ、U)不受影响。
    """
    terms, weights = [], []
    for sigma in (0, 1):
        for site in range(N_SITE - 1):
            c = hop * (physics.V if site == 0 else physics.t)    # 杂质–浴第一格为 V,浴内为 t
            i, j = mode(sigma, site), mode(sigma, site + 1)
            terms += [((i, 1), (j, 0)), ((j, 1), (i, 0))]
            weights += [c, c]
        terms.append(((mode(sigma, 0), 1), (mode(sigma, 0), 0)))       # µ n₀σ
        weights.append(physics.mu)
    up, dn = mode(1, 0), mode(0, 0)
    terms.append(((up, 1), (up, 0), (dn, 1), (dn, 0)))                 # U n₀↑ n₀↓
    weights.append(physics.U)
    return nk.operator.FermionOperator2nd(hi, terms, weights)


H = build_hamiltonian(+1)          # 字面写法(验证脚本与 ham_chain 逐项对照用的就是它)


# --------------------------------------------------------------------
# 2. 网络:我们的 ViT,包成 NetKet 的 apply_fun
# --------------------------------------------------------------------
def encode_chain_jax(sigma):
    """
    (..., 80) 的 0/1 构型 → (M, 4, 20) 图片,与 config.encode_chain 相同的纯 reshape:
    (M, 80) → (M, 2 自旋, 2 半链, 20) → (M, 4, 20);第 2σ 行 = 前半链(格点 0–19),第 2σ+1 行 = 后半链(20–39)。
    """
    x = jnp.asarray(sigma, dtype=jnp.float64).reshape(-1, 2, 2, NL)
    return x.reshape(-1, 2 * 2, NL)


T_SCHED = train.max_iter - 1      # 与 sr_jvp.schedule 相同:第 0 轮起点值,第 999 轮终点值(N_ITER 较短时调度不缩短)
lr_sched = optax.linear_schedule(train.lr_init, train.lr_final, T_SCHED)
lam_sched = optax.linear_schedule(train.diag_shift_init, train.diag_shift_final, T_SCHED)


# --------------------------------------------------------------------
# 2b. SR 的线性求解器:本征基 CG(12-09 用户批准;推导与对照见 holistic/笔记/任务3_VMC方案.md §9)
# --------------------------------------------------------------------
# 为什么要换:NetKet 默认用 jax.scipy.sparse.linalg.cg 在 P = 18688 维参数空间解 (S + λ)x = F。
#   S 的条件数随训练涨(第 0 轮 κ ≈ 5e5 → 第 300 轮 3.5e6,λ = 5e-5 时约 4e9),CG 迭代数 ≈ 2.5√κ
#   (814 → 4818 → 外推约 1.6e5)。每次迭代要读两遍 2048×18688 的雅可比(约 300 MB),
#   这块 GPU(fp64 只有 fp32 的 1/64)每次约 4.5 ms ⇒ 后期每轮几百秒。
# 做法(数学上与 NetKet 的 CG 逐步相同):
#   S = OᵀO(O 为 (2N_s, P) 实矩阵:每个样本的雅可比实部、虚部两行,已减均值、除以 √N_s),
#   Gram 矩阵 G = O Oᵀ = U Λ Uᵀ ⇒ O = U Σ Vᵀ,V = Oᵀ U Σ⁻¹(P × 2N_s,列正交)。
#   F = Oᵀ ε 落在 V 的列空间里(实测 |F − V VᵀF|/|F| ≤ 2e-11),所以从 x0 = 0 出发的 CG 每一步都待在 V 张成的
#   子空间里;在 V 基下 S + λ = diag(Λ + λ)。对角阵上的 CG 与 P 维 CG 在精确算术下迭代点逐个相同,
#   残差范数相同 ⇒ 停止判据 |r| ≤ tol·|F| 在同一步触发。
#   代价:每轮一次 G(2N_s × 2N_s)和一次本征分解,之后每次 CG 迭代只是长度 2N_s 的向量运算。
# 有限精度下的差别(CPU 快照对照):本征基 CG 迭代数 778/2530/3839/4704,NetKet 814/2583/3860/4818;
#   解相差 2.1e-4 / 1.2e-4 / 3.3e-5 / 7.8e-5(第 0/100/200/300 轮)。作为对照,精确解与 NetKet CG 差 4e-4–2e-3。
CG_TOL = 1e-5             # = jax.scipy.sparse.linalg.cg 的默认 tol(NetKet SR 的默认求解器),停止判据 |r|² ≤ tol²·|F|²
EIG_RTOL = 1e-14          # Gram 本征值 ≤ 最大值 × 1e-14 视为零模(减均值造成的 2 个零模及舍入);保留的最小非零本征值 ~ 1e-11 × 最大值


def _diag_cg_host(a, c, bs, maxiter):
    """
    在 host(numpy)上跑对角阵 diag(a) 上的 CG,算法与 jax.scipy.sparse.linalg.cg 逐行相同
    (x0 = 0、无预条件、停止判据 |r|² ≤ tol²·bs,bs = |F|² 用 P 维的完整右端)。
    放在 host 上是因为每次迭代只有几个长度 2N_s 的向量运算:GPU 上每次迭代的启动开销反而比运算本身大得多。
    返回 (y, 迭代数)。
    """
    # pure_callback 传进来的是 CPU 上的 jax 数组:全部先转成 numpy / Python 数,否则比较运算会被当成 jax 运算
    # 派发到 GPU 的 jit 上下文里(报 "incompatible devices")
    a = np.asarray(a, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    maxiter = int(maxiter)
    atol2 = CG_TOL ** 2 * float(np.asarray(bs))
    x = np.zeros_like(c)
    r = c.copy()
    p = r.copy()
    rs = float(r @ r)
    k = 0
    while rs > atol2 and k < maxiter:
        ap = a * p
        alpha = rs / float(p @ ap)
        x += alpha * p
        r -= alpha * ap
        rs_new = float(r @ r)
        p = r + (rs_new / rs) * p
        rs = rs_new
        k += 1
    return x, np.int32(k)


def eig_cg_solver(A, b, x0=None):
    """
    NetKet SR 的 solver 接口:solver(A, b, x0) -> (x, info)。A 是 QGTJacobianDense(NetKet 传进来时 scale = None),
    b 是展平成实向量的力 F。info 返回 CG 迭代数(训练 log 里记为 cg_iter)。
    只支持"实参数、复输出"(complex 模式)与实模式;冷启动(x0 必须为 None,与 SR 的 solver_restart=False 一致)。
    """
    if x0 is not None:
        raise NotImplementedError("eig_cg_solver 只做冷启动(x0 = 0),与 NetKet SR 默认 solver_restart=False 一致")
    if A.mode not in ("real", "complex") or jnp.iscomplexobj(A.O) or A.scale is not None:
        raise NotImplementedError(f"eig_cg_solver 不支持 mode={A.mode} / 复数 O / scale≠None")
    O = A.O.reshape(-1, A.O.shape[-1])                     # (2N_s, P):complex 模式下 O 形状 (N_s, 2, P)
    lam = A.diag_shift
    ev, U = jnp.linalg.eigh(O @ O.T)                       # G = O Oᵀ,本征值升序
    keep = ev > ev[-1] * EIG_RTOL
    sig = jnp.sqrt(jnp.where(keep, ev, 1.0))               # 零模处放 1 只为避免除零,对应分量下面都置 0
    c = jnp.where(keep, (U.T @ (O @ b)) / sig, 0.0)        # c = Vᵀ b
    b_perp = b - O.T @ (U @ (c / sig))                     # b − V Vᵀ b(舍入级,≤ 2e-11|b|)
    a = jnp.where(keep, ev + lam, 1.0)                     # V 基下 S + λ 的对角元
    maxiter = 10 * b.size                                  # = jax cg 默认 maxiter(10 × P)
    y, k = jax.pure_callback(
        _diag_cg_host,
        (jax.ShapeDtypeStruct(c.shape, c.dtype), jax.ShapeDtypeStruct((), jnp.int32)),
        a, c, b @ b, maxiter)
    # x = V y + b_⊥/λ(b_⊥ 在 S 的零空间里,P 维 CG 收敛到 b_⊥/λ;它是舍入级的量,保留只为与 P 维 CG 对齐)
    x = O.T @ (U @ jnp.where(keep, y / sig, 0.0)) + b_perp / lam
    return x, k


def build(seed, ns, hop=+1, solver="eig"):
    """
    搭好一次 VMC 需要的全部对象(验证脚本也调用它,保证与正式训练是同一套设置)。
    网络:与 main_training 相同的构造 ViTNQS(..., rngs=nnx.Rngs(seed));
    采样器 seed = seed(jax PRNGKey,与网络初始化的 nnx.Rngs 是两条独立的随机流)。
    hop:跃迁符号(见文件头),决定驱动用哪个 H。
    solver:"eig" = 本征基 CG(默认,第 2b 节);"nk" = NetKet 原生 CG(jax.scipy.sparse.linalg.cg)。
    返回 dict:ops(SrOps,借用其 _forward 与参数展平)、vs(MCState)、sampler、sr、optimizer、driver、chunk、H。
    """
    assert hop in (+1, -1)
    assert solver in ("eig", "nk")
    H_used = H if hop == +1 else build_hamiltonian(-1)
    model = vit_complex.ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(seed))
    ops = SrOps(model)

    def apply_fun(variables, sigma):
        """NetKet 约定:返回 log ψ(σ),形状 = σ.shape[:-1](复数)。"""
        lead = sigma.shape[:-1]
        lp = ops._forward(variables["params"]["w"], encode_chain_jax(sigma))
        return lp.reshape(lead)

    chunk = min(ns, CHUNK_MAX)
    # 采样器、变分态、优化器:全部 NetKet / optax 默认,只给论文写明的量
    sampler = nk.sampler.MetropolisFermionHop(hi, graph=nk.graph.Chain(N_SITE, pbc=False))
    vs = nk.vqs.MCState(sampler, apply_fun=apply_fun, variables={"params": {"w": ops.params_vec}},
                        n_samples=ns, sampler_seed=seed, chunk_size=chunk)
    optimizer = optax.sgd(lr_sched)
    sr_solver = eig_cg_solver if solver == "eig" else jax.scipy.sparse.linalg.cg
    sr = nk.optimizer.SR(qgt=nk.optimizer.qgt.QGTJacobianDense, solver=sr_solver, diag_shift=lam_sched)
    driver = nk.driver.VMC(H_used, optimizer, variational_state=vs, preconditioner=sr)
    return dict(ops=ops, vs=vs, sampler=sampler, sr=sr, optimizer=optimizer, driver=driver, chunk=chunk,
                apply_fun=apply_fun, H=H_used, solver=solver)


# --------------------------------------------------------------------
# 3. 训练与记录
# --------------------------------------------------------------------
def main():
    args = [a for a in sys.argv[1:] if "=" not in a]
    over = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    hop = int(over.pop("hop", 1))
    solver = over.pop("solver", "eig")
    assert not over, f"未知的参数 {over}(只认 hop=±1、solver=eig|nk)"
    seed = int(args[0]) if len(args) > 0 else 0
    n_iter = int(args[1]) if len(args) > 1 else train.max_iter
    ns = int(args[2]) if len(args) > 2 else train.NS
    obj = build(seed, ns, hop, solver)
    ops, vs, sampler, driver = obj["ops"], obj["vs"], obj["sampler"], obj["driver"]

    # log 实时写入;npz 每 100 轮存一次,中途停掉也有数据;同名已存在时加时间戳,不覆盖
    commit = git_commit_tag()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 脚本在 ground_state/ 下,logs/ 与 figures/ 在上一级(仓库根目录)
    os.makedirs(os.path.join(here, "logs"), exist_ok=True)
    base = os.path.join(here, "logs", f"vmc_NS{ns}_seed{seed}_{commit}" + ("-hopNeg" if hop == -1 else "")
                        + ("-eigCG" if solver == "eig" else ""))
    if os.path.exists(base + ".npz") or os.path.exists(base + ".log"):
        base += time.strftime("_%Y%m%d-%H%M%S")
    sys.stdout = _Tee(sys.stdout, base + ".log")

    print(f"[vmc_chain] {time.strftime('%Y-%m-%d %H:%M:%S')}  commit {commit}  NetKet {nk.__version__}  jax {jax.__version__}")
    print(f"[配置] SEED={seed}  N_ITER={n_iter}  NS={ns}  sampler_seed={seed}  chunk={obj['chunk']}  参数 P={ops.P}")
    print(f"[配置] 物理:Nb={physics.Nb}  U={physics.U}  mu={physics.mu}  V={physics.V}  t={physics.t}  "
          f"N↑=N↓={N_EL}  E_REF={E_REF}  跃迁符号 hop={hop:+d}")
    print(f"[配置] 采样:n_chains={sampler.n_chains}  sweep_size={sampler.sweep_size}  "
          f"n_discard_per_chain={vs.n_discard_per_chain}  每链样本={ns // sampler.n_chains}  "
          f"规则={type(sampler.rule).__name__}")
    print(f"[配置] 调度:lr {float(lr_sched(0)):.3g} → {float(lr_sched(T_SCHED)):.3g},"
          f"λ {float(lam_sched(0)):.3g} → {float(lam_sched(T_SCHED)):.3g}(第 0 → {T_SCHED} 轮,线性)")
    print(f"[配置] H 项数 {len(obj['H'].terms)};QGT = QGTJacobianDense;CG 冷启动(solver_restart={obj['sr'].solver_restart}),"
          f"tol = 1e-5;求解器 = {'本征基 CG(eig_cg_solver)' if solver == 'eig' else 'NetKet 原生 CG(jax cg,P 维)'}")

    rec = {k: np.full(n_iter, np.nan) for k in
           ("E", "E_im", "E_err", "E_var", "R_hat", "tau", "acc", "lam", "lr", "dp_norm", "theta_norm",
            "n_unique", "rel", "cg_iter")}
    snap_it, snap_theta = [], []
    t_start = time.perf_counter()
    t_last = [t_start]

    def save_npz():
        np.savez(base + ".npz", **rec, snap_it=np.asarray(snap_it), snap_theta=np.asarray(snap_theta),
                 NS=ns, seed=seed, sampler_seed=seed, hop=hop, n_iter=n_iter, chunk_size=obj["chunk"],
                 n_chains=sampler.n_chains, sweep_size=sampler.sweep_size,
                 n_discard_per_chain=vs.n_discard_per_chain, E_REF=E_REF, commit=commit,
                 netket_version=nk.__version__, paper_plateau=PAPER_PLATEAU.get(ns, np.nan), solver=solver)

    def callback(step, log_data, drv):
        """
        NetKet 3.22.3 把旧式 callback 挂在 before_parameter_update(_src/callbacks/legacy_wrappers.py):
        此时 drv.state.parameters = θ_t,drv._dp = 本轮 SR 解(更新量 = lr·dp),
        log_data["Energy"] = 用 θ_t 的样本算出的能量统计(与 2(a) 同一约定:E 对应 θ_t)。
        返回 False 即停止训练(能量非有限时)。
        """
        st = log_data["Energy"]
        E = float(np.real(st.mean))
        w = np.asarray(drv.state.parameters["w"])
        dp = np.asarray(jax.flatten_util.ravel_pytree(drv._dp)[0])
        rec["E"][step] = E
        rec["E_im"][step] = float(np.imag(st.mean))
        rec["E_err"][step] = float(st.error_of_mean)
        rec["E_var"][step] = float(st.variance)
        rec["R_hat"][step] = float(st.R_hat)
        rec["tau"][step] = float(st.tau_corr)
        try:
            rec["acc"][step] = float(drv.state.sampler_state.acceptance)
        except Exception:
            pass
        rec["lam"][step] = float(lam_sched(step))
        rec["lr"][step] = float(lr_sched(step))
        rec["dp_norm"][step] = float(np.linalg.norm(dp))
        rec["theta_norm"][step] = float(np.linalg.norm(w))
        rec["n_unique"][step] = len(np.unique(np.asarray(drv.state.samples).reshape(-1, L), axis=0))
        rec["rel"][step] = abs(E - E_REF) / abs(E_REF)
        try:
            rec["cg_iter"][step] = float(np.asarray(obj["sr"].info))   # 本征基 CG 返回迭代数;NetKet 原生 CG 返回 None ⇒ nan
        except Exception:
            pass
        if step % SNAP_EVERY == 0 or step == n_iter - 1:
            snap_it.append(step)
            snap_theta.append(w.copy())
        if step % 10 == 0 or step == n_iter - 1:
            now = time.perf_counter()
            print(f"iter {step:4d}  E={E:.10f}  rel={rec['rel'][step]:.3e}  ±{rec['E_err'][step] / abs(E_REF):.1e}  "
                  f"var={rec['E_var'][step]:.3e}  R̂={rec['R_hat'][step]:.3f}  τ={rec['tau'][step]:.2f}  "
                  f"acc={rec['acc'][step]:.3f}  uniq={int(rec['n_unique'][step])}  λ={rec['lam'][step]:.2e}  "
                  f"lr={rec['lr'][step]:.2e}  "
                  f"|lr·dp|/|θ|={rec['lr'][step] * rec['dp_norm'][step] / rec['theta_norm'][step]:.2e}  "
                  f"CG={rec['cg_iter'][step]:.0f}  "
                  f"({now - t_last[0]:.1f} s)")
            t_last[0] = now
        if step % SNAP_EVERY == 0:
            save_npz()
        if not np.isfinite(E):
            print(f"⚠ 第 {step} 轮能量非有限,停止")
            return False
        return True

    driver.run(n_iter=n_iter, callback=callback, show_progress=False)
    save_npz()

    elapsed = time.perf_counter() - t_start
    n_done = int(np.sum(np.isfinite(rec["E"])))
    print(f"\n训练总耗时 {int(elapsed // 60)} 分 {elapsed % 60:.0f} 秒,完成 {n_done} 轮")
    if n_done >= 200:
        E_tail = rec["E"][n_done - 200:n_done]
        plateau = abs(np.mean(E_tail) - E_REF) / abs(E_REF)
        ref = PAPER_PLATEAU.get(ns, np.nan)
        print(f"末 200 轮平均能量 {np.mean(E_tail):.10f} ⇒ 平台 rel = {plateau:.3e}"
              f"(论文 Fig. 2(b) 横线 {ref:.2e},比值 {plateau / ref:.2f})")
        print(f"末 200 轮逐轮 rel 中位数 {np.median(rec['rel'][n_done - 200:n_done]):.3e};"
              f"E < E_REF 的轮数 {int(np.sum(E_tail < E_REF))}/200")
    print(f"结果:{base}.npz / .log")


if __name__ == "__main__":
    main()
