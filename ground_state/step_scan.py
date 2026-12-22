"""
step_scan.py —— SR 一步是否"走过头"(离线,只读)

在快照 (θ_t, S_{t+1}) 上(正是第 t 轮 SR 的输入),按该 run 的调度取 (lr_t, λ_t),精确求 SR 方向
    δ = (S + λ)⁻¹ f,f = ∇E_θ(含 leak,与 sr_jvp 相同)
固定 S,沿 θ(α) = θ − α·lr·δ 扫 α,计算真实的 E_θ(α)(含 leak)与 E_S(α)(S 内 Rayleigh 商)。
α = 1 就是训练实际走的那一步。读数:
    · ΔE_θ(α) 与一阶预测 −α·lr·f·δ 的比值;
    · 拟合 E_θ(α) 的抛物线得最优 α*;α* < 0.5 ⇒ 实际步长超过最优的 2 倍,沿 δ 的迭代是发散的(梯度法的稳定条件);
    · α = 1 时 E_θ、E_S 是升还是降。
用法(项目目录,第 62 项):JAX_PLATFORMS=cpu python step_scan.py logs/xxx.npz 150 300 ...
"""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from flax import nnx
import os, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
from hyperpara import net, Np, NL
from config import encode_NO, _bits_to_intlist
from ham_NO import get_conn
from vit_complex import ViTNQS
import vit_complex as _vc
import sr_jvp
from sr_jvp import SrOps, compute_eloc_split

U5 = 1e-5
src = sys.argv[1]; its = [int(a) for a in sys.argv[2:]]
d = np.load(src)
_vc.set_init_cfg(**_vc.init_cfg_from_npz(d))
sr_jvp.SCHED_MODE = str(d["sched_mode"]) if "sched_mode" in d else "linear"
lam_scale = float(d["lam_scale"]) if "lam_scale" in d else 1.0
model = ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(0))
ops = SrOps(model)


def energies(vec, S, Se_list, Se_idx, x_pad, n):
    lp = np.asarray(ops.forward(jnp.asarray(vec), x_pad))[:n]
    lp = lp - lp.real.max()
    E_loc, E_in, _ = compute_eloc_split(S, Se_idx, lp)
    lpS = lp[[Se_idx[s] for s in S]]
    p = np.exp(2 * lpS.real); p /= p.sum()
    return float(np.real(np.sum(p * E_loc))), float(np.real(np.sum(p * E_in))), p, E_loc, E_in, lp


for it in its:
    k = int(np.where(d["snap_iter"] == it)[0][0])
    theta = np.asarray(d["snap_theta"][k]); S = _bits_to_intlist(d["snap_S"][k])
    Se = set(S)
    for s in S:
        Se.update(get_conn(s))
    Se_list = sorted(Se); Se_idx = {v: i for i, v in enumerate(Se_list)}
    x = encode_NO(Se_list); pad = (-len(Se_list)) % 256
    x_pad = jnp.asarray(np.pad(x, ((0, pad), (0, 0), (0, 0))) if pad else x)
    E0, ES0, p, E_loc, E_in, lp = energies(theta, S, Se_list, Se_idx, x_pad, len(Se_list))
    # SR 方向(与 sr_jvp 同一套量)
    O = np.asarray(ops.o_batch(jnp.asarray(theta), jnp.asarray(encode_NO(S))))
    mu = np.tensordot(p, O, axes=([0], [0]))
    Ot = ((O - mu[None]) * np.sqrt(p)[:, None, None]).transpose(1, 0, 2).reshape(2 * len(S), -1)
    z = E_loc - E0
    y = np.concatenate([np.sqrt(p) * z.real, np.sqrt(p) * z.imag])
    f = 2.0 * Ot.T @ y
    lr, lam = sr_jvp.schedule(it); lam *= lam_scale
    G = Ot @ Ot.T
    delta = (f - Ot.T @ np.linalg.solve(G + lam * np.eye(G.shape[0]), Ot @ f)) / lam
    pred = -lr * float(f @ delta)
    print(f"\n===== {os.path.basename(src)}  第 {it} 轮  NS={len(S)}  调度 {sr_jvp.SCHED_MODE}  lr={lr:.2e} λ={lam:.2e}  "
          f"‖δ‖/‖θ‖={np.linalg.norm(delta)/np.linalg.norm(theta):.2e}  rel={abs(E0+25.761016092729)/25.761016092729:.2e} =====")
    print(f"   一阶预测 ΔE_θ(α=1) = {pred / U5:+.3e}(1e-5 D)")
    print(f"   {'α':>5} {'ΔE_θ':>11} {'ΔE_S':>11} {'ΔE_θ/一阶':>10}")
    al = [0.25, 0.5, 1.0, 1.5, 2.0]; dE = []
    for a in al:
        Ea, ESa, *_ = energies(theta - a * lr * delta, S, Se_list, Se_idx, x_pad, len(Se_list))
        dE.append(Ea - E0)
        print(f"   {a:5.2f} {(Ea - E0) / U5:+11.3e} {(ESa - ES0) / U5:+11.3e} {(Ea - E0) / (a * pred):10.3f}")
    # 抛物线 ΔE(α) = bα + cα² 最小二乘(只用 α ≤ 1 的三点),α* = −b/(2c)
    A = np.array([[a, a * a] for a in al[:3]]); b, c = np.linalg.lstsq(A, np.array(dE[:3]), rcond=None)[0]
    astar = -b / (2 * c) if c > 0 else np.inf
    print(f"   抛物线拟合(α ≤ 1):b = {b / U5:+.3e},c = {c / U5:+.3e} ⇒ 最优 α* = {astar:.3f}"
          f"{'  ⚠ α* < 0.5:实际一步超过最优 2 倍,沿 δ 发散' if astar < 0.5 else ''}")
