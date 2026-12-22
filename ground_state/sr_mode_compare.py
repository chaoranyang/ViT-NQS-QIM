"""
sr_mode_compare.py —— 离线比较三种 SR 读法(第 57 项;只读,不改训练)

问题:作者用 NetKet 3。复数参数时 NetKet 提示 "Defaulting to holomorphic = False ... 如果模型全纯,
请指定 holomorphic = True"。作者的网络除 LayerNorm 的 |y−μ|² 方差外全部全纯(复数 softmax、全纯 GELU、logcosh)。
若作者打开了 holomorphic=True,SR 的几何会和我们不同。本脚本在同一快照 (θ_t, S_{t+1}) 上比较:

  real  : 现行实现 = NetKet holomorphic=False("complex" 模式)。QGT 用真实雅可比。
  holo  : NetKet holomorphic=True。已用 NetKet 3.22.3 源码与玩具模型核对(差 5.6e-17):
          · QGT 的雅可比 = jax.vjp(cotangent=1) = Re(∂_a logψ) − i·Re(∂_b logψ)(θ = a + ib),
            即只用 Re logψ(对数振幅)的梯度,虚部(相位)的梯度按 Cauchy–Riemann 重建。
            实数拆分形式:Re 行不变;Im 行替换为 Im[:, a] = −R[:, b],Im[:, b] = R[:, a]。
            网络全纯时与真实雅可比逐位相同;不全纯处(LN 方差的路径)不同。
          · 力向量 = nkjax.vjp(conjugate=True),对任何网络都是真实梯度(玩具模型核对),与 real 相同。
          所以 holo 与 real 只差 QGT:δ = (S_holo + λ)⁻¹ f,f 为真实梯度。
  cg    : real 模式但用 CG(tol 1e-5,冷启动)求解,与 exact 比较(求解器读法)。

精确解用推入恒等式:(AᵀA + λ)⁻¹ v = (v − Aᵀ (AAᵀ + λ)⁻¹ A v)/λ,A 为 (2NS, P),只需解 2NS × 2NS。

读数(每个快照):
  · CR 违背度(按块):‖Im_true − Im_CR‖/‖Im_true‖。自检:LN2 之后的块(ff1、ff2、ln2)应为舍入误差量级。
  · δ 的模、与 real/exact 的夹角、块份额。
  · 一阶能量变化(θ ← θ − lr·δ):ΔE_θ = −lr f·δ,ΔE_S = −lr g_in·δ(T₂ 口径),ΔT₃ = ΔE_θ − ΔE_S。单位 1e-5 D / 步。
  · 剩余空间的衰减率代理:一步 SR 使 S 上 logψ 改变 −lr·O_true δ,
    剩余向量的线性化传播算子 M = O_true (AᵀA + λ)⁻¹ O_trueᵀ(real 模式 M = G(G+λ)⁻¹,本征值 σ²/(σ²+λ))。
    在真实 G 的本征基 u_i 上取 m_i = u_iᵀ M u_i,r_i = lr·m_i;W_fast(n) = Σ c_full,i² [r_i ≥ 1/n] / Σ c²
    (与 qgt_spectrum.py 同义;这里同一快照、同一剩余向量,只差预条件,可以直接比较)。
  · 参照:real 模式 λ × 0.01(第 55 项的做法),用来标定"多快才够"。

用法(在项目目录下):
  XLA_PYTHON_CLIENT_PREALLOCATE=false /home/chaoranyang/netket_env/bin/python sr_mode_compare.py logs/xxx.npz 0 300 999
结果打印到终端,数值存到 logs/srmode_<npz 名>.npz(已存在则加 _1、_2 …,不覆盖)。1024 每个快照约 1 分钟。
"""

import os
import sys
sys.path.insert(0, os.getcwd())                       # 从项目目录运行,导入项目模块

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
from flax import nnx

import os, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
from hyperpara import net, train, Np, NL
from config import encode_NO, _bits_to_intlist
from ham_NO import get_conn
from vit_complex import ViTNQS
import vit_complex as _vc
from sr_jvp import SrOps, compute_eloc_split

E_REF = -25.761016092729
U5 = 1e-5                                             # 能量单位 1e-5 D


def schedule(it):
    """与 sr_jvp.sr_update 相同的线性调度(λ × 1,论文调度)。"""
    prog = it / max(train.max_iter - 1, 1)
    lr = train.lr_init + (train.lr_final - train.lr_init) * prog
    lam = train.diag_shift_init + (train.diag_shift_final - train.diag_shift_init) * prog
    return lr, lam


def leaf_table(model):
    """按 ravel_pytree 顺序列出叶子:(名字去掉 _re/_im, 're'/'im', 下标数组)。"""
    _, st = nnx.split(model)
    out, start = [], 0
    for path, leaf in jax.tree_util.tree_flatten_with_path(st)[0]:
        name = "/".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path).replace("/.value", "")
        name = name.replace("blocks/0/", "")
        part = None
        for suf in ("_re", "_im"):
            if name.endswith(suf):
                name, part = name[:-3], suf[1:]
        n = int(leaf.size)
        out.append((name, part, np.arange(start, start + n)))
        start += n
    return out


def pair_index(table):
    """返回对齐的 (idx_re, idx_im):同一个复数参数的实部、虚部在展平向量中的下标。"""
    re = {nm: ix for nm, pt, ix in table if pt == "re"}
    im = {nm: ix for nm, pt, ix in table if pt == "im"}
    assert set(re) == set(im) and all(pt in ("re", "im") for _, pt, _ in table), "存在不成对的参数"
    names = sorted(re)
    return (np.concatenate([re[n] for n in names]), np.concatenate([im[n] for n in names]))


# 块分组:LN1 之前(输入侧)、注意力、LN2、FF
GROUPS = {
    "输入侧(embed/pos/ln1)": ("embed/", "pos_embed", "ln1/"),
    "注意力(WQKV/WO)": ("attn/",),
    "ln2": ("ln2/",),
    "FF(ff1/ff2)": ("ff1/", "ff2/"),
}


def group_index(table):
    g = {k: [] for k in GROUPS}
    for nm, _, ix in table:
        key = nm + "/" if "/" not in nm else nm
        hit = [k for k, pre in GROUPS.items() if any(key.startswith(p) for p in pre)]
        assert len(hit) == 1, f"参数 {nm} 没有唯一归组"
        g[hit[0]].append(ix)
    return {k: np.concatenate(v) for k, v in g.items()}


def block_index(table):
    b = {}
    for nm, _, ix in table:
        b.setdefault(nm, []).append(ix)
    return {k: np.concatenate(v) for k, v in b.items()}


def solve_exact(A, v, lam):
    """(AᵀA + λ)⁻¹ v,A: (m, P),m ≪ P。"""
    GA = A @ A.T
    w = np.linalg.solve(GA + lam * np.eye(GA.shape[0]), A @ v)
    return (v - A.T @ w) / lam


def prop_diag(Ot, A, Gt, U, lam):
    """M = O_t (AᵀA+λ)⁻¹ O_tᵀ 在 G_t 本征基 U 上的对角元。M = (G_t − Kᵀ (G_A+λ)⁻¹ K)/λ,K = A O_tᵀ。"""
    K = A @ Ot.T
    GA = A @ A.T
    M = (Gt - K.T @ np.linalg.solve(GA + lam * np.eye(GA.shape[0]), K)) / lam
    return np.einsum("ji,jk,ki->i", U, M, U)


def analyze(ops, theta, S, it, table, pairs, groups):
    vec = jnp.asarray(theta)
    NS = len(S)

    # ---- 1–2. Se 上的 logψ、局部能量、p、E、E_S(与 qgt_spectrum.analyze 相同)----
    Se_set = set(S)
    for s in S:
        Se_set.update(get_conn(s))
    Se_list = sorted(Se_set)
    Se_idx = {v: i for i, v in enumerate(Se_list)}
    x_se = encode_NO(Se_list)
    pad = (-len(Se_list)) % 256
    x_pad = np.pad(x_se, ((0, pad), (0, 0), (0, 0))) if pad else x_se
    lp = np.asarray(ops.forward(vec, jnp.asarray(x_pad)))[:len(Se_list)]
    lp = lp - np.max(lp.real)
    E_loc, E_loc_in, (rows, cols, vals) = compute_eloc_split(S, Se_idx, lp)
    lp_S = lp[[Se_idx[s] for s in S]]
    psi2 = np.exp(2.0 * lp_S.real)
    p = psi2 / psi2.sum()
    E = float(np.real(np.sum(p * E_loc)))
    E_S = float(np.real(np.sum(p * E_loc_in)))
    H_SS = np.zeros((NS, NS))
    np.add.at(H_SS, (np.asarray(rows), np.asarray(cols)), np.asarray(vals))
    E_ex_S = float(np.linalg.eigvalsh(0.5 * (H_SS + H_SS.T))[0])

    # ---- 3. 真实雅可比(与 sr_jvp 相同)与全纯读法的雅可比 ----
    O = np.asarray(ops.o_batch(vec, jnp.asarray(encode_NO(S))))          # (NS, 2, P)
    mu = np.tensordot(p, O, axes=([0], [0]))
    Ot = ((O - mu[None]) * np.sqrt(p)[:, None, None]).transpose(1, 0, 2).reshape(2 * NS, -1)
    del O
    ia, ib = pairs
    R, Im_true = Ot[:NS], Ot[NS:]
    Im_cr = np.empty_like(Im_true)
    Im_cr[:, ia] = -R[:, ib]                                            # Cauchy–Riemann:∂_a v = −∂_b u
    Im_cr[:, ib] = R[:, ia]                                             #                 ∂_b v =  ∂_a u
    Oh = np.concatenate([R, Im_cr], axis=0)

    # CR 违背度(按块;实部、虚部参数合在一起)
    cr = {}
    for nm, ix in block_index(table).items():
        cr[nm] = float(np.linalg.norm(Im_true[:, ix] - Im_cr[:, ix]) / max(np.linalg.norm(Im_true[:, ix]), 1e-300))

    # ---- 4. 剩余向量、力向量 ----
    def split_y(z):
        return np.concatenate([np.sqrt(p) * z.real, np.sqrt(p) * z.imag])
    y_full = split_y(E_loc - E)
    y_in = split_y(E_loc_in - E_S)
    f = 2.0 * Ot.T @ y_full                                             # 真实梯度 ∇E_θ(两种模式相同)
    g_in = 2.0 * Ot.T @ y_in                                            # ∇E_S

    lr, lam = schedule(it)

    # ---- 5. 各种 SR 方向 ----
    deltas = {
        "real":        solve_exact(Ot, f, lam),
        "holo":        solve_exact(Oh, f, lam),
        "real_lam/100": solve_exact(Ot, f, lam * 0.01),
        "holo_lam/100": solve_exact(Oh, f, lam * 0.01),
    }
    d_cg, _ = ops.cg_solve(jnp.asarray(Ot), jnp.asarray(f), lam, jnp.zeros_like(jnp.asarray(f)))
    deltas["real_cg"] = np.asarray(d_cg)

    # ---- 6. 剩余空间衰减率代理 ----
    Gt = Ot @ Ot.T
    w, U = np.linalg.eigh(Gt)
    w, U = np.maximum(w[::-1], 0.0), U[:, ::-1]
    c_full = U.T @ y_full
    c_in = U.T @ y_in
    m = {
        "real": w / (w + lam),
        "holo": prop_diag(Ot, Oh, Gt, U, lam),
        "real_lam/100": w / (w + 0.01 * lam),
        "holo_lam/100": prop_diag(Ot, Oh, Gt, U, 0.01 * lam),
    }
    # 自检:real 的 prop_diag 应等于 σ²/(σ²+λ)
    m_chk = prop_diag(Ot, Ot, Gt, U, lam)
    # 传播算子 M 的最大本征值(real 模式 < 1;> 1 表示某些方向一步走过头,需靠 lr·2ε·m < 2 才稳定)
    def m_eigmax(A, lam_):
        K = A @ Ot.T
        GA = A @ A.T
        M = (Gt - K.T @ np.linalg.solve(GA + lam_ * np.eye(GA.shape[0]), K)) / lam_
        ev = np.linalg.eigvalsh(0.5 * (M + M.T))
        return float(ev[-1]), int(np.sum(ev > 1.0)), int(np.sum(ev > 1.0 / lr))
    eigM = {"real": m_eigmax(Ot, lam), "holo": m_eigmax(Oh, lam),
            "real_lam/100": m_eigmax(Ot, 0.01 * lam), "holo_lam/100": m_eigmax(Oh, 0.01 * lam)}
    chk_prop = float(np.max(np.abs(m_chk - m["real"])))

    res = dict(it=it, lr=lr, lam=lam, E=E, E_S=E_S, E_ex_S=E_ex_S, cr=cr, chk_prop=chk_prop,
               w=w, c_full=c_full, c_in=c_in, m=m, eigM=eigM, theta_norm=float(np.linalg.norm(theta)))
    ref = deltas["real"]
    res["d"] = {}
    for k, d in deltas.items():
        res["d"][k] = dict(
            ratio=float(np.linalg.norm(d) / np.linalg.norm(theta)),
            cos=float(d @ ref / (np.linalg.norm(d) * np.linalg.norm(ref))),
            dE=float(-lr * f @ d) / U5,
            dES=float(-lr * g_in @ d) / U5,
            # 真实度量下的步长平方 ‖O_true δ‖²(Fubini–Study 距离²/lr²),以及二阶模型 H ≈ 2ε S_true 下
            # 使一阶收益被二阶项抵消的激发能 ε* = f·δ /(lr·δᵀS_trueδ);ε* 小于物理激发能(约 1–2.5 D)时这一步会让能量上升
            fs=float(np.sum((Ot @ d) ** 2)),
            eps_star=float((f @ d) / (lr * np.sum((Ot @ d) ** 2))),
            share={g: float(np.sum(d[ix] ** 2) / np.sum(d ** 2)) for g, ix in groups.items()},
        )
        res["d"][k]["dT3"] = res["d"][k]["dE"] - res["d"][k]["dES"]
    return res


def report(r):
    print(f"\n==================== 第 {r['it']} 轮(lr = {r['lr']:.3e},λ = {r['lam']:.3e}) ====================")
    print(f"[自检] E = {r['E']:.10f}  rel = {abs(r['E'] - E_REF) / abs(E_REF):.3e}  "
          f"T₂ = {(r['E_S'] - r['E_ex_S']) / U5:.3f}e-5  T₃ = {(r['E'] - r['E_S']) / U5:.3f}e-5  "
          f"传播算子自检(应 ~1e-10 以下)= {r['chk_prop']:.1e}")
    print("[CR 违背度] ‖Im_true − Im_CR‖/‖Im_true‖(ff1/ff2/ln2 应为舍入量级):")
    print("    " + "  ".join(f"{k}={v:.1e}" for k, v in r["cr"].items()))
    print(f"[SR 方向]  {'读法':14s}{'‖δ‖/‖θ‖':>10s}{'cos(·,real)':>13s}"
          f"{'ΔE_θ/步':>11s}{'ΔE_S/步':>11s}{'ΔT₃/步':>11s}   块份额(" + " / ".join(GROUPS) + ")")
    for k, v in r["d"].items():
        sh = " / ".join(f"{100 * v['share'][g]:5.1f}%" for g in GROUPS)
        print(f"           {k:14s}{v['ratio']:10.3e}{v['cos']:13.5f}{v['dE']:11.3e}{v['dES']:11.3e}{v['dT3']:11.3e}   {sh}")
    print("           (ΔE 单位 1e-5 D,一阶预测;负 = 下降)")
    print(f"[步长与稳定性] {'读法':14s}{'lr²‖O_trueδ‖²':>15s}{'ε*':>11s}{'max eig(M)':>13s}{'#eig>1':>8s}{'#eig>1/lr':>11s}")
    for k, v in r["d"].items():
        if k in r["eigM"]:
            em = r["eigM"][k]
            print(f"               {k:14s}{r['lr'] ** 2 * v['fs']:15.3e}{v['eps_star']:11.3e}{em[0]:13.3e}{em[1]:8d}{em[2]:11d}")
    w, lam, lr = r["w"], r["lam"], r["lr"]
    print("[剩余空间衰减率代理] W_fast(n) = 每步衰减率 lr·m_i ≥ 1/n 的剩余权重份额(y_full / y_in):")
    for k, mi in r["m"].items():
        rate = lr * mi
        s = []
        for n in (100, 700, 7000):
            a = np.sum(r["c_full"] ** 2 * (rate >= 1 / n)) / np.sum(r["c_full"] ** 2)
            b = np.sum(r["c_in"] ** 2 * (rate >= 1 / n)) / np.sum(r["c_in"] ** 2)
            s.append(f"n={n}: {a:.3f} / {b:.3f}")
        slow = (w < lam) & (w > 1e-10)
        boost = np.median(mi[slow] / (w[slow] / (w[slow] + lam))) if slow.any() else np.nan
        print(f"    {k:14s}" + "   ".join(s) + f"   慢方向(σ²<λ)m_i 相对 real 的中位倍数 {boost:.2f}")


if __name__ == "__main__":
    src = sys.argv[1]
    its = [int(a) for a in sys.argv[2:]]
    d = np.load(src)
    init_cfg = _vc.set_init_cfg(**_vc.init_cfg_from_npz(d))
    model = ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(0))
    ops = SrOps(model)
    table = leaf_table(model)
    pairs = pair_index(table)
    groups = group_index(table)
    assert sum(len(v) for v in groups.values()) == ops.P
    print(f"[SR 读法对比] 来源 {src}  NS = {int(d['NS'])}  P = {ops.P}  快照轮 {its}  读法 {init_cfg}")

    out = {}
    for it in its:
        k = np.where(d["snap_iter"] == it)[0]
        assert k.size == 1, f"来源快照轮为 {d['snap_iter'].tolist()}"
        theta = np.asarray(d["snap_theta"][int(k[0])])
        S = _bits_to_intlist(d["snap_S"][int(k[0])])
        r = analyze(ops, theta, S, it, table, pairs, groups)
        report(r)
        out[f"w_{it}"], out[f"c_full_{it}"], out[f"c_in_{it}"] = r["w"], r["c_full"], r["c_in"]
        for key, mi in r["m"].items():
            out[f"m_{key}_{it}"] = mi
        for key, v in r["d"].items():
            for q in ("ratio", "cos", "dE", "dES", "dT3", "fs", "eps_star"):
                out[f"{q}_{key}_{it}"] = v[q]

    base = os.path.join("logs", "srmode_" + os.path.splitext(os.path.basename(src))[0])
    path, n = base + ".npz", 0
    while os.path.exists(path):
        n += 1
        path = f"{base}_{n}.npz"
    np.savez(path, src=src, its=np.asarray(its), **out)
    print(f"\n已保存:{path}")
