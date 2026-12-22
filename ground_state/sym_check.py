"""
sym_check.py —— 离线检查训练过程中的自旋翻转 / 粒子-空穴对称性(第 43 项,只读,不训练)

物理背景(小体系 ED,Nb = 7、9 已验证):
    自旋翻转 P_s(交换 ↑、↓ 两个自旋块):精确基态 ψ(P_s s) = +ψ(s),逐构型成立,没有符号;
        在网络图片上恰好是行置换 (↑电子, ↑空穴) ↔ (↓电子, ↓空穴)。网络中唯一打破它的是位置编码
        (位置编码 ↑↓ 共用时,logψ(P_s s) − logψ(s) 在 1e-14 以内)。
    粒子-空穴 P_h(块内杂质、b 取反,v_j ↔ d_j 并取反):|ψ(P_h s)| = |ψ(s)|,符号随构型变化;
        不是 patch 置换(第 0 列不符),网络结构不能直接表示,只作对照。

读入 main_training.py(第 43 项起)存的快照:
    snap_S[k]     第 snap_iter[k] 轮截断得到的 S_{t+1}(位矩阵)
    snap_theta[k] 该轮 SR 更新前的参数 θ_t(正是它的 |ψ|² 排序截断出 S_{t+1})
对每个快照统计:
    缺伴     : S 中自旋伙伴 P_s(s) 不在 S 里的构型数(不计 P_s(s) = s 的不动点)
    缺伴质量 : 这些构型在网络 |ψ|²(S 上归一化)中的概率之和
    |Δr|     : ½|ln p_θ(P_s s) − ln p_θ(s)| = |Re logψ(P_s s) − Re logψ(s)|,精确为 0
               (S 内全部构型的中位数,及按 p_θ 加权的平均)
    缺伴 Δr  : 缺伴构型的 Re logψ(P_s s) − Re logψ(s) 的中位数(<0 表示伙伴被网络压低,所以没进 S)
    PH 列    : 同样的量对 P_h(只看模长)
末个快照另外做精确对角化:
    T₁(S) = E_ex(S) − E_REF,与 T₁(S ∪ P_s S) 对比(后者多了"缺伴"个构型),
    以及"按 S ∪ P_s S 上的精确 |c|² 取 top-NS"的 T₁(同样大小、对称闭合 + 完美排序的参照)。

用法:
    python sym_check.py logs/train_NS1024_seed0_xxxx.npz [更多 npz]
    (可加 JAX_PLATFORMS=cpu,训练占着 GPU 时用 CPU 跑,1024 约 1–2 分钟)
"""
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from flax import nnx

import os, sys
# 公共物理模块(参数、哈密顿量、NO 变换)在仓库根目录的 impurity/ 下,先加进搜索路径才能 import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impurity"))
from hyperpara import net, physics, Np, NL, L
from config import encode_NO
from vit_complex import ViTNQS
from diag_split import build_H, ground_U

B = physics.Nb + 1                     # 每个自旋块的位数


# ---------------- 两个对称变换(作用在物理位串上) ----------------
def P_s(s):
    """自旋翻转:低 B 位(σ=0 块)与高 B 位(σ=1 块)互换。"""
    return ((s & ((1 << B) - 1)) << B) | (s >> B)


_PI = list(range(B))                   # 块内置换:杂质 0、b 1 不动;v_j(2..NL)↔ d_j(NL+1..Nb)
for _a, _b in zip(range(2, NL + 1), range(NL + 1, B)):
    _PI[_a], _PI[_b] = _b, _a


def P_h(s):
    """粒子-空穴:n'_{π(i)} = 1 − n_i,两个自旋块同样处理。"""
    out = 0
    for blk in range(2):
        base = blk * B
        for i in range(B):
            if not (s >> (base + i)) & 1:
                out |= 1 << (base + _PI[i])
    return out


def bits_to_ints(bits):
    """(N, L) 位矩阵 → 大整数列表(_intlist_to_bits 的逆)。"""
    packed = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


# ---------------- 网络:参数向量 → logψ ----------------
_model0 = ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(0))
_GRAPH, _st0 = nnx.split(_model0)
_vec0, _UNRAVEL = ravel_pytree(_st0)


def fresh_param_vec(seed):
    """用给定 seed 新建网络的参数向量(用于检查 snap_theta[0] 是否就是随机初值)。"""
    m = ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(int(seed)))
    return np.asarray(ravel_pytree(nnx.split(m)[1])[0])


def logpsi_fn(theta):
    assert theta.size == _vec0.size, f"参数个数 {theta.size} ≠ 当前网络 {_vec0.size}(网络结构变了?)"
    model = nnx.merge(_GRAPH, _UNRAVEL(jnp.asarray(theta)))

    def f(cfgs, chunk=4096):
        out = []
        for i in range(0, len(cfgs), chunk):
            out.append(np.asarray(model(jnp.asarray(encode_NO(cfgs[i:i + chunk])))))
        return np.concatenate(out)
    return f


def pair_stats(S, lpS, P, f):
    """S 上关于变换 P 的统计。返回 dict。"""
    Sset = set(S)
    img = [P(s) for s in S]
    fixed = np.array([a == b for a, b in zip(img, S)])
    unp = np.array([t not in Sset for t in img])
    lpP = f(img)
    dr = (lpP - lpS).real                                     # Re logψ(Ps) − Re logψ(s)
    w = np.exp(2 * lpS.real - np.max(2 * lpS.real)); w /= w.sum()   # p_θ 在 S 上归一化
    nf = ~fixed
    return dict(n_unp=int(unp.sum()), mass_unp=float(w[unp].sum()),
                med_abs=float(np.median(np.abs(dr[nf]))),
                wmean_abs=float(np.sum(w[nf] * np.abs(dr[nf])) / max(w[nf].sum(), 1e-300)),
                med_unp=float(np.median(dr[unp])) if unp.any() else float("nan"),
                img=img, unp=unp)


def T1_of(cfgs, E_REF):
    E, c = ground_U(build_H(cfgs))
    return E - E_REF, c


def analyze(path):
    z = np.load(path, allow_pickle=False)
    if "snap_S" not in z.files:
        print(f"{path}: 没有 snap_S 字段(第 43 项之前的结果),跳过")
        return
    E_REF = float(z["E_REF"]); NS = int(z["NS"]); seed = int(z["SEED"])
    commit = str(z["commit"])
    snapS, snapT, snapI = z["snap_S"], z["snap_theta"], z["snap_iter"]
    print("=" * 100)
    print(f"{path}\nNS={NS} SEED={seed} commit={commit}  快照 {len(snapI)} 个(iter {snapI[0]}–{snapI[-1]})")

    # ---- 自检:无预训练时 θ_0 应逐位等于同 seed 新建网络的随机初值(验证参数往返无误)----
    if not commit.endswith("-pre") and snapI[0] == 0:
        d0 = np.max(np.abs(snapT[0] - fresh_param_vec(seed)))
        print(f"[自检] snap_theta[0] 与 seed {seed} 随机初值的最大差 = {d0:.1e}"
              f"(应 ≲ 1e-15;训练在 GPU、本脚本在 CPU 时随机数变换有末位差异)")
    S0 = bits_to_ints(snapS[0])
    assert len(S0) == NS and all(bin(s).count("1") == L // 2 for s in S0), "S 快照解码失败"

    hdr = (f"{'iter':>5s} | {'缺伴':>5s} {'缺伴质量':>9s} {'|Δr|中位':>9s} {'|Δr|加权':>9s} {'缺伴Δr':>8s}"
           f" || PH: {'缺伴':>5s} {'|Δr|中位':>9s} {'|Δr|加权':>9s}")
    print("自旋翻转 P_s(精确 Δr ≡ 0)                                 粒子-空穴 P_h(只看模长)")
    print(hdr)
    for k in range(len(snapI)):
        S = bits_to_ints(snapS[k])
        f = logpsi_fn(snapT[k])
        lpS = f(S)
        a = pair_stats(S, lpS, P_s, f)
        b = pair_stats(S, lpS, P_h, f)
        print(f"{int(snapI[k]):5d} | {a['n_unp']:5d} {a['mass_unp']:9.2e} {a['med_abs']:9.3f} {a['wmean_abs']:9.3f}"
              f" {a['med_unp']:+8.3f} || PH: {b['n_unp']:5d} {b['med_abs']:9.3f} {b['wmean_abs']:9.3f}")

    # ---- 末个快照:精确对角化估计"缺伴"的子空间代价 ----
    S = bits_to_ints(snapS[-1])
    f = logpsi_fn(snapT[-1])
    a = pair_stats(S, f(S), P_s, f)
    T1_S, c_S = T1_of(S, E_REF)
    closure = list(dict.fromkeys(S + [t for t, u in zip(a["img"], a["unp"]) if u]))
    T1_C, c_C = T1_of(closure, E_REF)
    top = np.argsort(-np.abs(c_C) ** 2, kind="stable")[:NS]
    T1_top, _ = T1_of([closure[i] for i in top], E_REF)
    c2 = np.abs(c_S) ** 2; c2 /= c2.sum()
    print(f"\n[末快照 iter {int(snapI[-1])}] 缺伴 {a['n_unp']} 个,精确 |c|²(S 上)质量 {c2[a['unp']].sum():.2e}")
    print(f"   T₁(S)                       = {T1_S:.4e}   (|S| = {len(S)})")
    print(f"   T₁(S ∪ P_s S)               = {T1_C:.4e}   (|S ∪ P_s S| = {len(closure)})")
    print(f"   T₁(S ∪ P_s S 中精确 top-NS) = {T1_top:.4e}   (|·| = {NS},对称闭合 + 完美排序参照)")
    in_top = set(closure[i] for i in top)
    print(f"   精确 top-NS 中:来自原 S {sum(s in in_top for s in S)} 个,来自补上的伙伴 "
          f"{sum(t in in_top for t, u in zip(a['img'], a['unp']) if u)} 个")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
