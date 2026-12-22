"""
qgt_spectrum.py —— QGT 谱诊断(第 49 项,离线,只读,不改训练)

目的
────
第 46–48 项:S 固定时 T₂ 下降很慢;L-BFGS 直接最小化 T₂ 比 SR 还慢 20–60 倍。
本脚本回答:在某个快照 (θ_t, S_{t+1}) 上,剩余的 T₂ "住"在 SR 的哪些方向上、每个方向每步能被消掉多少。

数学(与 sr_jvp.py 完全同一套量)
──────────────────────────────
· O_flat:(2NS, P) 中心化、√p 缩放的雅可比,行为 [Re 块; Im 块](sr_jvp 第 4 步)。QGT S = O_flatᵀ O_flat。
  P = 18688 ≫ 2NS = 2048,故 S 至多 2048 个非零本征值。对 Gram 矩阵 G = O_flat O_flatᵀ(2048 × 2048)
  做稠密对角化:G = U Σ² Uᵀ,即 SVD O_flat = U Σ Vᵀ;σ_i² 就是 S 的非零本征值。
· 剩余向量(S 内,只用 s' ∈ S 的局部能量,与 T₂ 同口径):
      y_in(s) = √p(s) · (E_loc^in(s) − E_S),拆成 [Re; Im] 两块,长度 2NS
  物理含义:y_in 是 (H_SS − E_S)|ψ_S⟩ / ‖ψ_S‖ 逐分量乘上相位 ψ*(s)/|ψ(s)|,
  即虚时演化 e^{−τH} 要走的方向;‖y_in‖² = ⟨ψ_S|(H − E_S)²|ψ_S⟩/‖ψ_S‖² = S 内能量方差 Var_in。
  E_S 的严格梯度 = 2 O_flatᵀ y_in。
· 投影:c_i = u_iᵀ y_in。‖y_in‖² = Σ_i c_i² + ‖y_⊥‖²。
    - y_⊥(落在雅可比列空间之外):任何参数的一阶改变都跟不上的部分 → 一阶意义下的表达力缺口;
    - c_i²(落在第 i 个方向):SR 每步在该方向上把剩余量乘以 (1 − lr·σ_i²/(σ_i² + λ))(一阶,虚时投影),
      故每步衰减率 r_i = lr·σ_i²/(σ_i² + λ);σ_i² ≪ λ 时 r_i ≈ lr·σ_i²/λ,被 diag shift 压慢。
· 同样对 SR 实际使用的 y_full(含 leak,z = E_loc − E)做一遍,用于自检 ‖δ‖/‖θ‖:
      δ = (S + λ)⁻¹ f,f = 2 O_flatᵀ y_full = 2 V Σ Uᵀ y_full ⇒ δ 在 V_i 上的分量 = 2 σ_i (u_iᵀ y_full)/(σ_i² + λ)
  (f 不含 V 以外的分量,冷启动 CG 的解同样如此),与 log 的 ‖δ‖/‖θ‖ 比较(CG tol 1e-5,应一致到约 1e-4 相对)。

自检(与来源 log 同一轮比较):E、T₂ = E_S − E_exact(S)、‖δ‖/‖θ‖、√Var(含 leak)。

用法
────
    python qgt_spectrum.py logs/xxx.npz 300 999      对 npz 中这些快照轮各算一次
    python qgt_spectrum.py logs/xxx.npz 300 --blocks  另做参数块分解(第 50 项,见 block_report)
    结果打印到终端,谱与投影另存 logs/qgt_<npz 名>.npz(已存在则加 _1、_2 …,不覆盖)

第 56 项(读法扫描)补充
──────────────────────
· 网络按来源 npz 的 init_cfg 构造(没有该字段的旧文件按默认读法),否则 ln=flax 的 θ 长度对不上。
· 输出 npz 另存:
    wfast_in_{t} / wfast_full_{t} :剩余量中每步衰减率 r_i = lr·σ_i²/(σ_i² + λ) ≥ 1/n 的权重份额,
                                    n 依次为 WFAST_STEPS = (100, 700, 7000);读法扫描的主判据取 n = 700
                                    (剩下 700 轮内能衰减一个 e 倍),y_in 为 T₂ 口径,y_full 为 SR 实际用的含 leak 剩余量;
    --blocks 时:blk_names_{t}、blk_n_{t}、blk_rms_{t}、blk_stiff_{t}(tr(S_b)/n_b)、
                 blk_dng_{t}(λ → 0 所需一阶步的块份额)、blk_dsr_in_{t} / blk_dsr_full_{t}
                 (SR 实际方向的块份额,分别用 y_in 与 y_full;第 50 项打印的是 y_in 版)。
    init_cfg:来源的读法配置(JSON)。
"""

import os
import sys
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


def schedule(it):
    """与 sr_jvp.sr_update 第 5 步完全相同的线性调度,返回 (lr, λ)。"""
    progress = it / max(train.max_iter - 1, 1)
    lr = train.lr_init + (train.lr_final - train.lr_init) * progress
    lam = train.diag_shift_init + (train.diag_shift_final - train.diag_shift_init) * progress
    return lr, lam


def analyze(ops, theta, S, it):
    """在 (θ_t, S_{t+1}) 上算 QGT 非零谱与剩余向量的投影。返回 dict(全部 numpy)。"""
    vec = jnp.asarray(theta)
    NS = len(S)

    # ---- 1. Se = S ∪ N(S) 上的 logψ(与主循环同一做法:按实部最大值平移,补邻不需要——S ⊂ Se 且 S 的邻居都在 Se)----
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

    # ---- 2. 局部能量(完整 / 只对 S 内)、p、E、E_S、E_exact(S) ----
    E_loc, E_loc_in, (rows, cols, vals) = compute_eloc_split(S, Se_idx, lp)
    lp_S = lp[[Se_idx[s] for s in S]]
    psi2 = np.exp(2.0 * lp_S.real)
    p = psi2 / psi2.sum()
    E = float(np.real(np.sum(p * E_loc)))
    E_S = float(np.real(np.sum(p * E_loc_in)))
    H_SS = np.zeros((NS, NS))
    np.add.at(H_SS, (np.asarray(rows), np.asarray(cols)), np.asarray(vals))
    E_ex_S = float(np.linalg.eigvalsh(0.5 * (H_SS + H_SS.T))[0])

    # ---- 3. O_flat:与 sr_jvp 第 3–4 步逐行相同 ----
    x_S = jnp.asarray(encode_NO(S))
    O = np.asarray(ops.o_batch(vec, x_S))                 # (NS, 2, P)
    mu = np.tensordot(p, O, axes=([0], [0]))
    O_flat = ((O - mu[None]) * np.sqrt(p)[:, None, None]).transpose(1, 0, 2).reshape(2 * NS, -1)
    del O

    # ---- 4. Gram 矩阵对角化:G = O_flat O_flatᵀ = U Σ² Uᵀ ----
    G = O_flat @ O_flat.T
    w, U = np.linalg.eigh(G)                               # 升序
    w, U = w[::-1], U[:, ::-1]                             # 改为降序
    w = np.maximum(w, 0.0)                                 # 舍入产生的 −1e-18 之类归零

    # ---- 5. 剩余向量及其投影 ----
    def split_y(z):
        return np.concatenate([np.sqrt(p) * z.real, np.sqrt(p) * z.imag])
    y_in = split_y(E_loc_in - E_S)                         # S 内,T₂ 口径
    y_full = split_y(E_loc - E)                            # SR 实际用的(含 leak)
    c_in = U.T @ y_in
    c_full = U.T @ y_full

    # ---- 6. 自检:SR 步长 ‖δ‖/‖θ‖(用 λ_t 精确求解,不经 CG)----
    lr, lam = schedule(it)
    sig = np.sqrt(w)
    delta_coef = 2.0 * sig * c_full / (w + lam)            # δ 在 V_i 上的分量(V_i 正交归一)
    delta_ratio = float(np.linalg.norm(delta_coef) / np.linalg.norm(theta))

    r = dict(it=it, lr=lr, lam=lam, E=E, E_S=E_S, E_ex_S=E_ex_S, T2=E_S - E_ex_S,
             var_in=float(y_in @ y_in), var_full=float(y_full @ y_full),
             w=w, c_in=c_in, c_full=c_full, delta_ratio=delta_ratio, P=O_flat.shape[1])
    if DO_BLOCKS:
        # 参数空间中的本征方向 V_i = O_flatᵀ u_i / σ_i(只取非零本征值;V_i 正交归一,长度 P)
        nz = w > RANK_TOL * w[0]
        r["V"] = (O_flat.T @ U[:, nz]) / sig[nz][None, :]     # (P, r) 约 18688 × 1500 × 8 B ≈ 220 MB
        r["nz"] = nz
    return r


# ====================================================================
# 参数块分解(--blocks,第 50 项)
# ====================================================================
RANK_TOL = 1e-14
DO_BLOCKS = "--blocks" in sys.argv
WFAST_STEPS = (100, 700, 7000)      # W_fast 的门槛:每步衰减率 ≥ 1/n(第 56 项主判据取 n = 700)


def wfast(r, which):
    """剩余量(which = "c_in" 或 "c_full")中每步衰减率 r_i ≥ 1/n 的权重份额,n 取 WFAST_STEPS。
    U 含 G 的全部 2NS 个本征向量,Σ_all c_i² = ‖y‖²,所以份额的分母就是 Σ c_i²。"""
    rate = r["lr"] * r["w"] / (r["w"] + r["lam"])
    c2 = r[which] ** 2
    return np.array([np.sum(c2[rate >= 1.0 / n]) / np.sum(c2) for n in WFAST_STEPS])


def param_blocks(model):
    """
    按 ravel_pytree 的顺序给出每个参数块在展平向量中的下标。
    实部 / 虚部(W_re / W_im 等)合并为同一块,因为它们是同一个复数参数的两个分量。
    返回 {块名: 下标数组},块名如 "embed/W"、"blocks/0/attn/WQKV/b"、"pos_embed"。
    """
    _, st = nnx.split(model)
    leaves = jax.tree_util.tree_flatten_with_path(st)[0]     # 与 ravel_pytree 同序
    blocks, start = {}, 0
    for path, leaf in leaves:
        name = "/".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path)
        name = name.replace("/.value", "")
        for suf in ("_re", "_im"):                            # W_re → W,pos_embed_im → pos_embed
            if name.endswith(suf):
                name = name[: -len(suf)]
        name = name.replace("blocks/0/", "")                   # 只有 1 层 encoder,去掉前缀便于阅读
        n = int(leaf.size)
        blocks.setdefault(name, []).append(np.arange(start, start + n))
        start += n
    return {k: np.concatenate(v) for k, v in blocks.items()}


def block_report(r, theta, blocks):
    """
    把本征方向 V_i 分解到参数块:B[b, i] = Σ_{k∈b} V_ki²(对每个 i,Σ_b B[b, i] = 1)。
    打印:
      (1) 每块的大小、参数 RMS、平均"刚度" tr(S_b)/n_b = Σ_{k∈b} S_kk / n_b(logψ 对该块参数的平均敏感度²);
      (2) 不同谱段方向的块组成(按方向平均,以及按剩余权重 c_i² 加权);
      (3) 最陡方向(σ²_max)的块组成;
      (4) 消掉全部剩余量所需的一阶参数改变:λ → 0 时 δ_ng = Σ_i (c_i/σ_i) V_i(只取 σ² > 1e-8,更小的方向
          c/σ 被舍入误差主导),以及 SR 在当前 λ 下的实际方向 δ_sr = Σ_i σ_i c_i/(σ_i² + λ) V_i;
          两者的块范数之比 = 该块被 diag shift 压掉的程度。
    c 用 S 内剩余向量 y_in(T₂ 口径);δ 只差一个与块无关的整体因子(2 与 lr),比较块间分布时不影响。
    """
    w, c, V, nz = r["w"], r["c_in"], r["V"], r["nz"]
    lam = r["lam"]
    wn, cn = w[nz], c[nz]
    sig = np.sqrt(wn)
    names = list(blocks.keys())
    B = np.stack([np.sum(V[blocks[b]] ** 2, axis=0) for b in names])   # (n_block, r)

    print(f"\n---------- 参数块分解(第 {r['it']} 轮,λ = {lam:.2e}) ----------")
    print(f"{'块':22s}{'参数数':>7s}{'RMS(θ)':>10s}{'tr(S_b)/n_b':>13s}")
    Skk = (V ** 2) @ wn                                         # S 的对角元 S_kk = Σ_i σ_i² V_ki²
    for b in names:
        idx = blocks[b]
        print(f"{b:22s}{idx.size:7d}{np.sqrt(np.mean(theta[idx] ** 2)):10.3e}{np.mean(Skk[idx]):13.3e}")

    bands = [("σ² > λ(快)", wn > lam),
             ("1e-3 < σ² ≤ λ", (wn > 1e-3) & (wn <= lam)),
             ("1e-5 < σ² ≤ 1e-3(剩余主体)", (wn > 1e-5) & (wn <= 1e-3)),
             ("1e-8 < σ² ≤ 1e-5", (wn > 1e-8) & (wn <= 1e-5)),
             ("σ² ≤ 1e-8", wn <= 1e-8)]
    print("\n各谱段方向的块组成(每格:按方向平均 / 按剩余权重 c_i² 加权,单位 %;每列和为 100)")
    header = f"{'块':22s}" + "".join(f"{lab:>30s}" for lab, _ in bands)
    print(header)
    for j, b in enumerate(names):
        row = f"{b:22s}"
        for _, m in bands:
            if m.sum() == 0:
                row += f"{'—':>30s}"
                continue
            avg = 100 * B[j, m].mean()
            wt = 100 * np.sum(B[j, m] * cn[m] ** 2) / max(np.sum(cn[m] ** 2), 1e-300)
            row += f"{avg:>17.1f} / {wt:>9.1f}"
        print(row)
    print("  各谱段方向数 / 剩余权重占比:" + "  ".join(
        f"{lab} {int(m.sum())} / {np.sum(cn[m]**2) / r['var_in']:.3f}" for lab, m in bands))

    top = np.argsort(-B[:, 0])
    print(f"\n最陡方向 σ²_max = {wn[0]:.3e} 的块组成:" +
          "  ".join(f"{names[j]} {100*B[j,0]:.1f}%" for j in top[:5]))
    B10 = B[:, :10].mean(axis=1)
    top10 = np.argsort(-B10)
    print(f"前 10 个最陡方向(σ² {wn[9]:.1e}–{wn[0]:.1e})平均块组成:" +
          "  ".join(f"{names[j]} {100*B10[j]:.1f}%" for j in top10[:5]))

    keep = wn > 1e-8
    d_ng = V[:, keep] @ (cn[keep] / sig[keep])                      # λ → 0 的一阶所需步
    d_sr = V @ (sig * cn / (wn + lam))                               # 当前 λ 下 SR 的方向
    cf = r["c_full"][nz]
    d_sr_full = V @ (sig * cf / (wn + lam))                          # 同上,但用 SR 实际的含 leak 剩余量(第 56 项)
    print(f"\n消掉剩余量所需的一阶参数改变(λ → 0,σ² > 1e-8)与 SR 实际方向(λ = {lam:.2e})的块分布:")
    print(f"{'块':22s}{'‖δ_ng,b‖²占比%':>16s}{'‖δ_sr,b‖²占比%':>16s}{'‖δ_sr,b‖/‖δ_ng,b‖':>20s}{'‖δ_ng,b‖/‖θ_b‖':>18s}")
    ng2, sr2 = np.sum(d_ng ** 2), np.sum(d_sr ** 2)
    for b in names:
        idx = blocks[b]
        a, s_ = np.sum(d_ng[idx] ** 2), np.sum(d_sr[idx] ** 2)
        print(f"{b:22s}{100*a/ng2:16.1f}{100*s_/sr2:16.1f}{np.sqrt(s_/a):20.2e}"
              f"{np.sqrt(a)/max(np.linalg.norm(theta[idx]),1e-300):18.2e}")
    print(f"  整体:‖δ_sr‖/‖δ_ng‖ = {np.sqrt(sr2/ng2):.2e}(1 = 无阻尼),‖δ_ng‖/‖θ‖ = {np.sqrt(ng2)/np.linalg.norm(theta):.2e}")

    # 第 56 项:块统计存盘(读法扫描的对照表由 init_scan_report.py 读取)
    srf2 = np.sum(d_sr_full ** 2)
    summ = dict(
        blk_names=np.array(names),
        blk_n=np.array([blocks[b].size for b in names]),
        blk_rms=np.array([np.sqrt(np.mean(theta[blocks[b]] ** 2)) for b in names]),
        blk_stiff=np.array([np.mean(Skk[blocks[b]]) for b in names]),
        blk_dng=np.array([np.sum(d_ng[blocks[b]] ** 2) / ng2 for b in names]),
        blk_dsr_in=np.array([np.sum(d_sr[blocks[b]] ** 2) / sr2 for b in names]),
        blk_dsr_full=np.array([np.sum(d_sr_full[blocks[b]] ** 2) / srf2 for b in names]))
    att = [j for j, b in enumerate(names) if b.startswith("attn/") and b.endswith("/W")]
    print(f"  注意力权重(WQKV/W + WO/W)在 SR 方向中的份额:y_in 版 {100*summ['blk_dsr_in'][att].sum():.1f}%,"
          f"y_full 版 {100*summ['blk_dsr_full'][att].sum():.1f}%")
    return summ


def report(r, rank_tol):
    """打印一个快照的结果。rank_tol:判定"非零本征值"的相对门槛(相对最大本征值)。"""
    w, c = r["w"], r["c_in"]
    lr, lam = r["lr"], r["lam"]
    var = r["var_in"]
    nz = w > rank_tol * w[0]
    print(f"\n==================== 第 {r['it']} 轮(lr = {lr:.3e},λ = {lam:.3e}) ====================")
    print(f"[自检] E = {r['E']:.10f}   T₂ = E_S − E_exact(S) = {r['T2']:.4e}   "
          f"‖δ‖/‖θ‖(精确解)= {r['delta_ratio']:.3e}   √Var(含 leak)= {np.sqrt(r['var_full']):.2e}")
    print(f"[谱]   P = {r['P']},2NS = {len(w)},数值秩(> {rank_tol:.0e}·σ²_max)= {nz.sum()}")
    qs = [0, 9, 99, 499, 999, 1499, len(w) - 1]
    print("       σ² 第 k 大:" + "  ".join(f"#{k+1}={w[k]:.2e}" for k in qs if k < len(w)))
    for t in (1e-1, lam, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8):
        print(f"       σ² > {t:.1e} 的方向数:{int(np.sum(w > t)):5d}")

    # 剩余向量在各谱段上的分布(S 内,T₂ 口径)
    # U 含 G 的全部 2NS 个本征向量(零本征值的也在内),Σ_all c_i² ≡ ‖y‖²;
    # "雅可比列空间之外" = 落在数值零本征值方向(σ² ≤ rank_tol·σ²_max)上的权重
    perp = float(np.sum(c[~nz] ** 2))
    print(f"[剩余] S 内能量方差 Var_in = ‖y_in‖² = {var:.4e}(√ = {np.sqrt(var):.3e})")
    print(f"       落在雅可比列空间之外(一阶跟不上,表达力缺口):{perp / var:.4f}")
    edges = [np.inf, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 0.0]
    print("       各谱段的权重  Σc_i²/Var(以及该段的每步衰减率 r = lr·σ²/(σ²+λ) 的范围):")
    for hi, lo in zip(edges[:-1], edges[1:]):
        m = (w <= hi) & (w > lo) if lo > 0 else (w <= hi)
        if m.sum() == 0:
            continue
        rr = lr * w[m] / (w[m] + lam)
        print(f"         σ² ∈ ({lo:.0e}, {hi:.0e}]  方向数 {int(m.sum()):5d}  权重 {float(np.sum(c[m]**2)) / var:.4f}"
              f"   r ∈ [{rr.min():.1e}, {rr.max():.1e}]")
    # 按衰减率分组:在当前 (lr, λ) 下,多少权重需要 > 100 / > 700 步才能衰减 e 倍
    rate = lr * w / (w + lam)
    for n_steps in (10, 100, 700, 7000):
        m = rate < 1.0 / n_steps
        print(f"       每步衰减率 < 1/{n_steps}(e 折叠需 > {n_steps} 步)的权重:{float(np.sum(c[m]**2)) / var:.4f}")
    # 若 λ = 0(纯自然梯度)同一 lr 下的对照
    print(f"       对照 λ → 0:所有 σ² > 0 的方向每步衰减率都是 lr = {lr:.2e}(e 折叠 {1/lr:.0f} 步)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src = args[0]
    its = [int(a) for a in args[1:]]
    d = np.load(src)
    NS = int(d["NS"])
    # 按来源的读法配置建网络(第 56 项):ln=flax 参数个数不同;其余读法只影响初值,θ 随后被快照覆盖
    init_cfg = _vc.set_init_cfg(**_vc.init_cfg_from_npz(d))
    model = ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(0))
    ops = SrOps(model)
    print(f"[QGT 谱] 来源 {src}  NS = {NS}  P = {ops.P}  快照轮 {its}  读法 {init_cfg}")

    out = {}
    for it in its:
        k = np.where(d["snap_iter"] == it)[0]
        assert k.size == 1, f"来源快照轮为 {d['snap_iter'].tolist()},没有第 {it} 轮"
        k = int(k[0])
        theta = np.asarray(d["snap_theta"][k])
        assert theta.size == ops.P, f"参数个数 {theta.size} ≠ 当前网络 {ops.P}"
        S = _bits_to_intlist(d["snap_S"][k])
        r = analyze(ops, theta, S, it)
        report(r, rank_tol=RANK_TOL)
        wf_in, wf_full = wfast(r, "c_in"), wfast(r, "c_full")
        print("[W_fast] 每步衰减率 ≥ 1/n 的剩余权重份额(y_in / y_full):" + "  ".join(
            f"n={n}: {a:.3f} / {b:.3f}" for n, a, b in zip(WFAST_STEPS, wf_in, wf_full)))
        out[f"wfast_in_{it}"], out[f"wfast_full_{it}"] = wf_in, wf_full
        if DO_BLOCKS:
            summ = block_report(r, theta, param_blocks(model))
            r.pop("V")                                    # 220 MB,不存盘
            for key, val in summ.items():
                out[f"{key}_{it}"] = val
        for key in ("w", "c_in", "c_full"):
            out[f"{key}_{it}"] = r[key]
        for key in ("lr", "lam", "E", "E_S", "E_ex_S", "T2", "var_in", "var_full", "delta_ratio"):
            out[f"{key}_{it}"] = r[key]

    # 存盘:不覆盖已有文件
    base = os.path.join("logs", "qgt_" + os.path.splitext(os.path.basename(src))[0])
    path, n = base + ".npz", 0
    while os.path.exists(path):
        n += 1
        path = f"{base}_{n}.npz"
    np.savez(path, src=src, its=np.asarray(its), init_cfg=_vc.init_cfg_to_str(init_cfg),
             wfast_steps=np.asarray(WFAST_STEPS), **out)
    print(f"\n谱与投影已保存:{path}")
