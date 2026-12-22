"""
s0_grow_check.py —— 第 76 项:逐层外扩 S0(config.ini_config_grow)的体检(不训练,只读)。

对每个 NS 比较三种 S0:窗口(ini_config,现状)、外扩 m = 0(不保底)、外扩 m = 默认(NS // 128):
    (1) 外扩过程:每个 k 最后一次对角化的候选池大小与池上基态能 E_k − E_REF;
    (2) S0 的激发深度直方图;
    (3) T₁(S0) = E_exact(S0) − E_REF(H 投影到 S0 上的最低本征值);
    (4) 随机初始网络(与 calib.py 第 0 轮相同的构造)的 rel₀、N_eff,
        以及第 0 轮截断 S1 = top-NS(Se) 后:S0 保留数、深层(深度 > K_WINDOW)构型在 S0 / S1 中的个数与存活数。
用法(项目目录,CPU 即可):
    JAX_PLATFORMS=cpu /home/chaoranyang/netket_env/bin/python s0_grow_check.py 256 512 1024
"""
import os, sys, time, collections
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
from config import (ini_config, ini_config_grow, grow_subspace, default_grow_m, excitation_depth,
                    encode_NO, K_WINDOW, _hcol_cached, _ground_state_on, _reference_configs)
from ham_NO import get_conn
import vit_complex
from sr_jvp import compute_eloc

E_REF = -25.761016092729
NS_LIST = [int(a) for a in sys.argv[1:]] or [256, 512, 1024]
SEEDS = [0, 1, 2]
hcol = _hcol_cached()
REFS = set(_reference_configs())


def rel(E):
    return abs(E - E_REF) / abs(E_REF)


def depth_hist(S):
    h = collections.Counter(excitation_depth(s) for s in S)
    return " ".join(f"{d}:{h[d]}" for d in sorted(h))


def iter0(S0, NS, seed):
    """calib.py 第 (1)–(6) 步:Se = S0 ∪ N(S0) → 随机网络前向 → top-NS 截断 → 补邻 → p 加权 E(含 leak)。"""
    Se_set = set(S0)
    for s in S0:
        Se_set.update(get_conn(s))
    Se_list = sorted(Se_set); Se_idx = {v: i for i, v in enumerate(Se_list)}
    model = vit_complex.ViTNQS(d=net.d, h=net.h, Nl=net.Nl, Np=Np, NL=NL, rngs=nnx.Rngs(seed))
    lp_raw = np.asarray(model(jnp.asarray(encode_NO(Se_list)))); lp_se = lp_raw - lp_raw.real.max()
    prob = np.exp(2.0 * lp_se.real); prob /= prob.sum()
    top_idx = np.argsort(-prob)[:NS]; S1 = [Se_list[i] for i in top_idx]
    extra = set()
    for s in set(S1) - set(S0):
        extra.update(get_conn(s))
    extra_list = sorted(extra - Se_set)
    if extra_list:
        lp_e = np.asarray(model(jnp.asarray(encode_NO(extra_list)))) - lp_raw.real.max()
        lp_all = np.concatenate([lp_se, lp_e])
    else:
        lp_all = lp_se
    idx_all = dict(Se_idx)
    for k, v in enumerate(extra_list):
        idx_all[v] = len(Se_list) + k
    E_loc = compute_eloc(S1, idx_all, lp_all)
    p = np.exp(2.0 * lp_all[top_idx].real); p /= p.sum()
    E_p = float(np.real(np.sum(p * E_loc)))
    deep0 = {s for s in S0 if excitation_depth(s) > K_WINDOW}
    deep1 = {s for s in S1 if excitation_depth(s) > K_WINDOW}
    return dict(rel0=rel(E_p), neff=1 / np.sum(p ** 2), Se=len(Se_list),
                keep=len(set(S1) & set(S0)), deep0=len(deep0), deep1=len(deep1),
                deep_surv=len(deep0 & set(S1)), refs_in_S1=len(REFS & set(S1)))


for NS in NS_LIST:
    m_def = default_grow_m(NS)
    print(f"\n==================== NS = {NS}(默认 m = {m_def})====================")
    S0s = {"窗口": ini_config(NS)}
    for m in (0, m_def):
        t = time.time()
        S, c2, hist = grow_subspace(NS, m)
        S0s[f"外扩 m={m}"] = list(S)
        print(f"\n[外扩过程 m={m}] 用时 {time.time() - t:.1f} s;每个 k 最后一次对角化:")
        last = {}
        for (k, it, npool, E, ch) in hist:
            last[k] = (it + 1, npool, E)
        print("   k : " + " ".join(f"{k:>7d}" for k in last))
        print("  内迭代: " + " ".join(f"{v[0]:>7d}" for v in last.values()))
        print("  |池| : " + " ".join(f"{v[1]:>7d}" for v in last.values()))
        print("  E_k−E_REF(1e-5): " + " ".join(f"{(v[2] - E_REF) / 1e-5:>7.2f}" for v in last.values()))
    assert S0s[f"外扩 m={m_def}"] == ini_config_grow(NS), "ini_config_grow 与 grow_subspace 结果不一致"

    print(f"\n[S0 对比]")
    for name, S0 in S0s.items():
        E_S0, _ = _ground_state_on(sorted(S0), hcol)
        ndeep = sum(excitation_depth(s) > K_WINDOW for s in S0)
        print(f"  {name:<9s} T₁(S0) = {(E_S0 - E_REF) / 1e-5:7.3f}e-5   含参考态 {len(REFS & set(S0))}/4   "
              f"深度 > {K_WINDOW}: {ndeep:4d}   深度直方图 {depth_hist(S0)}")

    print(f"\n[随机网络第 0 轮] seed 0 / 1 / 2")
    for name, S0 in S0s.items():
        rs = [iter0(S0, NS, sd) for sd in SEEDS]
        fmt = lambda key, f: " / ".join(f.format(r[key]) for r in rs)
        print(f"  {name:<9s} rel₀ {fmt('rel0', '{:.3f}')}   N_eff {fmt('neff', '{:.0f}')}   |Se| {fmt('Se', '{}')}   "
              f"S0 保留 {fmt('keep', '{}')}   参考态在 S1 {fmt('refs_in_S1', '{}')}   "
              f"深层: S0 {rs[0]['deep0']} → 存活 {fmt('deep_surv', '{}')},S1 共 {fmt('deep1', '{}')}")
