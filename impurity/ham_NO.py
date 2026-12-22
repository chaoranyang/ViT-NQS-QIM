"""
ham_NO.py —— 自然轨道(NO)基下的哈密顿量(规则引擎)

与 ham_chain.py 的关系:
    - 引擎结构(规则列表 + count_one 费米子符号 + H_act_on 分项作用)完全相同;
    - 唯一区别是"几何数据源":
        ham_chain : 链几何(杂质 0 - 1 - 2 - ... - Nb,hopping 为 V/t)
        ham_NO    : 叉形几何,单粒子矩阵 h_NO 由 NO_hf.py 计算,
                    本文件读取 h_NO,生成规则。

NO 几何(块内排序,半满时 Nv = Nd = NL-1):
    每个自旋轨道 α=(m,σ) 的块内 site_no 顺序为:
        site_no = 0           → 杂质 |0⟩(Kanamori 四体项作用的轨道)
        site_no = 1           → |b⟩(active 轨道)
        site_no = 2..Nv+1     → v 链(valence,费米面之下,几乎满)
        site_no = Nv+2..Nb    → d 链(conduction,费米面之上,几乎空)
    块内叉形连接:0-b、0-v1、0-d1、b-v1、b-d1,加 v/d 两条链内部三对角。

物理约定:
    - 哈密顿量是精确的:单粒子部分按 h_NO 全部矩阵元生成,
      四体项(Kanamori)作用在每块第 0 位(杂质轨道,变换中精确保留),照抄 ham_chain;
    - 对角项 = Σ_s h_NO[s,s]·n_s + Kanamori,μ 已含在 h_NO[0,0] 内,
      不再单独加 μ·n_0;
    - 半满:每个块 n_α = NL,Nv = n_α−1 = NL−1,Nd = Nb−n_α = NL−1;
    - 位串仍是物理占据(0/1),空穴翻转只发生在 encode 的图片层,与本文件无关。

验收标准(黄金测试):
    ED(ham_NO) == ED(ham_chain) == -2.8737262729(Nb=3 单轨道半满)
    谱不随基变换变化;若不一致,说明规则生成 / 对角项 / JW 排序有 bug。
"""

import os
import random
import numpy as _np             # 只用于轨道规范 σ(第 90 项)
from hyperpara import physics, L
from NO_hf import no_geometry

# ============ 物理超参数 ============
No = physics.No    # 轨道数
Nb = physics.Nb    # 浴槽格点数(必须奇数)
mu = physics.mu
t  = physics.t
V  = physics.V
U  = physics.U
J  = physics.J

# ============ 实时计算h_NO ============
_geo = no_geometry(No, Nb, mu, t, V, U, J, verbose=False)   # 实时算:HF 自洽 + NO 变换 + 扣回
# verbose=True会报HF迭代的信息，防止在正式训练刷屏，设为False
H_NO = _geo['h_NO']            # (Nb+1, Nb+1) 物理单粒子矩阵(NO 基)
N_STAR = _geo['n_star']        # HF 收敛的每自旋杂质占据(应 ≈ 0.5)
EPS_EFF = _geo['eps_eff']      # HF 收敛的有效能级(应 ≈ 0)

NL = (Nb + 1) // 2             # 每个块填充数 = 每条链长度
NV = NL - 1                    # v 链长度 = n_α − 1
ND = Nb - NL                   # d 链长度 = Nb − n_α(半满时 ND = NV)
assert NV == ND == NL - 1, "半满情形必须 NV = ND = NL−1"
assert H_NO.shape == (Nb + 1, Nb + 1)


# ====================================================================
# 轨道规范(第 90 项,任务 1):c_k → σ_k c_k,h_NO → D h_NO D,D = diag(σ),↑↓ 共用同一组 σ
# ====================================================================
# 论文没写 NO 轨道的符号约定。现行 G0 = NO_naive.py 的 eigh + Lanczos(β > 0)+ ⟨0|ρ|b⟩ ≥ 0,
# 两条链 36 条键全为 +β,基态振幅沿链逐格交错(holistic/笔记/任务1_NO符号结构.md §3.4)。
#   G1:σ_{v_j} = σ_{d_j} = (−1)^{j+1}          —— 只翻链:36 条链键全负,接口 5 条键不变
#   G2:σ_{v_j} = (−1)^j,σ_{d_j} = (−1)^{j+1}  —— 再翻 v1:0–v1、b–v1 也变号;
#                                                  离线测量(笔记 §9)中对尾部 + leak 构型对最优的规范
# 物理上什么都不变:谱、E_REF、|c(s)|² 都不变;只有基态振幅的符号图样变成 c'(s) = ε(s) c(s),
# ε(s) = Π_k σ_k^{n_k(s)},网络要学的符号结构随之改变。杂质(site 0)从不翻,
# 所以 Kanamori 项(单轨道只有对角的 U n↑n↓;多轨道的交换 / 配对项只作用在杂质)不受影响。
# 选择方式:环境变量 NO_GAUGE(import 时读取,默认 G0 = 现行)。main_training.py 的 gauge= 开关
# 在 import 本模块之前写入它;离线脚本可直接设环境变量。G0 时 H_NO 是原对象,与之前逐位相同。
GAUGES = ("G0", "G1", "G2")
GAUGE = os.environ.get("NO_GAUGE", "G0") or "G0"
assert GAUGE in GAUGES, f"NO_GAUGE 只能是 {GAUGES},收到 {GAUGE!r}"


def gauge_signs(name=None):
    """按 site_no 返回长度 Nb+1 的 σ(imp = 0、b = 1、v_j = 1 + j、d_j = NL + j)。"""
    name = GAUGE if name is None else name
    sig = _np.ones(Nb + 1)
    if name in ("G1", "G2"):
        for j in range(1, NV + 1):
            sig[1 + j] = (-1.0) ** (j + 1) if name == "G1" else (-1.0) ** j
        for j in range(1, ND + 1):
            sig[NL + j] = (-1.0) ** (j + 1)
    return sig


H_NO_G0 = H_NO                 # 现行规范下的原矩阵(只供诊断 / 自检)
if GAUGE != "G0":
    _sig = gauge_signs()
    H_NO = _sig[:, None] * H_NO * _sig[None, :]          # h'_ij = σ_i h_ij σ_j,对角元不变
    print(f"[ham_NO] 轨道规范 = {GAUGE}(非默认),翻转的 site_no = {[k for k in range(Nb + 1) if _sig[k] < 0]}")


# ====================================================================
# JW 线性序(第 80 项)
# ====================================================================
# 三种"顺序"要分开(第 80 项笔记):
#   ① 位串存储顺序:index() 给出的位号,块内按 site_no = [imp, b, v1..v19, d1..d19] —— 本开关不动它;
#   ② JW 顺序:定义基矢 |s> = Π c†|0> 时算符的排列顺序,count_one 按它数"排在前面的占据轨道";
#   ③ 图片布局:config.encode_NO 拼出的网络输入 —— 也不动。
# 换 JW 序只改变 H 非对角元的符号(H' = D H D,D = diag(±1)),谱不变;
# 基态振幅变成 c'(s) = ε(s) c(s),网络要学的符号图样随之改变。
# 每个块内的 JW 顺序(用 site_no 列出;块与块之间的顺序不变,α = 0, 1, ... 依次排列):
#   site       : [imp, b, v1..v19, d1..d19]   = 存储顺序,10 月以来的实现(默认)
#   img        : [imp, d1..d19, b, v1..v19]   = 把占据串按行 reshape 成图片的顺序(第 80 项 K3,
#                                               [42] 的 TTN 两个分支:杂质 + 导带链、reservoir + 价带链)
#   img_mirror : 前面的块同 img,最后一个块 [b, v1..v19, imp, d1..d19](Fig. 1(a) 行号镜像的读法;
#                与 img 只差精确的单格点规范 (−1)^(n_imp + N_d),作用在最后一个块)
#   tree42     : [d19..d1, imp, b, v1..v19]   = [42] Fig. 3 的线性格点序(画图用)
# 选择方式:环境变量 JW_ORDER(本模块 import 时读取并建掩码表)。main_training.py 的 jw= 开关
# 在 import 本模块之前写入它;离线脚本(uniform_rel0.py、calib.py 等)可直接用环境变量。
JW_ORDERS = ("site", "img", "img_mirror", "tree42")
JW_ORDER = os.environ.get("JW_ORDER", "site") or "site"
assert JW_ORDER in JW_ORDERS, f"JW_ORDER 只能是 {JW_ORDERS},收到 {JW_ORDER!r}"


def jw_block_orders(name=None):
    """返回每个块(α = 0..2No−1)内按 JW 顺序排列的 site_no 列表。"""
    name = JW_ORDER if name is None else name
    imp, b = [0], [1]
    v = list(range(2, NL + 1))            # v1..v19
    d = list(range(NL + 1, Nb + 1))       # d1..d19
    per = {"site": imp + b + v + d,
           "img": imp + d + b + v,
           "img_mirror": imp + d + b + v,
           "tree42": d[::-1] + imp + b + v}[name]
    orders = [list(per) for _ in range(2 * No)]
    if name == "img_mirror":
        orders[-1] = b + v + imp + d      # 只有最后一个自旋块镜像
    for o in orders:
        assert sorted(o) == list(range(Nb + 1)), "块内 JW 顺序必须是 site_no 的一个排列"
    return orders


def _build_mask_before(name):
    """
    _MASK_BEFORE[i] = 按 JW 顺序排在位 i 之前的全部位(含前面整块)组成的掩码。
    count_one(state, i) = popcount(state & _MASK_BEFORE[i]) 就是 JW 串的长度奇偶来源。
    site 序时恰好 _MASK_BEFORE[i] = (1 << i) − 1,与原实现逐位相同。
    """
    masks = [0] * L
    for a, order in enumerate(jw_block_orders(name)):
        base = a * (Nb + 1)
        acc = (1 << base) - 1             # 前面所有块的全部位都排在本块之前
        for site_no in order:
            bit = base + site_no
            masks[bit] = acc
            acc |= 1 << bit
    return masks


_MASK_BEFORE = _build_mask_before(JW_ORDER)
if JW_ORDER == "site":
    assert all(m == (1 << i) - 1 for i, m in enumerate(_MASK_BEFORE)), "site 序掩码必须等于原实现"
else:
    print(f"[ham_NO] JW 线性序 = {JW_ORDER}(非默认),块内 site_no 顺序 = {jw_block_orders()}")


# ====================================================================
# 位索引与费米子符号
# ====================================================================
def index(m, sigma, site_no):
    """
    根据 (m, sigma, site_no) 计算二进制位索引。

    全局布局(与 ham_chain 相同):按自旋轨道 α=(m,σ) 分块,
        idx = site_no + (2*m + sigma)*(Nb+1)

    块内 site_no 按 NO 序(见文件头)。JW 符号由 count_one 按 JW_ORDER 指定的线性序
    计算(默认 site 序 = 本位号顺序),覆盖叉形支路之间的交换,无需额外处理。
    """
    return site_no + (2 * m + sigma) * (Nb + 1)


def count_one(state, i):
    """
    返回按 JW 顺序排在位 i 之前的所有位中 '1' 的个数,用于 Jordan-Wigner 符号。
    site 序(默认)时就是"位索引 < i 的 1 的个数",与 ham_chain 及原实现完全相同;
    其他 JW 序只换掩码表,位串本身不动(见上方"JW 线性序"一节)。
    """
    return (state & _MASK_BEFORE[i]).bit_count()


# ====================================================================
# 规则生成:h_NO 的全部矩阵元 → 对角项 + single 跃迁
# ====================================================================
def H_trans_rules():
    """
    从缓存 h_NO 生成跃迁规则。

    对角项单独处理(见 H_act_on 第 4 步);本函数只生成单粒子跃迁:
        对每个 α,扫 h_NO 上三角非零元 h_NO[i,j] → ('single', coeff, src, dst)
        及厄米共轭。

    返回 rules 列表,格式与 ham_chain 一致:
        ('single', coeff, src, dst)
    """
    rules = []
    tol = 1e-10
    # ==================== 1. 单粒子跃迁 ====================
    for m in range(No):
        for sigma in range(2):
            for i in range(Nb + 1):
                for j in range(i + 1, Nb + 1):       # 只扫上三角
                    coeff = H_NO[i, j]
                    if abs(coeff) < tol:
                        continue                     # 叉形结构零元,跳过
                    src = index(m, sigma, j)         # 源位
                    dst = index(m, sigma, i)         # 目标位
                    rules.append(('single', coeff, src, dst))   # c†_i c_j
                    rules.append(('single', coeff, dst, src))   # 厄米共轭 c†_j c_i

    # ==================== 2. 杂质上的交换项与配对项 ====================
    # 只作用在 site=0(杂质)的不同轨道 m 与 m' 之间（m != mp）
    for m in range(No):
        for mp in range(No):
            if m == mp:
                continue
            # ---- 交换项: -J · c†_{m',↑,0} c_{m',↓,0} · c†_{m,↓,0} c_{m,↑,0} ----
            # 读法:srcp→dstp 与 src→dst 两对翻转,条件 srcp=1,dstp=0,src=1,dst=0
            srcp = index(mp, 0, 0)    # (m',↓) 源
            dstp = index(mp, 1, 0)    # (m',↑) 目标
            src  = index(m, 1, 0)     # (m,↑) 源
            dst  = index(m, 0, 0)     # (m,↓) 目标
            rules.append(('exchange', -J, srcp, dstp, src, dst))

            # ---- 配对项: +J · c†_{m',↑,0} c†_{m',↓,0} c_{m,↓,0} c_{m,↑,0} ----
            # 条件 src1=1,src2=1,dst1=0,dst2=0
            src1 = index(mp, 0, 0)    # (m',↓) 源1
            src2 = index(mp, 1, 0)    # (m',↑) 源2
            dst1 = index(m, 1, 0)     # (m,↑) 目标1
            dst2 = index(m, 0, 0)     # (m,↓) 目标2
            rules.append(('pair', +J, src1, src2, dst1, dst2))

    return rules

    

rules = H_trans_rules()          # 模块级全局规则表(与 ham_chain 接口一致)


# ====================================================================
# 哈密顿量作用
# ====================================================================
def H_act_on(s):
    """
    计算 NO 基下哈密顿量 H 作用于态 |s> 的结果。

    分两部分:
        (A) 非对角项:按 rules 作用 single / exchange / pair(引擎与 ham_chain 相同);
        (B) 对角项:Σ_s h_NO[s,s]·n_s + Kanamori(四体,杂质位)。

    返回 dict {s' : <s'|H|s>}(含对角项 s'=s)。
    """
    results = {}

    def add_result(key, coeff):
        if key in results:
            results[key] += coeff
        else:
            results[key] = coeff

    # ==================== (A) 单粒子跃迁 ====================
    for rule in rules:
        typ = rule[0]
        if typ == 'single':
            coeff, src, dst = rule[1], rule[2], rule[3]
            # 条件:src 有粒子,dst 为空
            if ((s >> src) & 1) == 1 and ((s >> dst) & 1) == 0:
                s_srcflip = s & ~(1 << src)
                sgnsrc = -1 if (count_one(s, src) % 2) else 1
                s_final = s_srcflip | (1 << dst)
                sgndst = -1 if (count_one(s_srcflip, dst) % 2) else 1
                add_result(s_final, coeff * sgnsrc * sgndst)

        # ==================== (A-2) spin-flip(交换项,论文式 (S1) 的 −J 项) ====================
        # 多轨道(No ≥ 2)才有这类规则;单轨道规则表里没有,Fig. 2 的结果不受影响。
        # 物理:两个杂质轨道上的反平行自旋同时翻转,S=1 三重态靠它保持简并。
        # 数值:四个算符从右到左逐个作用,每一步都在"当前"位串上数 JW 符号;
        #       与 ham_chain 的同名分支逐行一致,只是 count_one 用本模块的 JW 掩码。
        elif typ == 'exchange':
            coeff, srcp, dstp, src, dst = rule[1:]
            # 条件:srcp=1, dstp=0, src=1, dst=0
            if (((s >> srcp) & 1) == 1 and ((s >> dstp) & 1) == 0 and
                    ((s >> src) & 1) == 1 and ((s >> dst) & 1) == 0):
                s1 = s & ~(1 << srcp)
                sgn1 = -1 if (count_one(s, srcp) % 2) else 1
                s2 = s1 | (1 << dstp)
                sgn2 = -1 if (count_one(s1, dstp) % 2) else 1
                s3 = s2 & ~(1 << src)
                sgn3 = -1 if (count_one(s2, src) % 2) else 1
                s_final = s3 | (1 << dst)
                sgn4 = -1 if (count_one(s3, dst) % 2) else 1
                add_result(s_final, coeff * sgn1 * sgn2 * sgn3 * sgn4)

        # ==================== (A-3) pair-hopping(配对项,论文式 (S1) 的 +J 项) ====================
        # 物理:一个杂质轨道上的 ↑↓ 电子对整体跳到另一个空的杂质轨道。
        elif typ == 'pair':
            coeff, src1, src2, dst1, dst2 = rule[1:]
            # 条件:src1=1, src2=1, dst1=0, dst2=0
            if (((s >> src1) & 1) == 1 and ((s >> src2) & 1) == 1 and
                    ((s >> dst1) & 1) == 0 and ((s >> dst2) & 1) == 0):
                s1 = s & ~(1 << src1)
                sgn1 = -1 if (count_one(s, src1) % 2) else 1
                s2 = s1 & ~(1 << src2)
                sgn2 = -1 if (count_one(s1, src2) % 2) else 1
                s3 = s2 | (1 << dst1)
                sgn3 = -1 if (count_one(s2, dst1) % 2) else 1
                s_final = s3 | (1 << dst2)
                sgn4 = -1 if (count_one(s3, dst2) % 2) else 1
                add_result(s_final, coeff * sgn1 * sgn2 * sgn3 * sgn4)

        else:
            # 以前未识别的规则会被静默跳过,多轨道能量因此算错;现在直接报错。
            raise ValueError(f"H_act_on 不认识的规则类型: {typ!r}")

    # ==================== (B-1) 单粒子对角项:h_NO[s,s]·n_s ====================
    locn = 0.0
    for m in range(No):
        for sigma in range(2):
            for site_no in range(Nb + 1):
                bit = (s >> index(m, sigma, site_no)) & 1
                locn += H_NO[site_no, site_no] * bit
    # 注意:μ 已含在 H_NO[0,0] 里,此处不额外加 μ·n_0

    # ==================== (B-2) Kanamori 四体对角项(杂质位,照抄 ham_chain) ====================
    # 变换 U 精确保留 |0⟩,四体项形式不变,作用在各块第 0 位。
    # 1) U * n_{m,↑} n_{m,↓}
    for m in range(No):
        n_up = (s >> index(m, 1, 0)) & 1
        n_dn = (s >> index(m, 0, 0)) & 1
        locn += U * n_up * n_dn

    # 2) (U-2J) * n_{m,↓} n_{m',↑},m ≠ m'
    for m in range(No):
        for mp in range(No):
            if m == mp:
                continue
            n_m0 = (s >> index(m, 0, 0)) & 1
            n_mp1 = (s >> index(mp, 1, 0)) & 1
            locn += (U - 2 * J) * n_m0 * n_mp1

    # 3) (U-3J) * n_{m,σ} n_{m',σ},m < m'
    for m in range(No):
        for mp in range(No):
            if m >= mp:
                continue
            for sigma in range(2):
                n_m = (s >> index(m, sigma, 0)) & 1
                n_mp = (s >> index(mp, sigma, 0)) & 1
                locn += (U - 3 * J) * n_m * n_mp

    add_result(s, locn)   # 对角项:键 = s 自身

    return results


# ====================================================================
# 邻居与矩阵元
# ====================================================================
def get_conn(s):
    """返回所有与 s 通过 H 相连的构型(邻居)列表,排除 s 自身。"""
    res_dict = H_act_on(s)
    return [key for key in res_dict.keys() if key != s]


def H_mat_element(sa, sb):
    """计算矩阵元 <sa|H|sb>,即 H|sb> 展开中 sa 的系数,不存在则 0。"""
    res_dict = H_act_on(sb)
    return res_dict.get(sa, 0.0)


# ====================================================================
# 位串工具(与排序约定无关,原样移植)
# ====================================================================
def str_to_int(bin_str):
    """二进制字符串转整数,bin_str[0] 对应整数第 0 位(最低位)。"""
    num = 0
    for i, ch in enumerate(bin_str):
        if ch == '1':
            num |= (1 << i)
    return num


def int_to_str(num, L):
    """整数转长度 L 的二进制字符串,位 0 对应第 0 个字符。"""
    chars = ['0'] * L
    for i in range(L):
        if (num >> i) & 1:
            chars[i] = '1'
    return ''.join(chars)


# ====================================================================
# 自检
# ====================================================================
if __name__ == '__main__':
    print(f"NO 几何加载: No={No}, Nb={Nb}, NL={NL}, Nv={NV}, Nd={ND}")
    print(f"HF 收敛值: n*={N_STAR:.6f}, ε_eff*={EPS_EFF:.6f}")
    print(f"规则数量: {len(rules)}\n")

    # ---- 1. 打印 h_NO 的非零结构(确认叉形)----
    labels = ["0", "b"] + [f"v{i}" for i in range(1, NV + 1)] \
             + [f"d{i}" for i in range(1, ND + 1)]
    print("h_NO 非零结构(应只有:对角、0-b、0-v1、0-d1、b-v1、b-d1、两链三对角):")
    for i in range(Nb + 1):
        row = []
        for j in range(Nb + 1):
            if abs(H_NO[i, j]) > 1e-8:
                row.append(f"{labels[i]}-{labels[j]}={H_NO[i,j]:.4f}")
        if row:
            print("  " + "  ".join(row))
    print()

    # ---- 2. 厄米性抽查:随机半满构型,验证 <sa|H|sb> = <sb|H|sa> ----
    random.seed(0)
    half = L // 2
    samples = []
    while len(samples) < 50:
        pos = random.sample(range(L), half)
        samples.append(sum(1 << p for p in pos))

    hermitian = True
    for a, sa in enumerate(samples):
        for sb in samples[a:]:
            m_ab = H_mat_element(sa, sb)
            m_ba = H_mat_element(sb, sa)
            if abs(m_ab - m_ba) > 1e-10:
                hermitian = False
                print(f"厄米性破坏: <{int_to_str(sa, L)}|H|{int_to_str(sb, L)}> = {m_ab}, 转置 = {m_ba}")
    print("厄米性抽查:", "通过" if hermitian else "失败")