"""
init_scan_report.py —— 初始化 / 归一化读法扫描(第 56 项)第 1 级的对照表(只读,不训练)

背景(交接文档 53- 第 7.7、7.8 节):
    第 50 项:输入侧(embed、pos)刚度比注意力高 100–3000 倍,各向同性 diag shift 让 SR 步约 80% 流向输入侧,
    注意力 1000 轮只变 2–3%;FF / LN2 几乎不参与。第 55 项:全局 λ × 0.01 就能让 1024 达到论文水平。
    读法扫描在**原调度**下比较不同的初始化 / LN 读法,看哪一种能让 SR 在原 λ 下走得动。

第 1 级流程(每个候选):
    1. python main_training.py 0 301 1024 0 - - 1 full frozen <key=value …>     原调度跑第 0–300 轮
    2. python qgt_spectrum.py logs/<上一步的 npz> 300 --blocks                    第 300 轮快照上的 QGT 诊断
    3. python init_scan_report.py logs/<候选1>.npz logs/<候选2>.npz …            本脚本:汇总成一张表
    基线 B0 = 第 44 项 1024 seed 0(logs/train_NS1024_seed0_4e0d913-dirty.npz),同样需要先跑第 2 步。

表中各列(第 IT 轮,默认 300):
    读法          非默认的初始化 / LN 选项(npz 的 init_cfg)
    rel / T₁ / T₂ / T₃   训练 log 第 IT 轮的误差分解(T 为绝对误差,单位 1e-5 D)
    突变          第 1–IT 轮中 rel 单轮升高 > 10 倍的次数(括号内为最大单轮升高倍数);NaN 表示发散
    W_fast        剩余量中每步衰减率 r_i = lr·σ_i²/(σ_i² + λ) ≥ 1/700 的权重份额(y_full 含 leak / y_in)。主判据
    刚度比        输入侧(embed/W、embed/b、pos_embed)与注意力权重(WQKV/W、WO/W)的平均刚度之比(按参数数加权)
    注意力份额    SR 实际方向 δ_sr(y_full 版)落在注意力权重上的 ‖·‖² 份额

进入第 2 级的条件(交接文档 53- 第 7.8 节,运行前定下):
    W_fast(y_full) ≥ 3 × B0,且第 IT 轮 rel 不比 B0 差 30% 以上,且无突变 / 发散;
    例外:P2(pos = 0)若第 IT 轮 T₁ 比 B0 低 30% 以上,也进入第 2 级。

用法:
    python init_scan_report.py logs/train_NS1024_seed0_<…>-iEmbLecun.npz logs/… [it=300] [base=logs/<B0>.npz]
"""

import sys
import os
import glob
import json
import numpy as np

BASE_DEFAULT = "logs/train_NS1024_seed0_4e0d913-dirty.npz"
INPUT_BLOCKS = ("embed/W", "embed/b", "pos_embed")
ATTN_BLOCKS = ("attn/WQKV/W", "attn/WO/W")
WFAST_N = 700                         # 主判据的门槛 n(衰减率 ≥ 1/n)
JUMP = 10.0                           # 单轮升高超过此倍数记为一次突变(B 类;第 44 项 seed 1 第 223 轮为 360 倍,
                                      # 而 seed 0 第 40、50 轮的 2–3 倍属于早期正常起伏,不算)


def find_qgt(train_npz, it):
    """找 qgt_spectrum 对该训练 npz 的输出(qgt_<名>.npz 或 _1、_2 …),取含第 it 轮块统计的最新一个。"""
    base = os.path.join(os.path.dirname(train_npz) or ".",
                        "qgt_" + os.path.splitext(os.path.basename(train_npz))[0])
    cands = [base + ".npz"] + sorted(glob.glob(base + "_*.npz"))
    good = []
    for c in cands:
        if not os.path.exists(c):
            continue
        q = np.load(c, allow_pickle=False)
        if f"wfast_full_{it}" in q.files and f"blk_stiff_{it}" in q.files:
            good.append(c)
    return max(good, key=os.path.getmtime) if good else None


def summarize(train_npz, it):
    d = np.load(train_npz, allow_pickle=False)
    cfg = json.loads(str(d["init_cfg"])) if "init_cfg" in d.files else {}
    default = {"embed": "normal0.01", "ff": "normal0.01", "pos": 0.02, "ln": "complex"}
    diff = {k: v for k, v in cfg.items() if (float(v) if k == "pos" else v) != default[k]}
    label = ",".join(f"{k}={v}" for k, v in sorted(diff.items())) or "默认(B0)"

    rel = np.asarray(d["rel_err"], dtype=float)
    assert it < len(rel), f"{train_npz} 只有 {len(rel)} 轮"
    seg = rel[: it + 1]
    fin = np.where(np.isfinite(seg))[0]
    assert fin.size, f"{train_npz} 前 {it + 1} 轮没有有限的 rel"
    seg = seg[fin[0]:]                       # 续训的 run 在起点之前是 nan,不算发散
    diverged = bool(np.any(~np.isfinite(seg)))
    ok = seg[np.isfinite(seg)]
    ratios = ok[1:] / ok[:-1] if ok.size > 1 else np.array([1.0])
    jumps = int(np.sum(ratios > JUMP))
    row = dict(file=train_npz, label=label, rel=rel[it], diverged=diverged, jumps=jumps,
               max_jump=float(ratios.max()),
               is_p2=(set(diff) == {"pos"} and float(diff["pos"]) == 0.0),   # 只改 pos = 0 的候选 P2
               T1=float(d["T1"][it]) / 1e-5, T2=float(d["T2"][it]) / 1e-5, T3=float(d["T3"][it]) / 1e-5)

    qpath = find_qgt(train_npz, it)
    row["qgt"] = qpath
    if qpath is None:
        return row
    q = np.load(qpath, allow_pickle=False)
    steps = list(q["wfast_steps"])
    k = steps.index(WFAST_N)
    row["wf_full"] = float(q[f"wfast_full_{it}"][k])
    row["wf_in"] = float(q[f"wfast_in_{it}"][k])
    names = [str(x) for x in q[f"blk_names_{it}"]]
    n = np.asarray(q[f"blk_n_{it}"], dtype=float)
    stiff = np.asarray(q[f"blk_stiff_{it}"], dtype=float)
    dsr = np.asarray(q[f"blk_dsr_full_{it}"], dtype=float)
    inp = [names.index(b) for b in INPUT_BLOCKS]
    att = [names.index(b) for b in ATTN_BLOCKS]
    row["stiff_ratio"] = float(np.sum(n[inp] * stiff[inp]) / np.sum(n[inp])
                               / (np.sum(n[att] * stiff[att]) / np.sum(n[att])))
    row["attn_share"] = float(dsr[att].sum())
    return row


def main():
    args = sys.argv[1:]
    it = 300
    base = BASE_DEFAULT
    files = []
    for a in args:
        if a.startswith("it="):
            it = int(a[3:])
        elif a.startswith("base="):
            base = a[5:]
        else:
            files.append(a)
    rows = [summarize(base, it)] + [summarize(f, it) for f in files if f != base]
    b0 = rows[0]

    print(f"读法扫描第 1 级对照(第 {it} 轮;T 单位 1e-5 D;W_fast 门槛 r ≥ 1/{WFAST_N})")
    hdr = (f"{'读法':28s}{'rel':>10s}{'T₁':>7s}{'T₂':>7s}{'T₃':>7s}{'突变':>11s}"
           f"{'W_fast full/in':>16s}{'刚度比':>10s}{'注意力份额':>11s}  判定")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if "wf_full" in r:
            q = f"{r['wf_full']:7.3f}/{r['wf_in']:<7.3f}{r['stiff_ratio']:10.2e}{100 * r['attn_share']:10.1f}%"
        else:
            q = f"{'(缺 qgt 结果)':>36s}"
        verdict = ""
        if r is not b0:
            if r["diverged"]:
                verdict = "淘汰(发散)"
            elif "wf_full" not in r or "wf_full" not in b0:
                verdict = "待 qgt_spectrum"
            else:
                pass_w = r["wf_full"] >= 3 * b0["wf_full"]
                pass_rel = r["rel"] <= 1.3 * b0["rel"]
                pass_t1 = r["T1"] <= 0.7 * b0["T1"]          # 只对 P2(pos = 0)的例外条款
                is_p2 = r["is_p2"]
                if r["jumps"] > 0:
                    verdict = f"淘汰(突变 {r['jumps']} 次)"
                elif pass_w and pass_rel:
                    verdict = "→ 第 2 级"
                elif is_p2 and pass_t1:
                    verdict = "→ 第 2 级(P2 例外:T₁ 低 ≥ 30%)"
                else:
                    why = []
                    if not pass_w:
                        why.append(f"W_fast {r['wf_full'] / b0['wf_full']:.1f}× < 3×")
                    if not pass_rel:
                        why.append(f"rel {r['rel'] / b0['rel']:.2f}× > 1.3×")
                    verdict = "不进入(" + ";".join(why) + ")"
        else:
            verdict = "基线"
        jt = f"{r['jumps']}({r['max_jump']:.1f}×)"
        print(f"{r['label']:28s}{r['rel']:10.3e}{r['T1']:7.2f}{r['T2']:7.2f}{r['T3']:7.2f}{jt:>11s}{q}  {verdict}")
    print()
    for r in rows:
        print(f"  {r['label']:28s} 训练 {r['file']}   QGT {r['qgt']}")


if __name__ == "__main__":
    main()
