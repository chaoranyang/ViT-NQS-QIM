"""mut_windows.py —— 突变事件窗口(第 62 项,只读;运行:python3 mut_windows.py,RUNS 列表写在文件里):解析 log 的 [SR] / iter / [拆分] 三行,对每个失败 run 找第一次 rel 单轮升高 ≥ 3 倍(第 30 轮后)的事件,
打印事件前 8 轮到后 5 轮的诊断量。[SR] 行在同轮 iter 行之前,属于同一轮。"""
import re, sys
RUNS = [
    ("512 s0 线性(冷)", "logs/train_NS512_seed0_97c8efd-dirty.log"),
    ("512 s2 线性(冷)", "logs/train_NS512_seed2_97c8efd-dirty.log"),
    ("512 s2 G-λ(冷)", "logs/train_NS512_seed2_97c8efd-dirty-schedGeoLam.log"),
    ("256 s0 G-λ(冷)", "logs/train_NS256_seed0_7f28a73-dirty-schedGeoLam.log"),
    ("512 s1 线性(热,第42项)", "logs/train_NS512_seed1_6600520.log"),
]
f = lambda x: float(x) if x not in ("nan",) else float("nan")
p_sr = re.compile(r"\[SR\] λ=(\S+) lr=(\S+) N_eff=(\S+) .*max\|E_loc\|=(\S+) ‖δ‖/‖θ‖=(\S+).*?√Var=(\S+) massS=(\S+)")
p_it = re.compile(r"^iter +(\d+): \|Se\|= *(\d+) +补邻= *(\d+) +保留= *(\d+)/\d+ +pmax=(\S+) +spread= *(\S+) +E=\S+ +rel=(\S+)")
p_sp = re.compile(r"\[拆分\] T₁=(\S+)\s+T₂=(\S+)\s+T₃=(\S+).*1−F_S=(\S+)")
for name, path in RUNS:
    rows, sr = {}, None
    for line in open(path):
        m = p_sr.search(line)
        if m: sr = m.groups(); continue
        m = p_it.search(line)
        if m:
            it = int(m.group(1)); rows[it] = dict(se=m.group(2), bu=m.group(3), keep=m.group(4), pmax=m.group(5),
                                                 rel=f(m.group(7)), sr=sr); cur = it; continue
        m = p_sp.search(line)
        if m and rows: rows[max(rows)]["sp"] = m.groups()
    its = sorted(rows)
    ev = next((i for i in its[1:] if i > 30 and rows[i - 1]["rel"] > 0 and rows[i]["rel"] / rows[i - 1]["rel"] >= 3), None)
    print(f"\n===== {name}  首个事件:第 {ev} 轮 =====")
    print(f"{'轮':>4} {'保留':>4} {'补邻':>4} {'pmax':>6} {'rel':>8} {'T1':>7} {'T2':>8} {'T3':>8} {'1-F_S':>7} "
          f"{'λ':>7} {'N_eff':>5} {'maxEloc':>8} {'δ/θ':>8} {'√Var':>7} {'massS':>5}")
    for i in range(ev - 8, ev + 6):
        if i not in rows: continue
        r = rows[i]; s = r["sr"] or ("",) * 7; sp = r.get("sp", ("nan",) * 4)
        T = [f(x) * 1e5 for x in sp[:3]]
        print(f"{i:4d} {r['keep']:>4} {r['bu']:>4} {float(r['pmax']):6.3f} {r['rel']:8.2e} {T[0]:7.2f} {T[1]:8.2f} {T[2]:8.2f} "
              f"{f(sp[3]):7.1e} {s[0]:>7} {s[2]:>5} {float(s[3]):8.1f} {s[4]:>8} {s[5]:>7} {s[6]:>5}")
