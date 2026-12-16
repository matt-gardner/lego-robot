"""Match each touching row's predicted end gap to next tick's g0 (same pair, nearest point).
usage: gap_jump.py LOG"""
import re, sys
import numpy as np
row = re.compile(r"GAP row \((\d+),(\d+)\) p (\S+) (\S+) (\S+) g0_um (\S+) lin_um \S+ rigid_um \S+ second_um \S+ proj_um \S+ end_um (\S+)")
ticks, cur = [], []
for line in open(sys.argv[1]):
    m = row.search(line)
    if m:
        g = m.groups()
        cur.append((int(g[0]), int(g[1]), np.array([float(x) for x in g[2:5]]), float(g[5]), float(g[6])))
    elif "GAPBODY" in line:
        ticks.append(cur); cur = []
jumps, unmatched, new_deep = [], 0, []
for t in range(len(ticks) - 1):
    nxt = ticks[t + 1]
    for (a, b, p, g0, end) in ticks[t]:
        if end > 5.0:
            continue
        c = [(np.linalg.norm(q - p), g1) for (a1, b1, q, g1, _) in nxt if (a1, b1) == (a, b)]
        c = [x for x in c if x[0] < 0.3]
        if not c:
            unmatched += 1; continue
        d, g1 = min(c)
        jumps.append((g1 - end, d, t, a, b))
    # deep next-tick rows with no touching predecessor within 0.3 mm
    for (a1, b1, q, g1, _) in nxt:
        if g1 < -5.0 and not any((a, b) == (a1, b1) and np.linalg.norm(q - p) < 0.3 and end <= 50 for (a, b, p, g0, end) in ticks[t]):
            new_deep.append((t + 1, a1, b1, g1))
j = np.array([x[0] for x in jumps])
print(f"matched {len(j)} unmatched {unmatched}")
print(f"next g0 - predicted end (um): mean {j.mean():.3f} p5 {np.percentile(j,5):.3f} p50 {np.median(j):.3f} p95 {np.percentile(j,95):.3f} min {j.min():.3f}")
print(f"ticks: {len(ticks)}; jumps < -1um: {(j < -1).sum()}, < -3um: {(j < -3).sum()}")
for x in sorted(jumps)[:8]:
    print("  worst", [round(v, 3) if isinstance(v, float) else v for v in x])
print(f"deep rows (< -5um) appearing without a predecessor: {len(new_deep)}", new_deep[:8])
