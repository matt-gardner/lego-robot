"""Per-pair refresh-jump / rigid / projection sums from a LEGOPHYS_DIAG_GAP_BODY log. usage: gap_pairs.py LOG"""
import re, sys
import numpy as np
row = re.compile(r"GAP row \((\d+),(\d+)\) p (\S+) (\S+) (\S+) g0_um (\S+) lin_um (\S+) rigid_um (\S+) second_um \S+ proj_um (\S+) end_um (\S+)")
T, c = [], []
for l in open(sys.argv[1]):
    m = row.search(l)
    if m:
        g = m.groups()
        c.append((g[0] + "," + g[1], np.array([float(x) for x in g[2:5]]), *[float(x) for x in g[5:]]))
    elif "GAPBODY" in l:
        T.append(c); c = []
agg = {}
for t in range(len(T) - 1):
    for (pr, p, g0, lin, rig, proj, end) in T[t]:
        if end > 5:
            continue
        cand = [(np.linalg.norm(q[1] - p), q[2]) for q in T[t + 1] if q[0] == pr]
        cand = [x for x in cand if x[0] < 0.3]
        if not cand:
            continue
        d, g1 = min(cand)
        agg.setdefault(pr, []).append((g1 - end, rig, proj))
for pr, a in agg.items():
    a = np.array(a)
    print(pr, len(a), "jump sum %.2f mean %.3f" % (a[:, 0].sum(), a[:, 0].mean()), "rigid sum %.2f" % a[:, 1].sum(), "proj sum %.2f" % a[:, 2].sum())
