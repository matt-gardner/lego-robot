"""Gravity + support re-score of fz.py records: B is set down on the table (its lowest point at z=0), A keeps its
pose relative to B. Steps 3 ticks; at each tick judges the flagged leaf pair's rows (built from that tick's start
poses) against the oracle at those poses, and asserts the pair carries nonzero solver impulse.
usage: fzgrav.py RECORDS.jsonl [...]"""
import json, os, sys
import numpy as np
files = sys.argv[1:]
sys.argv = sys.argv[:1] + ["0", "0", "/dev/null"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fz.py")).read().split("out = open(OUT")[0])
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fzcw.py")).read()
exec(src[src.index("def judge_rows"):src.index("counts = {}")])
counts = {}
for f in files:
    for line in open(f):
        r = json.loads(line)
        for p in (r["A"], r["B"]):
            if p not in TXT: TXT[p] = open(find(p)).read(); MAN[p] = json.loads(TXT[p])
        ma, mb = MAN[r["A"]], MAN[r["B"]]
        probe = legophys.World.from_catalog_part(TXT[r["B"]], xyz=[0, 0, 0.5], wxyz=[1, 0, 0, 0])
        lo = np.array(probe.body_mass_properties()[0]["collision_bounds_m"][0]); tc, th, _ = probe.table_extents()
        dz = (tc[2] + th[2]) - lo[2] - 0.5 + 1e-5
        xa = (np.array(r["xyz"]) + [0, 0, dz]).tolist(); xb = [0, 0, 0.5 + dz]
        w = legophys.World.from_catalog_part(TXT[r["A"]], xyz=xa, wxyz=r["wxyz"])
        w.add_catalog_part(TXT[r["B"]], xb, [1, 0, 0, 0])
        w.set_velocities([[0] * 6, [0] * 6])
        ticks = []; imp = 0.0
        for k in range(3):
            P = np.asarray(w.poses(), float); w.step(1)
            rows = pair_rows(w)
            imp = max(imp, max([float(np.linalg.norm(c["solver_impulse_world_ns"])) for c in rows] or [0.0]))
            j = judge_rows(ma, mb, r["leafA"], r["leafB"], P, rows)
            bad = (j[3] > TOL) if r["kind"] == "over" else (j[4] > TOL)
            ticks.append((bad, None if j[0] is None else round(j[0], 3), j[2], j[3] if r["kind"] == "over" else j[4]))
        deep = any((t[2] or 0) > 0.5 for t in ticks)  # beyond the 0.5 mm projection clamp projection is expected
        cls = ("bad-all" if all(t[0] for t in ticks) else "bad-some" if any(t[0] for t in ticks) else "clean") + ("" if imp > 0 or deep else "/ZERO-IMPULSE")
        counts[cls] = counts.get(cls, 0) + 1
        print(cls, os.path.basename(f), r["trial"], r["kind"], r["A"], r["leafA"], r["B"], r["leafB"], "max pair impulse %.2e" % imp, "ticks (bad,row,lb,excess):", ticks, flush=True)
print(counts)
