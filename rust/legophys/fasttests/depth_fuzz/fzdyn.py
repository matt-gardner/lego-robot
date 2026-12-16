"""Re-score fz.py records dynamically: rebuild the pair, step 3 ticks, and at each tick compare the rows built
from that tick's start poses with the oracle at those poses. Classify each record cold-only (flagged at tick 1
only) or persistent (flagged at tick 2 or 3). usage: fzdyn.py RECORDS.jsonl [...]"""
import json, os, sys
import numpy as np
files = sys.argv[1:]
sys.argv = sys.argv[:1] + ["0", "0", "/dev/null"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fz.py")).read().split("out = open(OUT")[0])

def quat_R(q): return R(q)
def judge(ma, mb, i, j, P, rows):
    si, sj = ma["shapes"][i], mb["shapes"][j]
    Ra, xa = quat_R(P[0, 3:]), P[0, :3]; Rb, xb = quat_R(P[1, 3:]), P[1, :3]
    Ti = (Ra @ leaf_T(si)[0], Ra @ leaf_T(si)[1] + xa); Tj = (Rb @ leaf_T(sj)[0], Rb @ leaf_T(sj)[1] + xb)
    o = oracle(si, Ti, sj, Tj)
    mine = []
    for c in rows:
        s = c["subshapes"] if c["pair"][0] == 1 else c["subshapes"][::-1]
        if tuple(s) != (i, j): continue
        Rbody = Ra if c["pair"][0] == 1 else Rb
        mine.append((-c["signed_gap_m"] * 1e3, Rbody @ np.array(c["normal_body1"], float)))
    emax = max([d for d, _ in mine], default=None)
    over = 0.0
    for d, nw in sorted(mine, key=lambda x: -x[0])[:3]:
        if d <= TOL: break
        over = max(over, d - dir_upper(si, Ti, sj, Tj, nw / np.linalg.norm(nw)))
    under = o - max(emax or 0, 0) if o > TOL else 0.0
    return over, under, emax, o

res = {"cold-only": 0, "persistent": 0}
for f in files:
    for line in open(f):
        r = json.loads(line)
        for p in (r["A"], r["B"]):
            if p not in TXT: TXT[p] = open(find(p)).read(); MAN[p] = json.loads(TXT[p])
        ma, mb = MAN[r["A"]], MAN[r["B"]]
        w = legophys.World.from_catalog_part(TXT[r["A"]], xyz=r["xyz"], wxyz=r["wxyz"])
        w.add_catalog_part(TXT[r["B"]], [0, 0, 0.5], [1, 0, 0, 0])
        w.set_velocities([[0] * 6, [0] * 6])
        ticks = []
        for k in range(3):
            P = np.asarray(w.poses(), float)
            w.step(1)
            rows = [c for c in w.cached_pile_contact_geometry() if sorted(c["pair"]) == [1, 2] and c["solver_eligible"]]
            ov, un, e, o = judge(ma, mb, r["leafA"], r["leafB"], P, rows)
            bad = (ov > TOL) if r["kind"] == "over" else (un > TOL)
            ticks.append((bad, round(e, 3) if e is not None else None, round(o, 3), round(ov if r["kind"] == "over" else un, 3)))
        cls = "persistent" if any(t[0] for t in ticks[1:]) else ("cold-only" if ticks[0][0] else "not-reproduced")
        res[cls] = res.get(cls, 0) + 1
        print(cls, os.path.basename(f), r["trial"], r["kind"], r["A"], r["leafA"], r["kindA"], r["B"], r["leafB"], r["kindB"],
              "per tick (bad, row, oracle_lb, excess):", ticks, flush=True)
print(res)
