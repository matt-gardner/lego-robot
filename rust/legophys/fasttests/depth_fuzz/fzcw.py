"""Cold vs warm rows at an IDENTICAL pose. For each fz.py record: step the pair once (moves to P1 with
velocities V1), then (a) the same world steps again -> warm rows built from P1, (b) a fresh world built at P1 with V1
steps once -> cold rows built from P1. Compares the flagged leaf pair's rows (depth, count) and judges both against
the oracle at P1. usage: fzcw.py RECORDS.jsonl [...]"""
import json, os, sys
import numpy as np
files = sys.argv[1:]
sys.argv = sys.argv[:1] + ["0", "0", "/dev/null"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fz.py")).read().split("out = open(OUT")[0])
def judge_rows(ma, mb, i, j, P, rows):
    si, sj = ma["shapes"][i], mb["shapes"][j]
    Ra, xa = R(P[0, 3:]), P[0, :3]; Rb, xb = R(P[1, 3:]), P[1, :3]
    Ti = (Ra @ leaf_T(si)[0], Ra @ leaf_T(si)[1] + xa); Tj = (Rb @ leaf_T(sj)[0], Rb @ leaf_T(sj)[1] + xb)
    o = oracle(si, Ti, sj, Tj); mine = []
    for c in rows:
        s = c["subshapes"] if c["pair"][0] == 1 else c["subshapes"][::-1]
        if tuple(s) == (i, j):
            mine.append((-c["signed_gap_m"] * 1e3, (Ra if c["pair"][0] == 1 else Rb) @ np.array(c["normal_body1"], float)))
    emax = max([d for d, _ in mine], default=None)
    over = max([d - dir_upper(si, Ti, sj, Tj, n / np.linalg.norm(n)) for d, n in sorted(mine, key=lambda x: -x[0])[:3] if d > TOL] or [0.0])
    under = o - max(emax or 0, 0) if o > TOL else 0.0
    return emax, len(mine), round(o, 3), round(over, 3), round(under, 3)
def pair_rows(w):
    return [c for c in w.cached_pile_contact_geometry() if sorted(c["pair"]) == [1, 2] and c["solver_eligible"]]
counts = {}
for f in files:
    for line in open(f):
        r = json.loads(line)
        for p in (r["A"], r["B"]):
            if p not in TXT: TXT[p] = open(find(p)).read(); MAN[p] = json.loads(TXT[p])
        ma, mb = MAN[r["A"]], MAN[r["B"]]
        w = legophys.World.from_catalog_part(TXT[r["A"]], xyz=r["xyz"], wxyz=r["wxyz"])
        w.add_catalog_part(TXT[r["B"]], [0, 0, 0.5], [1, 0, 0, 0])
        w.set_velocities([[0] * 6, [0] * 6]); w.step(1)
        P1 = np.asarray(w.poses(), float); V1 = np.asarray(w.velocities(), float)
        w.step(1); warm = judge_rows(ma, mb, r["leafA"], r["leafB"], P1, pair_rows(w))
        f2 = legophys.World.from_catalog_part(TXT[r["A"]], xyz=P1[0, :3].tolist(), wxyz=P1[0, 3:].tolist())
        f2.add_catalog_part(TXT[r["B"]], P1[1, :3].tolist(), P1[1, 3:].tolist())
        f2.set_velocities(V1.tolist()); f2.step(1)
        cold = judge_rows(ma, mb, r["leafA"], r["leafB"], P1, pair_rows(f2))
        same = (cold[1] == warm[1]) and ((cold[0] is None and warm[0] is None) or (cold[0] is not None and warm[0] is not None and abs(cold[0] - warm[0]) < 0.05))
        bad = lambda x: (x[3] > TOL) if r["kind"] == "over" else (x[4] > TOL)
        cls = ("identical" if same else "cold!=warm") + "/" + ("cold-bad" if bad(cold) else "cold-ok") + "/" + ("warm-bad" if bad(warm) else "warm-ok")
        counts[cls] = counts.get(cls, 0) + 1
        fmt = lambda x: f"rowmax {None if x[0] is None else round(x[0], 3)} n {x[1]} lb {x[2]} over {x[3]} under {x[4]}"
        print(cls, os.path.basename(f), r["trial"], r["kind"], r["A"], r["leafA"], r["B"], r["leafB"], "| cold:", fmt(cold), "| warm:", fmt(warm), flush=True)
print(counts)
