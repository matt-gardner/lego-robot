"""Minimal repro of one fz.py record: two parts, A posed (xyz, wxyz), B at (0,0,0.5) identity; one step from rest,
prints the solver rows of the flagged leaf pair and the oracle bounds. usage: fzrep.py RECORDS.jsonl TRIAL LEAFA LEAFB"""
import json, os, sys
import numpy as np
sys.argv, args = sys.argv[:1] + ["0", "0", "/dev/null"], sys.argv[1:]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fz.py")).read().split("out = open(OUT")[0])
recs = [json.loads(l) for l in open(args[0])]
r = [x for x in recs if x["trial"] == int(args[1]) and x["leafA"] == int(args[2]) and x["leafB"] == int(args[3])][0]
for p in (r["A"], r["B"]):
    if p not in TXT:
        TXT[p] = open(find(p)).read(); MAN[p] = json.loads(TXT[p])
ma, mb = MAN[r["A"]], MAN[r["B"]]
xa, qa = np.array(r["xyz"]), np.array(r["wxyz"]); base = np.array([0, 0, 0.5])
w = legophys.World.from_catalog_part(TXT[r["A"]], xyz=xa.tolist(), wxyz=qa.tolist())
w.add_catalog_part(TXT[r["B"]], base.tolist(), [1, 0, 0, 0])
w.set_velocities([[0] * 6, [0] * 6]); w.step(1)
i, j = r["leafA"], r["leafB"]
si, sj = ma["shapes"][i], mb["shapes"][j]
print("A", r["A"], "leaf", i, {k: v for k, v in si.items() if k != "vertices_m"})
print("B", r["B"], "leaf", j, {k: v for k, v in sj.items() if k != "vertices_m"})
for c in w.cached_pile_contact_geometry():
    if sorted(c["pair"]) == [1, 2] and c["solver_eligible"]:
        s = c["subshapes"] if c["pair"][0] == 1 else c["subshapes"][::-1]
        if tuple(s) == (i, j):
            print("  row gap %.4f mm n1 %s" % (c["signed_gap_m"] * 1e3, np.round(c["normal_body1"], 3).tolist()))
Ra = R(qa)
Ti = (Ra @ leaf_T(si)[0], Ra @ leaf_T(si)[1] + xa); Tj = (leaf_T(sj)[0], leaf_T(sj)[1] + base)
print("oracle point-depth (lower bound) %.4f mm, convex-hull MTD %.4f mm, sampled separation %.4f mm" % (
    oracle(si, Ti, sj, Tj), mtd_upper(si, Ti, sj, Tj), sep_upper(si, Ti, sj, Tj)))
print("engine methods:", [(round(x[2] * 1e3, 4), x[3]) for x in w.current_contacts_with_methods() if sorted(x[:2]) == [1, 2]][:4])
