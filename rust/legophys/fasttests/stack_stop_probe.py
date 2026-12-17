"""Why stack_place's stop-on-contact (held top 3003 vs support gap <= 1e-5 m in current_contacts at a descent segment
end) fires or not: replays scenes._stack_place(stop_on_contact=False) and prints, at every descent segment end, the
minimum top-support gap from world.current_contacts(), the top's z above the support and the joint goal step.
usage (main fasttests dir on sys.path via cwd): stack_stop_probe.py"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
fx = json.load(open(os.path.join("fixtures", "stack_place_3003_press.json")))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
top, sup = ids
sch = fx["schedule"]
hold_i = next(i for i in range(len(sch) - 1, 0, -1) if sch[i][0][5] < -0.17)
pause_i = max(i for i in range(hold_i) if sch[i][1] >= 1000)
print("dt", w.dt, "pause_i", pause_i, "hold_i", hold_i)
for i, (g, ticks) in enumerate(sch):
    w.control(list(map(float, g)))
    w.step(ticks)
    if pause_i < i < hold_i:
        cc = [(a, b, gap) for a, b, gap in w.current_contacts() if {a, b} == {top + 1, sup + 1}]
        P = np.asarray(w.poses())
        mg = min((g_ for _, _, g_ in cc), default=None)
        print(f"seg {i} t {w.time:.3f} top-sup rows {len(cc)} min gap um {None if mg is None else round(mg * 1e6, 2)} "
              f"rel z mm {(P[top][2] - P[sup][2]) * 1e3:.3f}", flush=True)
    if i >= hold_i:
        break
