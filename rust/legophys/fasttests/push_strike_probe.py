"""Probe the push ramp replay around a fast part: per 5 ticks, the wrist/jaw link tracking error (actual link-4 origin vs
FK of the commanded goal), arm contacts with that part, and its speed.  usage: push_strike_probe.py FT T_END PART"""
import json, os, sys
import numpy as np
ft, t_end, part = sys.argv[1], float(sys.argv[2]), sys.argv[3]
import legophys
fx = json.load(open(os.path.join(ft, "fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
names = [p["manifest"]["part_id"] for p in fx["parts"]]
tgt = names.index(part)
sch = fx["schedule"]
print("schedule segments", len(sch), "first", [round(x, 3) for x in sch[0][0]], sch[0][1])
done = False
for i, (g, ticks) in enumerate(sch):
    w.control(list(map(float, g)))
    for k in range(0, ticks, 5):
        w.step(min(5, ticks - k))
        if w.time < t_end - 0.4:
            continue
        a4 = np.asarray(w.arm_poses()[4][:3]); c4 = np.asarray(w.arm_fk(list(map(float, g)))[4][:3])
        v = np.asarray(w.velocities())[ids[tgt], :3]
        ac = [(int(l), int(b), round(float(d) * 1e6, 1)) for l, b, d in w.arm_contacts() if b == ids[tgt] + 1]
        print(f"t {w.time:.3f} seg {i} link4 err_mm {np.round((a4 - c4) * 1e3, 2).tolist()} z {a4[2]*1e3:.1f} "
              f"q-g {np.round((np.asarray(w.joints()) - g) * 1e3, 1).tolist()} part v {np.linalg.norm(v):.3f} contacts {ac}")
        if w.time >= t_end:
            done = True
            break
    if done:
        break
