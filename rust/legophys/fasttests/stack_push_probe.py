"""Attribute the support push in a stack-place fixture replay: per schedule segment, the support's xy displacement
from its spawn, who touches it (held brick: current_contacts / contacts rows; arm links: arm_contacts), the gripper
command and the held-vs-support relative pose.  usage: stack_push_probe.py FT FIXTURE.json"""
import json, os, sys
import numpy as np
ft, name = sys.argv[1], sys.argv[2]
import legophys
fx = json.load(open(os.path.join(ft, "fixtures", name)))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
top, sup = ids
s0 = np.asarray(fx["parts"][1]["xyz"], float)
prev = 0.0
for i, (g, ticks) in enumerate(fx["schedule"]):
    w.control(list(map(float, g)))
    arm_t, top_t = set(), 0
    for k in range(0, ticks, 10):
        w.step(min(10, ticks - k))
        for l, b, d in w.arm_contacts():
            if b == sup + 1:
                arm_t.add(int(l))
        top_t += any({a, b} == {top + 1, sup + 1} for a, b, _ in w.contacts())
    P = np.asarray(w.poses())
    d = float(np.linalg.norm(P[sup][:2] - s0[:2]) * 1e3)
    if abs(d - prev) > 0.01 or arm_t:
        rel = (P[top][:3] - P[sup][:3]) * 1e3
        print(f"seg {i:3d} t {w.time:7.3f} ticks {ticks:5d} grip {g[5]:+.3f} support_xy_mm {d:.3f} (+{d - prev:.3f}) "
              f"arm_links_on_support {sorted(arm_t)} top_on_support_steps {top_t} rel_top_mm {np.round(rel, 2).tolist()}",
              flush=True)
    prev = d
print("final support xy mm", prev)
