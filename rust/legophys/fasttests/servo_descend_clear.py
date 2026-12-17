"""Find a contact-free variant of the servo_step 'descend' start: for candidate offsets of the descend goal, run the
2 s settle + each joint's +-0.2 rad step (as the scene does) and count ticks with any arm contact.
usage: servo_descend_clear.py FT"""
import json, os, sys
import numpy as np
ft = sys.argv[1]
import legophys
fx = json.load(open(os.path.join(ft, "fixtures", "grasp_3003_0p2_0p05_mjcf_jaws.json")))
start0 = np.asarray(fx["schedule"][2][0], float)
lim = None
for j, off in [(None, 0.0), (1, -0.1), (1, -0.2), (2, -0.1), (2, -0.2), (1, 0.1), (2, 0.1)]:
    start = start0.copy()
    if j is not None:
        start[j] += off
    touched, site_z = 0, []
    for k in range(6):
        w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
        lim = np.asarray(w.arm_limits())
        w.control(list(map(float, start)))
        for _ in range(40):
            w.step(50); touched += bool(w.arm_contacts())
        goal = start.copy(); goal[k] += 0.2
        if goal[k] > lim[k][1] - 0.01:
            goal[k] = start[k] - 0.2
        w.control(list(map(float, goal)))
        for _ in range(50):
            w.step(20); touched += bool(w.arm_contacts())
        site_z.append(round(min(p[2] for p in w.arm_poses()) * 1e3, 1))
    print(j, off, "ticks-with-contact", touched, "lowest link origin z mm per run", site_z, flush=True)
