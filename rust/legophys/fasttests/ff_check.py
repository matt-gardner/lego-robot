"""Gravity feedforward check: at several poses, command q* (no FF) and q* + G(q*)/kp (FF), settle 3 s, report
q - q* per joint and the friction band f/kp.  usage: ff_check.py FT"""
import json, os, sys
import numpy as np
ft = sys.argv[1]
import legophys
fx = json.load(open(os.path.join(ft, "fixtures", "grasp_3003_0p2_0p05.json")))
poses = [fx["schedule"][1][0], fx["schedule"][2][0], [0.3, -0.5, 0.6, 0.9, 0.0, 0.2], [-0.4, 0.4, 0.2, 1.2, 0.5, 0.2]]
for qs in poses:
    qs = np.asarray(qs, float)
    out = []
    for ff in (False, True):
        w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
        G, kp = w.arm_gravity_torque(list(map(float, qs)))
        cmd = qs.copy()
        if ff:
            cmd[:5] += np.asarray(G[:5]) / kp
        w.control(list(map(float, cmd)))
        w.step(int(round(3.0 / w.dt)))
        out.append(np.asarray(w.joints()) - qs)
    print("q*", np.round(qs, 3).tolist(), "G", np.round(G, 3).tolist())
    print("   noFF q-q* mrad", np.round(out[0] * 1e3, 1).tolist())
    print("   FF   q-q* mrad", np.round(out[1] * 1e3, 1).tolist(), "  G/kp mrad", np.round(np.asarray(G) / kp * 1e3, 1).tolist())
