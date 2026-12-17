import json, math, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import legophys.robot_file as rf
from pile_pick import quat_rot
import pick_plan as pp
w, robot = rf.load(os.environ["ROBOT_FILE"])
q0 = np.asarray(w.joints(), float)
for az in (0, 30):
    for h_off in (0, 45, 90):
        a = math.radians(az); pos = np.array([0.2 * math.cos(a), 0.2 * math.sin(a), 0.03])
        h = a + math.radians(h_off)
        qv, ep, er, ok = robot.ik(w, "grasp", list(pos), h, seed=list(q0))
        Rv = quat_rot(np.asarray(robot.site_pose(w, "grasp", qv)[3:]))
        res = []
        for tilt in (-30, -15, 15, 30):
            rhat = np.array([math.cos(a), math.sin(a), 0.])
            qd = list(map(float, qv)); qd[3] += 1e-3
            dz_ = quat_rot(np.asarray(robot.site_pose(w, "grasp", qd)[3:]))[:, 2] - Rv[:, 2]
            rhat = np.r_[dz_[:2] / np.linalg.norm(dz_[:2]), 0.]
            if tilt == -30: print("  tdir az", round(math.degrees(math.atan2(rhat[1], rhat[0])), 2), "base", math.degrees(math.atan2(*w.arm_fk(list(map(float, qv)))[1][1::-1])))
            u = math.cos(math.radians(tilt)) * np.array([0, 0, 1.]) + math.sin(math.radians(tilt)) * rhat
            rot = pp._rot_between(np.array([0, 0, 1.]), u) @ Rv
            q, ep2, er2, ok2 = robot.ik(w, "grasp", list(pos), h, seed=list(qv), desired_rot=rot.tolist())
            res.append((tilt, ok2, round(float(np.linalg.norm(ep2)) * 1e3, 2), np.round(er2, 3).tolist() if hasattr(er2, '__len__') else round(float(er2), 4)))
        print(az, h_off, ok, np.round(Rv[:, 2], 3), res)
