import json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pile_pick, pick_plan as pp, tilt_plan as tp
from pile_pick import shape_points, world_points, quat_rot
w, robot, pj, texts, rim = pile_pick.build()
pile_pick.control(w, w.joints()); w.step(round(0.5 / w.dt))
lim = np.asarray(w.arm_limits()); op = lim[5, 0] + 0.3 * (lim[5, 1] - lim[5, 0])
P = np.asarray(w.poses()); q0 = np.asarray(w.joints())
i = int(os.environ.get("I", "0"))
wd = world_points(P, [pp.dense_points(t) for t in texts]); D = wd[i]; c = (D.min(0) + D.max(0)) / 2
rhat = np.r_[c[:2] / np.linalg.norm(c[:2]), 0.]; z = np.array([0., 0, 1])
for h in pp.headings(P[i]):
    gx = np.array([math.cos(h), math.sin(h), 0.])
    cv, _ = pp.grasp_contact(D, h)
    qv, ep, er, ok = robot.ik(w, "grasp", list(map(float, cv + [0, 0, .05])), h, seed=list(map(float, np.r_[q0[:5], op])))
    Rv = quat_rot(np.asarray(robot.site_pose(w, "grasp", qv)[3:]))
    print("h", round(math.degrees(h)), "gx.r", round(float(gx @ rhat), 2), "vert ok", ok, "Rv z-col", Rv[:, 2].round(2), "Rv cols", Rv.round(2).tolist())
    for th in (0, 15, 30):
        for side in (1, -1):
            a = math.cos(math.radians(th)) * z + math.sin(math.radians(th)) * side * rhat
            gxe = gx - (gx @ a) * a; gxe /= np.linalg.norm(gxe)
            rot = np.c_[gxe, np.cross(a, gxe), a] @ np.c_[gx, np.cross(z, gx), z].T @ Rv
            q, ep, er, ok = robot.ik(w, "grasp", list(map(float, cv + a * .03)), h, seed=list(map(float, np.r_[qv[:5], op])), desired_rot=rot.tolist())
            print("  th", th, side, ok, "ep", np.round(ep, 5), "er", np.round(er, 4))
