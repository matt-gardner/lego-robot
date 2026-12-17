import json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legophys.robot_file as rf
import pick_plan as pp
from pile_pick import quat_rot
scan, T = sys.argv[1], int(sys.argv[2])
for l in open(scan):
    r = json.loads(l)
    if r["audit"]["i"] == T and r["ok"]:
        break
c = [x for x in r["placements"] if x["ok"]][0]["cand"]; tj = json.loads(c["tilt_json"])
w, robot = rf.load(os.environ["ROBOT_FILE"]); q0 = np.asarray(w.joints())
rot = np.asarray(tj["rot"]); n = np.asarray(tj["n"]); h = tj["heading"]; contact = np.asarray(tj["contact"])
def ik(pos, seed, R):
    q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), h, seed=list(map(float, seed)), desired_rot=R.tolist())
    return q, ok, float(np.linalg.norm(ep)) * 1e3, er
at, ok, e, er = ik(contact, q0, rot); print("at", ok, e, er)
lift, ok, e, er = ik(contact + n * c["approach_dz_mm"] * 1e-3, at, rot); print("lift", ok, e, er, np.round(lift, 3))
site = np.asarray(robot.site_pose(w, "grasp", lift)[:3]); print("site", site, "rot site z", quat_rot(np.asarray(robot.site_pose(w, "grasp", lift)[3:]))[:, 2], "n", n)
rot_v = pp._rot_between(n, np.array([0, 0, 1.])) @ rot
print("rot_v z col", rot_v[:, 2])
for dz in (0.015, 0.03):
    for seed in (lift, q0):
        q, ok, e, er = ik(site + [0, 0, dz], seed, rot_v); print("reo", dz, ok, round(e, 2), er, np.round(q, 3))
    qq, _, _, okk = robot.ik(w, "grasp", list(map(float, site + [0, 0, dz])), h, seed=list(map(float, lift)))
    print(" plain vertical", okk, np.round(qq, 3), quat_rot(np.asarray(robot.site_pose(w, "grasp", qq)[3:]))[:, 2])
