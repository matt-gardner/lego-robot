"""Per-phase target rotation and the reachability of the place target (pp_record._place silently stops the transport
path at the first IK failure). usage: ROBOT_FILE=... place_phase.py RUN.npz"""
import json, os, sys
import numpy as np
import legophys.robot_file as rf
from pile_pick import quat_rot

d = np.load(sys.argv[1], allow_pickle=True)
w, robot = rf.load(os.environ["ROBOT_FILE"])
ph = [str(x) for x in d["phase"]]; T = int(d["target"]); B = d["bodies"]; q = d["q"]
R = lambda f: quat_rot(B[f][T][3:])
ang = lambda A, C: float(np.degrees(np.arccos(np.clip((np.trace(A.T @ C) - 1) / 2, -1, 1))))
firsts = {}
for i, p in enumerate(ph):
    firsts.setdefault(p, i)
order = sorted(firsts, key=firsts.get)
rot = {p: round(ang(R(0), R(firsts[p])), 1) for p in order}
site = lambda qq: np.asarray(robot.site_pose(w, "grasp", list(map(float, qq)))[:3])
f0 = firsts["transport"]; s0 = site(q[f0]); b0 = B[f0][T][:3]
tgt = np.r_[np.asarray(d["goal"])[:2] + s0[:2] - b0[:2], s0[2]]
res = json.loads(str(d["result"]))
h = np.radians(res["heading_deg"])
qq, ep, er, ok = robot.ik(w, "grasp", list(map(float, tgt)), float(h), seed=list(map(float, q[f0])))
print(json.dumps(dict(run=os.path.basename(sys.argv[1]), rot_from_start_deg_at_phase_start=rot,
                      final_rot_deg=round(ang(R(0), R(len(ph) - 1)), 1),
                      place_target_radius_mm=round(float(np.hypot(*tgt[:2])) * 1e3, 1), ik_ok=bool(ok), ik_pos_err_mm=round(float(np.linalg.norm(ep)) * 1e3, 2))))
