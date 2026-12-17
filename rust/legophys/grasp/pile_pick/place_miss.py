"""Place-miss decomposition for a pp_record npz.
miss = brick_final - goal = track + shift + release
  track   = site_actual(release start) - site_target, site_target = goal + off (off = site - brick at transport start,
            the held offset pp_record._place aims with); commanded TCP = site(cmd q) also reported
  shift   = (brick - site)(release start) - (brick - site)(transport start)      (part moved in the jaw)
  release = brick_final - brick(release start)                                     (motion during release/settle)
usage: ROBOT_FILE=... place_miss.py RUN.npz"""
import json, os, sys
import numpy as np
import legophys.robot_file as rf
from pile_pick import quat_rot

d = np.load(sys.argv[1], allow_pickle=True)
w, robot = rf.load(os.environ["ROBOT_FILE"])
ph = [str(x) for x in d["phase"]]; T = int(d["target"]); B = d["bodies"]; q = d["q"]
cmd = d["cmd"]; tp = [str(x) for x in d["tick_phase"]]
f0 = ph.index("transport"); fr = ph.index("release") if "release" in ph else len(ph) - 1
site = lambda qq: np.asarray(robot.site_pose(w, "grasp", list(map(float, qq)))[:3])
s0, sr = site(q[f0]), site(q[fr])
b0, br, bf = B[f0][T][:3], B[fr][T][:3], B[-1][T][:3]
off = s0[:2] - b0[:2]
goal = np.asarray(d["goal"])[:2]
GOAL_XY = goal  # goal record holds GOAL_XY in xy
tgt = GOAL_XY + off
# commanded at release start: last commanded joint vector of the run before release (cmd log is per tick)
i_rel = tp.index("release") if "release" in tp else len(tp) - 1
sc = site(cmd[min(i_rel, len(cmd) - 1)])
R0 = quat_rot(B[f0][T][3:]); Rr = quat_rot(B[fr][T][3:])
ang = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ Rr) - 1) / 2, -1, 1))))
mm = lambda v: np.round(np.asarray(v) * 1e3, 2).tolist()
out = dict(run=sys.argv[1], miss_mm=mm(bf[:2] - goal), miss_norm_mm=float(np.linalg.norm(bf[:2] - goal) * 1e3),
           track_mm=mm(sr[:2] - tgt), cmd_vs_target_mm=mm(sc[:2] - tgt), actual_vs_cmd_mm=mm(sr[:2] - sc[:2]),
           shift_mm=mm((br[:2] - sr[:2]) - (b0[:2] - s0[:2])), shift_z_mm=mm((br[2] - sr[2]) - (b0[2] - s0[2])),
           rot_in_transport_deg=ang, release_mm=mm(bf[:2] - br[:2]),
           t_transport=float(d["t"][f0]), t_release=float(d["t"][fr]))
print(json.dumps(out))
