"""COM climb of the target in the grasp-site frame over transport (+ place), and the flip.
usage: ROBOT_FILE=... com_climb.py RUN.npz"""
import json, os, sys
import numpy as np
import legophys.robot_file as rf
from pile_pick import quat_rot
d = np.load(sys.argv[1], allow_pickle=True)
w, robot = rf.load(os.environ["ROBOT_FILE"])
T = int(d["target"]); ph = [str(x) for x in d["phase"]]
cb = np.asarray(json.loads(json.loads(str(d["texts"]))[T])["inertial"]["center_of_mass_m"])
R0 = quat_rot(d["bodies"][0][T][3:])
zs, rots = [], []
for f, p in enumerate(ph):
    if p not in ("transport", "place"):
        continue
    B = d["bodies"][f][T]; R = quat_rot(B[3:])
    sp = robot.site_pose(w, "grasp", list(map(float, d["q"][f]))); Rs = quat_rot(np.asarray(sp[3:]))
    rel = (B[:3] + R @ cb - np.asarray(sp[:3])) @ Rs
    zs.append(rel[2]); rots.append(float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))))
zs = np.asarray(zs); held = np.abs(zs - zs[0]) < 0.03
res = json.loads(str(d["result"]))
print(json.dumps(dict(run=os.path.basename(sys.argv[1]), com_z0_mm=round(zs[0] * 1e3, 2), com_climb_max_mm=round(float((zs[held].max() - zs[0]) * 1e3), 2),
                      max_rot_deg=round(max(rots), 1), final_tilt_deg=round(res.get("final_tilt_deg", -1), 1), xy_mm=round(res.get("final_xy_error_mm", -1), 1),
                      placed=res.get("placed"))))
