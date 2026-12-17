import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legophys.robot_file as rf
import pick_plan as pp, dense_tilt
from pile_pick import quat_rot, shape_points, world_points
from pathlib import Path
T = int(os.environ["TARGET"]); d = Path(os.environ["PILE"])
pj = json.loads((d / "pile.json").read_text()); P = np.asarray(pj["final_poses_xyzwxyz"], float)
texts = [(d.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
w, robot = rf.load(os.environ["ROBOT_FILE"]); q0 = np.asarray(w.joints(), float)
tilt, offs = dense_tilt.offsets(P, texts, T)
for r, s, off in offs:
    P2 = P.copy(); P2[:, :2] += off
    R = quat_rot(P2[T][3:]); k_up = int(np.argmax(np.abs(R[2, :]))); u = R[:, k_up] * np.sign(R[2, k_up])
    D = pp.dense_points(texts[T]) @ R.T + P2[T][:3]; sv = D @ u; ctr = D[sv >= sv.max() - 0.001].mean(0)
    print("r", r, "u", np.round(u, 3), "arm plane", np.round(dense_tilt.arm_plane_dir(w, robot, ctr), 3))
    for k_ax in [a for a in range(3) if a != k_up]:
        for sgn in (1, -1):
            gx = sgn * R[:, k_ax]; a = (D - ctr) @ gx; half = float(np.abs(a).max()); h = math.atan2(gx[1], gx[0])
            contact = ctr - gx * (half + 0.001 - 0.00735) + u * 0.0024
            qv, ep, er, ok = robot.ik(w, "grasp", list(map(float, contact + [0, 0, 0.05])), h, seed=list(map(float, q0)))
            Rv = quat_rot(np.asarray(robot.site_pose(w, "grasp", qv)[3:]))
            rot = (pp._rot_between(np.array([0., 0., 1.]), u) @ Rv)
            q, ep2, er2, ok2 = robot.ik(w, "grasp", list(map(float, contact)), h, seed=list(map(float, qv)), desired_rot=rot.tolist())
            print("  ax", k_ax, sgn, "w", round(2 * half * 1e3, 1), "vert ok", ok, "tilted ok", ok2, "pos err mm", round(float(np.linalg.norm(ep2)) * 1e3, 2), "rot err", np.round(er2, 3), "q", np.round(q, 2))
