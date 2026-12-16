"""Arm vs static obstacle (ENGINE PROBE; needs World.add_static_box). Native robot file + IK; no MuJoCo.

    LEGOPHYS_SERVO_IMPLICIT=1 PYTHONPATH=src python rust/legophys/grasp/obstacle.py [--speed-mm-s 100] [--out f.json]

A static box (half extents 10 x 30 x 25 mm) stands in front of the arm. The closed gripper sweeps a line at
12 mm above the table that passes THROUGH the box (goal path continues 30 mm beyond it). A free 3003 rests
behind the box (must not be disturbed: the arm must not tunnel through the wall).
Reports: max arm penetration (arm_depth), tip progress past the wall face (tunnel = tip beyond far face),
brick drift, finiteness, joint tracking error at the end (blocked arm must not explode).
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")]
from legophys import robot_file  # noqa: E402

ROBOT = REPO / "rust/legophys/robot/so101.legophys-robot.json"
MAN = Path("/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/manifests/3003.json")
TABLE_Z = -.003


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed-mm-s", type=float, default=100.)
    ap.add_argument("--out")
    a = ap.parse_args()
    w, robot = robot_file.load(ROBOT)
    m = json.loads(MAN.read_text())
    lo = min(v[2] for s in m["shapes"] for v in s.get("vertices", [[0, 0, -.0096]])) if False else -.0096
    brick = w.add_catalog_part(MAN.read_text(), [0.24, 0.06, TABLE_Z + .0096 + 1e-5], [1., 0, 0, 0]) - 1
    wall_c = np.array([0.21, 0.0, TABLE_Z + .025])
    half = np.array([.01, .03, .025])
    sid = w.add_static_box(wall_c.tolist(), half.tolist(), [1., 0, 0, 0], None)
    q0 = np.asarray(w.joints())
    w.control(q0.tolist())
    w.step(round(.5 / w.dt))
    b0 = np.asarray(w.poses()[brick][:3])
    z = TABLE_Z + .012 + .0024
    start, end = np.array([0.16, 0.0, z]), np.array([0.26, 0.0, z])  # passes through wall x 0.20..0.22
    yaw = math.pi / 2
    closed = w.arm_limits()[5][0]
    seed = np.r_[q0[:5], closed]
    path = []
    n = int(np.linalg.norm(end - start) / .005)
    for k in range(n + 1):
        p = start + (end - start) * k / n
        q, err, _, ok = robot.ik(w, "grasp", p.tolist(), yaw, seed=list(seed))
        if not ok:
            print(json.dumps({"status": "ik_unreachable", "at": p.tolist()}))
            return
        seed = np.r_[q[:5], closed]
        path.append(seed.copy())
    above = robot.ik(w, "grasp", (start + [0, 0, .06]).tolist(), yaw, seed=list(path[0]))[0]
    w.control(list(np.r_[above[:5], closed])); w.step(round(1.5 / w.dt))
    w.control(list(map(float, path[0]))); w.step(round(1. / w.dt))
    seg = max(1, round(.005 / (a.speed_mm_s * 1e-3) / w.dt))
    depth, tip_x, finite = 0., -1., True
    for q in path[1:]:
        w.control(list(map(float, q)))
        for _ in range(seg):
            w.step(1)
            depth = max(depth, float(w.arm_depth()))
            s = robot.site_pose(w, "grasp", w.joints())
            tip_x = max(tip_x, s[0])
            finite &= bool(np.isfinite(w.joints()).all() and np.isfinite(np.asarray(w.poses())).all())
    w.step(round(1. / w.dt))
    err = float(np.abs(np.asarray(w.joints())[:5] - path[-1][:5]).max())
    rep = {"record_kind": "ENGINE_PROBE_NOT_DEMONSTRATION", "speed_mm_s": a.speed_mm_s, "static_id": sid,
           "wall_x_m": [float(wall_c[0] - half[0]), float(wall_c[0] + half[0])],
           "grasp_site_max_x_m": tip_x, "tunneled": bool(tip_x > wall_c[0] + half[0]),
           "arm_depth_max_mm": depth * 1e3, "brick_drift_mm": float(np.linalg.norm(np.asarray(w.poses()[brick][:3]) - b0) * 1e3),
           "finite": finite, "final_joint_goal_error_rad": err, "arm_contacts_end": [list(c) for c in w.current_arm_contacts()][:6]}
    print(json.dumps(rep, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
