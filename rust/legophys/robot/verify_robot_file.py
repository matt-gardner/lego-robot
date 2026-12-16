"""ONE-TIME verification (dev/test only; imports mujoco): legophys native FK/IK vs MuJoCo FK, and arm golden
identity when the arm is loaded from the robot file instead of compiled MJCF.

    python rust/legophys/robot/verify_robot_file.py ROBOT.json SOURCE.xml [--n 1000] [--golden-dir DIR]
"""
import argparse, json, math, sys
from pathlib import Path

import mujoco as mj
import numpy as np
from legophys import robot_file

HERE = Path(__file__).resolve().parent


def mj_model(robot_path):
    """MuJoCo model of exactly the normalized MJCF stored in the robot file (absolute meshdir)."""
    return mj.MjModel.from_xml_string(json.loads(Path(robot_path).read_text())["mjcf_source"])


def quat_angle(a, b):
    d = abs(float(np.dot(a, b)))
    return 2 * math.acos(min(1., d))


def main():
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser()
    ap.add_argument("robot", type=Path)
    ap.add_argument("source", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    world, robot = robot_file.load(a.robot)
    model = mj_model(a.robot)
    data = mj.MjData(model)
    arm_bodies = [int(b) for b in model.jnt_bodyid[:6]]
    lim = model.jnt_range[:6]
    rng = np.random.default_rng(1234)
    worst_p, worst_r, site_p, site_r = 0., 0., 0., 0.
    gs = robot.site("grasp")
    for _ in range(a.n):
        q = rng.uniform(lim[:, 0], lim[:, 1])
        data.qpos[:6] = q
        mj.mj_kinematics(model, data)
        native = world.arm_fk(q.tolist())
        for f, b in zip(native, arm_bodies):
            worst_p = max(worst_p, float(np.linalg.norm(np.asarray(f[:3]) - data.xpos[b])))
            worst_r = max(worst_r, quat_angle(f[3:], data.xquat[b]))
        s = robot.site_pose(world, "grasp", q)
        sid = model.site("grasp").id
        site_p = max(site_p, float(np.linalg.norm(np.asarray(s[:3]) - data.site_xpos[sid])))
        sq = np.empty(4)
        mj.mju_mat2Quat(sq, data.site_xmat[sid])
        site_r = max(site_r, quat_angle(s[3:], sq))
    # IK round trip: random reachable grasp-site targets (FK of random q), tool z up, check by MuJoCo FK.
    ik_ok, ik_worst = 0, 0.
    trials = 200
    for _ in range(trials):
        q = rng.uniform(lim[:, 0] * .6, lim[:, 1] * .6)
        data.qpos[:6] = q
        mj.mj_kinematics(model, data)
        sid = model.site("grasp").id
        target = data.site_xpos[sid].copy()
        qs, ep, er, ok = robot.ik(world, "grasp", target.tolist(), 0.3, desired_rot=data.xmat[model.body("gripper").id].reshape(3, 3).tolist())
        data.qpos[:6] = qs
        mj.mj_kinematics(model, data)
        err = float(np.linalg.norm(data.site_xpos[sid] - target))
        ik_ok += ok and err < 3e-4
        ik_worst = max(ik_worst, err if ok else 0.)
    out = {"robot_file_sha256": robot.sha256, "fk_configs": a.n,
           "link_max_position_error_m": worst_p, "link_max_rotation_error_rad": worst_r,
           "grasp_site_max_position_error_m": site_p, "grasp_site_max_rotation_error_rad": site_r,
           "ik_trials": trials, "ik_converged_and_mujoco_checked": int(ik_ok),
           "ik_max_mujoco_position_error_m_converged": ik_worst,
           "rotation_note": "rotation errors via 2*acos(|q.q'|): float floor ~1e-7 rad"}
    out["golden_identity"] = golden(a.robot)
    print(json.dumps(out, indent=1))


def golden(robot_path):
    """fasttests arm_trace (8 hold ticks + 8x100 driven) with the world built from the robot file."""
    import hashlib
    ft = HERE.parent / "fasttests"
    sys.path.insert(0, str(ft))
    import scenes
    res = {}
    for name, brick in (("arm_robot_only_identity", False), ("arm_with_catalog_brick_identity", True)):
        w, _ = robot_file.load(robot_path)
        if brick:
            m = scenes.catalog("3003")
            b = scenes.bounds_z(m)
            w.add_catalog_part(json.dumps(m), [0.24, -0.1, scenes.TABLE_Z - b[0, 2]], [1.0, 0, 0, 0])
        w.control(list(w.joints()))
        rec = []
        for _ in range(8):
            w.step(1)
            rec.append(scenes._hex(list(w.joints()) + list(w.joint_velocities())))
        w.control([0.3, -0.3, 0.3, 0.2, 0.2, 0.3])
        for _ in range(8):
            w.step(100)
            rec.append(scenes._hex(list(w.joints()) + list(w.joint_velocities()) + list(np.ravel(w.arm_poses())) +
                                   list(np.ravel(w.poses()))))
        h = hashlib.sha256(json.dumps(rec).encode()).hexdigest()
        want = (ft / "golden" / f"{name}.txt").read_text().split()[0]
        res[name] = {"hash": h, "golden": want, "identical": h == want}
    return res


if __name__ == "__main__":
    main()
