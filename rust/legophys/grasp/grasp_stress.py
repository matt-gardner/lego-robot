"""Grasp-and-hold stress for the from_compiled SO-101 + native catalog bricks (ENGINE PROBE, not a demonstration).

Reuses scripts/probe_arm_catalog_pile.py (arm_xml, ik) and so101.grasp_slip (original coupled.rs slip metric).
MuJoCo is used ONLY to compile the arm and for FK/IK planning; mj_step is patched to raise.

    PYTHONPATH=src python rust/legophys/grasp/grasp_stress.py --part 3003 [--yaw-deg 0] [--close -0.17453]
        [--hold-s 10] [--xy 0.23 0.01] [--out report.json]

--close: gripper goal (rad); the jaw range minimum (-0.1745) = maximum squeeze (servo saturates at forcerange).
Reports slip (max |held^-1 * relative| translation, link-4 frame, anchored after the close settles) total, per
phase and during the hold (re-anchored at hold start), a 1 Hz hold curve, lift, and max arm penetration.
"""
import argparse, json, math, sys, time
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
import mujoco as mj  # noqa: E402
import legophys  # noqa: E402
from legophys.mjcf_scene import load  # noqa: E402
import probe_arm_catalog_pile as probe  # noqa: E402
from so101 import grasp_slip  # noqa: E402

MANIFESTS = Path("/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/manifests")
TABLE_Z = -0.003


def yaw_q(deg):
    a = math.radians(deg) / 2
    return [math.cos(a), 0., 0., math.sin(a)]


def rel(f, b):
    return grasp_slip._inv_mul(grasp_slip._pose(f), grasp_slip._pose(b))


def ik_site(model, data, position, yaw, seed):
    """Same algorithm as so101.robot_sim.RobotSimulation.ik (grasp site, tool z up, yaw about vertical)."""
    site, grip = model.site("grasp").id, model.body("gripper").id
    lim = model.jnt_range[:6]
    desired = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    rng, best = np.random.default_rng(0), math.inf
    for attempt in range(12):
        data.qpos[:6] = seed
        if attempt:
            data.qpos[:5] = rng.uniform(lim[:5, 0] * .8, lim[:5, 1] * .8)
        for _ in range(180):
            mj.mj_forward(model, data)
            ep = position - data.site_xpos[site]
            cur = data.xmat[grip].reshape(3, 3)
            q = np.empty(4)
            mj.mju_mat2Quat(q, (desired @ cur.T).ravel())
            if q[0] < 0:
                q *= -1
            mag = np.linalg.norm(q[1:])
            er = q[1:] * (2 * math.atan2(mag, q[0]) / max(mag, 1e-9))
            best = min(best, float(np.linalg.norm(ep)))
            if np.linalg.norm(ep) < .0002 and np.linalg.norm(er) < .01:
                return data.qpos[:5].copy(), float(np.linalg.norm(ep))
            jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mj.mj_jacSite(model, data, jp, jr, site)
            jac = np.vstack((jp[:, :5], .06 * jr[:, :5]))
            d = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-5, np.r_[ep, .06 * er])
            d *= min(1, .15 / max(np.linalg.norm(d), 1e-9))
            data.qpos[:5] = np.clip(data.qpos[:5] + d, lim[:5, 0] + .01, lim[:5, 1] - .01)
    return None, best


def run(a):
    xml = probe.arm_xml(Path(a.tmp) / "arm.xml")
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    rep = {"record_kind": "ENGINE_PROBE_NOT_DEMONSTRATION", "engine": legophys.__version__, "args": vars(a)}
    with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden")):
        w, _, _, _ = load(xml, probe.ASSETS, model.qpos0.copy())
        text = (MANIFESTS / f"{a.part}.json").read_text()
        props = legophys.World.from_catalog_part(text, xyz=[0, 0, 1], wxyz=[1, 0, 0, 0]).body_mass_properties()[0]
        lo, hi = (np.asarray(v) for v in props["collision_bounds_m"])
        rep["mass_kg"], rep["bounds_m"] = props["mass_kg"], props["collision_bounds_m"]
        xyz = [a.xy[0], a.xy[1], TABLE_Z - lo[2] + 1e-5]
        target = w.add_catalog_part(text, xyz, yaw_q(a.yaw_deg)) - 1
        q0 = np.asarray(w.joints())
        w.control(q0.tolist())
        w.step(round(0.5 / w.dt))
        p = np.asarray(w.poses()[target][:3])
        top = p[2] + hi[2]
        contact = np.r_[p[:2], top + .0024 + a.grip_dz]
        opened = model.jnt_range[5, 0] + .55 * np.ptp(model.jnt_range[5])
        for heading in (math.radians(a.yaw_deg) + math.pi / 2 + a.heading_offset, math.radians(a.yaw_deg) - math.pi / 2 + a.heading_offset):
            # Fixed jaw sits on the gripper -x side, its tip spheres reach x = -0.00735 from the grasp site.
            # Shift the site toward the brick's -x face so the open fixed jaw clears it by --clearance.
            gx = np.array([math.cos(heading), math.sin(heading), 0.])
            half = float(np.abs(gx[:2]) @ np.maximum(np.abs(lo[:2]), np.abs(hi[:2]))) if a.yaw_deg % 90 == 0 else float(np.max(hi[:2]))
            contact = np.r_[p[:2] - gx[:2] * (half + a.clearance - 0.00735), top + .0024 + a.grip_dz]
            at, e2 = ik_site(model, data, contact, heading, q0)
            above, e1 = ik_site(model, data, contact + [0, 0, .05], heading, q0 if at is None else np.r_[at, 0])
            lift, e3 = ik_site(model, data, contact + [0, 0, a.lift_dz], heading, q0 if at is None else np.r_[at, 0])
            if at is not None and above is not None and lift is not None:
                break
        rep["ik_residual_m"] = [e1, e2, e3]
        rep["heading_rad"] = heading
        if at is None or above is None or lift is None:
            rep["status"] = "ik_unreachable"
            return rep
        times, link4, body, depth, phase = [], [], [], [], []

        def go(goal, seconds, name, sample=True):
            w.control(list(map(float, goal)))
            for _ in range(int(round(seconds / w.dt))):
                w.step(1)
                depth.append(float(w.arm_depth()))
                if sample:
                    times.append(w.time); link4.append(w.arm_poses()[4]); body.append(w.poses()[target]); phase.append(name)
        high, _ = ik_site(model, data, contact + [0, 0, .12], heading, np.r_[above, 0])
        if high is not None:
            go(np.r_[high, opened], 1.5, "raise", False)
        go(np.r_[above, opened], 1.5, "approach", False)
        go(np.r_[at, opened], 1.5, "descend", False)
        data.qpos[:6] = w.joints()
        mj.mj_forward(model, data)
        rep["after_descend"] = {"joint_err_rad": (np.asarray(w.joints())[:5] - at).tolist(),
                                "site_fk_m": data.site_xpos[model.site("grasp").id].tolist(), "contact_goal_m": contact.tolist(),
                                "brick_xyz": list(w.poses()[target][:3]), "arm_contacts": len(w.current_arm_contacts())}
        go(np.r_[at, a.close], 1.0, "close", False)
        z0 = float(w.poses()[target][2])
        rep["arm_contacts_after_close"] = [list(c) if not isinstance(c, (int, float)) else c for c in w.current_arm_contacts()][:12]
        anchor = w.time
        go(np.r_[at, a.close], .5, "settle_grip")
        go(np.r_[lift, a.close], 2.0, "lift")
        try:
            rep["jaw_loads_after_lift"] = w.jaw_loads(target + 1)
        except Exception as e:
            rep["jaw_loads_after_lift"] = repr(e)[:160]
        go(np.r_[lift, a.close], a.hold_s, "hold")
        slip = grasp_slip.grasp_slip_m(times, link4, body, anchor_time_s=anchor)
        held, hold0, curve = None, None, []
        for t, f, b, ph in zip(times, link4, body, phase):
            r = rel(f, b)
            held = held or r
            if ph == "hold" and hold0 is None:
                hold0 = r
            d = float(np.linalg.norm(grasp_slip._inv_mul(held, r)[0]))
            dh = float(np.linalg.norm(grasp_slip._inv_mul(hold0, r)[0])) if hold0 else 0.
            curve.append((t, ph, d, dh))
        hold = [c for c in curve if c[1] == "hold"]
        lift_vec = []
        h0 = None
        for t, f, b, ph in zip(times, link4, body, phase):
            if ph not in ("settle_grip", "lift"):
                continue
            r = rel(f, b)
            h0 = h0 or r
            lift_vec.append((round(t, 4), ph, [float(x) for x in grasp_slip._inv_mul(h0, r)[0]]))
        rep["lift_slip_vec_50hz_link4_m"] = lift_vec[::10]
        lift_m = float(w.poses()[target][2]) - z0
        rep.update(status="ran", lift_m=lift_m, slip_total_m=slip,
                   slip_per_phase_max_m={ph: max(c[2] for c in curve if c[1] == ph) for ph in dict.fromkeys(phase)},
                   hold_slip_m=max(c[3] for c in hold),
                   hold_slip_rate_m_per_s=(hold[-1][3] - hold[0][3]) / max(1e-9, hold[-1][0] - hold[0][0]),
                   hold_curve_1hz=[(round(c[0], 3), c[3]) for c in hold[::max(1, round(1 / w.dt))]],
                   arm_depth_max_m=max(depth), grade=grasp_slip.grade(lift_m, slip, max(depth)))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="3003")
    ap.add_argument("--yaw-deg", type=float, default=0.)
    ap.add_argument("--close", type=float, default=-0.17453)
    ap.add_argument("--grip-dz", type=float, default=0.0)
    ap.add_argument("--lift-dz", type=float, default=0.06)
    ap.add_argument("--clearance", type=float, default=0.001)
    ap.add_argument("--heading-offset", type=float, default=0.)
    ap.add_argument("--hold-s", type=float, default=10.)
    ap.add_argument("--xy", type=float, nargs=2, default=[.23, .01])
    ap.add_argument("--tmp", default="/tmp")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    r = run(a)
    r["wall_s"] = time.time() - t0
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "hold_curve_1hz"}, indent=1))
