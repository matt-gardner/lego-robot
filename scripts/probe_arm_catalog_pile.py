"""SO-101 arm + piles-rust-v2 catalog pile in one native legophys world (adapter probe).

Engine probe only, never a demonstration. No MuJoCo dynamics: mj_step is patched
to raise. MuJoCo is used only to compile the arm MJCF and compute FK for
planning the probe's joint targets.
"""
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys
import legophys._native
from legophys.mjcf_scene import load

DATA = Path("/mnt/dockyard/lego-robot-data")
TEMPLATE = DATA / "lego-canonical/piles/sft/50d51bd1-continuous-grasp-v2-unwalled/families/pile_0001-01e402dc2401/model.xml"
TEMPLATE_SHA = "192dc9f799df034c4a03b0bda5cb5b31ef50c732b9218bfb61c3218e3ab9836b"
ASSETS = DATA / "lego-canonical/piles/assets/robot-model/assets"
PILE_OFFSET = np.array([.23, .01, 0.])  # translate settled pile into the collector's reach region
PLACEHOLDER_XYZ = [-.25, .35, -.003 + .004]  # wrapper needs >=1 MJCF free body; parked far from arm/pile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def arm_xml(out):
    if sha(TEMPLATE.read_bytes()) != TEMPLATE_SHA:
        raise RuntimeError("robot template changed")
    tree = ET.parse(TEMPLATE)
    tree.find("compiler").set("meshdir", str(ASSETS))
    wb, asset = tree.find("worldbody"), tree.find("asset")
    for c in list(wb):
        if c.tag == "body" and (c.find("freejoint") is not None or c.find("joint[@type='free']") is not None):
            wb.remove(c)
    used = {g.get("mesh") for g in tree.findall(".//geom") if g.get("mesh")}
    for m in list(asset.findall("mesh")):
        if m.get("name", Path(m.get("file", "")).stem) not in used:
            asset.remove(m)
    b = ET.SubElement(wb, "body", name="adapter_placeholder", pos=" ".join(map(str, PLACEHOLDER_XYZ)))
    ET.SubElement(b, "freejoint")
    ET.SubElement(b, "geom", type="box", size=".004 .004 .004", mass=".0005", rgba=".5 .5 .5 1")
    out.write_text(ET.tostring(tree.getroot(), encoding="unicode"))
    return out


def ik(model, data, q_seed, tip_xyz):
    """Position-only FK fit of the fixed-jaw tip midpoint, gripper pointing down (planning only)."""
    from scipy.optimize import least_squares
    tips = [model.geom(n).id for n in ("fixed_jaw_sph_tip2", "fixed_jaw_sph_tip3")]
    grip = model.body("gripper").id

    def residual(arm):
        data.qpos[:5] = arm
        mj.mj_kinematics(model, data)
        mj.mj_fwdPosition(model, data)
        down = data.xmat[grip].reshape(3, 3)[:, 2]
        return np.r_[(data.geom_xpos[tips].mean(0) - tip_xyz) * 100., (down[2] + 1.) * .1]
    fit = least_squares(residual, np.asarray(q_seed[:5]),
                        bounds=(model.jnt_range[:5, 0] + 1e-5, model.jnt_range[:5, 1] - 1e-5), max_nfev=300)
    return fit.x, float(np.linalg.norm(residual(fit.x)[:3]) / 100.)


def grasp_probe(w, model, data, ids, q0):
    """ONE scripted close+lift on the highest free part: engine probe only, never a demonstration.

    Slip uses so101.grasp_slip (original coupled.rs definition, unchanged strict 100 um gate),
    anchored at the first sample after the close settles, sampled every native tick.
    """
    from so101 import grasp_slip
    poses = np.asarray(w.poses())
    target = max(ids, key=lambda i: poses[i, 2])
    p = poses[target, :3]
    out = {"target_body_index": target, "record_kind": "ENGINE_PROBE_NOT_DEMONSTRATION",
           "scripted_engine_probe_not_demonstration": True}
    times, link4, body = [], [], []

    def run(goal, seconds, sample):
        w.control(goal.tolist())
        for _ in range(int(round(seconds / w.dt))):
            w.step(1)
            if sample:
                times.append(w.time)
                link4.append(w.arm_poses()[4])
                body.append(w.poses()[target])
    opened = q0.copy()
    opened[5] = model.jnt_range[5, 1] * .9
    above, err1 = ik(model, data, q0, p + [0, 0, .05])
    at, err2 = ik(model, data, above, p + [0, 0, .005])
    lift, err3 = ik(model, data, at, p + [0, 0, .065])
    out["ik_residual_m"] = [err1, err2, err3]
    if max(out["ik_residual_m"]) > .005:
        out.update(status="not_run_ik_unreachable", passed=False)
        return out
    run(np.r_[above, opened[5]], 1.5, False)
    run(np.r_[at, opened[5]], 1.5, False)
    closed = model.jnt_range[5, 0]
    run(np.r_[at, closed], 1.0, False)
    z0 = float(w.poses()[target][2])
    anchor = w.time
    run(np.r_[at, closed], .5, True)
    run(np.r_[lift, closed], 2.0, True)
    run(np.r_[lift, closed], 1.0, True)
    slip = grasp_slip.grasp_slip_m(times, link4, body, anchor_time_s=anchor)
    out["grade"] = grasp_slip.grade(float(w.poses()[target][2]) - z0, slip, float(w.arm_depth()))
    out.update(status="ran", anchor_time_s=anchor, samples=len(times), passed=out["grade"]["passed"])
    return out


def main(pile_dir, out_dir):
    pile_dir, out_dir = Path(pile_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    pile = json.loads((pile_dir / "pile.json").read_text())
    pieces = pile_dir.parent / "pieces"
    report = {"schema": "rust-arm-catalog-pile-ENGINE-PROBE-v1",
              "record_kind": "ENGINE_PROBE_NOT_DEMONSTRATION",
              "warning": "Scripted engine probe. Never a demonstration, trajectory, training or collection record.",
              "pile": str(pile_dir),
              "engine": {"version": legophys.__version__, "native_sha256": sha(Path(legophys._native.__file__).read_bytes()),
                         "note": "development engine, not collector's pinned engine"},
              "pile_offset_m": PILE_OFFSET.tolist(), "probe_only_not_demonstration": True}
    xml = arm_xml(out_dir / "arm.xml")
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden")):
        w, names, _, _ = load(xml, ASSETS, model.qpos0.copy())
        n_mj = len(w.poses())
        final = np.asarray(pile["final_poses_xyzwxyz"])
        ids = []
        for row, pose in zip(pile["plan"], final):
            text = (pieces / f"{row['part_id']}.json").read_bytes()
            assert sha(text) == row["manifest_sha256"]
            body_id = w.add_catalog_part(text.decode(), (pose[:3] + PILE_OFFSET).tolist(), pose[3:].tolist())
            ids.append(body_id - 1)  # internal body ID (table=0) -> poses() index
        if ids != list(range(n_mj, n_mj + len(final))):
            raise RuntimeError(f"unexpected catalog body order: {ids}")
        start = np.asarray(w.poses())
        q0 = np.asarray(w.joints())
        report["mapping"] = w.mapping()
        report["pile_body_index_range"] = [ids[0], ids[-1]]

        def pile_drift():
            p = np.asarray(w.poses())
            return float(np.abs(p[ids, :3] - start[ids, :3]).max())

        # Phase A: arm loaded, held at its initial joints for 2 s.
        w.control(q0.tolist())
        w.configure_settlement(1., max_motion_m=1e-4)
        w.step(round(2.0 / w.dt))  # 2.0 s of native time, derived from w.dt
        s = w.settlement(criterion="path")
        cont = w.current_contacts()
        report["dt_s"] = w.dt
        if not abs(w.time - 2.0) < w.dt:
            raise AssertionError(f"phase A ran {w.time} s, expected 2.0 s at dt={w.dt}")
        report["phase_a_hold"] = {"duration_s": w.time, "pile_drift_m": pile_drift(), "settled": bool(s["settled"]), "finite": bool(s["finite"]),
            "deepest_overlap_mm": max([-g for _, _, g in cont], default=0.) * 1e3,
            "arm_contacts": len(w.current_arm_contacts()), "passed": bool(s["settled"] and pile_drift() < 1e-4)}

        # Phase B: short saved no-contact motion (base yaw +/-0.3 rad, shoulder lift up) away from pile.
        motion = [q0 + np.array([.3, -.2, 0, 0, 0, 0]), q0 + np.array([-.3, -.2, 0, 0, 0, 0]), q0]
        tracking, contacts_seen = [], 0
        for target in motion:
            w.control(target.tolist())
            chunk = round(.1 / w.dt)
            assert abs(chunk * w.dt - .1) < 1e-12, "dt does not divide 0.1 s"
            for _ in range(15):  # 15 x 0.1 s = 1.5 s per target
                w.step(chunk)
                contacts_seen += len(w.current_arm_contacts())
            tracking.append(float(np.abs(np.asarray(w.joints()) - target).max()))
        report["phase_b_motion"] = {"targets_rad": [m.tolist() for m in motion], "final_tracking_error_rad": tracking,
            "arm_contact_samples": contacts_seen, "pile_drift_m": pile_drift(),
            "passed": bool(contacts_seen == 0 and max(tracking) < .02 and pile_drift() < 1e-4)}
        report["phase_c_grasp_slip_probe"] = grasp_probe(w, model, data, ids, q0)
    (out_dir / "ENGINE-PROBE-report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("phase_a_hold", "phase_b_motion", "phase_c_grasp_slip_probe")}, indent=1))
    return w, model, data, ids, report


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
