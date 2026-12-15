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


def main(pile_dir, out_dir):
    pile_dir, out_dir = Path(pile_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    pile = json.loads((pile_dir / "pile.json").read_text())
    pieces = pile_dir.parent / "pieces"
    report = {"schema": "rust-arm-catalog-pile-adapter-probe-v1", "pile": str(pile_dir),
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
        for row, pose in zip(pile["plan"], final):
            text = (pieces / f"{row['part_id']}.json").read_bytes()
            assert sha(text) == row["manifest_sha256"]
            w.add_catalog_part(text.decode(), (pose[:3] + PILE_OFFSET).tolist(), pose[3:].tolist())
        ids = list(range(n_mj, n_mj + len(final)))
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
        w.step(1000)
        s = w.settlement(criterion="path")
        cont = w.current_contacts()
        report["phase_a_hold"] = {"pile_drift_m": pile_drift(), "settled": bool(s["settled"]), "finite": bool(s["finite"]),
            "deepest_overlap_mm": max([-g for _, _, g in cont], default=0.) * 1e3,
            "arm_contacts": len(w.current_arm_contacts()), "passed": bool(s["settled"] and pile_drift() < 1e-4)}

        # Phase B: short saved no-contact motion (base yaw +/-0.3 rad, shoulder lift up) away from pile.
        motion = [q0 + np.array([.3, -.2, 0, 0, 0, 0]), q0 + np.array([-.3, -.2, 0, 0, 0, 0]), q0]
        tracking, contacts_seen = [], 0
        for target in motion:
            w.control(target.tolist())
            for _ in range(15):
                w.step(50)
                contacts_seen += len(w.current_arm_contacts())
            tracking.append(float(np.abs(np.asarray(w.joints()) - target).max()))
        report["phase_b_motion"] = {"targets_rad": [m.tolist() for m in motion], "final_tracking_error_rad": tracking,
            "arm_contact_samples": contacts_seen, "pile_drift_m": pile_drift(),
            "passed": bool(contacts_seen == 0 and max(tracking) < .02 and pile_drift() < 1e-4)}
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("phase_a_hold", "phase_b_motion")}, indent=1))
    return w, model, data, ids, report


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
