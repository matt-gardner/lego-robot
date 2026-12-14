"""Test self-collision filtering and static obstacles on temporary scene copies."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from mjcf_scene import load


def vec(values):
    return " ".join(map(str, values))


def check(trace_path):
    trace = json.loads(trace_path.read_text())
    root = trace_path.parents[2]
    assets = root.parents[1] / "assets/robot-model/assets"
    source = root / "families" / Path(trace["entry"]["root"]).name / "model.xml"
    q = trace["rows"][0]["pre_qpos"]
    baseline, _, _, _ = load(source, assets, q)
    frames = baseline.arm_poses()
    baseline.step(1)
    assert not baseline.self_contacts()
    with TemporaryDirectory() as temp:
        path = Path(temp) / "model.xml"
        for mode in ("colliding", "excluded", "masked"):
            tree = ET.parse(source)
            for i, name in ((0, "shoulder"), (4, "gripper")):
                frame = frames[i]
                rotation = np.empty(9)
                mj.mju_quat2Mat(rotation, np.asarray(frame[3:]))
                center = np.array([0.4, 0.25, 0.2 + (0.0099 if i else 0.)])
                local = rotation.reshape(3, 3).T @ (center - frame[:3])
                ET.SubElement(tree.find(f".//body[@name='{name}']"), "geom",
                              type="sphere", pos=vec(local), size=".005",
                              contype="4" if mode == "masked" and i else "2",
                              conaffinity="3" if mode != "masked" or not i else "5")
            if mode == "excluded":
                ET.SubElement(ET.SubElement(tree.getroot(), "contact"), "exclude",
                              body1="gripper", body2="shoulder")
            tree.write(path)
            world, _, _, _ = load(path, assets, q)
            before = world.save()
            current = world.current_self_contacts()
            assert world.save() == before
            assert bool(current) == (mode == "colliding")
            world.step(1)
            if mode == "colliding":
                assert any(a == 4 and b == 0 and gap < 0 for a, b, gap in world.self_contacts())
                assert world.joints() != baseline.joints()
            else:
                assert not world.self_contacts() and world.joints() == baseline.joints()
        tree = ET.parse(source)
        # Put a static box through the middle of a free part, not the table.
        ET.SubElement(tree.find("worldbody"), "geom", name="test_wall",
                      pos=vec(q[6:9]), type="box", size=".001 .025 .03")
        tree.write(path)
        world, _, _, _ = load(path, assets, q)
        assert not world.contacts()  # Fresh query works before any cached solve.
        assert min(gap for _, _, gap in world.current_contacts()) < -0.0001
        assert world.step(1) > 0.0001
        assert world.poses()[0] != baseline.poses()[0]
    print("Self-contact response, excludes, bitmasks and static wall passed")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
