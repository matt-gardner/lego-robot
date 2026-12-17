"""Set the jaw sliding friction coefficient in a legophys robot file (MJCF default classes "collision_gripper" and
"collision_gripper_mesh", first `friction` value; torsion/rolling values untouched).

    python rust/legophys/robot/apply_gripper_friction.py BASE.json OUT.json MU

legophys reads the collision_gripper class value for the gripper links (fixed jaw 4, moving jaw 5) via
Arm::contact_friction; MuJoCo reads the same classes (priority 1, so the jaw value governs jaw-part pairs).
Menagerie ships mu = 1 with no documented measurement; the SO-101 jaws are bare printed PLA against ABS bricks
(literature roughly 0.3-0.5). Use this for the coordinator's 0.35 / 0.5 / 1.0 sensitivity sweep.
"""
import hashlib, json, re, sys
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


def apply(base: Path, out: Path, mu: float):
    assert mu >= 0.
    raw = base.read_bytes()
    doc = json.loads(raw)
    x = doc["mjcf_source"]
    n = 0
    for cls in ("collision_gripper", "collision_gripper_mesh"):
        m = re.search(rf'<default class="{cls}">\s*<geom[^>]*?friction="([^"]*)"', x)
        assert m, f"no {cls} friction"
        vals = m.group(1).split()
        new = " ".join([repr(float(mu))] + vals[1:])
        x = x[:m.start(1)] + new + x[m.end(1):]
        n += 1
    doc["mjcf_source"] = x
    doc["provenance"]["gripper_friction"] = {"base_robot_file_sha256": sha(raw), "mu": mu,
                                             "tool": "robot/apply_gripper_friction.py", "classes_edited": n,
                                             "replaced": "Menagerie collision_gripper friction 1 (undocumented)"}
    blob = json.dumps(doc, allow_nan=False, indent=1, sort_keys=True).encode()
    out.write_bytes(blob)
    Path(str(out) + ".sha256").write_text(f"{sha(blob)}  {out.name}\n")
    return sha(blob)


if __name__ == "__main__":
    print("sha256", apply(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])))
