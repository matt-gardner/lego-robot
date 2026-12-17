"""Re-bake a captured fixture onto a new robot file whose change is collision-only (e.g. jaw hulls).

    python rebake_fixture_robot.py FIXTURE.json OLD_ROBOT.json NEW_ROBOT.json [OUT.json]

A grasp_capture.py fixture embeds compiled = {"xml": robot["mjcf_source"], "description": json.dumps(robot["description"])}
exactly as robot_file.load passes them to World.from_compiled. When the new robot file differs only in
description.links collision leaves (kinematics, inertials, mjcf_source unchanged - asserted), the IK goals, parts and
schedule of the capture are unchanged, so replacing the embedded description is byte-identical to recapturing with
the new file. Used for captures whose harness no longer emits the same schedule format (push_pile.py now ramps the
goal per tick; the ramp fixture is derived from the step-goal capture).
"""
import hashlib, json, sys
from pathlib import Path

fx_path, old_path, new_path = map(Path, sys.argv[1:4])
out = Path(sys.argv[4]) if len(sys.argv) > 4 else fx_path
fx = json.loads(fx_path.read_text())
old, new = json.loads(old_path.read_text()), json.loads(new_path.read_text())
c = fx["compiled"]
assert c["xml"] == old["mjcf_source"] == new["mjcf_source"], "mjcf_source differs: not a collision-only change"
assert c["description"] == json.dumps(old["description"], allow_nan=False), "fixture was not captured from OLD_ROBOT"
do, dn = old["description"], new["description"]
assert {k: v for k, v in do.items() if k != "links"} == {k: v for k, v in dn.items() if k != "links"}, "non-collision change"
c["description"] = json.dumps(dn, allow_nan=False)
fx["source"] = dict(fx.get("source") or {}, rebaked_robot={
    "tool": "rebake_fixture_robot.py", "old_robot_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
    "new_robot_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
    "reason": new.get("provenance", {}).get("jaw_hulls", {}).get("justification", "")[:300]})
out.write_text(json.dumps(fx))
print("rebaked", out)
