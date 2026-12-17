"""Re-bake a captured fixture onto a new robot file whose change is collision-only (e.g. jaw hulls).

    python rebake_fixture_robot.py FIXTURE.json OLD_ROBOT.json NEW_ROBOT.json [OUT.json]

A grasp_capture.py fixture embeds compiled = {"xml": robot["mjcf_source"], "description": json.dumps(robot["description"])}
exactly as robot_file.load passes them to World.from_compiled. When the new robot file differs only in
description.links collision leaves (kinematics, inertials, mjcf_source unchanged - asserted), the IK goals, parts and
schedule of the capture are unchanged, so replacing the embedded description is byte-identical to recapturing with
the new file. Used for captures whose harness no longer emits the same schedule format (push_pile.py now ramps the
goal per tick; the ramp fixture is derived from the step-goal capture).
"""
import hashlib, json, re, sys
from pathlib import Path

ACT_ONLY = "--actuator-only" in sys.argv
MU_ONLY = "--gripper-friction-only" in sys.argv
argv = [a for a in sys.argv[1:] if a not in ("--actuator-only", "--gripper-friction-only")]
fx_path, old_path, new_path = map(Path, argv[:3])
out = Path(argv[3]) if len(argv) > 3 else fx_path
fx = json.loads(fx_path.read_text())
old, new = json.loads(old_path.read_text()), json.loads(new_path.read_text())
c = fx["compiled"]
do, dn = old["description"], new["description"]
if not (ACT_ONLY or MU_ONLY):
    assert c["description"] == json.dumps(old["description"], allow_nan=False), "fixture was not captured from OLD_ROBOT"
if MU_ONLY:
    # --gripper-friction-only (robot/apply_gripper_friction.py): mjcf_source may differ ONLY in the first `friction`
    # value of the collision_gripper / collision_gripper_mesh default classes. Same commands, different jaw mu.
    strip = lambda x: re.sub(r'(<default class="collision_gripper(?:_mesh)?">\s*<geom[^>]*?friction=")[^ "]*', r'\1MU', x)
    assert c["xml"] == old["mjcf_source"], "fixture xml is not OLD_ROBOT's"
    assert strip(old["mjcf_source"]) == strip(new["mjcf_source"]), "mjcf_source differs outside the gripper friction"
    assert do == dn, "description differs: not a friction-only change"
    c["xml"] = new["mjcf_source"]
    reason = "gripper friction: " + json.dumps(new.get("provenance", {}).get("gripper_friction", {}).get("mu"))
elif ACT_ONLY:
    # --actuator-only (robot/apply_servo_params.py): mjcf_source may differ ONLY in the sts3215 default class and the
    # <custom> servo numerics. Only the fixture's xml is replaced (its description, whatever robot file it came from,
    # is kept). The fixture's commands (IK goals, schedule) are replayed as-is on the new servo: re-baking = "same
    # commands, corrected actuator", not a recapture.
    strip = lambda x: re.sub(r'\s*forcerange="[^"]*"', '', re.sub(r'\s*<custom>.*?</custom>', '', re.sub(r'<default class="sts3215">.*?</default>', 'STS', x, flags=re.S), flags=re.S)).split()
    assert c["xml"] == old["mjcf_source"], "fixture xml is not OLD_ROBOT's"
    assert strip(old["mjcf_source"]) == strip(new["mjcf_source"]), "mjcf_source differs outside the servo class/custom"
    assert do == dn, "description differs: not an actuator-only change"
    c["xml"] = new["mjcf_source"]
    reason = "servo parameters: " + json.dumps(new.get("provenance", {}).get("servo_params", {}).get("params", {}))
else:
    assert c["xml"] == old["mjcf_source"] == new["mjcf_source"], "mjcf_source differs: not a collision-only change"
    assert {k: v for k, v in do.items() if k != "links"} == {k: v for k, v in dn.items() if k != "links"}, "non-collision change"
    reason = new.get("provenance", {}).get("jaw_hulls", {}).get("justification", "")[:300]
    c["description"] = json.dumps(dn, allow_nan=False)
fx["source"] = dict(fx.get("source") or {}, rebaked_robot={
    "tool": "rebake_fixture_robot.py", "old_robot_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
    "new_robot_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
    "reason": reason})
out.write_text(json.dumps(fx))
print("rebaked", out)
