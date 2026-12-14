"""Run from outputs/solid_brick_v1/after-100 with the extension on PYTHONPATH."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

from legophys import World

parts = []
for mesh in ElementTree.parse("model.xml").findall("asset/mesh"):
    if mesh.get("name").startswith("solid"):
        vertices = iter(map(float, mesh.get("vertex").split()))
        parts.append(list(zip(vertices, vertices, vertices, strict=True)))
assert len(parts) == 61
primitive = "--primitives" in sys.argv
world = World.primitive_3001() if primitive else World(parts)
step = 0
for event in json.loads(Path("drops.json").read_text())["events"]:
    target = round(500 * event["simulation_time_s"])
    world.step(target - step)
    step = target
    world.add_event(json.dumps(event["placements"]))
assert len(world.poses()) == 100 and world.contacts()
copy = World.restore(world.save())
assert copy.tick == world.tick and copy.dt == world.dt
assert copy.velocities() == world.velocities()
assert world.step(200) == copy.step(200)
assert world.poses() == copy.poses() and world.contacts() == copy.contacts()
print("100-body continuation matched")
paths = [s for s in sys.argv[1:] if s != "--primitives"]
if paths:
    world.step(1300)
    world.start_pick(paths[0], accessible=primitive, paired=primitive)
    target, _ = world.pick_state()
    initial_z = world.poses()[target - 1][2]
    world.step(1000)
    assert len(world.arm_poses()) == 6 and world.arm_contacts()
    snapshot = world.save()
    copy = World.restore(snapshot)
    assert copy.joints() == world.joints() and copy.joint_velocities() == world.joint_velocities()
    assert copy.velocities() == world.velocities() and copy.arm_velocities() == world.arm_velocities()
    assert copy.jaw_loads(target) == world.jaw_loads(target)
    assert copy.current_contacts() == world.current_contacts()
    assert copy.current_arm_contacts() == world.current_arm_contacts()
    assert copy.current_self_contacts() == world.current_self_contacts()
    assert snapshot == world.save()  # Read-only queries preserve original caches.
    world.step(800)
    copy.step(800)
    assert world.arm_poses() == copy.arm_poses() and world.poses() == copy.poses()
    assert world.arm_contacts() == copy.arm_contacts()
    assert world.pick_state() == copy.pick_state()
    if primitive:
        world.step(3200)
    lift = world.poses()[target - 1][2] - initial_z
    slip = world.pick_state()[1]
    print(f"target {target}: lift {lift*1000:.5f} slip {slip*1000:.5f} mm")
    assert lift >= 0.060 and slip < 0.0001 and world.arm_depth() < 0.00005
    print("coupled arm continuation matched")
