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
world = World(parts)
step = 0
for event in json.loads(Path("drops.json").read_text())["events"]:
    target = round(500 * event["simulation_time_s"])
    world.step(target - step)
    step = target
    world.add_event(json.dumps(event["placements"]))
assert len(world.poses()) == 100 and world.contacts()
copy = World.restore(world.save())
assert world.step(200) == copy.step(200)
assert world.poses() == copy.poses() and world.contacts() == copy.contacts()
print("100-body continuation matched")
if len(sys.argv) > 1:
    world.step(1300)
    initial_z = world.poses()[84][2]
    world.start_pick(sys.argv[1])
    world.step(1000)
    assert len(world.arm_poses()) == 6 and world.arm_contacts()
    copy = World.restore(world.save())
    world.step(800)
    copy.step(800)
    assert world.arm_poses() == copy.arm_poses() and world.poses() == copy.poses()
    assert world.arm_contacts() == copy.arm_contacts()
    assert world.poses()[84][2] - initial_z >= 0.060
    print("coupled arm continuation matched")
