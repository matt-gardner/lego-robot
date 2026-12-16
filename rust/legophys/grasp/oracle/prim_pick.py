"""arm_pick_primitive_after100 standalone: prints lift/slip/depth and pick_state over time."""
import json, os, sys
import legophys
root = "/workspace/wt-ft-suite3/outputs/solid_brick_v1/after-100"
if not os.path.isdir(root):
    root = "/mnt/dockyard/lego-robot-data/outputs/solid_brick_v1/after-100"
robot = "/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml"
w = legophys.World.primitive_3001()
step = 0
for ev in json.load(open(os.path.join(root, "drops.json")))["events"]:
    target = round(500 * ev["simulation_time_s"]); w.step(target - step); step = target
    w.add_event(json.dumps(ev["placements"]))
w.step(1300)
w.start_pick(robot, accessible=True, paired=True)
tgt, _ = w.pick_state(); z0 = w.poses()[tgt - 1][2]
for k in range(50):
    w.step(100)
    if k % 5 == 4 or k < 3:
        print(f"tick {(k+1)*100} lift_mm {(w.poses()[tgt-1][2]-z0)*1e3:.2f} slip_mm {w.pick_state()[1]*1e3:.3f} depth_mm {w.arm_depth()*1e3:.4f} contacts {len(w.current_arm_contacts())}", flush=True)
