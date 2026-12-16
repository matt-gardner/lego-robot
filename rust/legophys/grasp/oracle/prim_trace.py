"""prim pick trace: brick speed/pos and arm contacts per few ticks in a window."""
import json, os, sys
import numpy as np
import legophys
t0, t1, every = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
root = "/workspace/wt-ft-suite3/outputs/solid_brick_v1/after-100"
robot = "/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml"
w = legophys.World.primitive_3001()
step = 0
for ev in json.load(open(os.path.join(root, "drops.json")))["events"]:
    target = round(500 * ev["simulation_time_s"]); w.step(target - step); step = target
    w.add_event(json.dumps(ev["placements"]))
w.step(1300)
w.start_pick(robot, accessible=True, paired=True)
tgt, _ = w.pick_state(); p0 = np.array(w.poses()[tgt - 1][:3])
w.step(t0)
for k in range(t0, t1, every):
    w.step(every)
    P = np.array(w.poses()[tgt - 1][:3]); V = np.array(w.velocities()[tgt - 1])
    print(f"tick {k+every} brick d_mm {np.round((P-p0)*1e3,3).tolist()} v_mm_s {np.round(V[:3]*1e3,1).tolist()} w {np.round(V[3:],2).tolist()} arm {[(a,b,round(d*1e6,1)) for a,b,d in w.current_arm_contacts()][:6]} q5 {w.joints()[5]:.4f} dq {np.round(w.joint_velocities(),3).tolist()}", flush=True)
