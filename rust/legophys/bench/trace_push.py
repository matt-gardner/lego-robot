"""trace_push.py ENGINE NAME OUT [K=V ...]: replay a push and keep, per tick, the joints, the target's pose and what every
neighbour did to it (normal and friction force, N)."""
import sys
sys.path.insert(0, '/workspace/lego-contact/scripts')
import numpy as np
import check_pushes as c
from pathlib import Path
folder, name, out = sys.argv[1:4]
settings = dict(x.split('=', 1) for x in sys.argv[4:])
rec_mod = c.use(Path(folder).resolve(), settings)
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
t = load_trajectory(c.HOME / 'data/trajectories' / name)
arm = planner.Arm(str(c.HOME / 'data/robot' / f"robot-{t.doc['robot_sha256']}.json"))
scene = planner.Scene(t.pile.part_bytes, np.asarray(t['body_poses_xyz_wxyz'][0]), t.static_boxes)
target = t.command['target_index']
demo = rec_mod.Demonstration(arm, scene, 'push', target, dict(goal=t.command['goal_xy']), saved=True)
rec, before = demo.recorder, None
rows, seen, hands = [], [], []
for phase, request in zip(t['tick_phase'], t['requested_joint_targets_rad'], strict=True):
    if before is None and phase == 'approach': before = demo.centre()
    rec.phase, rec.request = str(phase), np.asarray(request, float)
    rec.tick()
    f = np.zeros((4, 6))  # jaw 4, jaw 5, table, pieces: normal xyz, friction xyz
    for kind, body, impulse, normal in rec._contacts()[0]:
        k = {4: 0, 5: 1}.get(body, 3) if kind == 'arm' else 2 if kind == 'static' else 3
        f[k, :3] += np.asarray(normal) / .002
        f[k, 3:] += (np.asarray(impulse) - normal) / .002
    rows.append(np.r_[f.ravel()])
    seen.append(demo.world.poses()); hands.append(demo.world.arm_poses())
good, report = demo.push_result(before)
print(name, good, report)
np.savez(out, phase=t['tick_phase'], force=np.array(rows).reshape(-1, 4, 6), q=np.array(rec.q), request=t['requested_joint_targets_rad'], poses=np.array(seen), hands=np.array(hands),
         target=target, first=before, goal=t.command['goal_xy'])
