"""replay_recording.py ENGINE NAME OUT.npz [K=V ...]: replay a push or grasp in an engine build and measure its outcome.

Prints one JSON line. OUT holds, per tick, the joints, the target's pose and, for a push, the force of the table on the
target (normal xyz, friction xyz, N). ``JITTER=N`` in the environment adds a constant offset of 1e-7 rad to the requests:
what that alone changes is chance, not an effect of a setting.
"""
import json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
import check_pushes as c

folder, name, out = sys.argv[1:4]
recorder = c.use(Path(folder).resolve(), dict(x.split('=', 1) for x in sys.argv[4:]))
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

t = load_trajectory(c.HOME / 'data/trajectories' / name)
command, target, jitter = t.command['phrase'], t.command['target_index'], os.environ.get('JITTER')
shift = np.zeros(6) if jitter is None else np.random.default_rng(int(jitter)).normal(size=6) * c.SIZE
arm = planner.Arm(str(c.HOME / 'data/robot' / f"robot-{t.doc['robot_sha256']}.json"))
scene = planner.Scene(t.pile.part_bytes, np.asarray(t['body_poses_xyz_wxyz'][0]), t.static_boxes)
demo = recorder.Demonstration(arm, scene, command, target, dict(goal=t.command.get('goal_xy')), saved=True)
rec, before, forces, poses = demo.recorder, None, [], []
first = dict(grasp=('hold', demo.in_hand), push=('approach', demo.centre))[command]
for phase, request in zip(t['tick_phase'], t['requested_joint_targets_rad'], strict=True):
    if before is None and phase == first[0]:
        before = first[1]()
    rec.phase, rec.request = str(phase), np.asarray(request, float) + shift
    rec.tick()
    f = np.zeros(6)
    if command == 'push':
        for kind, _, impulse, normal in rec._contacts()[0]:
            if kind == 'static':
                f += np.r_[normal, np.asarray(impulse) - normal] / recorder.DT
    forces.append(f); poses.append(demo.world.poses()[target])
good, report = getattr(demo, f'{command}_result')(before)
if command == 'grasp' and good:  # Held 2 s longer with the same request: a piece both jaws grip must not move in the hand.
    start, seconds = demo.in_hand(), len(rec.step_seconds)
    for _ in range(1000):
        rec.tick()
    report['later_slip_mm'] = np.linalg.norm(demo.in_hand() - start) * 1e3
    del rec.step_seconds[seconds:]
np.savez(out, phase=t['tick_phase'], table=np.array(forces), pose=np.array(poses), q=np.array(rec.q), centre=demo.centre(), first=before)
print(json.dumps(dict(name=name, command=command, settings=sys.argv[4:], jitter=jitter, recorded=t.doc['success'], success=bool(good), seconds=float(np.sum(rec.step_seconds)),
                      ticks=len(poses), **{k: round(float(v), 4) for k, v in report.items()})))
