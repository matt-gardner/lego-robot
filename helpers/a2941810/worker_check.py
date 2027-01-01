"""Does the simulator's worker see and decide what the tests did? One saved try of a test, decision by decision, through play_worker.Player. usage: worker_check.py TEST-FOLDER ATTEMPT"""
import json, sys
from types import SimpleNamespace
import numpy as np
import play_worker as w
folder, name = sys.argv[1:3]
row = next(r for r in map(json.loads, open(f'{folder}/attempts.jsonl')) if r['attempt'] == name)
d, m = (np.load(f'{folder}/{part}/{name}.npz', allow_pickle=True) for part in ('decisions', 'motion'))
player = w.Player(w.BEST)
from so101.control_model.seen_command import Errors
from so101.rollout_policy import known_by_now
info = dict(recording=row['trajectory'], command=row['command'], target=row['target'], goal=row['goal'])
world, t = player.world(info), m['time_s']
applied = lambda i: m['applied_joint_targets_rad'][max(0, round(t[i] / .002) - 1)] if i else np.full(6, np.nan)
last = -1
for k, at in enumerate(d['time_s']):
    i = int(np.abs(t - at).argmin()); past = range(last + 1, i + 1); last = i
    a = dict(joints=m['joint_positions_rad'][i - 3:i + 1], previous_applied=np.array([applied(j) for j in range(i - 3, i + 1)]), arm_poses=m['arm_poses_xyz_wxyz'][i:i + 1], body_poses=m['body_poses_xyz_wxyz'][i:i + 1],
             since_joints=m['joint_positions_rad'][past], since_applied=np.array([applied(j) for j in past]), since_arm=m['arm_poses_xyz_wxyz'][past], since_piece=m['body_poses_xyz_wxyz'][past, row['target']])
    seed = int(d['seed'][k])
    belief = known_by_now(player.beliefs, SimpleNamespace(name='x'), a, world.view.limits, Errors())
    s = world.look(round(float(t[i]) * 30), seed, a['joints'], a['previous_applied'], a['arm_poses'], a['body_poses'], belief, 'x')
    chunk, _ = player.policy.decide([s], [seed]); plan = player.policy.targets(chunk[0], a['previous_applied'][-1], world.view.limits)
    other, _ = player.policy.decide([s], [12345]); plan2 = player.policy.targets(other[0], a['previous_applied'][-1], world.view.limits)
    print(k, round(float(at), 2), 'time off', round(float(t[i] - at), 4), 'applied off', np.abs(a['previous_applied'][-1] - d['applied_before_rad'][k]).max().round(5), 'picture', np.abs(np.asarray(s['images']).astype(int) - d['images'][k]).mean().round(3),
          'box', np.abs(np.asarray(s['entity_box']) - d['entity_box'][k])[np.asarray(s['entity_mask'])].max().round(4), 'history', max(np.abs(np.asarray(s[h]) - d[h][k]).max() for h in ('history_state', 'history_action')).round(4),
          'plan deg', np.degrees(np.abs(plan - d['plan_rad'][k][:16])).max().round(2), '| with another seed', np.degrees(np.abs(plan2 - d['plan_rad'][k][:16])).max().round(2), flush=True)
