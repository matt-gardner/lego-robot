"""Does the policy get the same input in a rollout as in training? Place and push starts. CPU only, no pictures.

At the start of a late attempt (no sideways shift) the rollout's state is the recording's. So what the policy saw there is compared
with what the training loader's own code makes from the recording at that frame: goal and piece box, joints, last targets.
At all later decisions the box is made again from the saved motion. The camera pose enters every box.
"""
import json, os, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as N
import numpy as np
sys.path.insert(0, '/Users/matt/lego-robot-rl-main/src')
import mitsuba as mi
mi.set_variant('scalar_rgb')
from so101 import wrist_renderer as R
from so101.control_model.live_amodal import LiveAmodal
from so101.trajectory_data import load_trajectory, policy_rows
P, ROOT = Path('/Users/matt/data/dockyard/lego-planner-takeover'), Path(os.environ['LEGO_ROOT'])
norm = json.loads((ROOT / 'outputs/grasp-rl-1/training/weights-25/metadata.json').read_text())['normalization']
with np.load(R.PROFILES / 'dense_arm_visual_v1.npz', allow_pickle=False) as z: rig = json.loads(z['meta'].item())
rig['camera'] = {k: np.asarray(v, float) if k in ('pos', 'rot') else v for k, v in rig['camera'].items()}
library, worst, engines = R.PartLibrary(), defaultdict(lambda: defaultdict(list)), defaultdict(int)


def scene(t, bodies, links):
    c = t.command
    return N(library=library, parts=t.parts, target_index=c['target_index'], phrase=c['phrase'], goal=np.asarray([*c['goal_xy'], -.003]), _rig=rig, _bodies=bodies, _links=links)


for d in ('attempts-2', 'attempts-3'):
    for line in open(P / d / 'attempts.jsonl'):
        r = json.loads(line)
        if r['command'] not in ('place', 'push'): continue
        t = load_trajectory(ROOT / 'data/trajectories' / r['trajectory']); seen = np.load(P / d / 'decisions' / f"{r['attempt']}.npz"); m = np.load(P / d / 'motion' / f"{r['attempt']}.npz")
        def boxes(s, frame, n):
            """Largest difference over both boxes, by role."""
            both = dict(zip(('object', 'destination'), LiveAmodal(s).sights(s, frame)))
            roles = [str(x) for x in seen['roles'][n]]; k = roles.index('destination')
            return dict(goal=float(np.abs(np.array(both['destination']) - seen['entity_box'][n][k]).max()), piece=float(np.abs(np.array(both['object']) - seen['entity_box'][n][1 - k]).max()))
        live = scene(t, m['body_poses_xyz_wxyz'], m['arm_poses_xyz_wxyz'])
        for n in range(len(seen['time_s'])):
            f = int(np.abs(m['time_s'] - seen['time_s'][n]).argmin())
            for k, v in boxes(live, f, n).items(): worst['later, from the saved motion'][k].append(v)
        if r['beside_mm']: continue
        f = int(np.abs(t['time_s'] - seen['time_s'][0]).argmin()); own = str(t.doc['engine'].get('version')) == '0.6.23'; engines[own] += 1
        found = boxes(scene(t, t['body_poses_xyz_wxyz'], t['arm_poses_xyz_wxyz']), f, 0)
        rows = policy_rows(t, f - 3, f + 1); arr = lambda key: np.array([x[key] for x in rows], np.float32)
        found['joints'] = float(np.abs((arr('state') - np.float32(norm['state_mean'])) / np.float32(norm['state_std']) - seen['history_state'][0]).max())
        found['last targets'] = float(np.abs((arr('previous_applied') - np.float32(norm['action_mean'])) / np.float32(norm['action_std']) - seen['history_action'][0]).max())
        for k, v in found.items(): worst['start, recorded in this engine' if own else 'start, recorded in an older engine'][k].append(v)
print(dict(engines))
for name, rows in worst.items():
    for k, v in rows.items(): print(f'{name:36} {k:13} n {len(v):5} median {np.median(v):.2e} largest {max(v):.2e}')
