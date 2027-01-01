"""Was the no-roll rule really active in the windows the combined run used? Ordinary: windows.jsonl names every window used. Corrections: the trainer's draw replayed and compared with the moments it logged at every step.
The flag is computed as the trainer does (rolling_native_loader: the window's source_frame < the frame listed under its recording_id), with the lists the run was given. Independent of the lists: is the piece's place in the picture at that frame, from the recording's arm and piece poses?
usage: roll_replay.py RUN"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from so101.control_model.blind_grasps import first_good_frames
from so101.control_model.rolling_resident import Snapshot
from so101.control_model.seen_command import FOCAL, HEIGHT, WIDTH, camera_frame
from so101.control_model.seen_scene import wrist_rig
from so101.corrections import CorrectionWindows
from so101.trajectory_data import load_trajectory

T = ROOT / 'outputs' / sys.argv[1] / 'training'
log = json.loads((T / 'sft_training.json').read_text())
config, rig = log['run_config'], wrist_rig()
first = first_good_frames(config['blind_grasps'])
argv = json.loads((T.parent / 'prepared.json').read_text())['argv']
last = lambda flag: argv[len(argv) - 1 - argv[::-1].index(flag) + 1]
ordinary, corrections = Path(last('--collection')), Path(last('--corrections'))
lists = {}
for file in config['blind_grasps']:
    lists.update(json.loads(Path(file).read_text()))


def in_picture(t):
    """Per frame: does the middle of the told piece's body lie inside the wrist picture?"""
    links, bodies = np.array(t['arm_poses_xyz_wxyz']), np.array(t['body_poses_xyz_wxyz'])[:, t.command['target_index'], :3]
    found = np.zeros(len(links), bool)
    for i in range(len(links)):
        origin, axes = camera_frame(links[i, rig['link']], rig)
        x, y, z = (bodies[i] - origin) @ axes
        found[i] = z > .001 and abs(x / z * FOCAL) < WIDTH / 2 and abs(y / z * FOCAL) < HEIGHT / 2
    return found


def report(title, used, where):
    counts, view, late = defaultdict(Counter), {}, defaultdict(list)
    for rid, frame in used:
        if rid not in view:
            t = load_trajectory(where[rid])
            view[rid] = in_picture(t), np.degrees(np.array(t['joint_positions_rad'])[:, 4])
        shown, roll = view[rid]
        row = lists[rid]
        kind = 'look first' if row.get('look_first') else 'old, listed' if row['blind'] else 'old, not listed'
        taught, there = not frame < first.get(rid, 0), bool(shown[min(frame, len(shown) - 1)])
        ahead = abs(roll[min(frame + 50, len(roll) - 1)] - roll[frame])
        counts[kind]['taught' if taught else 'no roll', 'in picture' if there else 'not in picture'] += 1
        if taught and not there:
            late[kind].append(ahead)
    print(title, len(used), 'grasp windows of', len(view), 'recordings')
    for kind, c in sorted(counts.items()):
        print(f'   {kind:16}', {' / '.join(k): v for k, v in sorted(c.items())}, '| roll taught, piece not in picture: turn within the window, 5 degrees or more:', sum(a >= 5 for a in late[kind]))
    gaps = defaultdict(list)
    for rid, (shown, _) in view.items():
        if rid in first and shown.any() and first[rid] < 100000:
            gaps['look first' if lists[rid].get('look_first') else 'old, listed'].append(first[rid] - int(np.argmax(shown[15:])) - 15)
    for kind, g in gaps.items():
        print(f'   {kind:16} listed frame minus first frame in the picture: 5, 25, 50, 75, 95 of 100', np.percentile(g, [5, 25, 50, 75, 95]).round(0).tolist())


rows = json.loads((ordinary / 'collection.json').read_text())['recordings']
used, off = [], 0
for line in map(json.loads, open(T / 'windows.jsonl')):
    for key, rid, command, _, *shifted in line['windows']:
        off += bool(shifted)
        if command == 'grasp':
            used.append((rid, int(key.rsplit(':', 1)[1])))
root = ordinary.parents[1].parent / 'trajectories'
report('ORDINARY', used, {rid: (root if root.is_dir() and not ordinary.parents[1].name.startswith('sft-') else ROOT / 'data/trajectories') / rows[rid]['trajectory'] for rid, _ in used})

value = lambda flag, kind: kind(last(flag))
snap = Snapshot(corrections)
windows = CorrectionWindows(snap, value('--seed', int), value('--corrections-at-decision', float), value('--corrections-groups', int), value('--corrections-closing', float), value('--corrections-turned', int), value('--corrections-newest', float))
used, alike = [], 0
steps = [s for s in log['steps'] if s['step'] > json.loads((T.parent / 'parent-receipt.json').read_text())['step']]
for step in steps:
    keys = windows.draw(16)
    drawn = Counter(f'{windows.command[key]}, {windows.where[key]}' for key in keys)
    alike += drawn == Counter({k: v for k, v in step['corrections_moments'].items() if k not in ('groups', 'turned')})
    used += [(snap.segments[snap.data[key][2]][0]['recording_id'], int(key.rsplit(':', 1)[1])) for key in keys if windows.command[key] == 'grasp']
print('replayed corrections: the moments fit the log in', alike, 'of', len(steps), 'steps')
names = snap.view.report['recordings']
report('CORRECTIONS', used, {rid: corrections.parent / 'trajectories' / names[rid]['trajectory'] for rid, _ in used})
