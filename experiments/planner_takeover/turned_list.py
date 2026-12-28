"""The states of which recordings exist that differ ONLY by how the told piece lies. usage: turned_list.py DATA CORRECTIONS_DIR OUT.json

One line per recording that is there and whole: set, split (by the pile: validation piles only in sets EVALUATION-ONLY-*), pile, target, scene (same = same moment, arm and history), angle_deg (how far the piece was turned about the vertical), folder, decision_tick,
turn_50 and turn_close (what the planner's answer orders the wrist roll to do in 50 rows of 30 Hz, and until its jaws begin to close, degrees), closes_s, moving (the arm at the decision).
pixels: of the piece in the 320x240 picture at the decision, asked for ONE lie of a scene, in all validation scenes and in 500 training scenes drawn by chance; null: not asked.
Scenes with a single lie are left out.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import place_error
import numpy as np

import other_targets
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

SETS = ['grasp-turned-piece-20261226', 'grasp-turned-near-20261226', 'grasp-turned-wide-20261226', 'grasp-turned-wide-stay-20261226', 'grasp-mirror-near-20261226', 'grasp-mirror-far-20261226', 'grasp-from-rest-near-20261226', 'grasp-from-rest-far-20261226',
        'grasp-from-rest-crowded-20261226', 'EVALUATION-ONLY-grasp-turned-piece-20261225', 'EVALUATION-ONLY-grasp-mirror-20261226', 'EVALUATION-ONLY-grasp-from-rest-20261226']


def main():
    data, root = Path(sys.argv[1]), Path(sys.argv[2])
    place_error.begin(data)
    names, hashes = other_targets.reserved_piles(data)
    scenes, wrong = defaultdict(list), Counter()
    for name in SETS:
        for path in sorted((root / name / 'trajectories').glob('*/*/trajectory.json')):
            doc = json.loads(path.read_text())
            entry = doc['correction']
            if not entry.get('turned') or not (path.parent / 'motion.npz').exists() or not doc['success']:
                wrong[name, 'not whole'] += 1
                continue
            held = doc['pile_id'] in names or doc['pile_sha256'] in hashes
            if held != name.startswith('EVALUATION'):
                wrong[name, 'pile of the other kind'] += 1
                continue
            with np.load(path.parent / 'motion.npz') as motion:
                told, phases, joints = motion['requested_joint_targets_rad'], motion['tick_phase'], motion['tick_joint_positions_rad']
            begin = entry['decision_tick']
            shut = np.flatnonzero(phases[begin:] == 'close')
            if not len(shut):
                wrong[name, 'never closes'] += 1
                continue
            close, now = begin + int(shut[0]), float(joints[begin][4])
            scenes[name, entry['turned']['id']].append(dict(set=name, split='validation' if held else 'training', pile=doc['pile_id'], target=doc['command']['target_index'], scene=entry['turned']['id'], angle_deg=entry['turned']['angle_deg'], lie=entry['turned'].get('lie'), recording=doc['recording_id'], folder=str(path.parent), decision_tick=begin,
                                                             turn_50=round(float(np.degrees(told[min(close, begin + round(50 / 30 / .002)), 4] - now)), 1), turn_close=round(float(np.degrees(told[close, 4] - now)), 1), closes_s=round((close - begin) * .002, 2), moving=bool(np.abs(joints[begin] - joints[max(0, begin - 50)]).max() > .002), pixels=None))
    single = [key for key, rows in scenes.items() if len({row['angle_deg'] for row in rows}) < 2]
    for key in single:
        del scenes[key]
    train = [key for key in scenes if not key[0].startswith('EVALUATION')]
    asked = [key for key in scenes if key[0].startswith('EVALUATION')] + [train[k] for k in np.random.default_rng(0).permutation(len(train))[:500]]
    for key in asked:
        row = scenes[key][0]
        recording = load_trajectory(Path(row['folder']), piles=data / 'piles', robots=data / 'robot')
        k = int(np.searchsorted(recording.observation_ticks, row['decision_tick'], side='right')) - 1
        poses = recording['body_poses_xyz_wxyz'][k].astype(float)
        row['pixels'] = int(planner.WristViewAside(place_error.ARM, planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes)).each_pixels([(recording['tick_joint_positions_rad'][row['decision_tick']].astype(float), poses)], row['target'])[0]) // 4
    rows = [row for some in scenes.values() for row in some]
    Path(sys.argv[3]).write_text(json.dumps(rows, indent=0))
    print('left out', dict(wrong), 'scenes with one lie', len(single))
    for name in SETS:
        some = [rows for key, rows in scenes.items() if key[0] == name]
        flat = [row for rows in some for row in rows]
        seen = [row['pixels'] for row in flat if row['pixels'] is not None]
        spread = [max(row['turn_close'] for row in rows) - min(row['turn_close'] for row in rows) for rows in some]
        print(f"{name}: {len(some)} scenes, {len(flat)} recordings, {len({row['pile'] for row in flat})} piles; lies per scene {dict(sorted(Counter(len(rows) for rows in some).items()))}; the answers' turns within a scene apart by {np.percentile(spread, [25, 50, 75]).round(0) if spread else '-'}; in view (150 pixels) {sum(p >= 150 for p in seen)} of {len(seen)} asked")


if __name__ == '__main__':
    main()
