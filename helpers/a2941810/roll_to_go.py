"""Two questions of the coordinator (Dec 27) about the look-first sets, from files alone; one process.
1. In windows with the piece in view, 0.3 s or more before the jaws close: how much roll is still to go until they close? Per set; ordinary windows as they are (each counts once), corrections drawn by the trainer's rule. And: turned right within the next second already?
2. The final grasp of each look-first recording against the one it replaced (same piece, same lie): the same, the other way round, or another one?"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

W, DATA, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
from so101.sft_view import current
from so101.trajectory_data import load_trajectory

LINK, SOON = 4, 9  # The hand; 0.3 s in frames.
rng = np.random.default_rng(0)
view = lambda s: json.loads((s / 'revisions' / current(s) / 'collection.json').read_text())
listed = lambda name: json.loads((W / name).read_text())
roll = lambda t: np.degrees(np.array(t['joint_positions_rad'])[:, 4])


def shares(name, togo, soon, step):
    a, b = np.abs(np.array(togo)), np.abs(np.array(soon))
    print(f'{name:24} {len(a):6} windows in view | roll still to go: under 5 {np.mean(a < 5):.0%}, 5 to 15 {np.mean((a >= 5) & (a <= 15)):.0%}, over 15 {np.mean(a > 15):.0%}, over 90 {np.mean(a > 90):.0%} | {step}, of these under 5 degrees {np.mean(a < 5) * float(step.split("%")[0]):.1f}%', flush=True)


for name, store, turns in (('ordinary, best model', DATA / 'sft-audited-20261226', 'blind-of-g/ordinary.json'), ('ordinary, combined', DATA / 'ordinary-look-first-20261227/sft', 'blind-ordinary-look-first-20261227/ordinary.json'),
                          ('ordinary, N2', DATA / 'ordinary-look-first-and-stay-20261227/sft', 'blind-ordinary-look-first-and-stay-20261227/ordinary.json')):
    r, about = view(store), listed(turns)
    folder = DATA / 'trajectories' if store.name.startswith('sft-') else store.parent / 'trajectories'
    rid_of = {row['trajectory']: rid for rid, row in r['recordings'].items()}
    keys, every, seen_windows, togo, soon = [], 0, 0, [], []
    for key in r['train_segments']:
        spec = r['segments'][key]
        every += len(spec['offsets'])
        a = about.get(rid_of[spec['trajectory']])
        if a and a['closes'] is not None and a['seen'] is not None:
            frames = [f for i in spec['offsets'] if a['seen'] <= (f := spec['range'][0] + i) <= a['closes'] - SOON]
            seen_windows += len(frames)
            keys.append((spec['trajectory'], a['closes'], frames))
    for i in rng.permutation(len(keys))[:900]:
        trajectory, closes, frames = keys[i]
        q = roll(load_trajectory(folder / trajectory))
        togo += (q[closes] - q[frames]).tolist()
        soon += (q[np.minimum(np.array(frames, int) + 30, closes)] - q[frames]).tolist()
    shares(name, togo, soon, f'{100 * seen_windows / every:.1f}% of all ordinary windows')

for name, folder, turns in (('corrections, best model', 'round-4-B', 'blind-of-g/corrections.json'), ('corrections, cleaned', 'round-4-B-without-faulty', 'blind-of-g/corrections.json'), ('corrections, combined', 'round-4-B-look-first', 'blind-round-4-B-look-first.json'), ('corrections, N2', 'round-4-B-look-first-one-side', 'blind-ordinary-look-first-and-stay-20261227/corrections.json')):
    store, about = DATA / 'corrections' / folder / 'sft', listed(turns)
    snap, known, togo, soon, every = Snapshot(store), {}, [], [], 0
    windows = CorrectionWindows(snap, seed=61000, at_decision=.8, groups=2, closing=.5, turned=0, newest=.5)
    for _ in range(300):
        for key in windows.draw(16):
            every += 1
            rid, frame = snap.segments[snap.data[key][2]][0]['recording_id'], int(key.rsplit(':', 1)[1])
            a = about.get(rid)
            if windows.command[key] != 'grasp' or not a or a['seen'] is None or a['closes'] is None or not a['seen'] <= frame <= a['closes'] - SOON:
                continue
            if rid not in known:
                known[rid] = roll(load_trajectory(store.parent / 'trajectories' / snap.view.report['recordings'][rid]['trajectory']))
            q = known[rid]
            togo.append(q[a['closes']] - q[frame])
            soon.append(q[min(frame + 30, a['closes'])] - q[frame])
    shares(name, togo, soon, f'{100 * len(togo) / every:.1f}% of all drawn corrections')
    del snap, windows

for part, old_store, new_folder, old_list, new_list in (('ordinary', None, DATA / 'ordinary-look-first-20261227/trajectories', 'blind-of-g/ordinary.json', 'blind-ordinary-look-first-20261227/ordinary.json'),
                                                       ('corrections', DATA / 'corrections/round-4-B/trajectories', DATA / 'corrections/round-4-B-look-first/trajectories', 'blind-of-g/corrections.json', 'blind-round-4-B-look-first.json')):
    use = json.loads((P / 'results/look-first' / ('remake' if old_store is None else 'remake-corrections') / 'use-2.json').read_text())
    old_rows = view(DATA / 'sft-audited-20261226' if old_store is None else DATA / 'corrections/round-4-B/sft')['recordings']
    before, after = listed(old_list), listed(new_list)
    kinds, apart, farther, n = Counter(), [], 0, 0
    names = sorted(rid for rid in use if rid in after and use[rid]['old_id'] in old_rows and before[use[rid]['old_id']]['closes'] is not None)
    for i in rng.permutation(len(names))[:600]:
        rid = names[i]
        a, b = use[rid], before[use[rid]['old_id']]
        new, old = load_trajectory(new_folder / a['trajectory']), load_trajectory((old_store or DATA / 'trajectories') / old_rows[a['old_id']]['trajectory'])
        x, y = np.array(new['arm_poses_xyz_wxyz'][after[rid]['closes']][LINK]), np.array(old['arm_poses_xyz_wxyz'][b['closes']][LINK])
        turn = np.degrees((Rotation.from_quat(np.roll(x[3:], -1)).inv() * Rotation.from_quat(np.roll(y[3:], -1))).magnitude())
        kinds['same, under 20 degrees' if turn < 20 else 'other way round, over 160' if turn > 160 else 'about a quarter turn, 70 to 110' if 70 <= turn <= 110 else 'another'] += 1
        apart.append(np.linalg.norm(x[:3] - y[:3]) * 1e3)
        q = roll(new)
        farther += abs(q[after[rid]['closes']] - q[after[rid]['seen']]) > 90
        n += 1
    print(f'{part}: {n} pairs of look-first and replaced grasp |', {k: f'{v / n:.0%}' for k, v in kinds.most_common()}, f'| hand apart, median {np.median(apart):.0f} mm | look-first ones that turn over 90 degrees after seeing: {farther / n:.0%}', flush=True)
