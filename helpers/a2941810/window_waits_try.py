"""Which lessons show an open hand at the grasp place, and how soon the planner closes from there? Drawn as rl-sft-2 / lessons-1 draw, and as turn-mix-7 did. CPU only, no pictures.
"At the place": the hand within NEAR mm of where it is when the jaws next begin to close in the same recording. Then how long until that: within the 15 rows carried out (0.5 s), within the 50 rows of the window (1.67 s), or later.
Weighted by what a window counts in the loss: weight of its part / windows of the part. usage: window_waits.py SET [NEAR=15]"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import time

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np
import torch

import quick
import rl_mix
from so101.control_model.rolling_resident import RollingResident, Snapshot
from so101.corrections import CorrectionWindows
from so101.off_path import robot_of
from so101.trajectory_data import decode_actions, encode_joints, load_trajectory

torch.set_num_threads(2)
SET, NEAR = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 15.
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
known = {}


def closings(t):
    """[(tick at which the closing begins, hand there)] of a recording: in each phase 'close', the order .1 rad narrower than at its beginning."""
    phase, asked = np.asarray(t['tick_phase']).astype(str), np.asarray(t['requested_joint_targets_rad'])
    q = np.asarray(t['tick_joint_positions_rad']) if 'tick_joint_positions_rad' in t else np.stack([np.interp(np.arange(len(asked) + 1), np.asarray(t.observation_ticks), joint) for joint in np.asarray(t['joint_positions_rad']).T], 1)  # Older recordings keep the joints at the camera frames only.
    robot, found = robot_of(t), []
    inside = np.flatnonzero(phase == 'close')
    for part in np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1) if len(inside) else []:
        jaw = asked[part, 5]
        shut = np.flatnonzero(jaw < np.maximum.accumulate(jaw) - .1)
        if len(shut):
            found.append((int(part[shut[0]]), robot.hand(q[part[shut[0]]])))
    return found, robot, q


def look(path, tick, source, weight, task):
    """One window as a row, or None if no closing follows in its recording."""
    if path not in known:
        t = load_trajectory(path)
        known[path] = (*closings(t), t.doc['control_dt_s'])
    shuts, robot, q, dt = known[path]
    after = [(k, hand) for k, hand in shuts if k > tick]
    if not after:
        return dict(source=source, weight=weight, task=task, near=False, wait=None)
    k, hand = after[0]
    return dict(source=source, weight=weight, task=task, near=bool(np.linalg.norm(robot.hand(q[tick]) - hand) * 1e3 < NEAR), wait=(k - tick) * dt)


def lines(rows, title):
    whole = sum(r['weight'] for r in rows)
    print('\n==', title, len(rows), 'windows; shares of the whole loss weight')
    print(f"  {'source':44} {'weight':>7} | open and at the place {'':>7} | closes in 0.5 s | in 1.67 s | later | mean wait s")
    by = defaultdict(list)
    for r in rows:
        by[r['source']].append(r)
        by['ALL'].append(r)
        by['ALL ' + r['task']].append(r)
    for source, own in sorted(by.items(), key=lambda x: (x[0].startswith('ALL'), x[0])):
        near = [r for r in own if r['near']]
        w = sum(r['weight'] for r in near)
        part = lambda low, high: sum(r['weight'] for r in near if low <= r['wait'] < high) / w if w else float('nan')
        print(f"  {source:44} {sum(r['weight'] for r in own) / whole:7.1%} | {w / whole:7.2%} ({len(near):5}) | {part(0, .5):7.0%} | {part(.5, 1.67):7.0%} | {part(1.67, 99):7.0%} | {np.average([r['wait'] for r in near], weights=[r['weight'] for r in near]) if near else float('nan'):.2f} | later as a share of all {part(1.67, 99) * w / whole if w else 0:.2%}")


store = ROOT / f'data/corrections/{SET}/sft'
s = Snapshot(store)
report = s.view.report
stats = report['normalization']
state_mean, state_std, action_mean, action_std = (np.asarray(stats[k], float) for k in ('state_mean', 'state_std', 'action_mean', 'action_std'))
path_of = lambda snap, rid: snap.view.trajectory(snap.view.report['recordings'][rid]['trajectory']).folder
paths = {}


def folder(snap, rid):
    if (id(snap), rid) not in paths:
        paths[id(snap), rid] = Path(path_of(snap, rid))
    return paths[id(snap), rid]


def of_key(snap, key, source, weight):
    _, task, segment, offset, _ = snap.data[key]
    md, rows = snap.segments[segment]
    return look(folder(snap, md['recording_id']), int(rows[offset]['tick']), source, weight, task)


# 1. The live corrections of rl-sft-2 and lessons-1.
windows, live, moments = CorrectionWindows(s, 2, .5, 2, None, 0, .7, None, None), [], []
for _ in range(6):
    for key in windows.draw(32):
        rid = s.segments[s.data[key][2]][0]['recording_id']
        own = report['corrections'][rid]
        name = str(own.get('newest') or 'older')
        row = of_key(s, key, f'corrections {name}', .8 / 32)
        live.append(row)
        moments.append(dict(row, source=f"{name} {own.get('moment') or '-'}"))
say('live corrections drawn')
# 2. Ordinary recordings, as the stream gives them.
main = Snapshot(ROOT / 'data' / os.environ.get('ORDINARY_SET', 'sft-audited-20261226'))
stream, ordinary = RollingResident(main, None, capacity=48, produce=lambda snap, key: key, lanes=1), []
for step in range(6):
    for key, _ in stream.take():
        ordinary.append(of_key(main, key, 'ordinary', 1. / 32))
    stream.commit(step + 1)
say('ordinary drawn')
# 3. The turned scenes and single windows, the same pool in both runs.
folders = {f.name: f for f in (ROOT / 'data/corrections').glob('*/trajectories/*/traj_*')}
folders.update({f.name: f for f in (ROOT / 'data/trajectories').glob('*/traj_*') if f.name not in folders})
say(len(folders), 'folders')
mix, turned, missing = rl_mix.Mix(stats, 2, 0), [], Counter()
for _ in range(6):
    some, _ = mix.choose()
    for r in some:
        name = r['id'].split('/')[-1]
        if name not in folders:
            missing['turned'] += 1
            continue
        tick = r['tick'] if r.get('tick') is not None else load_trajectory(folders[name]).doc['correction']['decision_tick']  # A scene begins at the decision.
        turned.append(look(folders[name], int(tick), 'turned ' + ('single ' + r['group'][2:] if r['group'][0] == 'N' else 'scene'), .5 / len(some), 'grasp'))
say('turned drawn, without a folder', dict(missing))


def tick_by_state(path, sample):
    """The camera frame whose joints are the sample's last state."""
    t = load_trajectory(path)
    states = np.asarray(encode_joints(np.asarray(t['joint_positions_rad']), t.joint_limits), float)
    off = np.abs(states - (np.asarray(sample['history_state'])[-1] * state_std + state_mean)).max(1)
    i = int(off.argmin())
    return int(t.observation_ticks[i]) if off[i] < .05 else None


# 4. turn-mix-7's fresh corrections: 10 a step, waiting grasp windows left out as there.
fresh, measure = [], quick.Quick()
every = [x for file in ('fresh-5b.pt', 'fresh-6.pt', 'fresh-7.pt', 'fresh-sink.pt', 'fresh-early7.pt', 'fresh-8.pt') for x in torch.load(W / file, weights_only=False)]
lasts = np.array([np.asarray(x['sample']['history_action'])[-1] * action_std + action_mean for x in every])
plans = np.stack([decode_actions(np.asarray(x['sample']['actions'], np.float32)[..., :6], last.astype(np.float32), stats) for x, last in zip(every, lasts)])
does = quick.kind(*measure(quick.radians(plans), quick.radians(lasts)))
for x, d in zip(every, does):
    if d == 'waits' and x['sample']['task'] == 'grasp':
        missing['fresh, waits, left out as there'] += 1
        continue
    path = folders.get(x['folder'])
    tick = path and tick_by_state(path, x['sample'])
    if tick is None:
        missing['fresh'] += 1
        continue
    fresh.append(look(path, tick, 'fresh corrections', 1., x['sample']['task']))
for r in fresh:
    r['weight'] = .3 * 120 / len(fresh)  # As many as 120 steps have.
say('fresh', len(fresh), dict(missing))
# 5. turn-mix-7's stored corrections, found again by their state among the older corrections.
at = defaultdict(list)
for rid, own in list(report['corrections'].items())[:300]:
    if str(own.get('newest') or '').startswith('rl1') or report['recordings'][rid]['command'] not in ('grasp', 'place'):
        continue
    t = s.view.trajectory(report['recordings'][rid]['trajectory'])
    states = np.asarray(encode_joints(np.asarray(t['joint_positions_rad']), t.joint_limits), float)
    for i, tick in enumerate(np.asarray(t.observation_ticks)):
        at[tuple(np.round(states[i], 1))].append((rid, int(tick), states[i].astype(np.float32)))
say('states of older corrections', sum(map(len, at.values())))
stored, leave = [], json.loads((W / 'leave-out-stored.json').read_text())
for file in sorted((W / 'mix-windows').glob('[0-9]*.pt'))[:6]:
    for part, b in torch.load(file, weights_only=False).items():
        if part == 'ordinary':
            continue
        for i, task in enumerate(b['task']):
            if i in leave.get(file.name, {}).get(part, ()):
                continue
            if task not in ('grasp', 'place'):
                stored.append(dict(source='stored corrections', weight=1., task=task, near=False, wait=None))
                continue
            state = b['history_state'][i, -1].numpy() * state_std + state_mean
            near = [x for key in {tuple(np.round(state + d, 1)) for d in (0, -.03, .03)} for x in at.get(key, ()) if np.abs(x[2] - state).max() < .01]
            if not near:
                missing['stored ' + task] += 1
                continue
            stored.append(look(folder(s, near[0][0]), near[0][1], 'stored corrections', 1., task))
for r in stored:
    r['weight'] = .5 * 120 / len(stored)
say('stored', len(stored), dict(missing))
push = [dict(source='push scenes', weight=.3 / 8, task='push', near=False, wait=None) for _ in range(120 * 8)]
lines(ordinary + live + turned + push, f'rl-sft-2 / lessons-1 ({SET})')
lines(ordinary + stored + fresh + turned + push, 'turn-mix-7')
lines(moments, 'the live corrections alone, by set and moment')
