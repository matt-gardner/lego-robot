"""Starts for attempts-6 and later, in blocks that are each complete. Training piles only; no recording that was started from before; as many different piles as there are.

Per 100: 50 grasps (25 from rest, 25 from 1 to 3 s before the hand closes; those whose hand must still turn a lot come first), 25 places, 15 pushes, 10 views, a part of them late.
usage: dagger_starts.py OUTPREFIX FIRST_BLOCK BLOCKS      CPU only; writes OUTPREFIX<n>/starts.json; every place has a spare start."""
from collections import Counter, defaultdict, deque
import json
import os
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
from so101.demo_recorder import DT
from so101.off_path import robot_of
from so101.policy_trial import start_tick
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import load_trajectory

prefix, first_block, blocks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
data, P = Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER'])
report = SftView(data / 'sft/revisions' / current(data / 'sft')).report
upcoming = upcoming_piles(data / 'sft')
held = {report['segments'][k]['trajectory'] for k in report['validation_segments']}
blocked = {r['pile_sha256'] for r in report['reserved_entries']} | {r['pile_sha256'] for r in report['recordings'].values() if r['trajectory'] in held} | set(report.get('validation_piles', {}).values()) | set(upcoming.values())
names = {n.split('/')[0] for n in held} | set(report.get('validation_piles', {})) | set(upcoming)
# Everything that was ever used to judge weights stays out as well, by the name of its pile.
judged = set()
for f in (W / 'wide-starts.json', W / 'fair.json', W / 'drift-validation.json'):
    judged |= {part for r in json.loads(f.read_text()) for part in str(r.get('trajectory', '')).split('/') if part.startswith('pile_')} | {r['pile'] for r in json.loads(f.read_text()) if r.get('pile')}
for f in P.glob('*EVALUATION-ONLY*/attempts.jsonl'):
    judged |= {r['pile'] for r in map(json.loads, open(f)) if r.get('pile')}
judged |= {f.name for g in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*') for f in P.glob(f'{g}/trajectories/pile_*')}
judged |= {json.loads(l)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for l in open(f)}
used, often = set(), Counter()
again = [*W.glob('rollouts-*/starts.json'), *W.glob('rollouts-*/starts-first.json'), *P.glob('attempts*/starts.json')]
if os.environ.get('OTHER_WEIGHTS'):  # From block 14 on: a recording may be started from again when only weights before step 670 had it; blocks 6 and later are all of step 670.
    again = [f for f in again if f.parent.name.startswith('rollouts-d') or f.parent.name.startswith('attempts-') and int(f.parent.name.split('-')[1]) >= 6]
for f in again:
    used |= {r['trajectory'] for r in json.loads(f.read_text())}
for f in P.glob('attempts*/attempts.jsonl'):
    for r in map(json.loads, open(f)):
        if r.get('trajectory'):
            if f in {g.parent / 'attempts.jsonl' for g in again}:
                used.add(r['trajectory'])
            often[r['trajectory'].split('/')[0]] += 1
rng, by = np.random.default_rng(20261225 + first_block), defaultdict(list)
for f in P.glob('attempts*/attempts.jsonl'):  # The first attempts name their start only.
    where = {r['name']: r['trajectory'] for r in json.loads((f.parent / 'starts.json').read_text())} if (f.parent / 'starts.json').exists() else {}
    for r in map(json.loads, open(f)):
        if not r.get('trajectory') and r['attempt'] in where:
            often[where[r['attempt']].split('/')[0]] += 1
small, engine = {}, 0
for r in report['recordings'].values():
    pile = r['trajectory'].split('/')[0]
    if r['trajectory'] not in held and r['pile_sha256'] not in blocked and pile not in names and pile not in judged and r['trajectory'] not in used:
        doc = json.loads((data / 'trajectories' / r['trajectory'] / 'trajectory.json').read_text())
        if pile not in small:
            small[pile] = len(load_trajectory(data / 'trajectories' / r['trajectory']).parts) < 40
        if not (doc.get('engine') or {}).get('settings'):
            engine += 1
        elif small[pile]:
            by[r['command']].append(r['trajectory'])
print('not usable: from an older engine', engine, 'recordings; 40 pieces or more', sum(not s for s in small.values()), 'piles')
print('piles kept out by the view', len(names), 'by having judged weights, beyond these', len(judged - names), '| started from before', len(used), 'recordings', flush=True)
print('eligible unused recordings (piles, piles without any attempt so far):', {c: (len(v), len({n.split('/')[0] for n in v}), len({n.split('/')[0] for n in v if not often[n.split('/')[0]]})) for c, v in sorted(by.items())}, flush=True)

robots = {}


def turn_left(t, tick):
    """Degrees the jaws still turn in the recording from here until they begin to close; half a turn grips the same."""
    robot = robots.setdefault(t.doc['robot_sha256'], None) or robot_of(t)
    robots[t.doc['robot_sha256']] = robot
    q, phases = t['tick_joint_positions_rad'], t['tick_phase']
    close = int(np.flatnonzero(phases == 'close')[0])
    way = lambda q: np.degrees(np.arctan2(*[robot.frames(q)[4][1][i, 0] for i in (1, 0)]))
    return float(abs((way(q[close]) - way(q[tick]) + 90) % 180 - 90)) if close > tick else 0.


def start(name, kind):
    t = load_trajectory(data / 'trajectories' / name)
    if len(t.parts) >= 40 or not (t.doc.get('engine') or {}).get('settings'):
        return None
    phases, ticks = t['tick_phase'], t.observation_ticks
    first, last = int(ticks[np.searchsorted(ticks, round(.5 / DT) + 1)]), len(phases) - 1
    if kind == 'whole':
        tick = first
    elif kind == 'close':
        if 'close' not in phases:
            return None
        tick = int(ticks[np.searchsorted(ticks, max(np.flatnonzero(phases == 'close')[0] - rng.uniform(1., 3.) / DT, 0))])
        if tick < first:
            return None
    else:
        tick = int(ticks[np.searchsorted(ticks, rng.uniform(first + 1. / DT, max(first + 1.2 / DT, first + .7 * (last - first))))])
    begin = tick
    while begin and phases[begin - 1] == phases[tick]:
        begin -= 1
    found = dict(phase=str(phases[tick]), offset_s=round((tick - begin) * DT, 4), occurrence=sum(1 for k in range(begin) if phases[k] == phases[tick] and (k == 0 or phases[k - 1] != phases[k])))
    try:
        if start_tick(t, **found) != tick:
            return None
    except ValueError:
        return None
    return dict(command=t.command['phrase'], kind='whole' if kind == 'whole' else 'late', phase=found['phase'], start_s=tick * DT, recording_left_s=(last - tick) * DT, beside_mm=0, trajectory=name,
                recording_id=t.doc['recording_id'], late=found, pieces=len(t.parts), target=t.command['target_index'], turn_left_deg=round(turn_left(t, tick), 1) if t.command['phrase'] == 'grasp' else None)


PLAN = [('grasp', 'whole')] * 25 + [('grasp', 'close')] * 25 + [('place', 'whole')] * 10 + [('place', 'mid')] * 15 + [('push', 'whole')] * 8 + [('push', 'mid')] * 7 + [('view', 'whole')] * 5 + [('view', 'mid')] * 5
queue = {c: deque(v[i] for i in rng.permutation(len(v))) for c, v in ((c, sorted(v)) for c, v in by.items())}
total, refused = Counter(often), Counter()


def pick(command, kind, taken, wants_turn):
    """The next good start, on a pile this block does not have, least used so far. For two grasps in three one whose hand must turn 30 degrees or more."""
    own, looked, best = queue[command], 0, None
    ranked = sorted((n for n in own if n.split('/')[0] not in taken), key=lambda n: total[n.split('/')[0]])[:200]
    for name in ranked:
        row = start(name, kind)
        if row is None:
            refused[command, kind] += 1
            own.remove(name)
            continue
        looked += 1
        if not wants_turn or row['turn_left_deg'] >= 30:
            best = row
            break
        best = best if best and best['turn_left_deg'] >= row['turn_left_deg'] else row
        if looked >= 12:
            break
    if best:
        own.remove(best['trajectory'])
        taken.add(best['trajectory'].split('/')[0])
        total[best['trajectory'].split('/')[0]] += 1
    return best


for block in range(first_block, first_block + blocks):
    order, taken, rows, spares = rng.permutation(len(PLAN)), set(), [], []
    for i, j in enumerate(order):
        command, kind = PLAN[j]
        place = 100 * ((block - 6) % 10) + i  # The player reads exactly three digits. Names repeat every ten blocks; each block has its own folder.
        for letter, into in (('a', rows), ('b', spares)):
            if row := pick(command, kind, taken, command == 'grasp' and j % 3 != 0):
                into.append(dict(name=f'd{place:03}{letter}', place=place, **row))
    out = Path(f'{prefix}{block}')
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'attempts.jsonl').exists(), 'this block has begun'
    leak = {r['trajectory'].split('/')[0] for r in rows + spares} & (names | judged)
    assert not leak, leak
    (out / 'starts.json').write_text(json.dumps(rows + spares, indent=1))
    turns = [r['turn_left_deg'] for r in rows if r['command'] == 'grasp']
    print('block', block, len(rows), 'starts and', len(spares), 'spares on', len(taken), 'piles;', dict(Counter(f"{r['command']} {r['kind']}" for r in rows)), '| grasps with 30+ degrees to turn', sum(t >= 30 for t in turns), 'of', len(turns), '| piles never used before', sum(often[r['trajectory'].split('/')[0]] == 0 for r in rows), flush=True)
print('unusable', {f'{c} {k}': n for (c, k), n in refused.items()})
