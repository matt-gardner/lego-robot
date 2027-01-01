"""How soon does closing begin in what the run really learned from, when the hand is already at its grasp? CPU only.
Ordinary windows from windows.jsonl; corrections drawn again with the run's seed and checked against the counts it logged at every step."""
from collections import Counter, defaultdict
from functools import lru_cache
import json, os, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory
D, O = Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_ROOT']) / 'outputs/entity-sft-corrections-1/training'
log = json.loads((O / 'sft_training.json').read_text()); steps = [s for s in log['steps'] if s['step'] > 11363]
snap = Snapshot(D / 'corrections/round-1/sft'); draw = CorrectionWindows(snap, 61000, .5, 2); drawn, agree, first_bad = [], 0, None
for s in steps:
    keys = draw.draw(16); got = Counter(f'{draw.command[k]}, {draw.where[k]}' for k in keys); same = dict(got) == {k: v for k, v in s['corrections_moments'].items() if k != 'groups'}; agree += same
    if not same and first_bad is None: first_bad = (s['step'], dict(got), s['corrections_moments'])
    drawn += keys
print('steps', len(steps), 'with the logged counts', agree, 'first that differs', first_bad)
from so101.sft_view import SftView
main = SftView(D / 'sft/revisions' / json.loads((O / 'windows.jsonl').open().readline())['revision']); names = {i: r['trajectory'] for i, r in main.report['recordings'].items()}


@lru_cache(2000)
def facts(folder):
    t = load_trajectory(folder); robot = robot_of(t); p = t['tick_phase']; q, ticks = np.array(t['joint_positions_rad']), np.array(t.observation_ticks)  # At camera frames; older recordings have no more.
    starts = [i for i in range(1, len(p)) if p[i] == 'close' and p[i - 1] != 'close']
    c = (t.doc.get('correction') or {}).get('decision_tick', 0); starts = [i for i in starts if i >= c]
    if not starts: return None
    centre = robot.hand(q[int(np.abs(ticks - starts[0]).argmin())]); return starts[0], centre, robot, q, p, ticks, np.degrees(np.asarray(t['requested_joint_targets_rad'])[:, 5])


def look(folder, frame):
    f = facts(str(folder))
    if f is None: return None
    close, centre, robot, q, p, ticks, jaw = f; k = int(ticks[frame]); return dict(to_close=(close - k) * .002, far=float(np.linalg.norm(robot.hand(q[min(frame, len(q) - 1)]) - centre) * 1e3), phase=str(p[min(k, len(p) - 1)]), jaw=float(jaw[min(k, len(jaw) - 1)]), jaw_at_close=float(jaw[close]))


kinds = defaultdict(list); missing = 0
for line in (O / 'windows.jsonl').open():
    for key, rec, command, *_ in json.loads(line)['windows']:
        if command not in ('grasp', 'place'): continue
        if rec not in names: missing += 1; continue
        if (x := look(D / 'trajectories' / names[rec], int(key.rsplit(':', 1)[1]))): kinds['ordinary ' + command].append(x)
for key in drawn:
    if draw.command[key] not in ('grasp', 'place'): continue
    rid = snap.segments[snap.data[key][2]][0]['recording_id']; x = look(D / 'corrections/round-1/trajectories' / snap.view.report['recordings'][rid]['trajectory'], int(key.rsplit(':', 1)[1]))
    if x: x['where'] = draw.where[key]; kinds['corrections ' + draw.command[key]].append(x)
print('ordinary windows whose recording is not in the view', missing)
for kind, own in kinds.items():
    near = [x for x in own if x['far'] <= 20 and 0 <= x['to_close']]; closing = [x for x in own if -1.3 <= x['to_close'] < 0]
    s = np.array([x['to_close'] for x in near])
    print(f"{kind:18} {len(own):6} windows drawn | hand within 20 mm, not closed yet: {len(near)} ({len(near) / len(own):.0%}); closing begins within 0.1/0.2/0.5/1.0 s: {'/'.join(f'{(s <= u).mean():.0%}' for u in (.1, .2, .5, 1.))}, median {np.median(s) if len(s) else float('nan'):.2f} s | already closing or lifting within 1.3 s: {len(closing)} ({len(closing) / len(own):.0%})", '| moments', dict(Counter(x.get('where') for x in own)) if 'corr' in kind else '')
    for lo, hi in ((0, 5), (5, 10), (10, 20)):
        z = np.array([x['to_close'] for x in near if lo <= x['far'] < hi])
        if len(z): print(f"      {lo:2}-{hi} mm: {len(z):5}, within 0.2/0.5/1.0 s {'/'.join(f'{(z <= u).mean():.0%}' for u in (.2, .5, 1.))}, median {np.median(z):.2f}")
