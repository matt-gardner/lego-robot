"""The coordinator's two checks of the look-first sets. usage: check_look.py [--apply]      one process, below 4 GB, no GPU
0. The lists are 21f1f7ff's final ones.
1. Share of grasps from or near home (the window begins 75 frames, 5 s, or more before the jaws close) among all windows of a step, before and after: corrections drawn by the trainer's own rule, ordinary windows in proportion to what each recording has (an estimate).
2. Starts from home where one piece is taught looking first and by an older grasp that turns 5 degrees or more before its piece is in view, with the roll taught. --apply takes the roll off these older ones (coordinator, Dec 27), at most 100."""
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np

W, DATA, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
from so101.sft_view import current
from so101.trajectory_data import load_trajectory

AWAY, TURN = 75, 5.
lines = lambda p: [line.split()[0] for line in p.read_text().splitlines() if line.strip()]
view = lambda s: json.loads((s / 'revisions' / current(s) / 'collection.json').read_text())
listed = lambda name: json.loads((W / name).read_text())
used = lambda: f'at most {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB'
ORDINARY, CORRECTIONS = 'blind-ordinary-look-first-20261227/ordinary.json', 'blind-round-4-B-look-first.json'
sets = dict(before=(DATA / 'sft-audited-20261226', DATA / 'corrections/round-4-B-without-faulty/sft', 'blind-real/ordinary.json', 'blind-of-g/corrections.json'),
            after=(DATA / 'ordinary-look-first-20261227/sft', DATA / 'corrections/round-4-B-look-first/sft', ORDINARY, CORRECTIONS))
o, c = view(sets['after'][0]), view(sets['after'][1])
new, fits = set(), True
for folder, report, sha in (('remake', o, '9d546ee2'), ('remake-corrections', c, '443fbcee')):
    use, gone = (set(lines(P / 'results/look-first' / folder / name)) for name in ('use-2.txt', 'replaced-2.txt'))
    there = use <= set(report['recordings'])
    got = hashlib.sha256(''.join(f"{rid} {report['recordings'][rid]['recording_sha256']}\n" for rid in sorted(use)).encode()).hexdigest() if there else 'missing'
    left = gone & set(report['recordings'])
    marked = {rid for rid, row in listed(ORDINARY if report is o else CORRECTIONS).items() if row.get('look_first')}
    fits &= got.startswith(sha) and not left and marked == use
    print(folder, len(use), 'final ones | sha', got[:8], got.startswith(sha), '| replaced ones still there', len(left), '| the no-roll list names the same ones', marked == use, flush=True)
    new |= use
print('LISTS FIT' if fits else 'LISTS DO NOT MATCH')

for name, (ordinary, corrections, turns, corrected_turns) in sets.items():
    a, closes = view(ordinary), {rid: row['closes'] for rid, row in listed(turns).items() if row['closes'] is not None}
    rid_of = {row['trajectory']: rid for rid, row in a['recordings'].items()}
    n = Counter()
    for key in a['train_segments']:
        spec = a['segments'][key]
        n['all'] += len(spec['offsets'])
        if (end := closes.get(rid_of[spec['trajectory']])) is not None:
            n['far'] += sum(end - spec['range'][0] - i >= AWAY for i in spec['offsets'])
    home = n['far'] / n['all']
    snap, closes = Snapshot(corrections), {rid: row['closes'] for rid, row in listed(corrected_turns).items() if row['closes'] is not None}
    windows, drawn = CorrectionWindows(snap, seed=61000, at_decision=.8, groups=2, closing=.5, turned=0, newest=.5), Counter()
    for _ in range(3000):
        for key in windows.draw(16):
            rid = snap.segments[snap.data[key][2]][0]['recording_id']
            grasp = windows.command[key] == 'grasp'
            drawn[grasp, grasp and rid in closes and closes[rid] - int(key.rsplit(':', 1)[1]) >= AWAY] += 1
    total = sum(drawn.values())
    share = drawn[True, True] / total
    print(f'{name:7} grasps from or near home: ordinary {home:.1%} of 32, corrections {share:.1%} of 16, together {(32 * home + 16 * share) / 48:.1%} of 48 | grasps among the corrections {(drawn[True, True] + drawn[True, False]) / total:.1%} |', used(), flush=True)
    del a, snap, windows
    gc.collect()

rows = {ORDINARY: listed(ORDINARY), CORRECTIONS: listed(CORRECTIONS)}
found = defaultdict(list)
for report, store, file in ((o, sets['after'][0], ORDINARY), (c, sets['after'][1], CORRECTIONS)):
    for rid, row in report['recordings'].items():
        about = rows[file].get(rid)
        if row['command'] != 'grasp' or about is None or about['closes'] is None or about['closes'] < AWAY:
            continue
        t = load_trajectory(store.parent / 'trajectories' / row['trajectory'])
        found[row['pile_sha256'], t.command['target_index']].append((file, rid, np.array(t['body_poses_xyz_wxyz'][0][..., :3]), np.array(t['joint_positions_rad'][0])))
pairs, wrong, unknown = 0, {}, set()
for group in found.values():
    for file, rid, bodies, joints in group:
        if rid in new:
            continue
        # The same start: every piece within 1 mm and every joint within half a degree.
        if not any(other in new and b.shape == bodies.shape and np.abs(b - bodies).max() < .001 and np.abs(j - joints).max() < np.radians(.5) for _, other, b, j in group):
            continue
        pairs += 1
        row = rows[file][rid]
        if row['blind']:
            continue
        if row['seen'] is None or row.get('done150') is None:
            unknown.add(rid)
        elif abs(row['done150']) >= TURN:
            wrong[rid] = file, row['done150']
print(sum(map(len, found.values())), 'grasps from or near home |', pairs, 'older ones with the start and piece of a look-first one |', len(wrong), f'of these teach the roll and turn {TURN:.0f} degrees or more before seeing |', len(unknown), 'of these never see the piece well |', used())
for rid, (_, turn) in sorted(wrong.items(), key=lambda item: -abs(item[1][1]))[:8]:
    print(f'   {turn:6.1f} degrees  {rid}')
(W / 'mixed-starts.json').write_text(json.dumps(dict(wrong=wrong, unknown=sorted(unknown))))
if '--apply' in sys.argv:
    if not fits or len(wrong) > 100:
        raise SystemExit('NOTHING CHANGED: ask the coordinator')
    for file, table in rows.items():
        for rid in [rid for rid, (its, _) in wrong.items() if its == file]:
            table[rid].update(blind=True, by='same start as a look-first grasp')
        part = W / f'{file}.part'
        part.write_text(json.dumps(table))
        part.replace(W / file)
    print('ROLL TAKEN OFF', len(wrong), 'older ones')
print('CHECKED')
