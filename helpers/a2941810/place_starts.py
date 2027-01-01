"""Places on TRAINING piles for the model's own attempts, whose endings the planner then corrects. Starts nothing. Never a score.
usage: place_starts.py OUT.json      50 with the piece in hand (start of the carrying), 30 on the way down to the grasp, 20 whole. One of a pile, half on 40 pieces or more; order mixed."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W, DATA, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np

from so101.policy_trial import start_tick
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import load_trajectory

store, rng = DATA / 'sft-audited-20261226', np.random.default_rng(20261228)
main = SftView(store / 'revisions' / current(store))
held = {main.report['segments'][k]['trajectory'] for k in main.report['validation_segments']}
coming = upcoming_piles(DATA / 'sft')
names = {n.split('/')[0] for n in held} | set(main.report['validation_piles']) | set(coming)
shas = {r['pile_sha256'] for r in main.report['reserved_entries']} | {r['pile_sha256'] for r in main.report['recordings'].values() if r['trajectory'] in held} | set(main.report['validation_piles'].values()) | set(coming.values())
judged = {json.loads(line)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for line in open(f)}
for pattern in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*', 'corrections/*/*EVALUATION-ONLY*', 'other-commands/*/*EVALUATION-ONLY*'):
    for part in ('trajectories', 'data/trajectories'):
        judged |= {f.name for f in P.glob(f'{pattern}/{part}/pile_*')}
judged |= {row['trajectory'].split('/')[0] for row in json.loads((P / 'other-commands/EVALUATION-ONLY-test-29-piles/TEST.json').read_text())}
found, size = [], {}
for rid, row in main.report['recordings'].items():
    pile = row['trajectory'].split('/')[0]
    if row['command'] != 'place' or row['trajectory'] in held or pile in names | judged or row['pile_sha256'] in shas:
        continue
    if pile not in size:
        size[pile] = len(json.loads((DATA / 'piles' / pile / 'pile.json').read_text())['final_poses_xyzwxyz'])
    if 10 <= size[pile] <= 150:
        found.append((rid, row, size[pile]))
print('possible', len(found), 'places on', len(size), 'piles; on 40 pieces or more:', sum(n >= 40 for *_, n in found))
KINDS = {'in hand': (50, dict(phase='transport', offset_s=0., occurrence=0)), 'late': (30, dict(phase='descend', offset_s=0., occurrence=0)), 'whole': (20, dict(phase='approach', offset_s=.034, occurrence=0))}
chosen, taken = [], set()
some = [found[i] for i in rng.permutation(len(found))]
for kind, (count, late) in KINDS.items():
    for low, high in ((40, 150), (10, 39)):
        n = 0
        for rid, row, pieces in some:
            pile = row['trajectory'].split('/')[0]
            if n >= count // 2 or pile in taken or not low <= pieces <= high:
                continue
            t = load_trajectory(DATA / 'trajectories' / row['trajectory'])
            if not (t.doc.get('engine') or {}).get('settings') or late['phase'] not in np.asarray(t['tick_phase']).astype(str):
                continue
            tick = start_tick(t, **late)
            taken.add(pile)
            n += 1
            chosen.append(dict(command='place', kind='whole' if kind == 'whole' else 'late', test_kind=kind, late=late, start_s=tick * t.doc['control_dt_s'], recording_left_s=(len(t['tick_phase']) - tick) * t.doc['control_dt_s'], trajectory=row['trajectory'], recording_id=rid, pieces=pieces, target=t.command['target_index'], goal=list(t.command['goal_xy']), use='training'))
chosen = [chosen[i] for i in rng.permutation(len(chosen))]
for i, row in enumerate(chosen):
    row.update(name=f'p{i:03d}', number=0, seed=420000 + i)
sha = {r['trajectory']: r['pile_sha256'] for r in main.report['recordings'].values()}
leak = [c for c in chosen if c['trajectory'].split('/')[0] in names | judged or sha[c['trajectory']] in shas]
print('LEAK CHECK against', len(names), 'held, validation and upcoming piles,', len(main.report['reserved_entries']), 'reserved entries,', len(judged), 'piles that judged weights:', 'OK, none' if not leak else f'PROBLEM {len(leak)}')
assert not leak
print(len(chosen), 'starts on', len(taken), 'piles', dict(Counter(c['test_kind'] for c in chosen)), '| pieces: median', np.median([c['pieces'] for c in chosen]), '40 or more:', sum(c['pieces'] >= 40 for c in chosen), '| seconds left in the recording, median by kind', {k: round(float(np.median([c['recording_left_s'] for c in chosen if c['test_kind'] == k])), 1) for k in KINDS})
Path(sys.argv[1]).write_text(json.dumps(chosen, indent=1))
