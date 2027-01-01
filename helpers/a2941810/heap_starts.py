"""Whole grasps on TRAINING piles of 40-150 pieces for the model's own attempts, which the planner then corrects. Starts nothing.
usage: heap_starts.py OUT.json [COUNT=300]      Half on 80 pieces or more, at most two of a pile, drawn with a fixed seed; order mixed, so that a run cut short has both."""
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

store, count, rng = DATA / 'sft-audited-20261226', int(sys.argv[2]) if len(sys.argv) > 2 else 300, np.random.default_rng(20261227)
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
    if row['command'] != 'grasp' or row['trajectory'] in held or pile in names | judged or row['pile_sha256'] in shas:
        continue
    if pile not in size:
        size[pile] = len(json.loads((DATA / 'piles' / pile / 'pile.json').read_text())['final_poses_xyzwxyz'])
    if 40 <= size[pile] <= 150:
        found.append((rid, row, size[pile]))
print('possible', len(found), 'grasps on', len({r['trajectory'].split('/')[0] for _, r, _ in found}), 'piles; 80 and more:', sum(n >= 80 for *_, n in found))
chosen, late = [], dict(phase='approach', offset_s=.034, occurrence=0)
for low, high in ((80, 150), (40, 79)):
    of = Counter()
    some = [found[i] for i in rng.permutation(len(found)) if low <= found[i][2] <= high]
    taken = 0
    for most in (1, 2):  # First one of every pile, then a second.
        for rid, row, n in some:
            pile = row['trajectory'].split('/')[0]
            if taken >= count // 2 or of[pile] >= most or any(rid == c['recording_id'] for c in chosen):
                continue
            t = load_trajectory(DATA / 'trajectories' / row['trajectory'])
            if not (t.doc.get('engine') or {}).get('settings'):
                continue
            tick = start_tick(t, **late)
            of[pile] += 1
            taken += 1
            chosen.append(dict(command='grasp', kind='whole', test_kind='whole', late=late, start_s=tick * t.doc['control_dt_s'], recording_left_s=(len(t['tick_phase']) - tick) * t.doc['control_dt_s'], trajectory=row['trajectory'], recording_id=rid, pieces=n, target=t.command['target_index'], use='training'))
chosen = [chosen[i] for i in rng.permutation(len(chosen))]
for i, row in enumerate(chosen):
    row.update(name=f'h{i:03d}', number=0, seed=410000 + i)
piles = {c['trajectory'].split('/')[0] for c in chosen}
sha = {r['trajectory']: r['pile_sha256'] for r in main.report['recordings'].values()}
leak = [c for c in chosen if c['trajectory'].split('/')[0] in names | judged or sha[c['trajectory']] in shas]
print('LEAK CHECK against', len(names), 'held, validation and upcoming piles,', len(main.report['reserved_entries']), 'reserved entries,', len(judged), 'piles that judged weights:', 'OK, none' if not leak else f'PROBLEM {len(leak)}')
assert not leak and len({c['name'] for c in chosen}) == len(chosen)
print(len(chosen), 'starts on', len(piles), 'piles', Counter('80-150' if c['pieces'] >= 80 else '40-79' for c in chosen), 'pieces: median', np.median([c['pieces'] for c in chosen]), '| simulated seconds allowed, median', np.median([1.5 * c['recording_left_s'] for c in chosen]).round(1), '| start at', {round(c['start_s'], 3) for c in chosen})
Path(sys.argv[1]).write_text(json.dumps(chosen, indent=1))
