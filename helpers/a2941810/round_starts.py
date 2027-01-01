"""Starts for a round of the model's own attempts on TRAINING piles: whole tasks from rest, that the earlier rounds did not have. Never a score.
Mix (coordinator, Dec 27): 60 % grasps, 30 % places, 10 % pushes, half of each on piles of 40 pieces or more, as many different piles as there are.

usage: round_starts.py OUT.json COUNT SEED EARLIER.json ...      EARLIER: start lists whose recordings, and same piece with the same command, are not taken again"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

W, DATA, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.sft_view import SftView, current, upcoming_piles

out, count, seed, earlier = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
view = SftView(DATA / 'sft-audited-20261226/revisions' / current(DATA / 'sft-audited-20261226'))
main = SftView(DATA / 'sft/revisions' / current(DATA / 'sft'))
held = {v.report['segments'][k]['trajectory'] for v in (view, main) for k in v.report['validation_segments']}
upcoming = upcoming_piles(DATA / 'sft')
names = {n.split('/')[0] for n in held} | set(upcoming).union(*(v.report['validation_piles'] for v in (view, main)))
shas = set(upcoming.values()).union(*(v.report['validation_piles'].values() for v in (view, main))) | {r['pile_sha256'] for v in (view, main) for r in v.report['reserved_entries']} | {r['pile_sha256'] for v in (view, main) for r in v.report['recordings'].values() if r['trajectory'] in held}
judged = {json.loads(line)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for line in f.open()}
judged |= {f.name for g in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*', 'corrections/*/*EVALUATION-ONLY*', 'other-commands/*/*EVALUATION-ONLY*') for t in ('trajectories', 'data/trajectories') for f in P.glob(f'{g}/{t}/pile_*')}
judged |= {row['trajectory'].split('/')[0] for f in P.glob('other-commands/*EVALUATION-ONLY*/TEST.json') for row in json.loads(f.read_text())}
print(len(names), 'held, validation and upcoming piles,', len(judged), 'piles that judged weights')

had = [row for file in earlier for row in json.loads(Path(file).read_text())]
for row in had:  # The lists that exist already are looked at too.
    assert row['trajectory'].split('/')[0] not in names | judged, f"LEAK in an earlier list: {row['name']}"
taken = {row['trajectory'] for row in had}
pieces_taken = {(row['command'], row['trajectory'].split('/')[0], row['target']) for row in had}
used = Counter(row['trajectory'].split('/')[0] for row in had)

guard = set((P / 'other-commands/short-winner/piles.txt').read_text().split())  # The fixed short play judges on these: nothing new from them.
training = {view.report['segments'][k]['trajectory'] for k in view.report['train_segments']}
rng, sizes, pool = np.random.default_rng(seed), {}, defaultdict(list)
for rid, row in sorted(view.report['recordings'].items()):
    name, command, pile = row['trajectory'], row['command'], row['trajectory'].split('/')[0]
    if command not in ('grasp', 'place', 'push') or name not in training or name in taken or pile in names | judged | guard or row['pile_sha256'] in shas:
        continue
    folder = P / 'data/trajectories' / name
    if not (folder / 'trajectory.json').exists():
        continue
    if pile not in sizes:
        sizes[pile] = len(json.loads((DATA / 'piles' / pile / 'pile.json').read_text())['final_poses_xyzwxyz'])
    big = lambda n: '80+' if n >= 80 else '40-79' if n >= 40 else 'under 40'
    pool[command, big(sizes[pile])].append((rid, row))

wanted, rows = {'grasp': round(count * .6), 'place': round(count * .3)}, []
wanted['push'] = count - sum(wanted.values())
if os.environ.get('SHARES'):  # e.g. {"grasp": 138, "place": 20, "push": 52}: how many of each instead.
    wanted = json.loads(os.environ['SHARES'])
parts = json.loads(os.environ.get('SIZES', '{}'))  # e.g. {"grasp": [7, 78, 40]}: how many on 80+, 40-79 and fewer pieces.
for command, number in wanted.items():
    large, middle, few = parts.get(command) or (round(number * .45), round(number * .2), number - round(number * .45) - round(number * .2))
    for big, share in (('80+', large), ('40-79', middle), ('under 40', few)):  # Round 7 on; before, half on 40 pieces or more.
        own, chosen = [pool[command, big][i] for i in rng.permutation(len(pool[command, big]))], []
        while len(chosen) < share and own:
            own.sort(key=lambda item: used[item[1]['trajectory'].split('/')[0]])  # Stable: the least used piles first, among them by chance.
            rid, row = own.pop(0)
            doc = json.loads((P / 'data/trajectories' / row['trajectory'] / 'trajectory.json').read_text())
            pile, ask = row['trajectory'].split('/')[0], doc['command']
            if (command, pile, ask['target_index']) in pieces_taken or not doc.get('success') or not (doc.get('engine') or {}).get('settings') or doc.get('correction'):
                continue
            pieces_taken.add((command, pile, ask['target_index']))
            used[pile] += 1
            chosen.append(dict(command=command, kind='whole', test_kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0), trajectory=row['trajectory'], recording_id=rid,
                               pieces=sizes[pile], target=ask['target_index'], goal=ask['goal_xy'], use='training'))
        if len(chosen) < share:
            print(f'only {len(chosen)} of {share} {command}, {big} pieces')
        rows += chosen
# In turn, so that whatever part gets ready or fits the time has the same mix.
size_class = lambda r: '80+' if r['pieces'] >= 80 else '40-79' if r['pieces'] >= 40 else 'under 40'
place = {id(row): (i + rng.random()) / n for key in {(r['command'], size_class(r)) for r in rows} for own in [[r for r in rows if (r['command'], size_class(r)) == key]] for n in [len(own)] for i, row in enumerate(own)}
rows.sort(key=lambda row: place[id(row)])
for i, row in enumerate(rows):
    row.update(name=f'{out.parent.name.replace("dagger-", "r")}-{i:03}', number=0, seed=int(seed) * 1000 + i)
assert len({r['trajectory'] for r in rows} | taken) == len(rows) + len(taken) and len({r['name'] for r in rows}) == len(rows)
barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
assert not {r['trajectory'].split('/')[0] for r in rows} & barred, 'a barred pile'
out.write_text(json.dumps(rows, indent=1))
print(len(rows), 'starts on', len({r['trajectory'].split('/')[0] for r in rows}), 'piles, of them in no earlier list', len({r['trajectory'].split('/')[0] for r in rows} - {r['trajectory'].split('/')[0] for r in had}), ';', dict(Counter((r['command'], size_class(r)) for r in rows)))
print('no validation, upcoming, reserved or judging pile among them or the earlier', len(had))
