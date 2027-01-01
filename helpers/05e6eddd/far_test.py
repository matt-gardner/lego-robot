"""far_test.py [--write]   A fixed test of 64 far places from rest, drawn from unplayed far tasks of the loop: 32 pieces at 28-35 cm, 32 goals at 27-33 cm, on the piles with the fewest lessons, at most 2 tasks a pile, distances spread evenly.

Left out: pieces with a lesson, tasks played already, barred piles. A pile's lessons: loop answers of both lists (withdrawn ones too) and its recordings in data/trajectories.
--write: work/far-test/STARTS.json (the 64 tasks), piles.txt, pieces.json. The loop's task files are left as they are; take_out.py does that."""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import barred_piles

B = Path('/mnt/data/lego-planner-takeover')
L, OUT = B / 'loop', B / 'work/far-test'
RANGE, WANTED, A_PILE, MOST = dict(piece=(280, 350), goal=(270, 330)), 32, 2, 8  # MOST: lessons of a pile.
lines = lambda path: [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
played = [r.get('start') or '' for r in lines(L / 'plays/attempts.jsonl')]
played = {name for name in played} | {name.rsplit('_rest', 1)[0] + '_rest' for name in played if '_rest' in name}
lessons, recorded, pieces = Counter(), Counter(), set()
for path in (L / 'answered.jsonl', L / 'answered-held.jsonl'):
    for r in lines(path):
        pile = r['trajectory'].split('/')[0]
        lessons[pile] += 1
        pieces.add((pile, r.get('target')))
for folder in (B / 'data/trajectories').glob('pile_*'):
    recorded[folder.name] = sum(1 for _ in folder.glob('traj_*'))
never, found, tasks_on = barred_piles.never(), [], Counter()
held = set(json.loads((B / 'work/held-sets.json').read_text())['piles'])  # The trainer draws no lesson there: as good as none, and nothing more is lost by barring them.
measured = held & set().union(*(set(re.findall(r'pile_\d+', path.read_text())) for path in barred_piles.LISTS), barred_piles.ALWAYS)
never -= held - measured
for pile in held:
    lessons[pile] = 0
for path in sorted((L / 'tasks').glob('*.json')):
    for t in json.loads(path.read_text()):
        pile = t['trajectory'].split('/')[0]
        if t['name'] in played:
            continue
        tasks_on[pile] += 1
        mm = t.get('piece_mm' if t.get('far') == 'piece' else 'goal_mm')
        if t.get('far') in RANGE and pile not in never and (pile, t['target']) not in pieces and lessons[pile] <= MOST and RANGE[t['far']][0] <= mm <= RANGE[t['far']][1]:
            found.append(dict(t, file=path.name, mm=mm, pile=pile))
order = random.Random(64)
order.shuffle(found)
taken, used, targets, counts = [], Counter(), set(), defaultdict(Counter)
for far in ('goal', 'piece'):
    low, high = RANGE[far]
    bands = [[t for t in found if t['far'] == far and (t['mm'] - low) * 4 // (high - low + 1) == k] for k in range(4)]
    for k, band in enumerate(bands):
        for t in sorted(band, key=lambda t: lessons[t['pile']]):
            if counts[far][k] < WANTED // 4 and used[t['pile']] < A_PILE and (t['pile'], t['target']) not in targets:
                taken.append(t)
                used[t['pile']] += 1
                targets.add((t['pile'], t['target']))
                counts[far][k] += 1
    for t in sorted((t for t in found if t['far'] == far), key=lambda t: (-t['mm'] // 5, lessons[t['pile']])):  # Where a quarter has too few: the farthest of the others.
        if sum(counts[far].values()) < WANTED and used[t['pile']] < A_PILE and (t['pile'], t['target']) not in targets:
            taken.append(t)
            used[t['pile']] += 1
            targets.add((t['pile'], t['target']))
            counts[far][(t['mm'] - low) * 4 // (high - low + 1)] += 1
piles = sorted(used)
print('candidates', Counter(t['far'] for t in found), 'on', len({t['pile'] for t in found}), 'piles')
print('taken', Counter(t['far'] for t in taken), 'by quarter of the range', {far: dict(c) for far, c in counts.items()}, 'on', len(piles), 'piles')
print('lessons of these piles in the loop lists', dict(sorted(Counter(lessons[p] for p in piles).items())), '; recordings', dict(sorted(Counter(recorded[p] for p in piles).items())))
print('pieces in pile, least / median / most', [sorted(t['pieces'] for t in taken)[k] for k in (0, len(taken) // 2, -1)])
print('unplayed tasks on these piles in all', sum(tasks_on[p] for p in piles), 'of', sum(tasks_on.values()))
if '--write' in sys.argv:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'STARTS.json').exists():
        raise SystemExit('the far test is there already; it is fixed')
    (OUT / 'STARTS.json').write_text(json.dumps([{key: value for key, value in t.items() if key not in ('file', 'mm', 'pile')} | dict(use='evaluation', task_file=t['file']) for t in taken], indent=1))
    (OUT / 'piles.txt').write_text('\n'.join(piles) + '\n')
    (OUT / 'pieces.json').write_text(json.dumps(sorted([p, t] for p, t in targets)))
