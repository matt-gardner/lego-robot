"""THE FAR TEST (262ce8a1, Jan 1 16:25Z): 64 starts from rest out of 05e6eddd's unplayed tasks, 32 far pieces (28-35 cm), 32 far goals (27-33 cm, the piece nearer than 28 cm), on the piles least used in training.
Order of choice: piles with the fewest lessons drawn by the loop, then the fewest recordings in the older set; at most 2 tasks a pile, no piece with any lesson, no piece twice, never one marked in also-in-lessons.
Writes other-commands/far-test-1/STARTS.json, far-test.json (names, piles, pieces) here and a copy in planner/work, and adds the names to loop-skip.txt. usage: far_test.py [write]"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

W, P, R = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT'])
lines = lambda f: [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
pile = lambda r: r['trajectory'].split('/')[0]


def main(write):
    from play_groups import group_of
    loop = P / 'loop'
    played = {r['start'] for r in lines(loop / 'plays/attempts.jsonl')}
    played_pieces = {(pile(r), r['target']) for r in lines(loop / 'plays/attempts.jsonl')}
    answered = [r for f in ('answered', 'answered-held') for r in lines(loop / f'{f}.jsonl')]
    of = {r['trajectory']: r for r in answered}
    fresh = json.loads((R / 'outputs/loop-1/fresh.json').read_text())
    drawn, taught = Counter(), {(pile(r), r.get('target')) for r in answered}
    for rid, a in fresh['about'].items():
        drawn[pile(a)] += fresh['drawn'].get(rid, 0)
    older = Counter()
    for name in (f"corrections/{os.environ['CORRECTIONS']}", 'sft-audited-20261226'):
        report = sorted((R / 'data' / name).glob('**/revisions/*/*.json'), key=lambda f: f.stat().st_mtime)[-1]
        older.update(pile(r) for r in json.loads(report.read_text())['recordings'].values())
    marked = {r.get('name') or r.get('start') or r.get('task') for r in lines(loop / 'tasks/also-in-lessons.jsonl')}
    skip, tests = set((W / 'loop-skip.txt').read_text().split()), set(json.loads((W / 'barred-piles.json').read_text())['barred'])
    for f in (P / 'other-commands').glob('standard-*/STARTS.json'):
        tests |= {pile(r) for r in json.loads(f.read_text())}
    rows, left = [], Counter()
    for f in sorted((loop / 'tasks').glob('far-*.json')):
        for r in json.loads(f.read_text()):
            kind, key = group_of(r), (pile(r), r['target'])
            why = ('not far' if kind not in ('piece', 'far') else 'played' if r['name'] in played or key in played_pieces else 'marked' if r['name'] in marked or r['name'] in skip else 'its piece has a lesson' if key in taught
                   else 'test pile' if pile(r) in tests else 'piece beyond 35 cm' if kind == 'piece' and (r.get('piece_mm') or 0) > 350 else 'goal beyond 33 cm' if kind == 'far' and (r.get('goal_mm') or 0) > 330 else None)
            left[why or kind] += 1
            if not why:
                rows.append((drawn[pile(r)], older[pile(r)], r['name'], kind, r))
    print(dict(left))
    chosen, piles, pieces = [], Counter(), set()
    for kind in ('piece', 'far'):
        count = 0
        for most in (1, 2, 3):
            for d, o, name, k, r in sorted(rows, key=lambda x: x[:3]):
                if k == kind and count < 32 and piles[pile(r)] < most and (pile(r), r['target']) not in pieces:
                    chosen.append(dict(r, far_test=kind, lessons_drawn_on_pile=d, older_on_pile=o))
                    piles[pile(r)] += 1
                    pieces.add((pile(r), r['target']))
                    count += 1
        print(kind, count)
    d = np.array([r['lessons_drawn_on_pile'] for r in chosen])
    print(len(chosen), 'starts on', len(piles), 'piles | lessons drawn on the pile: none at', int((d == 0).sum()), 'median', np.median(d), 'most', d.max(), '| older recordings: none at', sum(r['older_on_pile'] == 0 for r in chosen))
    for kind, field in (('piece', 'piece_mm'), ('far', 'goal_mm')):
        v = [r[field] for r in chosen if r['far_test'] == kind]
        print(kind, field, 'from', round(min(v)), 'to', round(max(v)), '| pieces in the pile, median', np.median([r['pieces'] for r in chosen if r['far_test'] == kind]))
    lost = [r for r in answered if pile(r) in piles]
    print('lessons in the lists on these piles:', len(lost), 'of', len(answered))
    if write:
        folder = P / 'other-commands/far-test-1'
        folder.mkdir(exist_ok=True)
        (folder / 'EVALUATION-ONLY.txt').write_text('The far test of 262ce8a1 (Jan 1 16:25Z): 32 far pieces, 32 far goals, from rest. Never a loop task, never a lesson or correction on these pieces or piles.\n')
        (folder / 'STARTS.json').write_text(json.dumps([dict(r, seed=620000 + i, number=0, limit_s=30.) for i, r in enumerate(chosen)]))
        about = json.dumps(dict(note='Far test, Jan 1: no loop task, lesson or correction on these piles from now on.', names=[r['name'] for r in chosen], piles=sorted(piles), pieces=sorted([p, int(t)] for p, t in pieces)), indent=1)
        (W / 'far-test.json').write_text(about), (P / 'work/far-test.json').write_text(about)
        (W / 'loop-skip.txt').write_text('\n'.join(sorted(skip | {r['name'] for r in chosen})) + '\n')
        print('WRITTEN')


if __name__ == '__main__':
    main(len(sys.argv) > 1)
