"""Hands the packed distance sets over to training, whole sets, each answer audited before. usage: give_sets.py [--try]"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import types

import loop_worker as W

KIND = 'short on the line of sight'
W.begin()
W.MOST_A_TASK = 5  # For these sets the coordinator allows five answers on one piece; elsewhere four.
data = W.DATA / 'data'
barred = W.reserved_piles(data)[0] | W.evaluation_piles(data) | W.guard_piles(data) | W.matt_plays.test_piles() | set(json.loads((W.DATA / 'other-commands/dagger-7/barred-piles.json').read_text())['barred'])
barred |= set().union(*(Path(path).read_text().split() for path in ('/tmp/planner/banned-any-size.txt', W.DATA / 'work/sight-sets/EVALUATION-ONLY-piles.txt', W.DATA / 'work/displaced/test-piles.txt', W.DATA / 'other-commands/short-winner/piles.txt')))
given = {row.get('line') for row in W.lines(W.DATA / 'loop/answered.jsonl')} - {None}
sets = defaultdict(list)
for row in W.lines(W.DATA / 'work/sight-sets/first-sets.jsonl'):
    if row['line'] not in given:
        sets[row['line']].append(row)
bad = {row['trajectory'].split('/')[0] for some in sets.values() for row in some if row['trajectory'].split('/')[0] in barred or W.ask_only(row['trajectory'].split('/')[0])}
print(len(sets), 'sets to hand over; on piles that may not be taught:', bad)
assert not bad
if '--try' not in sys.argv:
    desk = W.Desk(types.SimpleNamespace(loop=W.DATA / 'loop', work=W.DATA / 'work/loop-worker', now_seed=0))
    desk.held()
    sizes = Counter()
    for name, some in sets.items():
        if (name.split('-')[0], some[0]['piece']) in desk.unplayed():  # A whole set or none.
            print('an unplayed task now:', name)
            continue
        right = [row for row in some if row['place'] == 'stands right']
        short = sorted((row for row in some if row['place'] != 'stands right'), key=lambda row: -row['camera_mm'])
        if len(short) > 4:  # Five answers a set: of more, those between the farthest and the nearest hand are thinned out evenly.
            keep = {round(k * (len(short) - 1) / 3) for k in range(4)}
            short = [row for k, row in enumerate(short) if k in keep]
        done = 0
        for row in right + short:
            more = {key: row[key] for key in ('line', 'place', 'depth_mm', 'camera_mm', 'short_mm', 'picture_step', 'across_mm', 'turned_deg', 'moving', 'away_mm', 'pieces_in_pile', 'ruler', 'piece_px', 'stud_px', 'studs_clear', 'tube_px', 'tubes_clear')}
            audit = dict(named=row['named'], frames=row['frames'], turn_deg=row['audit_turn'], side_mm=row['audit_side'])
            done += desk.give(dict(saved=row['folder'], audit=audit, moment=KIND, more=more), 'mass', None, None)
        sizes[done] += 1
    print('answers a set', sorted(sizes.items()), dict(desk.counts))
