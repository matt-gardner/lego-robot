"""The sets to hand over: good-sets.jsonl + rulers.jsonl -> first-sets.jsonl; sets handed over already stay in the count. usage: sight_pack.py
Of the whole at most a third from small piles (under 40 pieces; all plays have more) and at most 30% without a ruler (two clear studs or tubes of the told piece at every distance; Matt, 1 January)."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random

E = Path('/mnt/data/lego-planner-takeover')
root, sets = E / 'work/sight-sets', defaultdict(list)
looks = {row['trajectory']: row for row in map(json.loads, (root / 'rulers.jsonl').open())}
away_of = {row['trajectory']: row['away_mm'] for row in map(json.loads, (root / 'sets.jsonl').open())}
for line in (root / 'good-sets.jsonl').open():
    row = json.loads(line)
    row['away_mm'] = away_of[row['trajectory']]  # The audit keeps lines from before this was measured.
    sets[row['line']].append(dict(row, **{key: looks[row['trajectory']][key] for key in ('piece_px', 'stud_px', 'studs_clear', 'tube_px', 'tubes_clear')}))
size = {name: len(json.loads((E / 'data/piles' / name.split('-')[0] / 'pile.json').read_text())['plan']) for name in sets}
ruler = {name: all(max(row['studs_clear'], row['tubes_clear']) >= 2 for row in some) for name, some in sets.items()}
gone = {row.get('trajectory') for row in map(json.loads, (E / 'loop/withdrawn.jsonl').open())}
given_rows = [row for row in map(json.loads, (E / 'loop/answered.jsonl').open()) if row.get('line')]
given = {row['line'] for row in given_rows}  # Also those withdrawn since: they do not come again.
alive = {row['line'] for row in given_rows if row['trajectory'] not in gone} & set(sets)
held = set((root / 'EVALUATION-ONLY-piles.txt').read_text().split())  # Kept back for measuring.
along = {row['line'] for row in map(json.loads, (root / 'along.jsonl').open()) if row['other_up'] > 20}  # Another piece comes up with the told one.
print('sets in which another piece is lifted along, not handed over:', len(along - given))
later = tuple(f'-{seed}-' for seed in os.environ.get('NOT_YET', '').split())
new = sorted(name for name in set(sets) - given - along if name.split('-')[0] not in held and not any(part in name for part in later))
random.Random(5).shuffle(new)
new.sort(key=lambda name: (not ruler[name], size[name] < 40))  # Rulers first, crowded before small.
peeled = {name: '-s' in name for name in sets}  # pile_0436-s1-p0-r1-451-p7: from a pile from which pieces were laid aside.
taken = {(name.split('-')[0], name.rsplit('-', 1)[1]) for name in given}
kept, added = list(alive), True
while added:  # The shares allow more as the set grows.
    added = False
    for name in new:
        piece = (name.split('-')[0], name.rsplit('-', 1)[1])
        if name in kept or piece in taken:  # One set a piece.
            continue
        small, plain = sum(size[k] < 40 for k in kept) + (size[name] < 40), sum(not ruler[k] for k in kept) + (not ruler[name])
        if (size[name] >= 40 or small <= (len(kept) + 1) / 3) and (ruler[name] or plain <= .3 * (len(kept) + 1)) and (not peeled[name] or sum(peeled[k] for k in kept) + 1 <= (len(kept) + 1) / 3):
            kept.append(name)
            taken.add(piece)
            added = True
rows = [dict(row, pieces_in_pile=size[name], ruler=ruler[name]) for name in kept for row in sets[name]]
(root / 'first-sets.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


def told(title, names):
    far = [row for name in names for row in sets[name] if row['place'] != 'stands right']
    away = [sets[name][0]['away_mm'] for name in names]
    print('told piece 280-360 mm from the robot:', sum(a >= 280 for a in away), 'of', len(away), '; over 300:', sum(a >= 300 for a in away))
    print(title, len(names), 'sets,', sum(len(sets[name]) for name in names), 'answers; ruler', sum(ruler[name] for name in names), 'small piles', sum(size[name] < 40 for name in names), 'laid aside', sum(peeled[name] for name in names), 'turned', sum(any(row['turned_deg'] for row in sets[name]) for name in names), 'moving', sum(any(row['moving'] for row in sets[name]) for name in names), '; short hands', len(far), 'at 90-130 mm to the origin', sum(90 <= row['depth_mm'] <= 130 for row in far))


(root / 'away.jsonl').write_text(''.join(json.dumps(dict(line=name, trajectory=row['trajectory'], away_mm=row['away_mm'])) + '\n' for name in sets for row in sets[name]))  # Also of those handed over before it was told with them.
told('made', list(sets))
told('handed over before and not withdrawn', list(alive))
told('to hand over now', [name for name in kept if name not in given])
told('whole then', kept)
