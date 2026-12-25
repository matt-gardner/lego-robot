"""Tables from picture_decides.py. usage: picture_table.py FILE"""
import json
import sys

import numpy as np

SEEN = 200  # Pixels of the told piece that the wrist camera must show at least.
doc = json.load(open(sys.argv[1]))
rows = [row for row in doc['rows'] if 'why' in row]
KINDS = 'box', 'square', 'neighbour', 'shift', 'other', 'no grasp fits'


def show(words, some, size=None):
    if not some:
        return
    n = len(some)
    share = {kind: sum(row['why'] == kind for row in some) / n for kind in KINDS}
    text = ', '.join(f'{kind} {value:.0%}' for kind, value in share.items() if value)
    print(f'{words}: {n}' + (f' of {size}' if size else '') + f' states; {text}')
    return share


print('skipped', len([row for row in doc['rows'] if 'skipped' in row]), 'errors', len([row for row in doc['rows'] if 'error' in row]))
names = list(dict.fromkeys(row['set'] for row in rows))
total = np.zeros(len(KINDS))
for name in names:
    share = show(name, [row for row in rows if row['set'] == name], doc['sizes'][name])
    if not name.startswith('ordinary'):
        total += np.array([share[kind] for kind in KINDS]) * doc['sizes'][name]
print('all correction sets, weighted by their size:', ', '.join(f'{kind} {value:.0f} ({value / total.sum():.0%})' for kind, value in zip(KINDS, total)))
print()
corrections = [row for row in rows if not row['set'].startswith('ordinary')]
for name, some in [(name, [row for row in rows if row['set'] == name]) for name in names if name.startswith('ordinary')] + [('corrections', corrections)]:
    print(name, '; skipped', sum(row['set'] == name and 'skipped' in row for row in doc['rows']))
    # Each state stands for this many of its set, so that small sets do not count too much.
    weight = {part: doc['sizes'][part] / sum(row['set'] == part for row in some) for part in {row['set'] for row in some}}
    everything = sum(weight[row['set']] for row in some)
    needs = [row for row in some if row['turns_deg'] > 15 and row['why'] in ('square', 'neighbour', 'other')]
    for words, part in (('to turn over 15 degrees', [row for row in some if row['turns_deg'] > 15]), ('and the picture decides the turn', needs), ('and the piece is seen', [row for row in needs if row['pixels'] >= SEEN])):
        print(f'  weighted by set size, {words}: {sum(weight[row["set"]] for row in part):.0f} of {everything:.0f} ({sum(weight[row["set"]] for row in part) / everything:.0%})')
    print('  middle distance to the grasp', np.median([row['hand_mm'] for row in some]), 'mm, seconds before it', np.median([row['seconds'] for row in some]))
    turn = [row for row in some if row['turns_deg'] > 15]
    show('  the hand still has to turn over 15 degrees', turn)
    hard = [row for row in turn if row['why'] in ('square', 'neighbour', 'other')]
    print(f'    of these the picture decides the turn in {len(hard)} ({len(hard) / max(1, len(some)):.0%} of all states), and the piece is seen (over {SEEN} pixels) in {sum(row["pixels"] >= SEEN for row in hard)}')
    square = [row for row in some if row['why'] == 'square']
    print('    square: a random turn would be right in', f'{np.mean([row["random_right"] for row in square]):.0%}' if square else '-', '; hand already right in', sum(row['left_deg'] <= 15 for row in square), 'of', len(square))
    away = [row for row in some if row['does_deg'] > 15 and row['why'] in ('box', 'shift')]
    print(f'    across the short side would fit, but the example closes another way (over 15 degrees): {len(away)} ({len(away) / len(some):.0%})')
    print('    the piece shows under', SEEN, 'pixels:', f'{np.mean([row["pixels"] < SEEN for row in some]):.0%}')
