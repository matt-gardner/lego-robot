"""Pairs of handed-over distance sets in which a small piece near and a large piece far look equally large: work/sight-sets/pairs.jsonl. usage: sight_pairs.py
Both show a ruler at every distance and come from different piles. Alike: same step of the ladder of picture sizes (widest measure), visible pixels within 20%; the large piece at least 1.25 times as wide and its hand at least 15 mm farther, beyond 95 mm. A set is in one pair at most; pairs once written stay."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

E = Path('/mnt/data/lego-planner-takeover')
root, out = E / 'work/sight-sets', E / 'work/sight-sets/pairs.jsonl'
looks = {row['trajectory']: row for row in map(json.loads, (root / 'rulers.jsonl').open())}
sets, held = defaultdict(list), set((root / 'EVALUATION-ONLY-piles.txt').read_text().split())
gone = {row.get('trajectory') for row in map(json.loads, (E / 'loop/withdrawn.jsonl').open())}
for row in map(json.loads, (E / 'loop/answered.jsonl').open()):
    if row.get('line') and row['trajectory'] not in gone:
        sets[row['line']].append(dict(row, **{key: looks[row['trajectory']][key] for key in ('piece_px', 'stud_px', 'studs_clear', 'tube_px', 'tubes_clear')}))
good = {name: some for name, some in sets.items() if all(max(row['studs_clear'], row['tubes_clear']) >= 2 for row in some)}
hands = defaultdict(list)
for name, some in good.items():
    for row in some:
        if row['picture_step'] is not None:
            hands[row['picture_step']].append(row)
pairs = [json.loads(line) for line in out.open()] if out.exists() else []
used, found = {name for pair in pairs for name in pair['lines']}, []
for some in hands.values():
    for near in some:
        for far in some:
            gap, wide, pixels = far['depth_mm'] - near['depth_mm'], far['across_mm'] / near['across_mm'], far['piece_px'] / near['piece_px']
            if gap >= 15 and far['depth_mm'] >= 95 and wide >= 1.25 and .8 <= pixels <= 1.25 and near['trajectory'].split('/')[0] != far['trajectory'].split('/')[0]:
                same_kind = (near['studs_clear'] >= 2) == (far['studs_clear'] >= 2)
                found.append((not same_kind, abs(np.log(pixels)) - gap / 100, near['trajectory'], far['trajectory'], near, far))
for *_, near, far in sorted(found, key=lambda row: row[:4]):
    if near['line'] in used or far['line'] in used:
        continue
    used |= {near['line'], far['line']}
    pairs.append(dict(pair=f"{near['line']}+{far['line']}", lines=[near['line'], far['line']], near=near['trajectory'], far=far['trajectory'], picture_step=near['picture_step'], depth_mm=[near['depth_mm'], far['depth_mm']], across_mm=[near['across_mm'], far['across_mm']], piece_px=[near['piece_px'], far['piece_px']],
                      studs_clear=[near['studs_clear'], far['studs_clear']], tubes_clear=[near['tubes_clear'], far['tubes_clear']]))
partial = out.with_suffix('.partial')  # The trainer reads the list at every step.
partial.write_text(''.join(json.dumps(pair) + '\n' for pair in pairs))
partial.rename(out)
q = lambda values: np.percentile(values, [10, 50, 90]).round(1).tolist()
print(len(sets), 'sets,', len(good), 'with a ruler;', len(pairs), 'pairs; farther by mm', q([p['depth_mm'][1] - p['depth_mm'][0] for p in pairs]), 'wider', q([p['across_mm'][1] / p['across_mm'][0] for p in pairs]), 'both show studs', sum(min(p['studs_clear']) >= 2 for p in pairs), 'both tubes', sum(min(p['tubes_clear']) >= 2 for p in pairs), 'on held piles', sum(name.split('-')[0] in held for p in pairs for name in p['lines']))
far = sorted(row['depth_mm'] for row in [])
gaps = [b - a for name, some in sets.items() if '-422-' in name or '-452-' in name for deep in [sorted(row['depth_mm'] for row in some if row['depth_mm'] >= 95)] for a, b in zip(deep, deep[1:])]
print('new kind: gaps between neighbouring hands beyond 95 mm', len(gaps), q(gaps) if gaps else '', 'of 8-12 mm', sum(8 <= g <= 12 for g in gaps))
