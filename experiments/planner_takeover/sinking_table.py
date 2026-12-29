"""Old and new answers of sinking_trial.py side by side, judged by results/turn-data/sinking-trial.md. usage: sinking_table.py STATES_DIR"""
import json
from pathlib import Path
import sys

import numpy as np

docs = [json.loads(path.read_text()) for path in sorted(Path(sys.argv[1]).glob('*.json'))]
pairs, had, again = [], 0, 0
for doc in docs:
    print(doc['name'], doc['kind'], f"{doc['seconds']:.0f} s", [row['result'] for row in doc['rows']])
    new = {row.get('name'): row for row in doc['rows']}
    for old in doc['before']:
        if not old.get('saved'):
            continue
        row = new.get(old['name'], {})
        had, again = had + 1, again + bool(row.get('saved'))
        if row.get('saved'):
            pairs.append((old, row))
            print('   ', 'stay' if abs(old['rolls_deg']) <= 8 else 'turn', 'above', old['hand_above_mm'], '| way in 0.5 s', old['went_mm'][0], '->', row['went_mm'][0], '| turned in 0.5 s', old['after_half_s'], '->', row['after_half_s'], 'of', row['turns_deg'], '| closes', old['closes_after_s'], '->', row['closes_after_s'], '|', old['kind'], '->', row['kind'])
print(len(docs), 'scenes;', again, 'of', had, 'hands have an answer again')
for stay in (True, False):
    some = [(old, row) for old, row in pairs if (abs(old['rolls_deg']) <= 8) == stay and 25 <= old['hand_above_mm'] <= 60]
    went = [row for _, row in some if row['kind'] == 'straight']
    if some:
        print('stay' if stay else 'turn', len(some), 'way in 0.5 s, middle', *(np.median([pair[k]['went_mm'][0] for pair in some]) for k in (0, 1)), '| closes', *(np.median([pair[k]['closes_after_s'] for pair in some]) for k in (0, 1)), '| new way taken', len(went), 'least way', min((row['went_mm'][0] for row in went), default=None))
