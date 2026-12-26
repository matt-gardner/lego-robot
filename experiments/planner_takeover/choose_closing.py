"""Chooses the states around a closing that are published. usage: choose_closing.py WORK_FOLDER PRESSED.json OUT [--evaluation]

Left out: open hands in a good place whose answer is not to close at once (closing slips there, which no picture shows); jaws shut on nothing while a finger presses on the piece; "holds" that
two fingers do not hold in a replay. Of a twin at most one recording of each state; "in place" and "open beside" must begin at the same tick. "In place" outside twins is not taken: there are
enough of those. "Holds" are at most half as many as "shut beside", twins first. OUT gets links and scenes.json.
"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

work, pressed, out, evaluation = Path(sys.argv[1]).resolve(), {row['id']: row for row in json.loads(Path(sys.argv[2]).read_text())}, Path(sys.argv[3]), '--evaluation' in sys.argv
left, twins, single = Counter(), defaultdict(dict), []
for path in sorted((work / 'states').glob('*.json')):
    for row in json.loads(path.read_text())['rows']:
        if row['result'] != 'works':
            continue
        folder = work.parent / row['saved'] if not Path(row['saved']).is_absolute() else Path(row['saved'])
        state, held = row['state'], pressed.get(folder.name)
        if state == 'open beside' and row['good']:
            left['in a good place, but closing at once slips'] += 1
        elif state in ('shut beside', 'holds') and (held is None or 'error' in held):
            left['not replayed'] += 1
        elif state == 'shut beside' and held['fingers']:
            left[f"shut beside, {held['fingers']} finger(s) press on the piece"] += 1
        elif state == 'holds' and held['fingers'] < 2:
            left['holds, but not between two fingers'] += 1
        elif row.get('twin'):
            if state in twins[row['twin']]:
                left['a second one of the same state'] += 1
            else:
                twins[row['twin']][state] = row, folder
        elif state == 'in place':
            left['in place, not in a twin'] += 1
        else:
            single.append((state, row, folder))
for twin in twins.values():
    if {'in place', 'open beside'} <= twin.keys() and twin['in place'][0]['tick'] != twin['open beside'][0]['tick']:
        left['in place at another tick'] += 1
        del twin['in place']
    if 'in place' in twin and 'open beside' not in twin:
        left['in place without its twin'] += 1
        del twin['in place']
chosen = [(state, row, folder) for twin in twins.values() for state, (row, folder) in twin.items()] + single
if not evaluation:
    most = sum(state == 'shut beside' for state, *_ in chosen) // 2
    holds = [entry for entry in chosen if entry[0] == 'holds']
    complete = lambda entry: entry[1].get('twin') is not None and len(twins[entry[1]['twin']]) == 4
    holds = sorted((holds[k] for k in np.random.default_rng(1).permutation(len(holds))), key=lambda entry: not complete(entry))
    left['more holds than half of shut beside'] = max(0, len(holds) - most)
    chosen = [entry for entry in chosen if entry[0] != 'holds'] + holds[:most]
shutil.rmtree(out, ignore_errors=True)
rows, seen = [], set()
for state, row, folder in chosen:
    if folder.name in seen:
        continue
    seen.add(folder.name)
    doc = json.loads((folder / 'trajectory.json').read_text())
    assert doc['correction']['closing']['state'] == state and not {'same_state', 'turned'} & doc['correction'].keys() and (doc['correction'].get('use') == 'evaluation only') == evaluation
    place = out / 'trajectories' / folder.parent.name
    place.mkdir(parents=True, exist_ok=True)
    os.symlink(folder, place / folder.name)
    rows.append(dict(id=folder.name, pile=folder.parent.name, state=state, twin=row.get('twin'), source='attempt' if doc['correction']['source_state'] == 'attempt' else 'recording', kind=row['kind'], tick=row['tick'], level_mm=row['level_mm'], high_mm=row['high_mm'], turn_deg=row['turn_deg'],
                     shut_for_s=row.get('shut_for_s'), opens_s=row.get('opens_s'), closes_s=row['closes_s'], rise_mm=row['rise_mm'], jaw_deg=pressed.get(folder.name, {}).get('jaw_deg')))
(out / 'scenes.json').write_text(json.dumps(rows, indent=1))
print('left out', dict(left))
print(len(rows), 'recordings on', len({row['pile'] for row in rows}), 'piles;', dict(Counter((row['state'], row['source']) for row in rows)))
whole = Counter(tuple(sorted(row['state'] for row in rows if row['twin'] == twin)) for twin in {row['twin'] for row in rows} - {None})
print('twins with in place and open beside', sum(n for states, n in whole.items() if {'in place', 'open beside'} <= set(states)), '; with all four', sum(n for states, n in whole.items() if len(set(states)) == 4))
pairs = [(a['jaw_deg'], b['jaw_deg']) for a in rows if a['state'] == 'holds' and a['twin'] for b in rows if b['twin'] == a['twin'] and b['state'] == 'shut beside']
if pairs:
    apart = np.array([a - b for a, b in pairs])
    print('jaw angle held minus missed, degrees, 10/50/90%', np.percentile(apart, [10, 50, 90]).round(1).tolist(), '; under 1 degree', int((apart < 1).sum()), 'of', len(apart))
