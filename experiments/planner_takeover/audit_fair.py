"""The conflict rule with a fair comparison. usage: audit_fair.py AUDIT_DIR LEFT.json DROP.json FINAL.json

A correction is asked at one moment, a recording at about eleven, so shares per recording cannot be compared. Here every ordinary recording counts with one moment as far from the closing as those of the set: for each correction the ordinary
moment nearest in time before the closing, one at random of those within 0.3 s. Rule: a set goes if over 5% of its recordings have a look-alike with another answer that is no choice between two good grasps, and that is over 3 points more.
"sure" leaves out pairs in which the ruler knows no fitting grasp for one of the two (both lifted the piece): there it is not known whether both are good.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

work = Path(sys.argv[1])
gone = {key for some in json.loads(Path(sys.argv[3]).read_text()).values() for key in some}
final = {Path(job['folder']).name for job in json.loads(Path(sys.argv[4]).read_text())}
rows, whole = [], {}
for name in ('ordinary', 'corrections'):
    for line in (work / f'{name}.jsonl').read_text().splitlines():
        row = json.loads(line)
        if 'error' in row or row['folder_name'] in gone or name == 'corrections' and row['folder_name'] not in final:
            continue
        rows.append(row)
        if row.get('manners'):
            whole[row['folder_name']] = row
known = lambda name: name in whole and whole[name]['manners']['off_level'] is not None
every, sure = set(), set()
for pair in json.loads(Path(sys.argv[2]).read_text()):
    if not pair['choice']:
        for name, tick in zip((pair['a'], pair['b']), pair['ticks']):
            every.add((name, tick))
            if known(pair['a']) and known(pair['b']):
                sure.add((name, tick))
left = lambda row: whole[row['folder_name']]['manners']['closes_s'] - (row['tick'] - whole[row['folder_name']]['tick']) * .002
ordinary = [row for row in rows if row['set'].startswith('ordinary') and row['folder_name'] in whole]
times = np.array([left(row) for row in ordinary])
marks = {name: np.array([(row['folder_name'], row['tick']) in found for row in ordinary]) for name, found in (('all', every), ('sure', sure))}
sets = defaultdict(list)
for row in rows:
    if not row['set'].startswith('ordinary'):
        sets[row['set']].append(row)
rng = np.random.default_rng(1)
print(f"{'':<52}     n  conflicts: all   ordinary at the same time | sure   ordinary")
for name, some in sorted(sets.items()):
    if len(some) < 60:
        continue
    near = [np.flatnonzero(np.abs(times - (left(row) if row['folder_name'] in whole else 0)) < .3) for row in some]
    base = {which: np.mean([mark[k].mean() for k in near if len(k)]) for which, mark in marks.items()}
    own = {which: np.mean([(row['folder_name'], row['tick']) in found for row in some]) for which, found in (('all', every), ('sure', sure))}
    out = [which for which in own if own[which] > .05 and own[which] > base[which] + .03]
    print(f"{name:<52} {len(some):>5}      {own['all']:6.1%}     {base['all']:6.1%}                    | {own['sure']:5.1%}  {base['sure']:5.1%}   {'RULE: OUT ' + str(out) if out else ''}")
