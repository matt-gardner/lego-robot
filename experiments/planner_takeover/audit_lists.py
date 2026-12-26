"""The drop lists. usage: audit_lists.py AUDIT_DIR RESULTS_DIR

A  the manners rule as fixed before the measurement.
B  the same, but "comes down early" changed AFTER the results were seen, because it named hands that merely START little more than 10 mm up: it now asks for over 10 degrees or 8 mm still to go at 3 mm height,
   or for the told piece pushed over 3 mm before the jaws close. Added to B: ways that lead through the arm itself (audit_itself.py).
Both: a turned scene (mirror, from rest) of which one lie would be left alone goes as a whole, because one lie without the other teaches the turn it was made to balance.
Files: corrections one trajectory id a line; ordinary recordings pile/trajectory.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from audit_table import family

work, results = map(Path, sys.argv[1:3])
jobs = json.loads((work / 'corrections-final.json').read_text())
named = json.loads((results / 'drop-manners.json').read_text())
early = {row['folder']: row for row in json.loads((work / 'early.json').read_text())}
itself = {line.split()[2] for line in (results / 'itself.txt').read_text().splitlines() if 'THROUGH ITSELF' in line}  # First letters of the ids.
sets = {Path(job['folder']).name: job['set'] for job in jobs}
scenes = defaultdict(list)
for job in jobs:
    turned = json.loads((Path(job['folder']) / 'trajectory.json').read_text())['correction'].get('turned')
    if turned:
        scenes[turned['id']].append(Path(job['folder']).name)
before = Counter(sets.values())
for letter in 'AB':
    why = {}
    for name, some in named.items():
        if name.startswith('ordinary'):
            continue
        for key, words in some.items():
            words = [word for word in words if word != 'no grasp known']
            if letter == 'B' and 'comes down early' in words:
                row = early[key]
                if not (row['turn_3'] > 10 or row['level_3'] > 8 or row['piece'] > 3):
                    words.remove('comes down early')
            if words and key in sets:
                why[key] = words
    if letter == 'B':
        why.update({key: why.get(key, []) + ['through the arm itself'] for key in sets if key[:12] in itself})
    single = len(why)
    for lies in scenes.values():
        left = [key for key in lies if key not in why]
        if len(lies) > 1 and len(left) == 1:
            why[left[0]] = ['its scene has no other lie left']
    (results / f'drop-corrections-{letter}.txt').write_text(''.join(key + '\n' for key in sorted(why)))
    (results / f'drop-corrections-{letter}.json').write_text(json.dumps(why, indent=0))
    gone = Counter(sets[key] for key in why)
    print(f'LIST {letter}: {len(why)} of {len(sets)} corrections, {single} for themselves;', Counter(word for words in why.values() for word in words))
    faulty = Counter(sets[key] for key, words in why.items() if words != ['its scene has no other lie left'])
    for name in sorted(before):
        if gone[name]:
            print(f"   {name:<52} {before[name]:>5} -> {before[name] - gone[name]:>5}   faulty {faulty[name] / before[name]:5.1%} {'SET OVER 25%' if faulty[name] / before[name] > .25 and before[name] >= 20 else ''}")
    kinds, total = Counter(family(sets[key]) for key in why), Counter(family(name) for name in sets.values())
    print('  ', {name: f'{kinds[name]} of {total[name]}' for name in sorted(total)})
folders = {Path(job['folder']).name: Path(job['folder']) for job in json.loads((work / 'ordinary.json').read_text())}
bad = {key: [word for word in words if word != 'no grasp known'] for name, some in named.items() if name.startswith('ordinary') for key, words in some.items()}
bad = {key: words for key, words in bad.items() if words}
(results / 'drop-ordinary.txt').write_text(''.join(f'{folders[key].parent.name}/{key}\n' for key in sorted(bad, key=lambda key: folders[key].parent.name)))
print('ORDINARY:', len(bad), 'of', len(folders), Counter(word for words in bad.values() for word in words))
