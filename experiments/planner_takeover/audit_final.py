"""The final list: list B, what the visibility rule names, and scenes of which only one lie would be left. usage: audit_final.py AUDIT_DIR RESULTS_DIR

Writes final-drop-corrections.txt (one trajectory id a line), final-drop-ordinary.txt (pile/trajectory, training recordings), final-per-set.txt and final-why.json.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

work, results = map(Path, sys.argv[1:3])
jobs = json.loads((work / 'corrections-final.json').read_text())
sets = {Path(job['folder']).name: job['set'] for job in jobs}
alone = 'its scene has no other lie left'
why = {key: words for key, words in json.loads((results / 'drop-corrections-B.json').read_text()).items() if words != [alone]}
for key in (results / 'drop-not-visible.txt').read_text().split():
    why[key] = why.get(key, []) + ['told piece not in view']
scenes = defaultdict(list)
for job in jobs:
    turned = json.loads((Path(job['folder']) / 'trajectory.json').read_text())['correction'].get('turned')
    if turned:
        scenes[turned['id']].append(Path(job['folder']).name)
for lies in scenes.values():
    left = [key for key in lies if key not in why]
    if len(lies) > 1 and len(left) == 1:
        why[left[0]] = [alone]
assert set(why) <= set(sets)
(results / 'final-drop-corrections.txt').write_text(''.join(key + '\n' for key in sorted(why)))
(results / 'final-why.json').write_text(json.dumps(why, indent=0))
ordinary = (results / 'drop-ordinary.txt').read_text().split()
held_out = set((work.parent / 'heldout' / 'list.txt').read_text().split())
assert len(ordinary) == len(set(ordinary)) and not held_out & set(ordinary)
(results / 'final-drop-ordinary.txt').write_text(''.join(name + '\n' for name in ordinary))
words = ['closes out of place', 'comes down early', 'told piece not in view', 'through the arm itself', alone]
lines = [f"{'set':<52} checked  dropped   stay | place  early  view  itself  alone   (one recording can have several reasons)"]
for name in sorted(set(sets.values())):
    mine = [why[key] for key in why if sets[key] == name]
    total = sum(value == name for value in sets.values())
    count = Counter(word for some in mine for word in some)
    lines.append(f"{name:<52} {total:>6} {len(mine):>5} {len(mine) / total:5.1%} {total - len(mine):>6} | " + ' '.join(f'{count[word]:>5}' for word in words))
count = Counter(word for some in why.values() for word in some)
lines.append(f"{'ALL CORRECTIONS':<52} {len(sets):>6} {len(why):>5} {len(why) / len(sets):5.1%} {len(sets) - len(why):>6} | " + ' '.join(f'{count[word]:>5}' for word in words))
lines.append(f"{'ordinary recordings (training)':<52} {len(json.loads((work / 'ordinary.json').read_text())):>6} {len(ordinary):>5}")
(results / 'final-per-set.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
