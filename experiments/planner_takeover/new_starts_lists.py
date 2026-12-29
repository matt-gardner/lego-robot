"""Which piles and which pieces new_starts.py may take. usage: new_starts_lists.py WORK_DIR   writes piles.json (80 pieces and more, those never played first) and used.json"""
import json
from pathlib import Path
import sys
import zlib

from collect_trajectories import reserved_piles
from guard import guard_piles

E = Path('/mnt/data/lego-planner-takeover')
work, data, other = Path(sys.argv[1]), E / 'data', E / 'other-commands'
work.mkdir(parents=True, exist_ok=True)
barred = json.loads(sorted(other.glob('dagger-*/barred-piles.json'))[-1].read_text())
names, hashes = reserved_piles(data)
held = {pile for some in json.loads((data / 'sft/held_piles.json').read_text()).values() for pile in some}
out = set(barred['barred']) | guard_piles(data) | set(names) | held
used, played = set(), set()
for path in [*other.glob('dagger-*/STARTS*.json'), *other.glob('dagger-*/new.json')]:
    for row in json.loads(path.read_text()):
        used.add((row['trajectory'].split('/')[0], int(row['target'])))
for path in other.glob('dagger-*/attempts/attempts.jsonl'):
    for row in map(json.loads, path.read_text().splitlines()):
        used.add((row['pile'], int(row['target'])))
played = {pile for pile, _ in used}
piles = []
for path in sorted((data / 'piles').glob('*/pile.json')):
    pile = path.parent.name
    if pile not in out and len(json.loads(path.read_text())['plan']) >= 80:
        docs = [json.loads(name.read_bytes()) for name in (data / 'trajectories' / pile).glob('traj_*/trajectory.json')]
        if any(doc['command']['phrase'] != 'view' and doc['success'] and not doc['sft_exclusion'] and 'engine' in doc and doc['pile_sha256'] not in hashes for doc in docs):
            piles.append(pile)
unchecked = [pile for pile in piles if pile not in set(barred['checked'])]
piles.sort(key=lambda pile: (pile in played, zlib.crc32(pile.encode())))
(work / 'piles.json').write_text(json.dumps(piles))
(work / 'used.json').write_text(json.dumps(sorted(used)))
print(len(piles), 'piles of 80 and more,', sum(pile not in played for pile in piles), 'never played;', len(used), 'pile + piece played or listed; not in "checked":', unchecked[:20], len(unchecked))
