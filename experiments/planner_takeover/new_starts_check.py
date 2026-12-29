"""The last check of new starts before they are handed over. usage: new_starts_check.py STARTS.json OTHER_STARTS.json [OTHER ...]

Stops if a pile is barred, held, reserved or of the guard, if a pile + piece stands in another list or was recorded, or a proof does not say that it is not taught. Counts the piles that "checked" does not name.
"""
import json
from pathlib import Path
import sys

from collect_trajectories import reserved_piles
from guard import guard_piles

E = Path('/mnt/data/lego-planner-takeover')
starts, data = json.loads(Path(sys.argv[1]).read_text()), E / 'data'
barred = json.loads(sorted((E / 'other-commands').glob('dagger-*/barred-piles.json'))[-1].read_text())
names, hashes = reserved_piles(data)
held = {pile for some in json.loads((data / 'sft/held_piles.json').read_text()).values() for pile in some}
out = set(barred['barred']) | guard_piles(data) | set(names) | held
others = {(row['trajectory'].split('/')[0], int(row['target'])) for path in sys.argv[2:] for row in json.loads(Path(path).read_text())}
piles = [row['trajectory'].split('/')[0] for row in starts]
assert len(set(piles)) == len(piles), 'a pile twice'
assert not set(piles) & out, set(piles) & out
assert not {(pile, row['target']) for pile, row in zip(piles, starts)} & others, 'in another list'
for pile, row in zip(piles, starts):
    doc = json.loads((E / row['recordings'] / 'trajectories' / row['trajectory'] / 'trajectory.json').read_text())
    assert doc['correction']['use'] == 'start only, not taught' and doc['success'] and doc['pile_sha256'] not in hashes and doc['recording_id'] == row['recording_id'] and doc['command']['target_index'] == row['target'], pile
    for path in (data / 'trajectories' / pile).glob('traj_*/trajectory.json'):
        assert json.loads(path.read_bytes())['command']['target_index'] != row['target'], (pile, 'recorded')
print(len(starts), 'starts all right;', min(row['pieces'] for row in starts), 'to', max(row['pieces'] for row in starts), 'pieces; not in "checked":', sorted(set(piles) - set(barred['checked'])))
