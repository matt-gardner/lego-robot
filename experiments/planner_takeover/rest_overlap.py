"""Which test grasps share a source with the scenes of the from-rest evaluation set. usage: rest_overlap.py SET OLD_TEST_FOLDER OUT.json

A test grasp of the 106 "shares its moments" if a scene was taken from an attempt that began from the same recording at the same moment; "shares its pile" if only the pile is the same.
"""
from collections import Counter
import json
from pathlib import Path
import sys

HOME = Path('/mnt/data/lego-planner-takeover')
chosen, folder, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


def key(row):
    return row['trajectory'].split('/')[-1], json.dumps({k: row['late'][k] for k in ('phase', 'offset_s')} if row['late'] else None, sort_keys=True)


lines = [json.loads(line) for line in (folder / 'attempts.jsonl').read_text().splitlines()]
lines = [row for row in lines if row.get('command', 'grasp') == 'grasp']
scenes, by_attempt = {}, {}
for path in sorted((HOME / 'work/rest-stretch-eval/states').glob('*.json')):
    job = json.loads(path.read_text())['job']
    by_attempt[job['name']] = job['source'], job['recording'].split('/')[-1], json.dumps({k: job['late'][k] for k in ('phase', 'offset_s')} if job['late'] else None, sort_keys=True)
for path in chosen.glob('trajectories/*/*/trajectory.json'):
    turned = json.loads(path.read_text())['correction']['turned']
    scenes[turned['id']] = path.parents[1].name, turned['band']
taken, piles = {}, {}
for scene, (pile, band) in scenes.items():
    taken.setdefault(by_attempt[scene][1:], []).append(scene)
    piles.setdefault(pile, []).append(scene)
rows = [dict(number=row['number'], repeat=row['repeat'], attempt=row['attempt'], pile=row['pile'], kind=row['kind'], shares='moments' if key(row) in taken else 'pile' if row['pile'] in piles else 'nothing', scenes=sorted(taken.get(key(row), ()))) for row in lines]
out.write_text(json.dumps(dict(test=folder.name, scenes=len(scenes), test_grasps=rows), indent=1))
print(len(rows), 'test grasps:', dict(Counter(row['shares'] for row in rows)))
print('from the same start:', sorted({(row['number'], row['pile'], row['kind']) for row in rows if row['shares'] == 'moments'}))
print('scenes from a start of the test:', sum(by_attempt[scene][1:] in {key(row) for row in lines} for scene in scenes), 'of', len(scenes), '; on a pile of the test:', sum(pile in {row['pile'] for row in lines} for pile, _ in scenes.values()))
