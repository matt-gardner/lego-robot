"""Which lie of each published mirror scene stays and which turns, as scenes.json of the mirror evaluation set. usage: mirror_scenes.py WORK SETS LEAVE_OUT.json OUT.json"""
import json
from pathlib import Path
import sys

work, sets, leave = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())['leave_out']
known = {}
for run in ('turn-near', 'turn-far', 'turn-wide-2', 'turn-wide'):
    for path in (work / run / 'states').glob('*.json'):
        job = json.loads(path.read_text())
        for row in job['rows']:
            if row['result'] == 'works':
                known[Path(row['saved']).name] = run, job, row
rows = []
for name in ('grasp-mirror-near-20261226', 'grasp-mirror-far-20261226', 'grasp-turned-near-20261226', 'grasp-turned-wide-stay-20261226'):
    out = {entry['id'] for entry in leave.get(name, ())}
    for path in sorted((sets / name / 'trajectories').glob('*/*/trajectory.json')):
        run, job, row = known[path.parent.name]
        assert json.loads(path.read_text())['correction']['turned']['id'] == job['name']
        rows.append(dict(set=name, id=path.parent.name, scene=job['name'], pile=path.parents[1].name, part='near' if run == 'turn-near' else 'far', hand=job['kind'], hand_mm=job['from_piece_mm'], measured_to='middle of the piece' if 'wide' in run else 'own grasp', piece=job['target'],
                         near_square=row['square'], needs_deg=row['least_deg'], planner_turns_deg=row['turns_deg'], after_half_s=row['after_half_s'], after_one_s=row['after_one_s'], closes_after_s=row['closes_after_s'], stay=abs(row['turns_deg']) < 10, leave_out=path.parent.name in out))
Path(sys.argv[4]).write_text(json.dumps(rows, indent=1))
scenes = {}
for row in rows:
    if not row['leave_out']:
        scenes.setdefault(row['scene'], []).append(row['stay'])
print(len(rows), 'recordings,', len({row['scene'] for row in rows}), 'scenes; after leaving out', sum(map(len, scenes.values())), 'and', len(scenes), '; stay', sum(map(sum, scenes.values())), '; scenes with both', sum(any(s) and not all(s) for s in scenes.values()))
