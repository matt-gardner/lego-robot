"""far_tasks.py NUMBER SET [MOST]   Loop tasks from the proven answers of play_places.py --far (other-commands/SET): loop/tasks/far-NNN.json, form of places-NNN.json, "proven": true. Open table, robot anywhere, goal or piece 26 to 33 cm out.
Only answers that the audit let through (SET/audit/left-out.txt) and that no earlier far-*.json has; each is replayed to its start as the practice server does. Links them into rl-starts-1/data."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import barred_piles
from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.policy_trial import PolicyTrial, start_tick
from so101.trajectory_data import load_trajectory

B = Path('/mnt/data/lego-planner-takeover')
O, D, L = B / 'other-commands', B / 'data', B / 'loop'
number, name, most = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100
out, source = L / 'tasks' / f'far-{number:03d}.json', O / 'rl-starts-1/data/trajectories'
assert not out.exists(), out
demo_recorder.engine(wheels=D / 'engine')
arm = planner.Arm(str(D / 'robot' / ROBOT))
left, never = set((O / name / 'audit/left-out.txt').read_text().split()), barred_piles.never()
seen = {path.name for path in (O / name / 'audit').rglob('traj_*')} | {Path(line).name for line in (O / name / 'audit').rglob('*.json')}
used = {row['trajectory'] for path in (L / 'tasks').glob('far-*.json') for row in json.loads(path.read_text())}
taught = {(row['trajectory'].split('/')[0], row.get('target')) for path in L.glob('answered*.jsonl') for row in map(json.loads, path.read_text().splitlines())}  # A task must be new to the model.
rows, count, last = [], Counter(), max(path.stat().st_mtime for path in (O / name / 'audit').glob('left-out*'))
shown = set(Path(f'/tmp/sheets-{name}-audit/shown.txt').read_text().split())  # What was drawn, and so looked at.
begun = {row['trajectory'].split('/')[0] for path in (L / 'tasks').glob('*.json') for row in json.loads(path.read_text())}
for path in sorted((O / name / 'states').glob('*.json'), key=lambda path: (path.stem in begun, path.stem)):  # Piles without any task first (a2941810).
    for row in json.loads(path.read_text())['rows']:
        if 'saved' not in row or len(rows) == most:
            continue
        saved = Path(row['saved'])
        pile, key = saved.parent.name, '/'.join(saved.parts[-2:])
        if key in used or (pile, row['piece']) in taught or pile in never or saved.name in left or saved.name not in shown:
            count['used, barred, left out by the audit or not audited yet'] += 1
            continue
        there = source / key
        there.parent.mkdir(exist_ok=True)
        if not there.exists():
            there.symlink_to(os.path.relpath(saved, there.parent))
        t, late = load_trajectory(there, piles=D / 'piles', robots=D / 'robot'), dict(phase='approach', offset_s=.034, occurrence=0)
        try:
            trial = PolicyTrial(arm, t, 30., late)
        except (RuntimeError, ValueError) as error:
            count[f'does not replay: {error}'[:80]] += 1
            there.unlink()
            continue
        tick, phases, pieces = start_tick(t, 'approach', .034, 0), list(map(str, t['tick_phase'])), t['body_poses_xyz_wxyz'].shape[1]
        goal = t.command['goal_xy']
        rows.append(dict(command='place', kind='whole', test_kind='whole', late=late, trajectory=key, recording_id=f"{pile}-place-{t.command['target_index']}-{saved.name[5:13]}-far{number}", pieces=pieces, target=t.command['target_index'], goal=[float(v) for v in goal],
                         use='training', name=f'loop-far-{number:03d}-{len(rows):03d}_rest', number=0, seed=700000 + number * 1000 + len(rows), recordings='other-commands/rl-starts-1/data', source='planner answer, own start', task_group='place 80+' if pieces >= 80 else 'place 40-79',
                         before_s=round((phases.index('close') - tick) * .002, 3), base=key, limit_s=30., proven=True, solvable="yes", grasp='planner', far=row['far'], goal_mm=row['goal_mm'], piece_mm=row['piece_mm'], away_mm=round(float(np.linalg.norm(np.asarray(goal) - trial.demo.centre()[:2])) * 1e3, 1)))
partial = out.with_suffix('.part')
partial.write_text(json.dumps(rows, indent=1))
partial.rename(out)
print(out, len(rows), 'tasks on', len({row['trajectory'].split('/')[0] for row in rows}), 'piles;', Counter(row['far'] for row in rows), 'goal mm', sorted(row['goal_mm'] for row in rows), dict(count), 'engine', t.doc['engine']['version'])
