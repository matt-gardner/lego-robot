"""One row a task of rl_tasks.py's list, for a run that makes the distances itself: usage: rl_tasks_one.py TASKS.json STARTS_DIR FILE

Writes STARTS_DIR/FILE with the row at 2.5 s of every task that has one, named like the task, and links its recording into STARTS_DIR/data. Grasps with 40 pieces and more come twice as often as in the list's own turns: two of them, then one other.
"""
import json
import os
from pathlib import Path
import sys

E = Path('/mnt/data/lego-planner-takeover')
tasks, folder = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
out = folder / sys.argv[3]
if out.exists():
    sys.exit(f'{out} is there already; a list that is handed over never changes')
rows = [{key: value for key, value in row.items() if key not in ('task', 'distance')} | dict(name=row['task'], recordings=str((folder / 'data').resolve().relative_to(E))) for row in tasks if row['distance'] == '2.5']
wanted = [row for row in rows if row['command'] == 'grasp' and row['pieces'] >= 40]
others = [row for row in rows if not (row['command'] == 'grasp' and row['pieces'] >= 40)]
ordered = []
while wanted or others:
    ordered += [some.pop(0) for some in (wanted, wanted, others) if some]
for row in ordered:
    place = folder / 'data/trajectories' / row['trajectory']
    place.parent.mkdir(exist_ok=True)
    if not place.is_symlink():
        place.symlink_to(os.path.relpath((E / 'data/trajectories' / row['trajectory']).resolve(), place.parent.resolve()))
    assert (place / 'trajectory.json').exists(), place
out.write_text(json.dumps([{'task_group' if key == 'group' else key: value for key, value in row.items()} for row in ordered], indent=1))  # Attempts have a ``group`` of their own.
for n in (100, 300, 600, len(ordered)):
    print(n, {group: sum(row['group'] == group for row in ordered[:n]) for group in sorted({row['group'] for row in ordered})})
