"""Every pile of Matt's test-piles.txt that is not barred yet: its recordings go to untaught-test-piles.txt (drawn by nobody, draws.py), the pile to barred-piles.json (rl_mix.py), its loop tasks to loop-skip.txt. Run before the trainer starts (loop_c.sh)."""
import json
import os
from pathlib import Path

W, P, R = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT'])
tests = (P / 'work/matt-queue/test-piles.txt').read_text().split()
if (far := W / 'far-test.json').exists():  # The far test (262ce8a1, Jan 1 16:25Z): out of tasks and lessons for good.
    tests += [pile for pile in json.loads(far.read_text())['piles'] if pile not in tests]
untaught, barred_file, skip = W / 'untaught-test-piles.txt', W / 'barred-piles.json', W / 'loop-skip.txt'
done = {line.split('/')[0] for line in untaught.read_text().splitlines() if line.strip()}
barred = json.loads(barred_file.read_text())
for pile in tests:
    names = {f'{pile}/{t.name}' for root in [*R.glob('data/trajectories'), *R.glob('data/*/trajectories'), *P.glob('other-commands/*/data/trajectories')] for t in (root / pile).glob('traj_*')}
    if pile not in done:
        with untaught.open('a') as out:
            out.writelines(f'{name} 0 9999\n' for name in sorted(names) or [f'{pile}/none'])
    if pile not in barred['barred']:
        barred['barred'].append(pile)
        part = barred_file.with_suffix('.part')
        part.write_text(json.dumps(barred))
        part.replace(barred_file)
    tasks = {row['name'] for file in (P / 'loop/tasks').glob('*.json') for row in json.loads(file.read_text()) if row['trajectory'].split('/')[0] == pile} - set(skip.read_text().split())
    with skip.open('a') as out:
        out.writelines(f'{name}\n' for name in sorted(tasks))
    print('test pile', pile, 'recordings', len(names), 'barred before', pile in done, 'tasks newly left out', sorted(tasks), flush=True)
