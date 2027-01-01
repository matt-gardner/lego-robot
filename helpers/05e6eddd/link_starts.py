"""link_starts.py SET... [--most N]   More open-table starts for place_tasks.py: the audited answers of play_places.py --far (other-commands/SET), at most two a pile, each replayed to its start as the practice server does, linked into rl-starts-1/data and named in loop/tasks/open-starts.jsonl.
The answer's own piece is no task by this; place_tasks.py orders other pieces from the same start. Piles that have no open start yet come first."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import barred_piles
from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.policy_trial import PolicyTrial
from so101.trajectory_data import load_trajectory
import hashlib

B = Path('/mnt/data/lego-planner-takeover')
O, D, L = B / 'other-commands', B / 'data', B / 'loop'
most = int(sys.argv[sys.argv.index('--most') + 1]) if '--most' in sys.argv else 10 ** 6
sets = [name for name in sys.argv[1:] if (O / name / 'audit').exists()]
source, out = O / 'rl-starts-1/data/trajectories', L / 'tasks/open-starts.jsonl'  # Not .json: the loop does not draw from it.
demo_recorder.engine(wheels=D / 'engine')
arm = planner.Arm(str(D / 'robot' / ROBOT))
never = barred_piles.never() | set(reserved_piles(D)[0])
have = Counter(json.loads(line)['trajectory'].split('/')[0] for line in out.read_text().splitlines()) if out.exists() else Counter()
known = {json.loads(line)['trajectory'] for line in out.read_text().splitlines()} if out.exists() else set()
listed = {row['trajectory'] for path in (L / 'tasks').glob('*.json') for row in json.loads(path.read_text())}
begun = {key.split('/')[0] for key in listed}
found, count = [], Counter()
for name in sets:
    audit = O / name / 'audit'
    left = set((audit / 'left-out.txt').read_text().split())
    last = max(path.stat().st_mtime for path in audit.glob('left-out*'))
    for path in sorted((O / name / 'states').glob('*.json')):
        for row in json.loads(path.read_text())['rows']:
            if 'saved' not in row:
                continue
            saved = Path(row['saved'])
            pile, key = saved.parent.name, '/'.join(saved.parts[-2:])
            if saved.name in left or path.stat().st_mtime > last or key in known or key in listed or pile in never or int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0:
                count['left out, barred, not audited or a start already'] += 1
                continue
            found.append((pile in begun, pile, key, saved, name))
print(len(found), 'to try on', len({row[1] for row in found}), 'piles;', len({row[1] for row in found if not row[0]}), 'piles without any task so far;', dict(count), flush=True)
done = 0
for _, pile, key, saved, name in sorted(found):
    if have[pile] >= 2 or done >= most:
        continue
    there = source / key
    new = not there.exists()
    if new:
        there.parent.mkdir(exist_ok=True)
        there.symlink_to(os.path.relpath(saved, there.parent))
    try:
        t = load_trajectory(there, piles=D / 'piles', robots=D / 'robot')
        if t.static_boxes:
            raise ValueError('boxes')
        PolicyTrial(arm, t, 30., dict(phase='approach', offset_s=.034, occurrence=0))
    except (RuntimeError, ValueError) as error:
        count[f'not usable: {error}'[:80]] += 1
        if new:
            there.unlink()
        continue
    have[pile] += 1
    done += 1
    with open(out, 'a') as file:
        file.write(json.dumps(dict(trajectory=key, made=name)) + '\n')
    if done % 10 == 0:
        print(done, dict(count), flush=True)
print('linked', done, 'on', len(have), 'piles', dict(count))
