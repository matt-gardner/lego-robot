"""usage: place_tasks.py NUMBER [COUNT] [LEAST_PIECES]   loop/tasks/places-NUMBER.json: COUNT (100) fresh places from rest on crowded training piles, form of loop-4's STARTS.json.

Pile, robot and settling come from a place or grasp recording in rl-starts-1/data; the order is a new one: a random uncovered piece within reach that has at least one grasp that fits (usual or finer), and a free goal 8 to 30 cm away. "proven": false,
as no whole place has been carried out. No task (pile and piece) that any earlier STARTS or tasks file has; as many different piles as there are, before any comes twice."""
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zlib
sys.path[:0] = ['/workspace/lego-grasps/scripts', '/workspace/lego-grasps/src']  # helper/all-graspable: every grasp that a hand has room for.
import numpy as np
from scipy.spatial import cKDTree
from collect_trajectories import ROBOT, reserved_piles
from so101 import all_grasps, arm_planner as planner, command_continuation as continuation
import barred_piles
from so101.trajectory_data import load_trajectory


def in_reach(centre):
    """Whether a piece lies where recordings have their targets, seen from the arm's base."""
    return planner.REACH[0] <= math.hypot(*centre[:2]) <= planner.REACH[1] and abs(math.atan2(centre[1], centre[0])) <= planner.AZIMUTH


def free_of_others(scene, target, goal):
    """Metres, seen from above, between the piece as it lies, moved to ``goal``, and the nearest other one at any height. A tilted plate over the goal leaves no room there."""
    there = scene.clouds[target][:, :2] - planner.box_centre(scene.clouds[target])[:2] + goal
    others = scene.others(target)[:, :2]
    near = others[np.linalg.norm(others - goal, axis=1) < .15]
    return cKDTree(near).query(there)[0].min() if len(near) else .15


B = Path('/mnt/data/lego-planner-takeover')
O, D, A = B / 'other-commands', B / 'data', Path('/tmp/audit')
number, count, least = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 100, int(sys.argv[3]) if len(sys.argv) > 3 else 60
out = B / 'loop/tasks' / f'places-{number:03d}.json'
assert not out.exists(), out
L_SPARE = out.with_name('finer-spare.jsonl')  # Not .json: the loop does not draw from it.
names = lambda path: set(re.findall(r'pile_\d+', path.read_text()))
barred = barred_piles.never() | set(reserved_piles(D)[0])
used, often = set(), Counter()
for path in [*O.glob('*/STARTS*.json'), *(O / 'rl-starts').glob('STARTS-*.json'), *(B / 'loop/tasks').glob('places-*.json')]:
    try:
        for row in json.loads(path.read_text()):
            used.add((row['trajectory'].split('/')[0], row['target']))
            often[row['trajectory'].split('/')[0]] += path.parent.name == 'tasks'
    except (KeyError, TypeError, ValueError):
        print('not read as starts:', path, flush=True)
for path in (B / 'loop/tasks').glob('far-*.json'):
    used |= {(row['trajectory'].split('/')[0], row['target']) for row in json.loads(path.read_text())}
for path in (B / 'loop').glob('answered*.jsonl'):  # No piece may be both a lesson and a task.
    used |= {(row['trajectory'].split('/')[0], row['target']) for row in map(json.loads, path.read_text().splitlines()) if row.get('target') is not None}
arm, rng = planner.Arm(str(D / 'robot' / ROBOT)), np.random.default_rng([20261231, number])
source = O / 'rl-starts-1/data/trajectories'
piles = [pile for pile in sorted(os.listdir(source)) if pile.startswith('pile_') and pile not in barred and int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5]
piles = sorted((piles[i] for i in rng.permutation(len(piles))), key=lambda pile: often[pile])
rows, spare, why, wanted = [], [], Counter(), dict(finer=round(.12 * count), usual=count - round(.12 * count))  # As in places-001 to -005, so that rounds can be compared (a2941810). Other finer ones go to finer-spare.jsonl.
rest = L_SPARE.read_text().splitlines() if L_SPARE.exists() else []
used |= {(row['trajectory'].split('/')[0], row['target']) for row in map(json.loads, rest)}
print(time.strftime('%H:%M:%S'), len(piles), 'piles to choose from,', len(used), 'tasks used already', flush=True)
sources = {pile: [] for pile in piles}  # Starts on an open table, as on the play page: recordings, and the far tasks' own starts with the robot elsewhere, for other pieces.
for path in sorted((B / 'loop/tasks').glob('far-*.json')):
    for row in json.loads(path.read_text()):
        if (pile := row['trajectory'].split('/')[0]) in sources:
            sources[pile].append(source / row['trajectory'])
for pile in piles:
    for path in sorted((source / pile).glob('traj_*/trajectory.json')):
        doc = json.loads(path.read_text())
        if doc['command']['phrase'] in ('place', 'grasp') and doc['success'] and doc['robot_sha256'] == ROBOT[6:70] and 'correction' not in doc and not doc['static_boxes']:
            sources[pile].insert(0, path.parent)
            break
if (B / 'loop/tasks/open-starts.jsonl').exists():  # link_starts.py: the robot stands elsewhere, so other pieces are within reach.
    for line in (B / 'loop/tasks/open-starts.jsonl').read_text().splitlines():
        if (pile := json.loads(line)['trajectory'].split('/')[0]) in sources:
            sources[pile].insert(0, source / json.loads(line)['trajectory'])
piles = [pile for pile in piles if sources[pile]]
print(time.strftime('%H:%M:%S'), len(piles), 'of them with a start on an open table', flush=True)
visits = Counter()
for pile in piles * 24:  # Eight rounds gave 96 tasks of 100 for places-008.
    if len(rows) == count:
        break
    found = sources[pile][visits[pile] % len(sources[pile])]
    visits[pile] += 1
    t = load_trajectory(found, piles=D / 'piles', robots=D / 'robot')
    if t['body_poses_xyz_wxyz'].shape[1] < least:
        why['fewer pieces'] += 1
        continue
    scene = planner.Scene(t.pile.part_bytes, np.asarray(t['body_poses_xyz_wxyz'][0], float), t.static_boxes)
    task = None
    usable = (int(i) for i in rng.permutation(len(scene.clouds)) if (pile, int(i)) not in used and in_reach(scene.centre(i)) and not planner.covered(scene, i))  # Looked at one by one: that is slow in a crowd.
    for target in itertools.islice(usable, 6):
        centre = scene.centre(target)
        toward = np.r_[centre, arm.site(arm.home)[3:]]
        pile_points = all_grasps.Pile(scene)
        kinds = ('usual', False), ('finer', True)
        if not wanted['finer'] and len(rest) + len(spare) >= 50:  # Enough of them: the finer search is the slow part.
            kinds = kinds[:1]
        grasp = next((kind for kind, fine in kinds if all_grasps.grasps_of(arm, pile_points, target, toward, fine)), None)
        if grasp is None:
            why['a piece without a grasp that fits'] += 1
            continue
        over = lambda g: free_of_others(scene, target, g) >= .002
        goal = next((g for g in continuation.places_free(scene, target, 'place', rng, 12) if .08 <= math.dist(g, centre[:2]) <= .30 and over(g)), None)
        if goal is None:
            why['a piece without a free goal'] += 1
            continue
        task = target, goal, grasp, len(all_grasps.grasps_of(arm, pile_points, target, toward, most=4))
        break
    if task is None:
        why['no task found'] += 1
        continue
    target, goal, grasp, grasps = task  # Fewer than 4 different grasps: a tight one. No play of rounds 1 and 2 succeeded there.
    used.add((pile, target))
    if len(rows) % 10 == 9:
        print(time.strftime('%H:%M:%S'), len(rows) + 1, dict(why), flush=True)
    phases = list(map(str, t['tick_phase']))
    ahead = phases.index('approach') + 17
    rows_or_spare = rows if wanted[grasp] else spare
    wanted[grasp] -= bool(wanted[grasp])
    rows_or_spare.append(dict(command='place', kind='whole', test_kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0), trajectory=f'{pile}/{found.name}', recording_id=f'{pile}-place-{target}-{found.name[5:13]}-l{number}', pieces=len(scene.clouds), target=target, goal=[float(v) for v in goal],
                     use='training', name=None, number=0, seed=None, recordings='other-commands/rl-starts-1/data', source='recording, retold', task_group='place 80+' if len(scene.clouds) >= 80 else 'place 40-79',
                     before_s=round((phases.index('close') - ahead) * .002, 3) if 'close' in phases else 3., base=f'{pile}/{found.name}', limit_s=30., proven=False, solvable='yes', grasp=grasp, grasps=grasps, tight=grasps < 4, away_mm=round(math.dist(goal, scene.centre(target)[:2]) * 1e3, 1)))
if len(rows) < count:
    sys.exit(f'only {len(rows)} of {count} tasks: {dict(why)}, {len(spare)} spare')  # No list rather than one with another share.
some = {kind: [row for row in rows if row['grasp'] == kind] for kind in ('usual', 'finer')}
rows = [row for _, _, row in sorted(((i + .5) / len(kind), k, row) for k, kind in enumerate(some.values()) for i, row in enumerate(kind))]  # Evenly mixed. No two have the same first two values.
for i, row in enumerate(rows):
    row.update(name=f'loop-places-{number:03d}-{i:03d}_rest', seed=600000 + number * 1000 + i)
for i, row in enumerate(spare):
    row.update(name=f'loop-spare-{number:03d}-{i:03d}_rest', seed=900000 + number * 1000 + i)
partial = out.with_suffix('.part')
partial.write_text(json.dumps(rows, indent=1))
partial.rename(out)
with open(L_SPARE, 'a') as file:
    file.writelines(json.dumps(row) + '\n' for row in spare)
print(out, len(rows), 'tasks on', len({row['trajectory'].split('/')[0] for row in rows}), 'piles; pieces', np.percentile([row['pieces'] for row in rows], [0, 50, 100]), 'away mm', np.percentile([row['away_mm'] for row in rows], [0, 50, 100]), Counter(row['grasp'] for row in rows), dict(why))
