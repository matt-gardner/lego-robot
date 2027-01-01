"""usage: run.sh /tmp/audit/returns.py OUT.jsonl WORKERS closed|ordinary [HOW-MANY]   Does the hand touch or move the piece on its way back to the next stroke, and how high does it pass over it?

``closed``: all pushes in my closed sets, from their decision on. ``ordinary``: HOW-MANY successful recorded pushes, one pile after the other in the order of a hash, whole. Goes on where OUT stops.

A stroke moves the piece 4 mm or more; pauses under half a second belong to it. A way is what lies between two strokes, or between the decision and the first one (then the hand may come from afar). The hand's place is
measured along the way to the goal from the middle of the piece. One line per recording: its strokes (to go before and after, hand along at the start) and its ways:
  back      mm the hand goes back against the way to the goal
  moved     mm the piece is moved at most meanwhile;  away: mm it is farther from its goal afterwards
  over      least height (mm) of a finger above what of the piece lies under it (3 mm around), on the way back, None if no finger ever is over it
  cross     the same, but only while the middle of the jaws is over the piece: the hand's height as it passes over it
  passes    as ``over``, but only while the hand is over 4 mm, level, from where the way begins and over 12 mm from where the stroke begins: neither lifting off nor coming down
  near      least distance (mm, about 1 too large because both surfaces are points 1.5 to 2 mm apart) of a finger from the piece on the way back, from 0.3 s after its beginning until just before its end
  front     mm along of the hand at the beginning, positive = beside the middle or on the goal's side
"""
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from collect_trajectories import ROBOT
from extract import DATA
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

O = DATA.parent / 'other-commands'
DT, tools = .002, {}


def finger_points():
    """{link: points on its fingers' surface, 1.5 mm apart, in the link's frame}."""
    found = {}
    for shape_link, shapes in enumerate(tools['arm'].robot.doc['description']['links']):
        if shape_link not in planner.FINGERS:
            continue
        for shape in shapes:
            size, turn, at = np.asarray(shape['size'], float), planner.rotation(shape['pose']['quat']), np.asarray(shape['pose']['xyz'], float)
            if shape['kind'] == 'mesh':
                corners = np.asarray(shape['vertices'], float).reshape(-1, 3)
            elif shape['kind'] == 'box':
                corners = np.stack(np.meshgrid(*np.c_[-size, size], indexing='ij'), -1).reshape(-1, 3)
            else:
                continue
            for a, b, c in corners[ConvexHull(corners).simplices]:
                n = max(1, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / .0015)))
                u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n)
                keep = u + v <= 1 + 1e-9
                found.setdefault(shape_link, []).append((a + u[keep][:, None] * (b - a) + v[keep][:, None] * (c - a)) @ turn.T + at)
    return {link: (points := np.vstack(some))[np.unique(np.floor(points / .0012).astype(int), axis=0, return_index=True)[1]] for link, some in found.items()}  # One point a cell: triangles overlap a lot.


def fingers(q):
    links = tools['arm'].world.arm_fk(q.tolist())
    return np.vstack([points @ planner.rotation(links[link][3:]).T + np.asarray(links[link][:3]) for link, points in tools['fingers'].items()])


def begin():
    tools['arm'] = planner.Arm(str(DATA / 'robot' / ROBOT))
    tools['fingers'] = finger_points()


def look(job):
    label, folder = job
    try:
        rec = load_trajectory(folder, piles=DATA / 'piles', robots=DATA / 'robot')
        command = rec.command
        if command['phrase'] != 'push' or not rec.doc['success']:
            return dict(set=label, name='/'.join(Path(folder).parts[-2:]), skip=True)
        ticks, target, goal = rec.observation_ticks, command['target_index'], np.asarray(command['goal_xy'], float)
        begun = int(np.searchsorted(ticks, rec.doc['correction']['decision_tick'])) if label != 'ordinary' else 0
        joints, poses = rec['joint_positions_rad'].astype(float), rec['body_poses_xyz_wxyz'][:, target].astype(float)
        cloud = planner.surface_points(rec.pile.part_bytes[target])
        points = [cloud @ planner.rotation(pose[3:]).T + pose[:3] for pose in poses]
        middles = np.array([planner.box_centre(some)[:2] for some in points])
        sites = [tools['arm'].site(q) for q in joints]
        hands = np.array([(s[:3] + planner.rotation(s[3:]) @ planner.JAW_FACE) for s in sites])
        left = np.linalg.norm(goal - middles, axis=1) * 1e3
        goes = np.flatnonzero(np.linalg.norm(middles[6:] - middles[:-6], axis=1) > .001) + 3
        if label == 'ordinary':  # The pile settles in the first half second.
            begun = int(np.searchsorted(ticks, 267))
        goes = goes[goes > begun]
        last = len(middles) - 1
        strokes = [(max(run[0] - 3, begun), min(run[-1] + 3, last)) for run in np.split(goes, np.flatnonzero(np.diff(goes) > 15) + 1) if len(run)]
        strokes = [(a, b) for a, b in strokes if np.linalg.norm(middles[b] - middles[a]) >= .004]

        def along(k):
            way = (goal - middles[k]) / max(np.linalg.norm(goal - middles[k]), 1e-9)
            return float((hands[k, :2] - middles[k]) @ way * 1e3)

        ways = []
        for number, (a, b) in enumerate(strokes):
            first = strokes[number - 1][1] if number else begun
            if a - first < 3:
                continue
            place = [along(k) for k in range(first, a + 1)]
            over = near_by = cross = passes = None
            top = int(np.argmax(place))
            rear = first + top + int(np.argmin(place[top:]))  # The way back ends where the hand is farthest behind.
            for k in range(first, rear + 1, 2):
                if np.linalg.norm(points[k] - hands[k], axis=1).min() > .08:
                    continue
                hand = fingers(joints[k])
                hand = hand[((hand > points[k].min(0) - .03) & (hand < points[k].max(0) + .03)).all(1)]  # The rest is farther than 30 mm.
                if not len(hand):
                    continue
                if k >= first + 9 and k < rear - 3:  # Not while it lets go of the piece, nor when it stands ready behind it.
                    gap = float(cKDTree(points[k]).query(hand)[0].min() * 1e3)
                    near_by = gap if near_by is None else min(near_by, gap)
                else:
                    continue
                here = hand[(np.abs(hand[:, :2] - middles[k]) < np.ptp(points[k][:, :2], axis=0) / 2).all(1)]
                if len(here):
                    level = points[k][:, :2]
                    apart, near = cKDTree(level).query(here[:, :2], k=24, distance_upper_bound=.003)
                    held = np.isfinite(apart)
                    near = np.where(held, near, 0)
                    # Over the piece only if there is piece on all four sides of the finger point; one beside it is not.
                    right, ahead = (level[near][..., axis] > here[:, None, axis] for axis in (0, 1))
                    inside = np.all([(held & (right == a) & (ahead == b)).any(1) for a in (False, True) for b in (False, True)], axis=0)
                    if inside.any():
                        gaps = (here[:, 2] - np.where(held, points[k][near, 2], -np.inf).max(1))[inside] * 1e3
                        over = float(gaps.min()) if over is None else min(over, float(gaps.min()))
                        if (np.abs(hands[k, :2] - middles[k]) < np.ptp(points[k][:, :2], axis=0) / 2).all():
                            cross = float(gaps.min()) if cross is None else min(cross, float(gaps.min()))
                        if np.linalg.norm(hands[k, :2] - hands[first, :2]) > .004 and np.linalg.norm(hands[k, :2] - hands[a, :2]) > .012:
                            passes = float(gaps.min()) if passes is None else min(passes, float(gaps.min()))
            ways.append(dict(first=not number, seconds=round(float(ticks[a] - ticks[first]) * DT, 2), afar=round(float(np.linalg.norm(points[first] - hands[first], axis=1).min() * 1e3), 1), front=round(place[0], 1),
                             back=round(float(np.maximum.accumulate(place)[-1] - min(place[int(np.argmax(place)):])), 1), moved=round(float(np.linalg.norm(middles[first:a + 1] - middles[first], axis=1).max() * 1e3), 2),
                             away=round(float(left[a] - left[first]), 2), over=None if over is None else round(float(over), 1), cross=None if cross is None else round(cross, 1), near=None if near_by is None else round(near_by, 1), passes=None if passes is None else round(passes, 1), at_s=round(float(ticks[first]) * DT, 2)))
        return dict(set=label, name='/'.join(Path(folder).parts[-2:]), strokes=[[round(float(left[a]), 1), round(float(left[b]), 1), round(along(a), 1), round(float(ticks[a]) * DT, 2)] for a, b in strokes], ways=ways)
    except Exception as error:  # noqa: BLE001 - one unreadable recording is reported, not hidden.
        return dict(set=label, name='/'.join(Path(folder).parts[-2:]), error=f'{type(error).__name__}: {error}'[:200])


if __name__ == '__main__':
    out, workers, which = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    done = {(row['set'], row['name']) for row in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = []
    if which == 'closed':
        for batch in sorted([*O.glob('rl-sft-1-batch-*'), *O.glob('between-strokes-batch-*'), *O.glob('hover-batch-*'), *O.glob('stretch-batch-*'), *O.glob('two-goals-batch-*')]):
            if (batch / 'CLOSED').exists():
                jobs += [(batch.name, str(batch / 'trajectories' / name)) for name in (batch / 'use.txt').read_text().split()]
    elif which == 'trained':  # The pushes of a list "pile/traj task group folder", a label of its own for those that begin at a decision.
        seen = {json.loads(line)['name'] for name in ('closed', 'ordinary', 'ordinary-all') for line in Path(f'/tmp/audit/ret/{name}.jsonl').read_text().splitlines()}
        for name, task, group, line_folder in (line.split(None, 3) for line in Path(sys.argv[4]).read_text().splitlines()):
            folder = line_folder
            if task == 'push' and name not in seen:
                folder = folder.strip().replace('/Volumes/App Storage/lego-robot/data', '/mnt/dockyard/lego-robot-data')
                if Path(folder).is_symlink():  # Links hold the path on the Mac.
                    folder = str(Path(folder).readlink()).replace('/Volumes/App Storage/lego-robot/planner', str(DATA.parent)).replace('/Volumes/App Storage/lego-robot/data', '/mnt/dockyard/lego-robot-data')
                jobs.append(('trained' if group != 'None' or '/corrections/' in line_folder else 'ordinary', folder))
    elif sys.argv[4] == 'all':  # Every one, newest first.
        held = {pile for piles in json.loads((DATA / 'sft/held_piles.json').read_text()).values() for pile in piles}
        found = []
        for doc in (DATA / 'trajectories').glob('pile_*/traj_*/trajectory.json'):
            if doc.parts[-3] not in held:
                row = json.loads(doc.read_text())
                if row['command']['phrase'] == 'push' and row.get('success') and not row.get('sft_exclusion'):
                    found.append((doc.stat().st_mtime, str(doc.parent)))
        jobs = [('ordinary', folder) for _, folder in sorted(found, reverse=True)]
    else:
        held = {pile for piles in json.loads((DATA / 'sft/held_piles.json').read_text()).values() for pile in piles}
        order = sorted((DATA / 'trajectories').iterdir(), key=lambda path: hashlib.sha256(path.name.encode()).hexdigest())
        wanted = int(sys.argv[4])
        for pile in order:
            if len(jobs) >= wanted:
                break
            if pile.name in held:
                continue
            for folder in sorted(pile.iterdir(), key=lambda path: hashlib.sha256(path.name.encode()).hexdigest()):
                doc = folder / 'trajectory.json'
                if doc.exists():
                    doc = json.loads(doc.read_text())
                    if doc['command']['phrase'] == 'push' and doc.get('success') and not doc.get('sft_exclusion'):
                        jobs.append(('ordinary', str(folder)))
                        break
    jobs = [job for job in jobs if (job[0], '/'.join(Path(job[1]).parts[-2:])) not in done]
    if which == 'closed' or sys.argv[4] != 'all':
        jobs.sort(key=lambda job: hashlib.sha256(job[1].encode()).hexdigest())  # Mixed, so that a part speaks for all.
    print(len(jobs), 'to do', flush=True)
    with Pool(workers, begin, maxtasksperchild=60) as pool, out.open('a') as file:
        for row in pool.imap_unordered(look, jobs, chunksize=4):
            file.write(json.dumps(row) + '\n')
            file.flush()
    print('done', flush=True)
