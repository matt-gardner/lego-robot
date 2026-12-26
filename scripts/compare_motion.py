"""How the planner's corrections for view, place and push move, against ordinary recordings on the same piles.

usage: compare_motion.py DATA OUT.json LIST... [--processes 3] [--ordinary 4]

Each LIST names correction folders, one a line. A correction counts from its decision on, an ordinary recording from its
start. For every pile the mean of each measure is taken over both kinds, and the difference is averaged over piles with a
95% interval from drawing the piles again. Corrections are split by how far the hand was from the piece at the decision.
Speeds are mm/s, distances mm, turns degrees, times s.
"""
import argparse
from collections import defaultdict
import json
import math
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101.pile_state import load_pile

DT = .002
STAGES = dict(near='near', touching='near', gripped='held', holding='held')
ARM = None


def turned(one, two):
    return math.degrees(2 * math.acos(min(1., abs(float(one @ two)))))


def way_there(hands, times, end):
    """The way to where the hand is at row ``end``: speed, height above that place and turn still to do at some distances."""
    apart = np.linalg.norm(hands[:end + 1, :3] - hands[end, :3], axis=1) * 1e3
    speed = np.r_[0., np.linalg.norm(np.diff(hands[:end + 1, :3], axis=0), axis=1) / np.maximum(np.diff(times[:end + 1]), 1e-6)] * 1e3
    found = {}
    for distance in (100, 50, 20, 10):
        outside = np.flatnonzero(apart > distance)
        if len(outside) and outside[-1] < end:  # The last time it comes that near.
            row = outside[-1] + 1
            found.update({f'speed at {distance}': speed[row], f'height at {distance}': (hands[row, 2] - hands[end, 2]) * 1e3, f'turn left at {distance}': turned(hands[row, 3:], hands[end, 3:])})
    if 'speed at 100' in found:
        begins, ends = np.flatnonzero(apart > 100)[-1] + 1, np.flatnonzero(apart > 20)[-1] + 1
        if ends - begins > 2:
            found['slowest between 100 and 20'] = speed[begins:ends].min()
    found['fastest'] = float(np.sort(speed)[-min(3, len(speed)):].mean()) if len(speed) > 3 else np.nan
    return found


def measure(job):
    global ARM
    data, folder, ordinary = job
    ARM = ARM or planner.Arm(str(data / 'robot' / ROBOT))
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz') as file:
        times, phases, joints, poses = file['time_s'], file['tick_phase'], file['joint_positions_rad'], file['body_poses_xyz_wxyz'][:, doc['command']['target_index']]
    first = 250 if ordinary else doc['correction']['decision_tick']
    rows = np.flatnonzero(times >= first * DT - 1e-6)
    times, joints, poses = times[rows], joints[rows], poses[rows]
    phase = phases[np.minimum(np.rint(times / DT).astype(int), len(phases) - 1)]
    hands = np.array([ARM.site(q) for q in joints])
    starts = lambda name: np.flatnonzero((phase == name) & np.r_[True, phase[:-1] != name])
    lasts = lambda name: np.flatnonzero((phase == name) & np.r_[phase[1:] != name, True])
    command, found = doc['command']['phrase'], {}
    speed = np.r_[0., np.linalg.norm(np.diff(hands[:, :3], axis=0), axis=1) / np.maximum(np.diff(times), 1e-6)] * 1e3
    if command == 'view' and len(starts('view')):
        end = len(hands) - 1
        found.update({f'way: {key}': value for key, value in way_there(hands, times, end).items()})
        camera, piece = ARM.site(joints[end], 'wrist_cam'), poses[end, :3]
        found.update({'camera above piece': (camera[2] - piece[2]) * 1e3, 'camera to piece': np.linalg.norm(camera[:3] - piece) * 1e3, 'camera beside piece': np.linalg.norm(camera[:2] - piece[:2]) * 1e3,
                      'held still s': times[-1] - times[starts('view')[-1]], 'highest hand on the way': (hands[:, 2].max() - hands[end, 2]) * 1e3})
    if command == 'place' and len(starts('release')):
        if len(starts('close')):
            end = starts('close')[0]
            found.update({f'grasp: {key}': value for key, value in way_there(hands, times, end).items()})
        down = starts('release')[-1]
        if len(starts('transport')):
            begin = starts('transport')[-1]
            carried = slice(begin, down + 1)
            rise, away = (poses[carried, 2] - poses[-1, 2]) * 1e3, np.linalg.norm(poses[carried, :2] - poses[-1, :2], axis=1) * 1e3
            pace = np.r_[0., np.linalg.norm(np.diff(poses[carried, :3], axis=0), axis=1) / np.maximum(np.diff(times[carried]), 1e-6)] * 1e3
            found['carry: highest piece'] = rise.max()
            if (far := away > 40).sum() > 3:
                found.update({'carry: usual height': np.median(rise[far]), 'carry: speed': np.median(pace[far])})
            sinking = np.r_[0., -np.diff(poses[carried, 2]) / np.maximum(np.diff(times[carried]), 1e-6)] * 1e3
            for height in (30, 10, 3):
                above = np.flatnonzero(rise > height)
                if len(above) and above[-1] + 1 < len(rise):
                    row = above[-1] + 1
                    found.update({f'set down: sinks at {height}': sinking[row], f'set down: beside goal at {height}': away[row]})
        tail = slice(down, len(hands))
        found.update({'leave: rises': (hands[tail, 2].max() - hands[down, 2]) * 1e3, 'leave: fastest': speed[tail].max(), 'leave: jaw opens by': math.degrees(joints[tail, 5].max() - joints[down, 5])})
    if command == 'push' and len(starts('push')):
        goal = np.asarray(doc['command']['goal_xy'])
        begins, ends = starts('push'), lasts('push')
        found['strokes'] = len(begins)
        begin, end = begins[0], ends[0]
        if begin > 5:  # Not from the middle of a stroke.
            found.update({f'way: {key}': value for key, value in way_there(hands, times, begin).items()})
        moving = np.r_[0., np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) / np.maximum(np.diff(times), 1e-6)] * 1e3
        touched = np.flatnonzero(moving[begin:end + 1] > 5)
        if len(touched) and np.linalg.norm(goal - poses[begin, :2]) > .01:
            hit, way = begin + touched[0], (goal - poses[begin, :2]) / np.linalg.norm(goal - poses[begin, :2])
            behind = poses[hit, :2] - hands[hit, :2]
            # Beside the line counts from the middle of the jaws to the middle of the piece; its catalog origin may lie centimetres off.
            turn = planner.rotation(poses[hit, 3:])
            middle = planner.box_centre(planner.surface_points(load_pile(data / 'piles' / doc['pile_id'] / 'pile.json').part_bytes[doc['command']['target_index']]) @ turn.T + poses[hit, :3])[:2]
            offset = middle - hands[hit, :2] - (planner.rotation(hands[hit, 3:]) @ planner.JAW_FACE)[:2]
            stroke = hands[end, :2] - hands[begin, :2]
            found.update({'stroke: hand behind piece': behind @ way * 1e3, 'stroke: jaws beside line': abs(offset @ np.array([-way[1], way[0]])) * 1e3, 'stroke: hand above table': hands[hit, 2] * 1e3,
                          'stroke: runs up before contact': np.linalg.norm(hands[hit, :2] - hands[begin, :2]) * 1e3, 'stroke: hand speed': np.median(speed[hit:end + 1]), 'stroke: hand fastest': speed[hit:end + 1].max(),
                          'stroke: piece speed': np.median(moving[hit:end + 1][moving[hit:end + 1] > 5]), 'stroke: length': np.linalg.norm(stroke) * 1e3,
                          'stroke: off the goal line': math.degrees(math.acos(np.clip(stroke @ way / max(np.linalg.norm(stroke), 1e-9), -1, 1)))})
        found['leave: rises'] = (hands[ends[-1]:, 2].max() - hands[ends[-1], 2]) * 1e3
    stage = 'ordinary' if ordinary else STAGES.get(doc['correction']['stage'], 'far')
    return command, stage, doc['pile_id'], str(folder), {key: float(value) for key, value in found.items() if np.isfinite(value)}


def compare(mine, theirs, rng):
    """``(piles, ordinary, mine, difference, low, high)`` over the piles that have both."""
    both = sorted(set(mine) & set(theirs))
    if len(both) < 8:
        return None
    one, two = (np.array([np.mean(values[pile]) for pile in both]) for values in (theirs, mine))
    apart = two - one
    drawn = apart[rng.integers(len(both), size=(1000, len(both)))].mean(1)
    return len(both), one.mean(), two.mean(), apart.mean(), *np.quantile(drawn, (.025, .975))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('lists', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=3)
    parser.add_argument('--ordinary', type=int, default=4, help='the most ordinary recordings for each pile and command')
    args = parser.parse_args()
    folders = [Path(line) for name in args.lists for line in name.read_text().split()]
    piles, jobs = {folder.parent.name for folder in folders}, [(args.data, folder, False) for folder in folders]
    seen = defaultdict(int)
    for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        if path.parts[-3] in piles:
            doc = json.loads(path.read_text())
            key = doc['pile_id'], doc['command']['phrase']
            if doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == ROBOT[6:70] and key[1] in ('view', 'place', 'push') and seen[key] < args.ordinary:
                seen[key] += 1
                jobs.append((args.data, path.parent, True))
    with multiprocessing.get_context('spawn').Pool(args.processes) as pool:
        rows = pool.map(measure, jobs, chunksize=8)
    args.out.write_text(json.dumps(rows))
    rng = np.random.default_rng(0)
    for command in ('view', 'place', 'push'):
        for stage in ('far', 'near', 'held'):
            sides = [[row for row in rows if row[0] == command and row[1] == kind] for kind in (stage, 'ordinary')]
            if not sides[0]:
                continue
            print(f'\n## {command}, hand {stage} at the decision: {len(sides[0])} corrections')
            print(f"{'':34}{'piles':>6}{'ordinary':>10}{'planner':>9}{'difference':>12}   95%")
            for name in dict.fromkeys(name for row in sides[1] + sides[0] for name in row[4]):
                values = [defaultdict(list), defaultdict(list)]
                for side, kept in zip(sides, values):
                    for row in side:
                        if name in row[4]:
                            kept[row[2]].append(row[4][name])
                if result := compare(*values, rng):
                    count, theirs, ours, apart, low, high = result
                    print(f"{name:34}{count:>6}{theirs:>10.1f}{ours:>9.1f}{apart:>+12.1f}   {low:+.1f} to {high:+.1f}{'  *' if low * high > 0 else ''}")


if __name__ == '__main__':
    sys.exit(main())
