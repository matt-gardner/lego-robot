"""Early answers against today's, and both against ordinary recordings that are under way. usage: style.py DATA SETS NEW_FOLDER NAME ... [--ordinary 400]

NEW_FOLDER/NAME is what remake_corrections.py wrote. Compared over the first 0.5 s, which a policy carries out:
turn     share of the turn needed until the first closing, and how often it goes the wrong way
fastest  the greatest speed of an arm joint's order, degrees a second, and of the hand, mm/s
jerk     the greatest change of an order's speed between two camera frames, degrees a second
bumped   how far any other piece has moved until the jaws close, mm
Ordinary: whole grasp recordings on training piles, at one moment 25 to 100 mm from the grasp, moving 20 mm/s or more.
"""
import argparse
import json
import math
from pathlib import Path

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from picture_decides import ordinary
from so101 import arm_planner as planner
from so101 import demo_recorder
from turned_near_piece import closing_way

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('sets', type=Path)
parser.add_argument('new', type=Path)
parser.add_argument('names', nargs='+')
parser.add_argument('--ordinary', type=int, default=400)
args = parser.parse_args()
demo_recorder.engine(wheels=args.data / 'engine')
arm = planner.Arm(str(args.data / 'robot' / ROBOT))
signed = lambda a, b: (b - a + math.pi / 2) % math.pi - math.pi / 2


def facts(folder, first=None):
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz', allow_pickle=False) as file:
        time, phases, joints, told, bodies = (file[key] for key in ('time_s', 'phase', 'joint_positions_rad', 'requested_joint_targets_rad', 'body_poses_xyz_wxyz'))
    ticks, target = np.rint(time / .002).astype(int), doc['command']['target_index']
    first = int(np.searchsorted(ticks, doc['correction']['decision_tick'])) if first is None else first(joints, phases, ticks)
    if first is None:
        return None
    closes = np.flatnonzero(phases[first:] == 'close')
    end = first + int(closes[0]) if len(closes) else len(joints) - 1
    sites = np.array([arm.site(q) for q in joints[first:end + 1]])
    ways = [closing_way(planner.rotation(site[3:])) for site in sites]
    course = np.degrees(np.cumsum([0., *(signed(a, b) for a, b in zip(ways, ways[1:]))]))
    orders = np.degrees(told[np.minimum(ticks[first - 2:first + 16], len(told) - 1)][:, :5])
    speeds = np.diff(orders, axis=0) * 30
    others = [i for i in range(bodies.shape[1]) if i != target]
    half = min(15, len(course) - 1)
    return dict(turn=course[-1], half=course[half], fastest=np.abs(speeds[1:]).max(), jerk=np.abs(np.diff(speeds, axis=0)).max(), hand=(np.linalg.norm(np.diff(sites[:16, :3], axis=0), axis=1) * 30e3).max(initial=0.),
                bumped=np.linalg.norm(bodies[end, others, :3] - bodies[first, others, :3], axis=1).max(initial=0.) * 1e3, closes_s=(end - first) / 30, far=np.linalg.norm(sites[0, :3] - sites[-1, :3]) * 1e3)


def show(words, rows):
    pick = lambda key: np.percentile([row[key] for row in rows], [50, 90, 99]).round(1).tolist()
    turning = [row for row in rows if abs(row['turn']) > 15]
    share = [row['half'] / row['turn'] for row in turning]
    print(f'{words}: {len(rows)}; turning over 15 deg {len(turning)}' + (f', share after 0.5 s {np.median(share):.2f}, wrong way {np.mean(np.array(share) < -.05):.0%}' if turning else ''))
    print(f'    middle, 90%, 99%: joint speed {pick("fastest")} deg/s; jerk {pick("jerk")}; hand {pick("hand")} mm/s; bumped {pick("bumped")} mm; closes after {pick("closes_s")} s')


def under_way(rng):
    def first(joints, phases, ticks):
        closes = np.flatnonzero(phases == 'close')
        if not len(closes):
            return None
        sites = np.array([arm.site(q)[:3] for q in joints[:closes[0] + 1]])
        away, speed = np.linalg.norm(sites - sites[-1], axis=1) * 1e3, np.r_[0., np.linalg.norm(np.diff(sites, axis=0), axis=1) * 30e3]
        fits = np.flatnonzero((away > 25) & (away < 100) & (speed >= 20) & (np.arange(len(away)) > 4))
        return int(rng.choice(fits)) if len(fits) else None
    return first


pairs, counts = [], {}
for name in args.names:
    found = json.loads((args.new / name.removesuffix('-20261225') / 'replacements.json').read_text())
    for old, what in found.items():
        counts[next(iter(what)) if 'none' not in what else 'none: ' + what['none'][:50]] = counts.get(next(iter(what)) if 'none' not in what else 'none: ' + what['none'][:50], 0) + 1
        if 'new' in what:
            before, = (args.sets / name / 'trajectories').glob(f'*/{old}')
            after, = (args.new / name.removesuffix('-20261225') / 'trajectories').glob(f"*/{what['new']}")
            pairs.append((facts(before), facts(after)))
print('remade:', counts)
rng = np.random.default_rng(1)
paths = ordinary(args.data)
under = [row for k in rng.permutation(len(paths))[:args.ordinary] if (row := facts(Path(paths[k]), under_way(rng)))]
near = [pair for pair in pairs if pair[0]['far'] < 80]
for words, some in (('all pairs', pairs), ('within 80 mm', near), ('farther', [pair for pair in pairs if pair[0]['far'] >= 80]), ('that need no turn (15 deg or less)', [pair for pair in pairs if abs(pair[0]['turn']) <= 15])):
    if some:
        print('==', words)
        show('  today', [a for a, _ in some])
        show('  early', [b for _, b in some])
print('== ordinary recordings under way')
show('  recordings', under)
