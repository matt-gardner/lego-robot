"""How often the picture decides about a grasp what the numbers about the told piece cannot say. Geometry only.

usage: picture_decides.py DATA OUT.json [--each 250] [--processes 16] SET [SET ...]      (SET: a correction set, or one of
    "ordinary"          whole recordings, at the last moment 40 mm from the grasp: the turn is mostly over by then
    "ordinary-start"    the same, at their first moment
    "ordinary-turning"  the same, at the last moment with over 15 degrees left to turn; those without one are skipped)

The policy gets joints, and of the told piece the direction to its middle and a tensor of its size: that holds the direction
of its long side, not its neighbours. From these alone the best guess is to close the jaws across the short side at the
piece's middle. For each state all grasps that fit are listed (turned_near_piece.fitting), once in the real pile and once as
if the told piece lay alone. A state counts for the first of these that holds:

square      seen from above the piece is about as wide as long (spread of its points, short over long, above SQUARE), so the
            numbers hold no direction, and by chance alone the guess would not be right
neighbour   across the short side a grasp fits if the piece lies alone, but none in the pile
other       across the short side none fits even alone (shape, height, reach)
shift       it fits in the pile, but only away from where it would fit nearest to the middle alone (over SHIFT)
box         the guess is right

``does`` is what the recording or correction does in the end: the angle between its closing way and the guess.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turned_near_piece import between, closing_way, fitting

SETS = Path('/mnt/data/lego-planner-takeover/corrections')
SQUARE, RIGHT, SHIFT, NEAR = .85, math.radians(15), .006, .04


def study(job):
    data, name, folder = job
    try:
        demo_recorder.engine(wheels=data / 'engine')
        arm = planner.Arm(str(data / 'robot' / ROBOT))
        recording = load_trajectory(Path(folder), piles=data / 'piles', robots=data / 'robot')
        target, phases = recording.command['target_index'], recording['phase']
        joints, bodies = recording['joint_positions_rad'], recording['body_poses_xyz_wxyz']
        start = 0
        if 'correction' in recording.doc:
            start = int(np.searchsorted(recording.observation_ticks, recording.doc['correction']['decision_tick']))
        closes = np.flatnonzero(phases[start:] == 'close')
        if not len(closes):
            return dict(set=name, folder=folder, skipped='does not close any more')
        end = start + int(closes[0])
        if name == 'ordinary':  # The last moment at which the hand is still NEAR from where it will close.
            hands = np.array([arm.site(q)[:3] for q in joints[:end]])
            far = np.flatnonzero(np.linalg.norm(hands - arm.site(joints[end])[:3], axis=1) > NEAR)
            start = int(far[-1]) if len(far) else 0
        if name == 'ordinary-turning':  # The last moment at which over RIGHT is still left to turn.
            last = closing_way(planner.rotation(arm.site(joints[end])[3:]))
            left = np.flatnonzero([between(closing_way(planner.rotation(arm.site(q)[3:])), last) > RIGHT for q in joints[:end]])
            if not len(left):
                return dict(set=name, folder=folder, skipped='never over 15 degrees to turn')
            start = int(left[-1])
        scene = planner.Scene(recording.pile.part_bytes, bodies[start].astype(float), recording.static_boxes)
        cloud, hand = scene.clouds[target], arm.site(joints[start])
        alone = planner.Scene((recording.pile.part_bytes[target],), bodies[start][[target]].astype(float), [])
        # Alone, nothing else is near; ``others`` needs at least one point, so one is put far away.
        alone.wall_points = [np.array([[5., 5., 0.]])]
        flat = cloud[:, :2] - cloud[:, :2].mean(0)
        spread, axes = np.linalg.eigh(flat.T @ flat / len(flat))
        ratio, guess = float(math.sqrt(spread[0] / spread[1])), math.atan2(axes[1, 0], axes[0, 0]) % math.pi
        middle = planner.box_centre(cloud)[:2]
        q = joints[start].astype(float)
        here, free = fitting(arm, scene, target, hand, q), fitting(arm, alone, 0, hand, q)
        right = lambda grasps: [np.linalg.norm(site[:2] - middle) for site, _, way in grasps if between(way, guess) <= RIGHT]
        fits, fits_alone = right(here), right(free)
        random = float(np.mean([any(between(a, way) <= RIGHT for _, _, way in here) for a in np.linspace(0, math.pi, 60, endpoint=False)])) if here else 0.
        why = 'no grasp fits' if not here else 'square' if ratio > SQUARE else 'neighbour' if fits_alone and not fits else 'other' if not fits else 'shift' if min(fits) - min(fits_alone, default=0.) > SHIFT else 'box'
        now, does = closing_way(planner.rotation(hand[3:])), closing_way(planner.rotation(arm.site(joints[end])[3:]))
        pixels = planner.WristViewAside(arm, scene).seen(q, scene.poses)
        return dict(set=name, folder=folder, pile=recording.doc['pile_id'], why=why, ratio=round(ratio, 3), random_right=round(random, 2), ways=len({round(math.degrees(way) / 15) for _, _, way in here}), ways_alone=len({round(math.degrees(way) / 15) for _, _, way in free}),
                    left_deg=round(math.degrees(min((between(now, way) for _, _, way in here), default=math.nan)), 1), does_deg=round(math.degrees(between(does, guess)), 1), turns_deg=round(math.degrees(between(now, does)), 1),
                    pixels=int(pixels[target]), seconds=round((recording.observation_ticks[end] - recording.observation_ticks[start]) * DT, 2), hand_mm=round(float(np.linalg.norm(arm.site(joints[end])[:3] - hand[:3])) * 1e3, 1))
    except Exception as error:
        return dict(set=name, folder=folder, error=f'{type(error).__name__}: {error}'[:200])


def ordinary(data):
    """Whole grasp recordings on training piles, by the same rules as draw_states of continue_commands.py."""
    from other_targets import reserved_piles
    names, hashes = reserved_piles(data)
    found = []
    for path in sorted((data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        doc = json.loads(path.read_bytes())
        if doc['success'] and not doc['sft_exclusion'] and doc['command']['phrase'] == 'grasp' and doc['pile_id'] not in names and doc['pile_sha256'] not in hashes and doc['robot_sha256'] == ROBOT[6:70]:
            found.append(str(path.parent))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('sets', nargs='+')
    parser.add_argument('--each', type=int, default=250)
    parser.add_argument('--processes', type=int, default=16)
    args = parser.parse_args()
    rng, jobs, sizes = np.random.default_rng(1), [], {}
    for name in args.sets:
        folders = ordinary(args.data) if name.startswith('ordinary') else sorted(str(path.parent) for path in (SETS / name / 'trajectories').glob('*/*/trajectory.json'))
        sizes[name] = len(folders)
        jobs += [(args.data, name, folders[i]) for i in rng.permutation(len(folders))[:args.each]]
    kept = args.out.with_suffix('.jsonl')  # A line for each finished state: an interrupted run goes on from there.
    rows = [json.loads(line) for line in kept.read_text().splitlines()] if kept.exists() else []
    done = {(row['set'], row['folder']) for row in rows}
    jobs = [job for job in jobs if job[1:] not in done]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=30) as pool, kept.open('a') as file:
        for row in pool.imap_unordered(study, jobs):
            rows.append(row)
            print(json.dumps(row), file=file, flush=True)
    args.out.write_text(json.dumps(dict(sizes=sizes, rows=sorted(rows, key=lambda row: (row['set'], row['folder']))), indent=1))
    bad = [row['error'] for row in rows if 'error' in row]
    print(len(rows), 'states;', len(bad), 'errors', sorted(set(bad))[:3], '; sizes', sizes)


if __name__ == '__main__':
    main()
