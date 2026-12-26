"""How the grasp corrections of a training round move, set by set, beside ordinary recordings in like situations. usage: sets_against_recordings.py DATA LINKS.txt OUT.json [--ordinary 1200] [--processes 4]

LINKS.txt: one correction folder a line. A situation is the hand's distance and heading from where its own jaws close, and whether it stands.
From the decision on: the share of the way and of the turn that the orders have done after 0.5 and 1 s, the fastest order, the rise above the start, the seconds until the jaws
close. ``choice``: how the grasp differs from that of the recording the state came from, in the piece's own axes; only for the recording's own piece while it lies as it did.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import multiprocessing
from pathlib import Path

from planner_takeover import ROWS, at_frames  # First: sets thread counts before numpy.
import numpy as np

from against_recordings import closing
from against_recordings_table import choice, heading, three, whole
from collect_trajectories import ROBOT, reserved_piles
from other_targets import evaluation_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.trajectory_data import load_trajectory

DISTANCES, TURNS = (0, 5, 20, 50, 100, 200, 1000), (0, 10, 30, 181)


def begin(data):
    global ARM, DATA
    DATA = data
    demo_recorder.engine(wheels=data / 'engine')
    ARM = planner.Arm(str(data / 'robot' / ROBOT))


def facts(joints, orders, close, tick):
    """What the orders do from ``tick`` on."""
    hand, end = ARM.site(joints[tick]), ARM.site(joints[close])
    before = ARM.site(joints[max(0, tick - 25)])
    plan = np.array([ARM.site(q) for q in at_frames(orders, tick, ROWS)])
    far, turn = np.linalg.norm(hand[:3] - end[:3]), whole(heading(hand), heading(end))
    share = lambda k: float(1 - np.linalg.norm(plan[k, :3] - end[:3]) / far) if far > .005 else None
    turned = lambda k: float(whole(heading(hand), heading(plan[k])) / turn) if abs(turn) > 10 else None
    return dict(far=float(far * 1e3), turn=float(turn), stands=bool(np.linalg.norm(hand[:3] - before[:3]) / .05 < .02), closes_s=(close - tick) * .002, way=[share(15), share(30)], turned=[turned(15), turned(30)],
                fastest=float(np.linalg.norm(np.diff(plan[:16, :3], axis=0), axis=1).max() * 30e3), rise=float((plan[:, 2].max() - hand[2]) * 1e3), over=float((hand[2] - end[2]) * 1e3))


def on_piece(site, pose):
    """The grasp as if the piece lay with its axes along the table's."""
    turn = planner.rotation(pose[3:])
    return np.r_[turn.T @ (site[:3] - pose[:3]), continuation.quaternion(turn.T @ planner.rotation(site[3:]))]


def correction(folder):
    folder = Path(folder)
    doc = json.loads((folder / 'trajectory.json').read_text())
    if doc['command']['phrase'] != 'grasp':
        return None
    with np.load(folder / 'motion.npz', allow_pickle=False) as file:
        joints, orders, phases, bodies, times = (file[key] for key in ('tick_joint_positions_rad', 'requested_joint_targets_rad', 'tick_phase', 'body_poses_xyz_wxyz', 'time_s'))
    tick, target = doc['correction']['decision_tick'], doc['command']['target_index']
    shuts = closing(phases[tick:])
    if shuts is None:
        return None
    row = dict(facts(joints.astype(float), orders.astype(float), tick + shuts, tick), set=folder.parents[2].name, name=folder.name, pile=doc['pile_id'], kind=doc['correction']['kind'], state=doc['correction']['attempt'], decision=doc['correction']['decision'], target=target)
    source = load_trajectory(DATA / 'trajectories' / doc['correction']['recording'])
    if source.command['phrase'] == 'grasp' and source.command['target_index'] == target:
        close, frame = closing(source['tick_phase']), int(np.searchsorted(times, tick * .002 - 1e-6))
        old = source['body_poses_xyz_wxyz']
        lay = old[0, target].astype(float)
        now = bodies[frame, target].astype(float)
        if np.linalg.norm(now[:3] - lay[:3]) < .003 and continuation.turn_between(now[3:], lay[3:]) < math.radians(5):
            row['choice'] = choice(ARM.site(source['tick_joint_positions_rad'][close].astype(float)), ARM.site(joints[tick + shuts].astype(float)))
    return row


def ordinary(job):
    folder, seed = job
    doc = json.loads((Path(folder) / 'trajectory.json').read_text())
    with np.load(Path(folder) / 'motion.npz', allow_pickle=False) as file:
        joints, orders, phases, times = (file[key] for key in ('tick_joint_positions_rad', 'requested_joint_targets_rad', 'tick_phase', 'time_s'))
    close, first, rng, rows = closing(phases), int(np.flatnonzero(phases == 'approach')[0]), np.random.default_rng(seed), []
    ticks = [int(t) for t in np.rint(times / .002) if first + 50 <= t < close]
    away = np.array([np.linalg.norm(ARM.site(joints[t].astype(float))[:3] - ARM.site(joints[close].astype(float))[:3]) for t in ticks]) * 1e3
    for low, high in zip(DISTANCES, DISTANCES[1:]):
        fits = np.flatnonzero((away >= low) & (away < high))
        if len(fits):
            rows.append(dict(facts(joints.astype(float), orders.astype(float), close, ticks[int(rng.choice(fits))]), set='ordinary recordings', name=Path(folder).name, pile=doc['pile_id'], kind='recording'))
    return rows


def band(value, edges):
    return next(k for k in range(len(edges) - 1) if value < edges[k + 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('links', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--ordinary', type=int, default=1200)
    parser.add_argument('--processes', type=int, default=4)
    args = parser.parse_args()
    if not args.out.exists():
        held, paths = set(reserved_piles(args.data)[0]) | set(evaluation_piles(args.data)), []
        for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
            if path.parent.parent.name not in held and (doc := json.loads(path.read_bytes()))['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == ROBOT[6:70] and doc['source'] == 'scripts/collect_trajectories.py':
                paths.append(str(path.parent))
        rng = np.random.default_rng(3)
        with multiprocessing.get_context('spawn').Pool(args.processes, begin, (args.data,)) as pool:
            rows = [row for rows in pool.imap_unordered(ordinary, [(paths[k], int(k)) for k in rng.permutation(len(paths))[:args.ordinary]], chunksize=8) for row in rows]
            rows += [row for row in pool.imap_unordered(correction, args.links.read_text().split(), chunksize=8) if row]
        args.out.write_text(json.dumps(rows))
    rows = json.loads(args.out.read_text())
    sets, table = Counter(row['set'] for row in rows), defaultdict(list)
    print('recordings or moments:', dict(sets))
    print('\ngrasp chosen, against the recording that the state came from:')
    for name in sets:
        found = Counter(row['choice'] for row in rows if row['set'] == name and 'choice' in row)
        if found:
            print(f'  {name}: {sum(found.values())}', {key: f'{n / sum(found.values()):.0%}' for key, n in found.most_common()})
    for row in rows:
        table[band(row['far'], DISTANCES), band(abs(row['turn']), TURNS), row['stands']].append(row)
    pick = lambda some, key, k: [row[key][k] for row in some if row[key][k] is not None]
    for key in sorted(table):
        far, turn, stands = key
        print(f"\n== {DISTANCES[far]}-{DISTANCES[far + 1]} mm away, {TURNS[turn]}-{TURNS[turn + 1]} deg to turn, {'stands' if stands else 'moves'}   (10/50/90%)")
        for name in ['ordinary recordings'] + sorted(set(sets) - {'ordinary recordings'}):
            some = [row for row in table[key] if row['set'] == name]
            if len(some) >= 8:
                print(f"  {name[:46]:46} {len(some):4}  closes {three([row['closes_s'] for row in some])} s; way done .5 s {three(pick(some, 'way', 0))}, 1 s {three(pick(some, 'way', 1))}; turn done .5 s {three(pick(some, 'turned', 0))}, 1 s {three(pick(some, 'turned', 1))}; "
                      f"fastest {three([row['fastest'] for row in some])} mm/s; rises {three([row['rise'] for row in some])} mm")


if __name__ == '__main__':
    main()
