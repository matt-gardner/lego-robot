"""The coordinator's questions 2 to 4 about places on the 29 piles. usage: places_more.py SET (after where_place.py SET). One process, files only.
2. late places: which phase they start in, with the piece in hand or not, and how they end.
3. picks the piece up (10 mm or more, moving with the hand, for 5 frames): places against plain grasps of the same kind of start, by the same measure.
4. let go beside the goal: how much of the distance is the hand's, how much the way the piece is held. Hand's part: where the piece would lie if it were held as in the planner's own recording."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model import seen_command as s
from so101.control_model.seen_scene import wrist_rig
from so101.trajectory_data import load_trajectory

name, rig = sys.argv[1], wrist_rig()
TEST = Path(os.environ['LEGO_PLANNER']) / 'other-commands/EVALUATION-ONLY-test-29-piles'
test = {row['name']: row for row in json.loads((TEST / 'TEST.json').read_text())}
why = {f['start']: f for f in json.loads((W / f'where-place-{name}.json').read_text())}
folder = W / 'validation' / name
matrix = lambda pose: Rotation.from_quat(np.roll(pose[3:], -1))


def carried(m, target, begin):
    arm, piece = m['arm_poses_xyz_wxyz'][:, rig['link']], m['body_poses_xyz_wxyz'][:, target]
    jaws = np.array([s.between_jaws(a, rig) for a in arm])
    lift, apart = (piece[:, 2] - piece[begin, 2]) * 1e3, np.linalg.norm(jaws - piece[:, :3], axis=1)
    return np.flatnonzero((lift[begin:] > 10) & (apart[begin:] < .06)) + begin, lift, apart


table, late, apart_table = defaultdict(list), [], []
for row in map(json.loads, open(folder / 'attempts.jsonl')):
    t0 = test[row['start']]
    m = dict(np.load(folder / 'motion' / f"{row['attempt']}.npz"))
    ticks = np.rint(m['time_s'] / .002).astype(int)
    begin = int(abs(ticks - row['outcome']['late_start']['tick']).argmin())
    held, lift, apart = carried(m, row['target'], begin)
    phase = t0['phase']
    band = 'under 40' if t0['pieces'] < 40 else '40-79' if t0['pieces'] < 80 else '80+'
    in_hand = row['outcome']['late_start']['lift_at_handover_mm'] > 3
    if not in_hand:
        table[t0['test_kind'], row['command']].append((phase, band, len(held) >= 5, t0['trajectory'].split('/')[0], bool(row['success'])))
    if row['command'] != 'place':
        continue
    f = why[row['start']]
    if t0['test_kind'] == 'late':
        late.append((phase, 'in hand' if in_hand else 'not in hand', f['why'] + (', ' + f['grasp'] if 'grasp' in f else '')))
    if 'parted_mm' in f and not f['ok']:
        t = load_trajectory(TEST / 'data/trajectories' / row['trajectory'])
        arm, piece, goal = m['arm_poses_xyz_wxyz'][:, rig['link']], m['body_poses_xyz_wxyz'][:, row['target']], np.array(row['goal'])
        end = int(np.argmin(abs(np.linalg.norm(piece[:, :2] - goal, axis=1) * 1e3 - f['parted_mm']) + 1e3 * (np.arange(len(piece)) < held[0]) + 1e-3 * abs(np.arange(len(piece)) - held[-1])))
        own, body = np.array(t['arm_poses_xyz_wxyz'])[:, rig['link']], np.array(t['body_poses_xyz_wxyz'])[:, row['target']]
        up = np.flatnonzero((body[:, 2] - body[0, 2]) * 1e3 > 10)
        k = int(up[len(up) // 2])
        inside = matrix(own[k]).inv().apply(body[k, :3] - own[k, :3])  # The piece in the planner's hand.
        now = matrix(arm[end]).inv().apply(piece[end, :3] - arm[end, :3])
        would = arm[end, :3] + matrix(arm[end]).apply(inside)
        hand, hold = (would[:2] - goal) * 1e3, (piece[end, :2] - would[:2]) * 1e3
        apart_table.append(dict(start=row['start'], kind=t0['test_kind'], why=f['why'], parted_mm=f['parted_mm'], hand_mm=float(np.linalg.norm(hand)), hold_mm=float(np.linalg.norm(hold)), held_apart_mm=float(np.linalg.norm(now - inside) * 1e3), height=f['parted_height'], judged=f['judged'], nearest=f['nearest_goal_mm']))

print('2. late places:')
for key, n in sorted(Counter(late).items()):
    print('  ', n, key)
print('3. picks the piece up, of the starts without the piece in hand:')
rng = np.random.default_rng(0)
for kind in ('whole', 'beside', 'late'):
    for command in ('place', 'grasp'):
        rows = table[kind, command]
        print(f'   {kind:7} {command:6} picked up {sum(r[2] for r in rows)} of {len(rows)} = {np.mean([r[2] for r in rows]):.0%} | succeeded {sum(r[4] for r in rows)} | by pieces', {b: f'{sum(r[2] for r in rows if r[1] == b)}/{sum(r[1] == b for r in rows)}' for b in ('under 40', '40-79', '80+')}, '| phases', dict(Counter(r[0] for r in rows)))
    a, b = table[kind, 'place'], table[kind, 'grasp']
    piles = sorted({r[3] for r in a + b})
    change = []
    for _ in range(3000):
        some = rng.choice(piles, len(piles))
        x, y = ([r[2] for p in some for r in rows if r[3] == p] for rows in (a, b))
        if x and y:
            change.append(100 * (np.mean(x) - np.mean(y)))
    print(f'           place minus grasp {100 * (np.mean([r[2] for r in a]) - np.mean([r[2] for r in b])):+.0f} points, 95% over {len(piles)} piles {np.percentile(change, 2.5):+.0f} to {np.percentile(change, 97.5):+.0f}')
print('4. picked up and failed, mm:')
for f in sorted(apart_table, key=lambda f: f['parted_mm']):
    print('  ', {k: round(v, 1) if isinstance(v, float) else v for k, v in f.items()})
