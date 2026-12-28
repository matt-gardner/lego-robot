"""What the decisions have in common in which a model plans a large roll the wrong way. usage: near_right_why.py look DATA NEAR_RIGHT.json OUT.json --runs NAME=FOLDER ...      then near_right_why.py table OUT.json NEED.json PLANS.npz MODEL

look     per decision, without any plan: pixels of the piece seen (of 320x240), share of its surface inside the picture (hidden or not), share of its own pixels that others or the jaws hide, distance and height to the nearest fitting grasp, whether the piece is about square,
         its length over its width, pieces in the pile, whether it lies free, roll of the last 0.5 s, and all directions in which jaws can lie on it within 30 mm: ``fits`` (a grasp fits) and ``sides`` (whether it fits or not), each as roll from the order in force, within half a turn
table    states with a planned roll over 10 degrees the wrong way against those the right way and those up to 10. For each: where the plan ends, against the nearest fitting grasp, ANOTHER fitting one (at least 20 degrees from it), another side that does not fit, or the middle between two
"""
import json
import math
from pathlib import Path
import sys

import place_error
import numpy as np

import height_readable
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turn_data import is_square, lies_free
from turned_near_piece import closing_way

REACH, TRIES, HIT, APART, LARGE = .03, 12, 6., 20., 10.


def half_turn(degrees):
    return (degrees + 90) % 180 - 90


def directions(arm, scene, target, joints, order):
    """``(fits, sides)``: rolls from ``order`` in degrees with their distance in mm; one for every direction that differs by 5 degrees."""
    hand, obstacles, fits, sides, tries = arm.site(joints), grasping.Obstacles(scene, target), [], [], {}
    more = arm.site(joints + np.r_[0., 0., 0., 0., .02, 0.])
    way = lambda turn: math.degrees(closing_way(turn))
    now = way(planner.rotation(hand[3:]))
    sign = 1. if half_turn(way(planner.rotation(more[3:])) - now) > 0 else -1.
    lag = math.degrees(joints[4] - order[4])
    for option in grasping.nearest_grasps(arm, scene, target, hand, joints):
        apart = float(np.linalg.norm(option[1] - hand[:3]))
        if apart > REACH:
            continue
        roll = sign * half_turn(way(option[2]) - now) + lag
        if not any(abs(half_turn(roll - other)) < 5 for other, _ in sides):
            sides.append((round(half_turn(roll), 1), round(apart * 1e3, 1)))
        near = min(range(len(sides)), key=lambda k: abs(half_turn(roll - sides[k][0])))
        if tries.get(near, 0) >= TRIES:
            continue
        tries[near] = tries.get(near, 0) + 1
        found = grasping.fit(arm, obstacles, option, joints)
        if found is not None:
            tries[near] = TRIES
            fits.append((round(half_turn(math.degrees(found['grip'][4] - order[4])), 1), round(apart * 1e3, 1)))
    return fits, sides


def inside(arm, joints, cloud):
    """Share of the points inside the wrist picture, hidden or not."""
    import mujoco  # Optional simulation dependency.
    if not hasattr(arm, 'eye'):
        spec = mujoco.MjSpec.from_string(arm.robot.doc['mjcf_source'])
        arm.eye = spec.compile()
        arm.eye_data = mujoco.MjData(arm.eye)
    model, data = arm.eye, arm.eye_data
    data.qpos[[model.joint(joint['name']).qposadr[0] for joint in arm.robot.joints]] = joints
    mujoco.mj_fwdPosition(model, data)
    camera = model.camera('wrist_cam').id
    local = (cloud - data.cam_xpos[camera]) @ data.cam_xmat[camera].reshape(3, 3)
    half, ahead = math.tan(math.radians(model.cam_fovy[camera]) / 2), -local[:, 2]
    return float(np.mean((ahead > 0) & (np.abs(local[:, 1]) < half * ahead) & (np.abs(local[:, 0]) < half * ahead * 4 / 3)))


def look(data, near, out, folders):
    height_readable.begin(data)
    arm, rows = place_error.ARM, []
    for run, attempts in json.loads(near.read_text()).items():
        folder = Path(folders[run])
        lines = {line['attempt']: line for line in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines())}
        for name, decisions in attempts.items():
            line = lines[name]
            recording, target = load_trajectory(data / 'trajectories' / line['trajectory'], piles=data / 'piles', robots=data / 'robot'), line['target']
            with np.load(folder / 'motion' / f'{name}.npz') as motion, np.load(folder / 'decisions' / f'{name}.npz') as plans:
                times, poses, joints, told, starts = motion['time_s'], motion['body_poses_xyz_wxyz'].astype(float), motion['tick_joint_positions_rad'].astype(float), motion['requested_joint_targets_rad'].astype(float), plans['time_s']
            for decision in decisions:
                tick = round(float(starts[decision]) / DT)
                now = poses[min(len(times) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))]
                scene = planner.Scene(recording.pile.part_bytes, now, recording.static_boxes)
                alone = now.copy()
                alone[[i for i in range(len(now)) if i != target], 2] -= 5.  # Everything else far below: only the jaws can hide the piece.
                seen, bare = planner.WristViewAside(arm, scene).each_pixels([(joints[tick], now), (joints[tick], alone)], target)
                cloud, at = scene.clouds[target], arm.site(joints[tick])
                spread = np.sqrt(np.linalg.eigvalsh(np.cov((cloud[:, :2] - cloud[:, :2].mean(0)).T)))
                fits, sides = directions(arm, scene, target, joints[tick], told[max(tick - 1, 0)])
                rows.append(dict(run=run, attempt=name, decision=decision, pile=line['pile'], pixels=int(seen) // 4, pixels_alone=int(bare) // 4, inside=round(inside(arm, joints[tick], cloud), 2), square=is_square(cloud), longer=round(float(spread[1] / spread[0]), 2),
                                 pieces=len(now), free=bool(lies_free(scene, target)), above_table=round(float(at[2] - planner.TABLE_Z) * 1e3, 1), jaw=round(float(joints[tick][5]), 2), rolled=round(float(np.degrees(told[tick - 1, 4] - told[max(0, tick - 250), 4])), 1), roll_now=round(float(np.degrees(joints[tick, 4])), 1), fits=fits, sides=sides))
    out.write_text(json.dumps(rows, indent=0))
    print(len(rows), 'decisions; fitting directions within 30 mm:', np.bincount([len(row['fits']) for row in rows]).tolist(), 'sides:', np.bincount([len(row['sides']) for row in rows]).tolist())


def ends_at(row, need, roll):
    """Where a planned roll leads."""
    hits = lambda some: any(abs(half_turn(roll - other)) <= HIT for other in some)
    others = [other for other, _ in row['fits'] if abs(half_turn(other - need)) >= APART]
    blocked = [other for other, _ in row['sides'] if abs(half_turn(other - need)) >= APART and all(abs(half_turn(other - some)) >= APART for some in others)]
    middles = [need + half_turn(other - need) / 2 for other in others + blocked]
    return 'nearest' if hits([need]) else 'another that fits' if hits(others) else 'another that does not fit' if hits(blocked) else 'middle' if hits(middles) else 'nothing'


def table(looks, needs, path, model):
    key = lambda row: (row['run'], row['attempt'], row['decision'])
    need = {key(row): row for row in json.loads(needs.read_text())}
    rows = [dict(row, **{k: v for k, v in need[key(row)].items() if k.endswith('_deg')}) for row in json.loads(looks.read_text())]
    with np.load(path) as file:
        at = {(run, attempt, int(k)): n for n, (run, attempt, k) in enumerate(zip(file['run'].tolist(), file['attempt'].tolist(), file['decision'].tolist()))}
        plans, applied = file[f'plan {model}'], file['applied']
    for row in rows:
        plan = plans[at[key(row)]]
        rolls = np.degrees(plan[:, 4] - applied[at[key(row)], 4])
        shuts = grasping.shut(plan)
        row.update(roll=float(rolls[-1]), shuts=shuts, roll_at_shut=None if shuts is None else float(rolls[shuts]), covered=1 - row['pixels'] / max(row['pixels_alone'], 1), ends=ends_at(row, row['need_from_order_deg'], float(rolls[-1])),
                   need=abs(row['need_from_order_deg']), left=abs(half_turn(row['need_from_order_deg'] - float(rolls[-1]))), other_fits=sum(abs(half_turn(other - row['need_from_order_deg'])) >= APART for other, _ in row['fits']))
    large = [row for row in rows if abs(row['roll']) > LARGE]
    groups = {'wrong way': [row for row in large if row['roll'] * row['need_from_order_deg'] < 0], 'right way': [row for row in large if row['roll'] * row['need_from_order_deg'] >= 0], 'up to 10': [row for row in rows if abs(row['roll']) <= LARGE]}
    print(f'{model}: ' + ', '.join(f"{name} {len(some)} decisions of {len({row['attempt'] for row in some})} attempts" for name, some in groups.items()))
    middle = lambda some, name: '/'.join(f'{v:.4g}' for v in np.percentile([row[name] for row in some], [25, 50, 75])) if some else '-'
    share = lambda some, test: f'{np.mean([test(row) for row in some]):.0%}' if some else '-'
    for name in ('pixels', 'inside', 'covered', 'above_table', 'longer', 'pieces', 'need', 'left', 'roll_now', 'jaw'):
        print(f'  {name:12}', *(f'{middle(some, name):>24}' for some in groups.values()))
    for name, test in {'square': lambda row: row['square'], 'free': lambda row: row['free'], 'under 80% inside': lambda row: row['inside'] < .8, 'under 150 pixels': lambda row: row['pixels'] < 150, 'over 30% covered': lambda row: row['covered'] > .3, 'plan shuts': lambda row: row['shuts'] is not None,
                       'over 10 before it shuts': lambda row: row['roll_at_shut'] is not None and abs(row['roll_at_shut']) > LARGE, 'was rolling (over 3)': lambda row: abs(row['rolled']) > 3, 'same way as before': lambda row: abs(row['rolled']) > 3 and row['rolled'] * row['roll'] > 0,
                       'another direction fits': lambda row: row['other_fits'] > 0, 'roll to more': lambda row: row['roll'] > 0, 'need up to 5': lambda row: row['need'] <= 5}.items():
        print(f'  {name:26}', *(f'{share(some, test):>10}' for some in groups.values()))
    for name in ('nearest', 'another that fits', 'another that does not fit', 'middle', 'nothing'):
        print(f'  ends at {name:26}', *(f"{sum(row['ends'] == name for row in some):>6}" for some in groups.values()))
    chance = [np.mean([ends_at(row, row['need_from_order_deg'], row['need_from_order_deg'] * 0 + sign * size) in ('another that fits', 'another that does not fit') for size in (abs(other['roll']) for other in groups['wrong way']) for sign in (-1, 1)]) for row in groups['wrong way']]
    print(f'  by chance (same sizes, either way) {np.mean(chance) if chance else 0:.0%} would end at another direction')
    looks.with_name(f'{looks.stem}-{model}.json').write_text(json.dumps(rows, indent=0))


if __name__ == '__main__':
    if sys.argv[1] == 'look':
        look(*map(Path, sys.argv[2:5]), dict(word.split('=', 1) for word in sys.argv[6:]))
    else:
        table(*map(Path, sys.argv[2:5]), sys.argv[5])
