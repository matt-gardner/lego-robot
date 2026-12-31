"""How much of the turn is done before the told piece is in the wrist picture, and how much of the piece is seen then?

usage: in_picture.py DATA AUDIT_DIR OUT.jsonl [--each 120] [--ordinary 300] [--processes 5] [--table]

Looks every 0.2 s from the decision (recordings: the beginning of the approach) until the piece is IN, at the longest until the jaws begin to close. 640x480 picture, a ray every 4 pixels from the collision shapes; other
pieces and the fingers hide what is behind them.
50, 150, 400   at least so many pixels of the piece are visible in the 320x240 picture that the policy gets (four times as many here), so that a box round them can be given
IN     at least 90% of its outline is inside the picture and at least half of that is visible
turn   how far the wrist roll joint turns until the jaws close: panning the arm towards a piece is known from its direction alone, the wrist's own turn is what the lie asks for.
       A share is given only where the whole turn is at least 15 degrees.
Sizes by the longest side of the outline from above: small under 20 mm, medium to 40, large.
Fixed before looking: an answer counts as "turned blind" if over half of a turn of at least 15 degrees is done before that moment.
"""
import argparse
from collections import defaultdict
import json
import math
import multiprocessing
from pathlib import Path
import traceback

import place_error
import numpy as np

from audit_table import family
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

STEP, TARGET, SOME = 100, 5, [1, 1, 1, 0, 0, 1]  # Ticks between looks; the geom group of the told piece; the groups that rays meet.
LEAST, INSIDE, OPEN = 80, .9, .5
BOXES = {'50': 50, '150': 150, '400': 400}  # Visible pixels of the policy's 320x240 picture from which a box is given.
KEYS = (*BOXES, 'in')


class View(planner.WristView):
    """A wrist view that tells the told piece apart from what hides it."""

    def __init__(self, arm, scene, target):
        super().__init__(arm, scene)
        cloud = planner.surface_points(scene.parts[target])
        middle = (cloud.min(0) + cloud.max(0)) / 2
        self.told, self.ball = target, (middle, float(np.linalg.norm(cloud - middle, axis=1).max()) + .005)  # The surface points lie 2 mm apart.
        own = self.model.body(f'piece{target}').id
        self.model.geom_group[self.model.geom_bodyid == own] = TARGET
        focal = 240 / math.tan(math.radians(self.model.cam_fovy[self.camera]) / 2)
        x, y = np.meshgrid(np.arange(-956, 1600, 8), np.arange(-716, 1200, 8))  # Four times as wide and high as the picture.
        wide = np.c_[(x.ravel() - 320) / focal, -(y.ravel() - 240) / focal, -np.ones(x.size)]
        self.wide, self.kinds = wide / np.linalg.norm(wide, axis=1)[:, None], None
        names = [self.model.body(int(b)).name for b in self.model.geom_bodyid]
        self.kinds = np.array(['piece' if name.startswith('piece') else 'finger' if name.startswith(('gripper', 'moving_jaw')) else 'rest' for name in names])

    def cast(self, rays, groups):
        turn, hit, distance = self.data.cam_xmat[self.camera].reshape(3, 3), np.full(len(rays), -1, np.int32), np.zeros(len(rays))
        self.mj.mj_multiRay(self.model, self.data, self.data.cam_xpos[self.camera], (rays @ turn.T).ravel(), np.array(groups, np.uint8), True, self.model.body('camera_mount').id, hit, distance, None, len(rays), 10.)
        return hit

    def toward(self, rays, poses):
        """Those of ``rays`` that can meet the told piece: the others pass the ball round it."""
        middle, reach = self.ball
        to = poses[self.told, :3] + planner.rotation(poses[self.told, 3:]) @ middle - self.data.cam_xpos[self.camera]
        far = np.linalg.norm(to)
        if far <= reach:
            return rays
        return rays[rays @ (self.data.cam_xmat[self.camera].reshape(3, 3).T @ to) >= math.sqrt(far * far - reach * reach)]

    def look(self, q, poses):
        """Pixels: ``whole`` outline, wherever it is; ``inside`` the picture; ``visible``; hidden by other ``pieces`` and by ``fingers``."""
        self.data.qpos[self.joints] = q
        self.data.mocap_pos[self.mocap], self.data.mocap_quat[self.mocap] = poses[:, :3], poses[:, 3:]
        self.mj.mj_fwdPosition(self.model, self.data)
        only = [0, 0, 0, 0, 0, 1]
        whole = 64 * int((self.cast(self.toward(self.wide, poses), only) >= 0).sum())
        if not whole:
            return dict(whole=0, inside=0, visible=0, pieces=0, fingers=0)
        rays = self.toward(self.rays, poses)
        mine = rays[self.cast(rays, only) >= 0]
        first = self.cast(mine, SOME) if len(mine) else np.zeros(0, int)
        group = self.model.geom_group[first] if len(first) else first
        kinds = self.kinds[first] if len(first) else np.zeros(0, str)
        return dict(whole=whole, inside=16 * len(mine), visible=16 * int((group == TARGET).sum()), pieces=16 * int(((group != TARGET) & (kinds == 'piece')).sum()), fingers=16 * int((kinds == 'finger').sum()))


def is_in(at):
    return at['whole'] > 0 and at['inside'] >= INSIDE * at['whole'] and at['visible'] >= OPEN * at['inside'] and at['visible'] >= LEAST


def course(joints):
    """Degrees that the wrist roll joint has turned. Seen from above the closing way is not defined while the hand points forward, as it does at home."""
    return np.degrees(joints[:, 4] - joints[0, 4])


def study(job):
    recording = load_trajectory(Path(job['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    entry, target, phases = recording.doc.get('correction'), recording.command['target_index'], recording['tick_phase']
    begin = entry['decision_tick'] if entry else int(np.flatnonzero(phases == 'approach')[0])
    shut = np.flatnonzero(phases[begin:] == 'close')
    if not len(shut):
        return None  # The jaws hold it already.
    close = begin + int(shut[0])
    ticks = [*range(begin, close, STEP), close]
    joints = recording['tick_joint_positions_rad'][np.arange(begin, close + 1, 10)].astype(float)
    turned = course(joints)
    at_tick = lambda tick: float(turned[min(len(turned) - 1, (tick - begin) // 10)])
    frames = [int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1 for tick in ticks]
    poses, measured = recording['body_poses_xyz_wxyz'].astype(float), recording['joint_positions_rad'].astype(float)
    scene = planner.Scene(recording.pile.part_bytes, poses[frames[0]], recording.static_boxes)

    def ask(_):
        view, found = View(place_error.ARM, scene, target), {}
        for tick, k in zip(ticks, frames):
            at = dict(view.look(measured[k], poses[k]), tick=tick)
            for name, enough in BOXES.items():
                if name not in found and at['visible'] >= 4 * enough:
                    found[name] = dict(at)
            if 'in' not in found and is_in(at):
                found['in'] = dict(at)
            if len(found) == len(KEYS):
                break
        return json.dumps(found)
    planner_view = planner.WristView
    try:
        planner.WristView = lambda *_: None  # The own view is built in the short-lived copy instead.
        found = json.loads(planner.WristViewAside(place_error.ARM, scene).answer(ask))
    finally:
        planner.WristView = planner_view
    cloud = scene.clouds[target]
    spans = [np.ptp(cloud[:, :2] @ [math.cos(a), math.sin(a)]) for a in np.arange(0, math.pi, math.pi / 36)]
    row = dict(set=job['set'], folder=Path(job['folder']).name, pile=recording.doc['pile_id'], long=float(max(spans) * 1e3), total=float(turned[-1]), closes_s=(close - begin) * .002, crowd=len(scene.clouds))
    for name in KEYS:
        if name in found:
            at, tick = found[name], found[name].pop('tick')
            k = frames[ticks.index(tick)]
            hand = place_error.ARM.site(measured[k])
            middle = (cloud.min(0) + cloud.max(0)) / 2
            row[name] = dict(at, before_s=(close - tick) * .002, after_s=(tick - begin) * .002, turned=at_tick(tick), high=float((hand[2] - planner.TABLE_Z) * 1e3), level=float(np.linalg.norm(hand[:2] - middle[:2]) * 1e3))
    return row


def one(job):
    try:
        return study(job)
    except Exception:
        return dict(set=job['set'], folder=Path(job['folder']).name, error=traceback.format_exc()[-300:])


def table(rows):
    print(len(rows), 'answers;', sum('error' in row for row in rows), 'errors', next((row['error'] for row in rows if 'error' in row), ''))
    rows = [row for row in rows if 'error' not in row]
    q = lambda v: '/'.join(f'{x:.0f}' for x in np.percentile(v, [25, 50, 75])) if len(v) else '-'
    size = lambda row: 'small' if row['long'] < 20 else 'medium' if row['long'] < 40 else 'large'

    def line(name, some):
        turning = [row for row in some if abs(row['total']) >= 15]
        out = f'{name:<50} {len(some):>5} {len(turning):>5}'
        for key in KEYS:
            at_once = np.mean([key in row and row[key]['after_s'] == 0 for row in some])
            share = [100. if key not in row else 100 * float(np.clip(1 - (row['total'] - row[key]['turned']) / row['total'], 0, 1)) for row in turning]
            out += f" | {at_once:4.0%} {np.mean([key not in row for row in some]):4.0%}  {np.median(share) if share else 0:4.0f}%  {np.mean([s > 50 for s in share]) if share else 0:4.0%}  {np.mean([abs(row['total']) >= 15 and (key not in row or row['total'] * row[key]['turned'] > .5 * row['total'] ** 2) for row in some]):4.0%}"
        print(out)
    head = 'at once never  done  blind  of all'
    print(f"\n{'':<50}     n  turn | " + ' | '.join(f'{key}: {head}' for key in KEYS) + f"\n   (at once: at the decision; never: not before the jaws close; done: middle share of the turn done before; blind: over half done before, of those that turn; the same of all answers)")
    groups, families = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[row['set']].append(row)
        families[family(row['set'])].append(row)
    for some in (families, groups):
        for name, chosen in sorted(some.items()):
            if len(chosen) >= 20:
                line(name, chosen)
        print()
    print('AT THAT MOMENT, only answers that begin before it: visible pixels of 640x480 (a quarter of that in 320x240), hidden shares of the outline inside, hand')
    for name, chosen in [('ordinary recordings', families['ordinary recordings']), ('corrections', [row for row in rows if not row['set'].startswith('ordinary')])]:
        for key in KEYS:
            for kind in ('small', 'medium', 'large'):
                some = [row for row in chosen if key in row and row[key]['after_s'] > 0 and size(row) == kind]
                if len(some) >= 10:
                    at = [row[key] for row in some]
                    hidden = {what: np.array([a[what] / max(1, a['inside']) for a in at]) for what in ('pieces', 'fingers')}
                    print(f"  {name:<20} {key:<5} {kind:<7} {len(some):>4}: visible {q([a['visible'] for a in at])}; inside the picture {np.median([a['inside'] / max(1, a['whole']) for a in at]):.0%}; hidden by pieces {hidden['pieces'].mean():.0%} (over a fifth in {np.mean(hidden['pieces'] > .2):.0%}), by fingers {hidden['fingers'].mean():.0%} (over a fifth in {np.mean(hidden['fingers'] > .2):.0%}); hand {q([a['high'] for a in at])} mm high, {q([a['level'] for a in at])} mm aside; {np.median([a['before_s'] for a in at]):.1f} s before closing")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--each', type=int, default=120)
    parser.add_argument('--ordinary', type=int, default=300)
    parser.add_argument('--processes', type=int, default=5)
    parser.add_argument('--gone', type=Path, nargs='*', default=[], help='lists of recordings that training leaves out')
    parser.add_argument('--table', action='store_true')
    args = parser.parse_args()
    if not args.table:
        gone = {line.split('/')[-1] for path in args.gone for line in path.read_text().split()}
        groups, rng, jobs = defaultdict(list), np.random.default_rng(21), []
        for name in ('ordinary', 'corrections-final'):
            for job in json.loads((args.folder / f'{name}.json').read_text()):
                if Path(job['folder']).name not in gone:
                    groups[job['set']].append(job)
        for name, some in sorted(groups.items()):
            jobs += [some[k] for k in rng.permutation(len(some))[:args.ordinary if name.startswith('ordinary') else args.each]]
        done = {json.loads(line)['folder'] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
        jobs = [jobs[k] for k in rng.permutation(len(jobs)) if Path(jobs[k]['folder']).name not in done]
        print(len(jobs), 'to do', flush=True)
        with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool, args.out.open('a') as file:
            for row in pool.imap_unordered(one, jobs, chunksize=2):
                if row:
                    file.write(json.dumps(row) + '\n')
                    file.flush()
    table([json.loads(line) for line in args.out.read_text().splitlines()])


if __name__ == '__main__':
    main()
