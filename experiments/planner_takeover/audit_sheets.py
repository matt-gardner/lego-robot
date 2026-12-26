"""Contact sheets for judging answers by eye, with the pictures the model is given: the training renderer on the CPU. usage: audit_sheets.py LIST.json OUT_DIR [--each 20] [--seed 20261226] [--sets NAME ...]

Run with the scratch copy of the source whose renderer uses LLVM in place of Metal. Of every set in LIST ``--each`` recordings at random. A tile has
left    the wrist picture at the decision, with the outline of the told piece's box (yellow) and the answer: the way of the point between the finger tips (white to red, one dot each 0.2 s
        until the jaws close or 1.67 s are over) and the line between the finger tips at the end of it (red; dashed if the jaws do not close within the plan)
right   the same seen from above, 160 mm across: told piece (green), others (grey), walls (black), the jaws now (blue) and where they close (red), the way between
below   number, what the answer does, and what was measured
OUT/SET.png and OUT/SET.json with ids in the order of the tiles.
"""
import argparse
import json
import math
from pathlib import Path
import zlib

import cv2
import drjit as dr
import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model.dense_wrist import LiveWristScene
from so101.control_model.live_amodal import LiveAmodal
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory

HOME = Path('/mnt/data/lego-planner-takeover')
SCALE, ABOVE = 1.5, 360  # Of the 320 x 240 picture; pixels of the square seen from above.


class Tile:
    def __init__(self, data):
        demo_recorder.engine(wheels=data / 'engine')
        self.data, self.arm = data, planner.Arm(str(data / 'robot' / ROBOT))

    def tips(self, joints):
        """Both finger tips' gripping points and the point between them, in the world."""
        site = self.arm.site(np.asarray(joints, float))
        turn, half = planner.rotation(site[3:]), max(.004, .5 * .11 * math.sin(max(0., joints[5] + .17)))
        return site[:3] - turn[:, 0] * half, site[:3] + turn[:, 0] * half, site[:3]

    def draw(self, folder, words):
        t = load_trajectory(folder, piles=self.data / 'piles', robots=self.data / 'robot')
        entry, phases, target = t.doc.get('correction'), t['tick_phase'], t.command['target_index']
        tick = entry['decision_tick'] if entry else words['tick']
        k = int(np.searchsorted(t.observation_ticks, tick, side='right')) - 1
        scene = LiveWristScene(t)
        picture = cv2.resize(np.asarray(scene.render_wrist(k)), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        pixels = int(scene.target_mask(k).sum())
        origin, basis = LiveAmodal.camera(scene, k)
        focal = 120 / math.tan(math.radians(scene._rig['wrist_fovy']) / 2)

        def seen(points):
            local = (np.atleast_2d(points) - origin) @ basis
            return [((160 + focal * x / -z) * SCALE, (120 - focal * y / -z) * SCALE) if z < -.004 else None for x, y, z in local]

        joints, told = t['tick_joint_positions_rad'], t['requested_joint_targets_rad']
        shut = np.flatnonzero(phases[tick:] == 'close')
        close = tick + int(shut[0]) if len(shut) else None
        end = min(tick + round(50 / 30 / DT), close if close is not None else 10 ** 9, len(told) - 1)
        ticks = np.unique(np.r_[np.arange(tick, end, round(.2 / DT)), end])
        way = np.array([self.tips(joints[i])[2] for i in ticks])
        a, b, _ = self.tips(joints[end])
        body = t['body_poses_xyz_wxyz'][k].astype(float)
        cloud = planner.Scene(t.pile.part_bytes, body, t.static_boxes)
        corners = self.box(cloud.clouds[target], body[target])
        self.lines(picture, seen(corners), [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)], (255, 220, 0), 1)
        spots = seen(way)
        for i, (p, q) in enumerate(zip(spots, spots[1:])):
            if p and q:
                cv2.line(picture, self.at(p), self.at(q), self.fade(i, len(spots)), 2, cv2.LINE_AA)
        for i, p in enumerate(spots):
            if p:
                cv2.circle(picture, self.at(p), 4, self.fade(i, len(spots)), -1, cv2.LINE_AA)
        within = close is not None and end == close
        self.lines(picture, seen(np.array([a, b])), [(0, 1)], (255, 30, 30), 3 if within else 1)
        above = self.above(cloud, target, joints, tick, end, close, way)
        tile = np.full((ABOVE + 62, 480 + ABOVE, 3), 255, np.uint8)
        tile[:ABOVE, :480], tile[:ABOVE, 480:] = picture, above
        for row, line in enumerate((words['title'] + f'   {pixels} px of the piece', words['line'])):
            cv2.putText(tile, line, (6, ABOVE + 24 + 26 * row), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
        return tile, pixels

    @staticmethod
    def at(p):
        return tuple(int(round(np.clip(v, -4000, 4000))) for v in p)

    @staticmethod
    def fade(i, n):
        u = i / max(1, n - 1)
        return tuple(int(v) for v in (255, 255 * (1 - u), 255 * (1 - u)))

    @staticmethod
    def box(cloud, pose):
        turn = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        own = (cloud - pose[:3]) @ turn
        low, high = own.min(0), own.max(0)
        return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]) @ turn.T + pose[:3]

    def lines(self, picture, points, pairs, colour, width):
        for i, j in pairs:
            if points[i] and points[j]:
                cv2.line(picture, self.at(points[i]), self.at(points[j]), colour, width, cv2.LINE_AA)

    def above(self, scene, target, joints, tick, end, close, way):
        middle, size = scene.centre(target)[:2], .16
        picture = np.full((ABOVE, ABOVE, 3), 250, np.uint8)
        at = lambda p: (int(round(ABOVE / 2 + (p[1] - middle[1]) * -ABOVE / size)), int(round(ABOVE / 2 - (p[0] - middle[0]) * ABOVE / size)))  # The arm stands below, looking up.
        for points in scene.wall_points:
            for p in np.atleast_2d(points)[::3]:
                cv2.circle(picture, at(p), 1, (60, 60, 60), -1)
        for i, cloud in enumerate(scene.clouds):
            if np.linalg.norm(cloud[:, :2].mean(0) - middle) < .14:
                hull = cv2.convexHull(np.array([at(p) for p in cloud], np.int32))
                shade = int(np.clip(225 - (cloud[:, 2].max() - planner.TABLE_Z) * 2500, 120, 225))  # Darker is higher.
                cv2.fillPoly(picture, [hull], (120, 215, 120) if i == target else (shade, shade, shade))
                cv2.polylines(picture, [hull], True, (0, 110, 0) if i == target else (90, 90, 90), 1, cv2.LINE_AA)
        for i, (p, q) in enumerate(zip(way, way[1:])):
            cv2.line(picture, at(p), at(q), self.fade(i + 2, len(way) + 2), 2, cv2.LINE_AA)
        for i, colour in ((tick, (40, 90, 255)), (end, (255, 150, 60)), (close, (225, 0, 0))):
            if i is not None:
                a, b, _ = self.tips(joints[i])
                cv2.line(picture, at(a), at(b), colour, 2, cv2.LINE_AA)
                for p in (a, b):
                    cv2.circle(picture, at(p), 5, colour, -1, cv2.LINE_AA)
        return picture


ROBOT = None


def main():
    global ROBOT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('list', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--each', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261226)
    parser.add_argument('--sets', nargs='+')
    parser.add_argument('--part', type=int, nargs=2, default=(0, 1), help='only every Nth set, from K')
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    dr.set_thread_count(args.threads)
    from collect_trajectories import ROBOT as own
    ROBOT = own
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, tiles = json.loads(args.list.read_text()), Tile(HOME / 'data')
    names = [name for name in sorted({job['set'] for job in jobs}) if not args.sets or name in args.sets]
    for name in names[args.part[0]::args.part[1]]:
        if (args.out / f'{name}.png').exists():
            continue
        some = sorted((job for job in jobs if job['set'] == name), key=lambda job: (job['folder'], job.get('tick', 0)))
        picked = [some[k] for k in np.random.default_rng([args.seed, zlib.crc32(name.encode())]).permutation(len(some))[:args.each]]
        drawn, kept = [], []
        for number, job in enumerate(picked, 1):
            doc = json.loads((Path(job['folder']) / 'trajectory.json').read_text())
            entry = doc.get('correction') or {}
            words = dict(tick=job.get('tick'), title=f"{number}  {doc['pile_id'][5:]} {doc['trajectory_id'][5:11]}  {entry.get('kind', '')} {entry.get('moment', '')} {(entry.get('turned') or {}).get('lie') or entry.get('made') or ''}"[:62], line=job.get('line', ''))
            tile, pixels = tiles.draw(job['folder'], words)
            drawn.append(tile)
            kept.append(dict(number=number, folder=job['folder'], tick=job.get('tick'), pixels=pixels))
        while len(drawn) % 4:
            drawn.append(np.full_like(drawn[0], 255))
        sheet = np.vstack([np.hstack(drawn[i:i + 4]) for i in range(0, len(drawn), 4)])
        cv2.imwrite(str(args.out / f'{name}.png'), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        (args.out / f'{name}.json').write_text(json.dumps(kept, indent=1))
        print(name, len(picked), 'of', len(some), flush=True)


if __name__ == '__main__':
    main()
