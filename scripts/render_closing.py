"""Videos of states around a closing: one start, four situations, four right answers, side by side. usage: render_closing.py DATA SET OUT TWIN [TWIN=heading ...] [--sheet] [--sketch]

SET is a set of miss_states.py with scenes.json. Each of the four pictures begins at its decision with a still, then all run together at half speed from one viewpoint, until the piece is up.
The arm is drawn as it is, the piece to grasp green, a line shows the way of the point between the fingertips. The camera is fixed during a video.
"""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from render_takeover import BAD, FAINT, FPS, GOOD, INK, PAPER, PLANNER, Film, font
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.pose_picture import PosePicture
from so101.trajectory_data import load_trajectory
from collect_trajectories import ROBOT

STATES = (('open beside', 'Not there yet', 'jaws open', 'Correct, then close'), ('in place', 'In the right place', 'jaws open', 'Close now'),
          ('shut beside', 'Missed', 'jaws shut on nothing', 'Open, move, close again'), ('holds', 'Holds the piece', 'jaws shut on it', 'Keep shut and lift'))
WIDE, HIGH, HEAD = 320, 584, 136
STILL, AFTER, SHOWN_S = 36, 36, 4.2
PHASES = {'approach': 'moves', 'descend': 'goes down', 'close': 'closes', 'lift': 'lifts', 'hold': 'holds it up', 'open': 'opens', 'back up': 'opens and rises'}


class Panel:
    def __init__(self, folder, arm):
        self.doc = json.loads((folder / 'trajectory.json').read_text())
        with np.load(folder / 'motion.npz', allow_pickle=False) as file:
            ticks = np.rint(file['time_s'] / .002).astype(int)
            first = int(np.searchsorted(ticks, self.doc['correction']['decision_tick']))
            keep = slice(first, first + round(SHOWN_S * FPS) + 1)
            self.bodies, self.links, self.phase, joints = file['body_poses_xyz_wxyz'][keep].astype(float), file['arm_poses_xyz_wxyz'][keep].astype(float), file['phase'][keep], file['joint_positions_rad'][keep].astype(float)
        self.site, self.jaw = np.array([arm.site(q)[:3] for q in joints]), np.degrees(joints[:, 5])

    def doing(self, i):
        i = min(i, len(self.phase) - 1)
        words = PHASES.get(str(self.phase[i]), '')
        back = max(0, i - 3)
        if str(self.phase[i]) in ('approach', 'descend', 'open') and self.jaw[i] - self.jaw[back] > .8:
            return 'opens'
        return words


def view(picture, panels, target):
    """The side from which the piece and the jaws are seen best at the start of all four."""
    low = np.min([p.site[:1].min(0) for p in panels] + [p.bodies[0, target, :3] for p in panels], 0)
    high = np.max([p.site[:1].max(0) for p in panels] + [p.bodies[0, target, :3] for p in panels], 0)
    middle, distance = (low + high) / 2 + [0, 0, .030], float(np.clip(.2 + .9 * np.linalg.norm((high - low)[:2]), .215, .32))  # The piece low in the picture, so that there is room for lifting it.
    jaw, plate = ([picture.model.geom(name).id for name in names] for names in (['arm42'], ['arm37', 'arm38', 'arm39']))
    turn = panels[0].links[0, 4, 3:]
    w, x, y, z = turn
    way, best = math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)), None
    for elevation in (-16, -26, -36):
        for azimuth in range(0, 360, 20):
            picture.look(middle, distance, azimuth, elevation)
            across, seen = abs(math.sin(math.radians(azimuth) - way)), []
            for p in panels:
                picture.pose(p.bodies[0], p.links[0])
                which = picture.which()
                a, b, c = (which == picture.target_geom).sum(), np.isin(which, jaw).sum(), np.isin(which, plate).sum()
                seen.append((.3 + across) * math.sqrt(float(a) * b) * b / (b + c + 1))
            score = np.mean(seen) + 2 * np.min(seen)
            if best is None or score > best[0]:
                best = score, azimuth, elevation
    return middle, distance, best[1], best[2]


def draw_panel(picture, panel, i, words):
    i = min(i, len(panel.site) - 1)
    picture.pose(panel.bodies[i], panel.links[i])
    image = np.ascontiguousarray(picture.picture())
    line = np.round(picture.pixels(panel.site[:i + 1]) * 8).astype(int)
    if i:
        cv2.polylines(image, [line], False, (255, 255, 255), 4, cv2.LINE_AA, 3)
        cv2.polylines(image, [line], False, PLANNER, 2, cv2.LINE_AA, 3)
    head = Image.new('RGB', (WIDE, HEAD), PAPER)
    draw = ImageDraw.Draw(head)
    draw.text((14, 10), words[1], font=font(21, True), fill=BAD if words[0] == 'shut beside' else INK)
    draw.text((14, 38), words[2], font=font(16), fill=FAINT)
    draw.text((14, 66), 'Right answer', font=font(14), fill=FAINT)
    draw.text((14, 84), words[3], font=font(18, True), fill=GOOD)
    draw.text((14, 110), 'now: ' + panel.doing(i) if i else 'the moment to decide', font=font(16), fill=PLANNER if i else FAINT)
    return np.vstack([np.asarray(head), image])


def video(args, arm, twin, heading):
    rows = {row['state']: row for row in json.loads((args.set / 'scenes.json').read_text()) if row['twin'] == twin}
    folders = [args.set / 'trajectories' / rows[state]['pile'] / rows[state]['id'] for state, *_ in STATES]
    panels = [Panel(folder, arm) for folder in folders]
    source = load_trajectory(args.data / 'trajectories' / panels[0].doc['correction']['recording'])
    target = panels[0].doc['command']['target_index']
    sheet, frames = [], min(round(SHOWN_S * FPS), max(len(p.site) for p in panels) - 1)
    with closing(PosePicture(source.parts, source.static_boxes, target, WIDE, HIGH)) as picture:
        middle, distance, azimuth, elevation = view(picture, panels, target)
        picture.look(middle, distance, azimuth, elevation)

        def frame(i):
            page = np.hstack([draw_panel(picture, p, i, words) for p, words in zip(panels, STATES)]).copy()
            for k in (1, 2, 3):
                page[:, k * WIDE - 1:k * WIDE + 1] = 205
            return page
        if args.sketch:
            for i in (0, 12, 30, 60):
                sheet.append(frame(i))
        else:
            partial = args.out / f'.{twin}.partial.mp4'
            with closing(Film(partial, 4 * WIDE, HEAD + HIGH)) as out:
                for i in range(frames + 1):
                    page = frame(i)
                    for _ in range(2 + {0: 2 * STILL, frames: 2 * AFTER}.get(i, 0)):
                        out.write(page)
                    if i in (0, 12, 30, 60):
                        sheet.append(page)
            partial.chmod(0o644)
            partial.rename(args.out / f'{twin}.mp4')
    if args.sheet or args.sketch:
        small = [cv2.resize(page, (960, 540), interpolation=cv2.INTER_AREA) for page in sheet]
        cv2.imwrite(str(args.out / f'{twin}-sheet.png'), np.vstack([np.hstack(small[:2]), np.hstack(small[2:4])])[..., ::-1])
    print(twin, {state: (round(rows[state]['level_mm'], 1), round(rows[state]['high_mm'], 1), round(rows[state]['turn_deg'])) for state, *_ in STATES}, 'view', azimuth, elevation, round(distance, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('set', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('twins', nargs='+')
    parser.add_argument('--sheet', action='store_true')
    parser.add_argument('--sketch', action='store_true', help='only a sheet of four moments')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    demo_recorder.engine(wheels=args.data / 'engine')
    arm = planner.Arm(str(args.data / 'robot' / ROBOT))
    for item in args.twins:
        twin, _, heading = item.partition('=')
        video(args, arm, twin, heading)


if __name__ == '__main__':
    main()
