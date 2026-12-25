"""One scene with its piece lying four ways, and the planner's answer to each, at real speed.

usage: render_turned.py DATA OUT.mp4 RECORDING_FOLDER x4 [--sheet]        (recordings of one group of turn_data.py)

All four begin with the same arm and the same other pieces. The small picture is what the wrist camera sees, in this renderer's plain look.
The first second stands still.
"""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import cv2
import numpy as np
from PIL import Image, ImageDraw

from collect_trajectories import ROBOT
from render_takeover import FAINT, GOOD, INK, PAPER, PLANNER, Film, font
from so101 import arm_planner as planner
from so101 import demo_recorder, pose_picture
from so101.trajectory_data import load_trajectory
from turned_near_piece import closing_way

WIDTH, HEIGHT, BAR, FPS = 640, 450, 66, 30
SMALL = 224, 168


class Panel:
    def __init__(self, data, arm, folder):
        recording = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
        first = int(np.searchsorted(recording.observation_ticks, recording.doc['correction']['decision_tick']))
        self.target, self.joints = recording.command['target_index'], recording['joint_positions_rad'][first:]
        self.bodies, self.links, phases = recording['body_poses_xyz_wxyz'][first:], recording['arm_poses_xyz_wxyz'][first:], recording['phase'][first:]
        self.sites = [arm.site(q) for q in self.joints]
        self.closes = int(np.flatnonzero(phases == 'close')[0])
        ways = [closing_way(planner.rotation(site[3:])) for site in self.sites]
        self.turned = np.degrees(np.cumsum([0., *((b - a + math.pi / 2) % math.pi - math.pi / 2 for a, b in zip(ways, ways[1:]))]))
        self.whole = self.turned[self.closes]
        self.picture = pose_picture.PosePicture(recording.parts, recording.static_boxes, self.target, WIDTH, HEIGHT, fine=True)
        self.points = np.vstack([np.array(self.sites)[:, :3], self.links[:, 4, :3], self.bodies[:, self.target, :3]])

    def visible(self, middle, distance, azimuth):
        self.picture.look(middle, distance, azimuth, -38)
        seen = []
        for i in (0, self.closes // 2, self.closes, len(self.sites) - 1):
            self.picture.pose(self.bodies[i], self.links[i])
            seen.append(min(1500, int((self.picture.which() == self.picture.target_geom).sum())))
        return min(seen) + np.mean(seen)

    def draw(self, i):
        i = min(i, len(self.sites) - 1)
        self.picture.pose(self.bodies[i], self.links[i], np.array(PLANNER) / 255)
        image = self.picture.picture()
        image[8:8 + SMALL[1], WIDTH - SMALL[0] - 8:WIDTH - 8] = cv2.resize(self.picture.wrist(), SMALL, interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (WIDTH - SMALL[0] - 9, 7), (WIDTH - 8, 8 + SMALL[1]), (255, 255, 255), 2)
        page = Image.new('RGB', (WIDTH, BAR), PAPER)
        pen, side = ImageDraw.Draw(page), 'left' if self.whole > 0 else 'right'
        pen.text((14, 6), f'Needs a turn of {abs(self.whole):.0f}\u00b0 to the {side}', font=font(21, True), fill=INK)
        pen.text((WIDTH - 82, 8), f'{i / FPS:.1f} s', font=font(19, True), fill=INK)
        done = i == len(self.sites) - 1
        words = 'Piece held' if done else f'turned so far: {abs(self.turned[min(i, self.closes)]):.0f}\u00b0' if i < self.closes else 'closes and lifts'
        pen.text((14, 36), words, font=font(17, done), fill=GOOD if done else FAINT)
        return np.vstack([image, np.asarray(page)])


def grid(panels, i):
    tiles = [panel.draw(i) for panel in panels]
    return np.ascontiguousarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('recordings', type=Path, nargs=4)
    parser.add_argument('--sheet', action='store_true')
    args = parser.parse_args()
    ids = {json.loads((folder / 'trajectory.json').read_text())['correction']['turned']['id'] for folder in args.recordings}
    if len(ids) != 1:
        parser.error('these are not of one scene')
    pose_picture.PALE = ((.93, .93, .92), (.88, .88, .87), (.83, .83, .82))
    demo_recorder.engine(wheels=args.data / 'engine')
    arm = planner.Arm(str(args.data / 'robot' / ROBOT))
    panels = [Panel(args.data, arm, folder) for folder in args.recordings]
    points = np.concatenate([panel.points for panel in panels])
    low, high = points.min(0), points.max(0)
    middle, distance = (low + high) / 2, float(np.clip(.26 + 1.1 * np.linalg.norm(high - low), .36, .8))
    azimuth = max(range(90, 271, 30), key=lambda azimuth: min(panel.visible(middle, distance, azimuth) for panel in panels))
    for panel in panels:
        panel.picture.look(middle, distance, azimuth, -38)
    count, last = max(len(panel.sites) for panel in panels), None
    partial = args.out.with_name(f'.{args.out.stem}.partial.mp4')
    with closing(Film(partial, 2 * WIDTH, 2 * (HEIGHT + BAR))) as film:
        for i in [*[0] * (FPS // 2), *range(0, count - 1, 2), count - 1, *[None] * FPS]:
            last = last if i is None else grid(panels, i)
            film.write(last)
            film.write(last)  # Every second camera frame, shown twice: real speed.
    partial.chmod(0o644)
    partial.rename(args.out)
    if args.sheet:
        cv2.imwrite(str(args.out.with_name(args.out.stem + '-begin.png')), grid(panels, 0)[..., ::-1])
        cv2.imwrite(str(args.out.with_name(args.out.stem + '-turned.png')), grid(panels, min(panel.closes for panel in panels))[..., ::-1])
    print(args.out, count, 'frames; turns', [round(float(panel.whole)) for panel in panels])


if __name__ == '__main__':
    main()
