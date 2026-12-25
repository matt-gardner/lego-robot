"""A video of corrections from one state: what the planner does for each command, target or goal, all at once.

usage: render_continuation.py DATA OUT.mp4 RECORDING [RECORDING ...] [--before 1.0] [--sheet]

RECORDING is the folder of a correction made by continue_commands.py; up to four play side by side from the same moment.
The last second before the planner takes over is shown greyed. The piece asked for is green, a ring marks the goal, and
the small picture is the wrist camera's view, drawn plainly. All panels have the same camera. The way home is left out.
``--sheet`` also writes a picture with six moments of each.
"""
import argparse
from contextlib import closing
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from render_takeover import FAINT, GOOD, INK, PAPER, PLANNER, Film, font
from so101.pose_picture import PosePicture
from so101.trajectory_data import load_trajectory

WIDTH, HEIGHT, BAR, FPS = 640, 540, 64, 30
MOVING = ('settle', 'approach', 'descend', 'realign', 'push', 'close', 'lift', 'transport', 'place', 'release', 'retract', 'open', 'back up', 'move')
WORDS = dict(approach='moves there', descend='comes down', realign='goes round the piece', push='pushes', close='closes', lift='lifts', transport='carries', place='sets it down', release='lets go',
             retract='leaves', view='keeps looking', hold='holds', rest='done', open='opens')


class Panel:
    def __init__(self, data, folder, before):
        self.recording = recording = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
        entry, command = recording.doc['correction'], recording.command
        self.start = int(np.searchsorted(recording.observation_ticks, entry['decision_tick']))
        self.first = max(0, self.start - round(before * FPS))
        self.target, self.goal = command['target_index'], command['goal_xy']
        differs = entry.get('differs') or ('own' if self.target == entry['same_state']['original_target'] else 'other target')  # Groups of one command only do not say it.
        self.title = command['phrase'] + {'own': '', 'other target': ' another piece', 'other goal': ' to another goal', 'other command': ' instead'}[differs]
        self.kind, self.phases = entry['kind'], recording['phase']
        self.bodies, self.links = recording['body_poses_xyz_wxyz'], recording['arm_poses_xyz_wxyz']
        self.picture = PosePicture(recording.parts, recording.static_boxes, self.target, WIDTH, HEIGHT, fine=False)
        done = np.flatnonzero(self.phases == 'retract')
        self.end = min(len(self.bodies), int(done[done >= self.start][0]) + FPS) if (done >= self.start).any() else len(self.bodies)  # The way home shows nothing.
        rows = slice(self.first, self.end)
        hands = self.links[rows, 4, :3]
        self.points = np.vstack([hands - [0, 0, .05], hands, self.bodies[rows][:, self.target, :3], *([[[*self.goal, 0.]]] if self.goal else [])])

    def visible(self, middle, distance, azimuth):
        """How well the piece is seen from there on the way: the least and the mean of six moments."""
        self.picture.look(middle, distance, azimuth, -36)
        seen = []
        for row in np.linspace(self.start, self.end - 1, 6).astype(int):
            self.picture.pose(self.bodies[row], self.links[row])
            seen.append(min(1500, int((self.picture.which() == self.picture.target_geom).sum())))
        return min(seen) + np.mean(seen)

    def frames(self):
        return self.end - self.first

    def draw(self, i):
        row = min(self.first + i, self.end - 1)
        self.picture.pose(self.bodies[row], self.links[row], None if row < self.start else np.array(PLANNER) / 255)
        image = self.picture.picture()
        if self.goal:
            a = np.linspace(0, 2 * math.pi, 40)
            ring = self.picture.pixels(np.c_[self.goal[0] + .008 * np.cos(a), self.goal[1] + .008 * np.sin(a), np.full(40, -.0025)])
            cv2.polylines(image, [np.round(ring * 8).astype(int)], True, (200, 30, 30), 2, cv2.LINE_AA, 3)
        wrist = cv2.resize(self.picture.wrist(), (212, 160), interpolation=cv2.INTER_AREA)
        image[8:168, WIDTH - 220:WIDTH - 8] = wrist
        cv2.rectangle(image, (WIDTH - 221, 7), (WIDTH - 8, 168), (255, 255, 255), 2)
        if row < self.start:
            image = (image * .55 + 105).astype(np.uint8)
        page = Image.new('RGB', (WIDTH, BAR), PAPER)
        pen = ImageDraw.Draw(page)
        pen.text((14, 6), self.title, font=font(22, True), fill=INK)
        phase = str(self.phases[row])
        words = 'before the planner takes over' if row < self.start else f'{self.kind}: {WORDS.get(phase, phase)}'
        pen.text((14, 36), words, font=font(16), fill=FAINT if row < self.start else GOOD if phase in ('view', 'hold', 'rest') else INK)
        pen.text((WIDTH - 90, 18), f'{(row - self.start) / FPS:+.1f} s', font=font(20, True), fill=INK)
        return np.vstack([image, np.asarray(page)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('recordings', type=Path, nargs='+')
    parser.add_argument('--before', type=float, default=1.)
    parser.add_argument('--sheet', action='store_true')
    parser.add_argument('--sheet-only', action='store_true')
    args = parser.parse_args()
    panels = [Panel(args.data, folder, args.before) for folder in args.recordings[:4]]
    if len({panel.recording.doc['correction']['same_state']['id'] for panel in panels}) > 1:
        parser.error('these recordings do not share a state')
    points = np.concatenate([panel.points for panel in panels])
    low, high = points.min(0), points.max(0)
    middle, distance = (low + high) / 2, float(np.clip(.30 + 1.1 * np.linalg.norm(high - low), .42, .9))
    # One camera for all: only what was asked may look different at the start.
    azimuth = max(range(90, 271, 30), key=lambda azimuth: min(panel.visible(middle, distance, azimuth) for panel in panels))
    for panel in panels:
        panel.picture.look(middle, distance, azimuth, -36)
    across = len(panels)
    count, blank = max(panel.frames() for panel in panels) + 15, np.full((HEIGHT + BAR, WIDTH, 3), 250, np.uint8)
    partial = args.out.with_name(f'.{args.out.stem}.partial.mp4')
    with closing(Film(partial, WIDTH * across, (HEIGHT + BAR) * math.ceil(len(panels) / across))) as film:
        for i in range(0, count if not args.sheet_only else 0, 2):
            shown = [panel.draw(i) for panel in panels]
            shown += [blank] * (-len(shown) % across)
            frame = np.ascontiguousarray(np.vstack([np.hstack(shown[k:k + across]) for k in range(0, len(shown), across)]))
            film.write(frame)
            film.write(frame)  # Every second camera frame, shown twice: real speed.
    if args.sheet_only:
        partial.unlink(missing_ok=True)
    else:
        partial.rename(args.out)
    if args.sheet or args.sheet_only:
        rows = []
        for panel in panels:
            last = panel.frames() - 1
            begin = panel.start - panel.first
            rows.append(np.hstack([cv2.resize(panel.draw(int(i)), (480, 453), interpolation=cv2.INTER_AREA) for i in np.linspace(begin, last, 6)]))
        cv2.imwrite(str(args.out.with_suffix('.png')), np.vstack(rows)[..., ::-1])
    print(args.out)


if __name__ == '__main__':
    sys.exit(main())
