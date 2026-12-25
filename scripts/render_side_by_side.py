"""Two policies' attempts from the same start with the same told piece, side by side, at real speed.

usage: render_side_by_side.py DATA OUT.mp4 FOLDER ATTEMPT TITLE FOLDER ATTEMPT TITLE [--sheet]

FOLDER is a collection's folder with ``attempts.jsonl`` and ``motion``. Only the hand (orange) and the told piece (green)
are coloured. The line is the way of the point between the fingertips so far; the number is its distance from the middle of
the piece now, and the least so far. Both panels have the same camera. The shorter attempt keeps its last picture.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

from waiting_at_piece import recording_folder  # First: sets thread counts before numpy.
import cv2
import numpy as np
from PIL import Image, ImageDraw

from collect_trajectories import ROBOT
from render_takeover import BAD, FAINT, GOOD, INK, PAPER, POLICY, Film, font
from so101 import arm_planner as planner
from so101 import demo_recorder, pose_picture
from so101.trajectory_data import load_trajectory

WIDTH, HEIGHT, BAR, FPS = 640, 540, 92, 30
SETS = Path('/mnt/data/lego-planner-takeover/corrections')
NEAR = 25


class Panel:
    def __init__(self, args, arm, folder, name, title):
        row = next(row for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()) if row['attempt'] == name)
        recording = load_trajectory(recording_folder(args, row['trajectory']), piles=args.data / 'piles', robots=args.data / 'robot')
        self.row, self.title, self.target = row, title, row['target']
        with np.load(folder / 'motion' / f'{name}.npz', allow_pickle=False) as file:
            late = row['outcome'].get('late_start')
            first = int(np.searchsorted(file['time_s'], late['time_s'])) if late else 0
            self.bodies, self.links = file['body_poses_xyz_wxyz'][first:], file['arm_poses_xyz_wxyz'][first:]
            self.sites = np.array([arm.site(q)[:3] for q in file['joint_positions_rad'][first:]])
        self.away = np.linalg.norm(self.bodies[:, self.target, :3] - self.sites, axis=1) * 1e3
        self.picture = pose_picture.PosePicture(recording.parts, recording.static_boxes, self.target, WIDTH, HEIGHT, fine=False)
        self.points = np.vstack([self.sites, self.links[:, 4, :3], self.bodies[:, self.target, :3]])

    def visible(self, middle, distance, azimuth):
        self.picture.look(middle, distance, azimuth, -36)
        seen = []
        for i in np.linspace(0, len(self.sites) - 1, 6).astype(int):
            self.picture.pose(self.bodies[i], self.links[i])
            seen.append(min(1500, int((self.picture.which() == self.picture.target_geom).sum())))
        return min(seen) + np.mean(seen)

    def draw(self, i):
        i = min(i, len(self.sites) - 1)
        self.picture.pose(self.bodies[i], self.links[i], np.array(POLICY) / 255)
        image = self.picture.picture()
        line = np.round(self.picture.pixels(self.sites[:i + 1]) * 8).astype(int)
        cv2.polylines(image, [line], False, (255, 255, 255), 5, cv2.LINE_AA, 3)
        cv2.polylines(image, [line], False, POLICY, 2, cv2.LINE_AA, 3)
        cv2.circle(image, tuple(line[-1]), 5 * 8, (255, 255, 255), -1, cv2.LINE_AA, 3)
        cv2.circle(image, tuple(line[-1]), 3 * 8, POLICY, -1, cv2.LINE_AA, 3)
        wrist = cv2.resize(self.picture.wrist(), (212, 160), interpolation=cv2.INTER_AREA)
        view = self.row['command'] == 'view'
        if view:  # The piece's middle may be at most this far off for the check.
            cv2.rectangle(wrist, (round(.35 * 212), round(.35 * 160)), (round(.65 * 212), round(.65 * 160)), (20, 20, 20), 1, cv2.LINE_AA)
        image[8:168, WIDTH - 220:WIDTH - 8] = wrist
        cv2.rectangle(image, (WIDTH - 221, 7), (WIDTH - 8, 168), (255, 255, 255), 2)
        page = Image.new('RGB', (WIDTH, BAR), PAPER)
        pen, least = ImageDraw.Draw(page), self.away[:i + 1].min()
        pen.text((14, 6), self.title, font=font(22, True), fill=INK)
        pen.text((WIDTH - 90, 8), f'{i / FPS:.1f} s', font=font(20, True), fill=INK)
        if view:
            pen.text((14, 36), "the piece's middle should come to rest in the box of the small picture", font=font(16), fill=INK)
        else:
            pen.text((14, 36), f'{self.away[i]:.0f} mm from the piece, nearest so far {least:.0f} mm', font=font(16), fill=GOOD if least <= NEAR else INK)
        if i == len(self.sites) - 1:
            won = self.row['success']
            pen.text((14, 62), 'Succeeded' if won else 'Failed: ' + ('the piece is not in the middle of the picture' if view else self.row['outcome']['furthest'].replace('touched the piece', 'touched the piece, did not lift it') if self.row['outcome']['furthest'] == 'touched the piece' else self.row['outcome']['furthest']), font=font(18, True), fill=GOOD if won else BAD)
        else:
            pen.text((14, 63), f"told: {self.row['command']} the green piece", font=font(16), fill=FAINT)
        return np.vstack([image, np.asarray(page)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('attempts', nargs=6, metavar='FOLDER ATTEMPT TITLE')
    parser.add_argument('--sheet', action='store_true')
    parser.add_argument('--sets', type=Path, default=SETS)
    args = parser.parse_args()
    pose_picture.PALE = ((.93, .93, .92), (.88, .88, .87), (.83, .83, .82))
    demo_recorder.engine(wheels=args.data / 'engine')
    arm = planner.Arm(str(args.data / 'robot' / ROBOT))
    panels = [Panel(args, arm, Path(args.attempts[k]), *args.attempts[k + 1:k + 3]) for k in (0, 3)]
    a, b = panels
    if a.target != b.target or a.row['trajectory'] != b.row['trajectory'] or np.abs(a.links[0] - b.links[0]).max() > 1e-6 or np.abs(a.bodies[0] - b.bodies[0]).max() > 1e-6:
        parser.error('these attempts do not begin alike')
    points = np.concatenate([panel.points for panel in panels])
    low, high = points.min(0), points.max(0)
    middle, distance = (low + high) / 2, float(np.clip(.30 + 1.1 * np.linalg.norm(high - low), .42, .9))
    azimuth = max(range(90, 271, 30), key=lambda azimuth: min(panel.visible(middle, distance, azimuth) for panel in panels))
    for panel in panels:
        panel.picture.look(middle, distance, azimuth, -36)
    count = max(len(panel.sites) for panel in panels)
    partial = args.out.with_name(f'.{args.out.stem}.partial.mp4')
    last = None
    with closing(Film(partial, 2 * WIDTH, HEIGHT + BAR)) as film:
        for i in [*range(0, count - 1, 2), count - 1, *[None] * FPS]:
            if i is not None:
                last = np.ascontiguousarray(np.hstack([panel.draw(i) for panel in panels]))
            film.write(last)
            film.write(last)  # Every second camera frame, shown twice: real speed.
    partial.chmod(0o644)
    partial.rename(args.out)
    if args.sheet:
        rows = [np.hstack([cv2.resize(panel.draw(int(i)), (480, 474), interpolation=cv2.INTER_AREA) for i in np.linspace(0, count - 1, 4)]) for panel in panels]
        cv2.imwrite(str(args.out.with_suffix('.png')), np.vstack(rows)[..., ::-1])
    print(args.out, count, 'frames; nearest', [round(float(panel.away.min()), 1) for panel in panels])


if __name__ == '__main__':
    sys.exit(main())
