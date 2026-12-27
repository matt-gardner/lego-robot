"""Two models' attempts at one test task side by side, drawn from the episode server's own motion files. No physics, no GPU.

usage: render_model_pair.py JOBS.json OUT [--sheet]

JOBS is a list of ``{name, data, trajectory, target, command, goal, test, models: [{title, motion, outcome}, ...]}``; ``data``
holds the engine, robot and piles, ``trajectory`` is the folder of the recording the task was cut from, and ``motion`` the
``.npz`` the server kept. Both begin at the hand-over, play at real speed and use the same camera; the shorter one keeps its
last picture. The camera comes closer as the hands reach the piece. For a place the ring on the table has the allowed distance of 10 mm around the goal.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from render_side_by_side import BAR, FPS, HEIGHT, NEAR, WIDTH, Panel  # First: sets thread counts before numpy.
from render_takeover import BAD, FAINT, GOOD, INK, PAPER, POLICY, Film, font
from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder, pose_picture
from so101.trajectory_data import load_trajectory

RING = (30, 100, 255)
ALLOWED = .010
ENDINGS = {'never touched the piece': 'Failed: never touched the piece', 'touched the piece': 'Failed: touched it, did not lift it',
           'lifted the piece': 'Failed: lifted it, did not hold it', 'held the piece': 'Failed: did not hold it to the end'}


def ending(command, outcome):
    if outcome['success']:
        return 'Succeeded'
    if command == 'place' and outcome['furthest'] not in ('never touched the piece', 'touched the piece'):
        return f"Failed: picked it up, ended {outcome['progress']['final_goal_error_mm']:.0f} mm from the goal"
    return ENDINGS.get(outcome['furthest'], 'Failed: ' + outcome['furthest'])


class Attempt(Panel):
    def __init__(self, job, model, recording, arm):
        self.job, self.title, self.target, self.outcome = job, model['title'], job['target'], model['outcome']
        with np.load(model['motion'], allow_pickle=False) as file:
            first = int(np.searchsorted(file['time_s'], self.outcome['late_start']['time_s'] - 1e-9))
            self.bodies, self.links = file['body_poses_xyz_wxyz'][first:], file['arm_poses_xyz_wxyz'][first:]
            self.sites = np.array([arm.site(q)[:3] for q in file['joint_positions_rad'][first:]])
        self.away = np.linalg.norm(self.bodies[:, self.target, :3] - self.sites, axis=1) * 1e3
        self.picture = pose_picture.PosePicture(recording.parts, recording.static_boxes, self.target, WIDTH, HEIGHT, fine=False)
        self.points = np.vstack([self.sites, self.links[:, 4, :3], self.bodies[:, self.target, :3]])
        self.ring = None
        if job.get('goal'):
            turn = np.linspace(0, 2 * np.pi, 49)
            self.ring = np.stack([job['goal'][0] + ALLOWED * np.cos(turn), job['goal'][1] + ALLOWED * np.sin(turn), np.full(49, .001)], 1)
            self.points = np.vstack([self.points, self.ring])

    def draw(self, i):
        i = min(i, len(self.sites) - 1)
        self.picture.pose(self.bodies[i], self.links[i], np.array(POLICY) / 255)
        image = self.picture.picture()
        if self.ring is not None:
            ring = np.round(self.picture.pixels(self.ring) * 8).astype(int)
            cv2.polylines(image, [ring], True, (255, 255, 255), 5, cv2.LINE_AA, 3)
            cv2.polylines(image, [ring], True, RING, 3, cv2.LINE_AA, 3)
        line = np.round(self.picture.pixels(self.sites[:i + 1]) * 8).astype(int)
        for colour, thick in (((255, 255, 255), 4), (POLICY, 2)):
            cv2.polylines(image, [line], False, colour, thick, cv2.LINE_AA, 3)
        cv2.circle(image, tuple(int(v) for v in line[-1]), 3 * 8, POLICY, -1, cv2.LINE_AA, 3)
        image[8:168, WIDTH - 220:WIDTH - 8] = cv2.resize(self.picture.wrist(), (212, 160), interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (WIDTH - 221, 7), (WIDTH - 8, 168), (255, 255, 255), 2)
        page, least = Image.new('RGB', (WIDTH, BAR), PAPER), self.away[:i + 1].min()
        pen = ImageDraw.Draw(page)
        pen.text((14, 6), self.title, font=font(22, True), fill=INK)
        pen.text((WIDTH - 90, 8), f'{i / FPS:.1f} s', font=font(20, True), fill=INK)
        pen.text((14, 36), f'hand {self.away[i]:.0f} mm from the piece, nearest so far {least:.0f} mm', font=font(16), fill=GOOD if least <= NEAR else INK)
        if i == len(self.sites) - 1:
            pen.text((14, 62), ending(self.job['command'], self.outcome), font=font(18, True), fill=GOOD if self.outcome['success'] else BAD)
        else:
            told = 'grasp the green piece' if self.job['command'] == 'grasp' else 'put the green piece into the blue ring'
            pen.text((14, 63), f'told: {told}', font=font(16), fill=FAINT)
        return np.vstack([image, np.asarray(page)])


def follow(panels, count):
    """One camera path for both panels: wide while a hand is far from the piece, close when both are at it."""
    boxes = []
    for i in range(count):
        points = [part for panel in panels for j in [min(i, len(panel.sites) - 1)] for part in (panel.sites[j], panel.bodies[j, panel.target, :3])]
        if panels[0].ring is not None:
            points.append(panels[0].ring.mean(0))
        boxes.append([np.min(points, 0), np.max(points, 0)])
    low, high = np.array(boxes)[:, 0], np.array(boxes)[:, 1]
    distances = np.clip(.30 + 1.25 * np.linalg.norm(high - low, axis=1), .34, .9)
    return gaussian_filter1d((low + high) / 2 + [0, 0, .02], FPS / 2, axis=0, mode='nearest'), gaussian_filter1d(distances, FPS / 2, mode='nearest')


def render(job, out, sheet):
    data = Path(job['data'])
    demo_recorder.engine(wheels=data / 'engine')
    arm = planner.Arm(str(data / 'robot' / ROBOT))
    recording = load_trajectory(job['trajectory'], piles=data / 'piles', robots=data / 'robot')
    panels = [Attempt(job, model, recording, arm) for model in job['models']]
    a, b = panels
    if np.abs(a.links[0] - b.links[0]).max() > 1e-6 or np.abs(a.bodies[0] - b.bodies[0]).max() > 1e-6:
        raise ValueError(f"{job['name']}: these attempts do not begin alike")
    points = np.concatenate([panel.points for panel in panels])
    low, high = points.min(0), points.max(0)
    middle, distance = (low + high) / 2, float(np.clip(.30 + 1.1 * np.linalg.norm(high - low), .42, .9))
    azimuth = max(range(90, 271, 30), key=lambda azimuth: min(panel.visible(middle, distance, azimuth) for panel in panels))
    for panel in panels:
        panel.picture.look(middle, distance, azimuth, -36)
    count, target = max(len(panel.sites) for panel in panels), out / f"{job['name']}.mp4"
    middles, distances = follow(panels, count)
    partial = target.with_name(f'.{target.stem}.partial.mp4')
    with closing(Film(partial, 2 * WIDTH, HEIGHT + BAR)) as film:
        for i in [*range(0, count - 1, 2), count - 1]:
            for panel in panels:
                panel.picture.look(middles[i], distances[i], azimuth, -36)
            last = np.ascontiguousarray(np.hstack([panel.draw(i) for panel in panels]))
            film.write(last)
            film.write(last)  # Every second camera frame, shown twice: real speed.
        for _ in range(2 * FPS):
            film.write(last)
    partial.chmod(0o644)
    partial.rename(target)
    if sheet:
        rows = []
        for panel in panels:
            shown = []
            for i in np.linspace(0, count - 1, 4).astype(int):
                panel.picture.look(middles[i], distances[i], azimuth, -36)
                shown.append(cv2.resize(panel.draw(int(i)), (480, 474), interpolation=cv2.INTER_AREA))
            rows.append(np.hstack(shown))
        cv2.imwrite(str(target.with_suffix('.png')), np.vstack(rows)[..., ::-1])
    for panel in panels:
        panel.picture.close()
    print(target.name, count, 'frames', [panel.outcome['furthest'] for panel in panels], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--sheet', action='store_true')
    args = parser.parse_args()
    pose_picture.PALE = ((.93, .93, .92), (.88, .88, .87), (.83, .83, .82))
    args.out.mkdir(exist_ok=True)
    for job in json.loads(args.jobs.read_text()):
        if not (args.out / f"{job['name']}.mp4").exists():
            render(job, args.out, args.sheet)


if __name__ == '__main__':
    main()
