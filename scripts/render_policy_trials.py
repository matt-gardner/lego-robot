"""Videos of policy trials: the wrist view the policy saw beside an outside view of the same moment.

usage: render_policy_trials.py DATA TRIALS [--ids ID ...] [--every 2] [--samples 64]

TRIALS is the output folder of run_policy_trials.py. Every finished trial with saved motion gets
TRIALS/videos/ID.mp4, in real time and labelled with command, piece and outcome; existing ones are
skipped. Both views are rendered from the recorded poses by the training renderer. The boxes drawn on
the wrist view are the ones the policy was given: green for the piece, red for the goal.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from so101.control_model.live_amodal import LiveAmodal
from so101.control_model.dense_wrist import LiveWristScene
from so101.control_model.live_policy import LiveScene
from so101.review_piles import H264Writer
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory

SIZE, BAR = 480, 74
GREEN, RED, WHITE = (90, 230, 90), (240, 90, 80), (255, 255, 255)


def outside_camera(scene, centre):
    """A fixed camera across the table that keeps arm and work area in view, and its point-to-pixel function."""
    import mitsuba as mi

    target = np.array([.55 * centre[0], .55 * centre[1], .05])
    side = np.array([-centre[1], centre[0]]) / (np.hypot(*centre[:2]) + 1e-9)
    ahead = np.asarray(centre[:2]) / (np.hypot(*centre[:2]) + 1e-9)
    origin = np.r_[target[:2] + .42 * ahead + .42 * side, .42]
    fov = 46.
    sensor = mi.load_dict({'type': 'perspective', 'fov': fov, 'fov_axis': 'y', 'near_clip': .001, 'far_clip': 10.,
                           'to_world': mi.ScalarTransform4f.look_at(origin=origin.tolist(), target=target.tolist(), up=[0, 0, 1]),
                           'film': {'type': 'hdrfilm', 'width': SIZE, 'height': SIZE, 'pixel_format': 'rgb', 'rfilter': {'type': 'box'}},
                           'sampler': {'type': 'independent'}})
    back = (origin - target) / np.linalg.norm(origin - target)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    basis, focal = np.stack([right, np.cross(back, right), back]), SIZE / 2 / np.tan(np.deg2rad(fov) / 2)

    def pixel(point):
        x, y, z = basis @ (np.asarray(point) - origin)
        return int(SIZE / 2 + focal * x / -z), int(SIZE / 2 - focal * y / -z)

    return sensor, pixel


def draw_box(image, features, colour):
    cx, cy, size, c, s = features
    spread, (h, w) = np.hypot(c, s), image.shape[:2]
    corners = cv2.boxPoints(((cx * 320, cy * 240), (400 * (size + spread), 400 * (size - spread)), float(np.rad2deg(np.arctan2(s, c) / 2))))
    cv2.polylines(image, [np.round(corners * [w / 320, h / 240]).astype(int)], True, colour, 2, cv2.LINE_AA)


def text(image, words, x, y, scale=.55, colour=WHITE):
    cv2.putText(image, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def outcome_words(row):
    if row.get('error'):
        return 'trial error', RED
    if row['success']:
        return 'SUCCESS', GREEN
    return f"FAILED: {row['failure']}; {row['furthest']}", RED


def render(row, trajectory, motion, path, every, samples):
    import mitsuba as mi

    live = LiveScene(trajectory)
    live.add(motion['body_poses_xyz_wxyz'], motion['arm_poses_xyz_wxyz'])
    scene = LiveWristScene(live)
    amodal, command = LiveAmodal(scene), trajectory.command
    bodies = motion['body_poses_xyz_wxyz']
    sensor, pixel = outside_camera(scene, bodies[0, command['target_index'], :3])
    words, colour = outcome_words(row)
    title = f"{command['phrase'].upper()}  piece {command['target_index']} ({trajectory.target_part}), {len(trajectory.parts)} pieces"
    frames = list(range(0, len(bodies), every))
    partial = path.with_suffix('.partial.mp4')
    with closing(H264Writer(partial, fps=30 / every, width=640 + SIZE, height=SIZE + BAR)) as video:
        for frame in frames + [frames[-1]] * round(1.5 * 30 / every):  # Hold the last picture for a moment.
            scene.start_wrist(frame)
            wrist = cv2.resize(scene.render_wrist(frame), (640, 480), interpolation=cv2.INTER_AREA)
            outside = scene.renderer.image(mi.render(scene.renderer.scene, sensor=sensor, spp=samples, seed=frame)).copy()
            for features, tint in zip(amodal.boxes(scene, frame, allow_missing=True, signed=True), (GREEN, RED)):
                if features is not None:
                    draw_box(wrist, features, tint)
            cv2.circle(outside, pixel(bodies[frame, command['target_index'], :3]), 13, GREEN, 2, cv2.LINE_AA)
            if scene.goal is not None:
                cv2.drawMarker(outside, pixel(scene.goal), RED, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
            bar = np.zeros((BAR, 640 + SIZE, 3), np.uint8)
            text(bar, title, 10, 26, .65)
            text(bar, words, 10, 58, .65, colour)
            text(bar, f"{motion['time_s'][frame]:5.1f} s", 640 + SIZE - 90, 26)
            text(bar, str(row['source'])[-46:], 640, 58, .42)
            text(wrist, 'wrist camera', 10, 468)
            text(outside, 'outside view', 10, 468)
            video.write(np.vstack([bar, np.hstack([wrist, outside])]))
    partial.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('trials', type=Path)
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--every', type=int, default=2, help='use every Nth camera frame')
    parser.add_argument('--samples', type=int, default=64, help='samples per pixel of the outside view')
    args = parser.parse_args()
    recordings = SftView(args.data / 'sft/revisions' / current(args.data / 'sft')).report['recordings']
    videos = args.trials / 'videos'
    videos.mkdir(exist_ok=True)
    for row in map(json.loads, (args.trials / 'results.jsonl').read_text().splitlines()):
        path, motion = videos / f"{row['id']}.mp4", args.trials / f"{row['id']}.npz"
        if path.exists() or not motion.exists() or args.ids and row['id'] not in args.ids:
            continue
        with np.load(motion, allow_pickle=False) as saved:
            render(row, load_trajectory(args.data / 'trajectories' / recordings[row['id']]['trajectory']), dict(saved), path, args.every, args.samples)
        print(path, flush=True)


if __name__ == '__main__':
    sys.exit(main())
