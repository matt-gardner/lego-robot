"""Sheets to judge corrections by eye: start, middle, closing and lifted, from outside and from the wrist. usage: hand_sheets.py DATA RESULTS_DIR SET_DIR OUT_PREFIX --draw A=10 C=5 D=5 [--seed 1]

Drawn at random from kinds.json. Orange: the hand; green: the told piece; the line is the way of the point between the fingertips from the start on. Numbers: hand against the place where it closes. No training renderer, no GPU.
"""
import argparse
import json
from pathlib import Path

import place_error
import cv2
import numpy as np
from PIL import Image, ImageDraw

from render_takeover import INK, PAPER, POLICY, font
from so101 import pose_picture
from so101.trajectory_data import load_trajectory

W, H, SMALL = 420, 330, (176, 132)


def row_of(data, folder, title):
    recording = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
    phases, joints, arm = recording['tick_phase'], recording['tick_joint_positions_rad'].astype(float), place_error.ARM
    begin, ticks = recording.doc['correction']['decision_tick'], recording.observation_ticks
    close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
    end = arm.site(joints[close])[:3]
    target, bodies, links = recording.command['target_index'], recording['body_poses_xyz_wxyz'], recording['arm_poses_xyz_wxyz']
    picture = pose_picture.PosePicture(recording.parts, recording.static_boxes, target, W, H, fine=False)
    frame = lambda tick: min(len(bodies) - 1, int(np.searchsorted(ticks, tick)))
    moments = [('start', begin), ('half way', (begin + close) // 2), ('begins to close', close), ('end', len(joints) - 1)]
    way = np.array([arm.site(q)[:3] for q in joints[begin:close + 1:10]])
    middle, best = (way.min(0) + way.max(0)) / 2 + (0, 0, .015), None
    distance = float(np.clip(.20 + 1.2 * np.linalg.norm(np.ptp(way, axis=0)), .22, .40))
    for azimuth in range(0, 360, 30):
        picture.look(middle, distance, azimuth, -28)
        seen = 0
        for _, tick in moments[:3]:
            picture.pose(bodies[frame(tick)], links[frame(tick)])
            seen += min(2500, int((picture.which() == picture.target_geom).sum()))
        if best is None or seen > best[0]:
            best = seen, azimuth
    cells = []
    for name, tick in moments:
        k = frame(tick)
        picture.look(middle + ((0, 0, .03) if name == 'end' else 0), distance * (1.25 if name == 'end' else 1), best[1], -28)
        picture.pose(bodies[k], links[k], np.array(POLICY) / 255)
        image = picture.picture().copy()
        line = np.round(picture.pixels(way) * 8).astype(int)
        cv2.polylines(image, [line], False, (255, 255, 255), 4, cv2.LINE_AA, 3)
        cv2.polylines(image, [line], False, POLICY, 2, cv2.LINE_AA, 3)
        image[4:4 + SMALL[1], W - SMALL[0] - 4:W - 4] = cv2.resize(picture.wrist(), SMALL, interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (W - SMALL[0] - 5, 3), (W - 4, 4 + SMALL[1]), (255, 255, 255), 1)
        page, off = Image.new('RGB', (W, 40), PAPER), (arm.site(joints[tick])[:3] - end) * 1e3
        pen = ImageDraw.Draw(page)
        pen.text((6, 2), title if name == 'start' else f'{(tick - begin) * .002:.1f} s', font=font(14, True), fill=INK)
        pen.text((6, 20), f'{name}: beside {np.hypot(*off[:2]):.0f}, high {off[2]:.0f} mm, roll left {np.degrees(joints[close][4] - joints[tick][4]):.0f}' if name != 'end' else 'end', font=font(13), fill=INK)
        cells.append(np.vstack([image, np.asarray(page)]))
    return np.hstack(cells)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('set', type=Path)
    parser.add_argument('out')
    parser.add_argument('--draw', nargs='+', required=True)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    place_error.begin(args.data)
    pose_picture.PALE = ((.93, .93, .92), (.86, .86, .85), (.79, .79, .78))
    kinds, use, rng = json.loads((args.results / 'kinds.json').read_text()), json.loads((args.results / 'use.json').read_text()), np.random.default_rng(args.seed)
    chosen = []
    for part in args.draw:
        kind, count = part.rsplit('=', 1)
        some = sorted(key for key, value in kinds.items() if value == kind)
        chosen += [some[i] for i in rng.permutation(len(some))[:int(count)]]
    rows = []
    for number, key in enumerate(chosen, 1):
        row = use[key]
        print(number, kinds[key], key, row['made'], row['pieces'], 'pieces', flush=True)
        rows.append(row_of(args.data, args.set / 'trajectories' / row['trajectory'], f"{number} {kinds[key]} {row['trajectory'].split('/')[0]} {row['made'].replace('displaced, ', '')}"))
        if len(rows) == 4 or number == len(chosen):
            cv2.imwrite(f'{args.out}-{(number + 3) // 4}.png', np.vstack(rows)[..., ::-1])
            rows = []


if __name__ == '__main__':
    main()
