"""Sheets of motions of hemmed_try.py, and how far ordinary grasps move the other pieces, for comparison.

usage: hemmed_sheets.py DATA OUT_PREFIX PILE-TARGET-RULES.json ...        four a sheet
       hemmed_sheets.py DATA shifts FOLDER [FOLDER ...]                   recordings PILE/traj_*
"""
import json
from pathlib import Path
import sys

import hand_sheets
import place_error
import cv2
import numpy as np

from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory


def shifts(data, folder):
    recording = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
    bodies, target = np.asarray(recording['body_poses_xyz_wxyz'], float), recording.command['target_index']
    middles = [planner.box_centre(planner.surface_points(raw)) for raw in recording.pile.part_bytes]
    at = lambda poses: np.array([p[:3] + planner.rotation(p[3:]) @ m for p, m in zip(poses, middles)])
    # The very first rows are the pile coming to rest.
    end = np.linalg.norm(at(bodies[-1]) - at(bodies[min(8, len(bodies) - 1)]), axis=1)[np.arange(len(middles)) != target] * 1e3
    return float(end.max()), int((end > 5).sum()), float(np.median(end)), len(end) + 1


def main():
    data = Path(sys.argv[1])
    if sys.argv[2] == 'shifts':
        rows = [shifts(data, Path(folder)) for folder in sys.argv[3:]]
        large, moved, median, pieces = map(np.array, zip(*rows))
        print(len(rows), 'recordings,', pieces.min(), 'to', pieces.max(), 'pieces; percentiles 25/50/75/90/100: largest shift mm', np.percentile(large, [25, 50, 75, 90, 100]).round(1), '; pieces moved over 5 mm', np.percentile(moved, [25, 50, 75, 90, 100]), '; median shift', np.percentile(median, [50, 90, 100]).round(2))
        return
    place_error.begin(data)
    rows, paths = [], sys.argv[3:]
    for number, path in enumerate(paths, 1):
        found = json.loads(Path(path).read_text())
        last = found['tries'][-1]
        print(number, Path(path).stem, last['level'][:60], last['shift_mm']['largest'][:3], last['shift_mm']['moved'], flush=True)
        rows.append(hand_sheets.row_of(data, Path(found['saved']), f"{number} {found['pile']} piece {found['target']}"))
        if len(rows) == 4 or number == len(paths):
            cv2.imwrite(f'{sys.argv[2]}-{(number + 3) // 4}.png', np.vstack(rows)[..., ::-1])
            rows = []


if __name__ == '__main__':
    main()
