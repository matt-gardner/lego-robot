"""How much of the told piece lies inside the wrist picture at the decision, hidden or not. usage: inside_picture.py DATA LIST.json OUT.json [LIST.json OUT.json ...]

A piece cut off by the picture's edge has too little to show how it lies, even with many pixels in view (05e6eddd, 28 December). LIST: a scenes list of r4_scenes.py. OUT: {recording id: share}, and under ``leave_out`` the scenes that lose
their stay or their turn (or, in lists without a stay, their second different turn) when answers with under 80% are dropped.
"""
import json
import math
from pathlib import Path
import sys

import place_error
import numpy as np

import height_readable
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

LEAST = .8


def inside(recording, begin, target):
    k = int(np.searchsorted(recording.observation_ticks, begin, side='right')) - 1
    pose, link = recording['body_poses_xyz_wxyz'][k, target].astype(float), recording['arm_poses_xyz_wxyz'][k, height_readable.RIG['link']].astype(float)
    frame = planner.rotation(link[3:])
    cloud = planner.surface_points(recording.pile.part_bytes[target]) @ planner.rotation(pose[3:]).T + pose[:3]
    local = (cloud - link[:3] - frame @ height_readable.RIG['pos']) @ (frame @ np.asarray(height_readable.RIG['rot']))
    half = math.tan(math.radians(planner.camera_fovy(place_error.ARM)) / 2)
    ahead = -local[:, 2]
    return float(np.mean((ahead > 0) & (np.abs(local[:, 1]) < half * ahead) & (np.abs(local[:, 0]) < half * ahead * 4 / 3)))


def main():
    data = Path(sys.argv[1])
    height_readable.begin(data)
    for source, out in zip(sys.argv[2::2], sys.argv[3::2]):
        scenes, shares, leave = json.loads(Path(source).read_text())['scenes'], {}, []
        for scene in scenes:
            for entry in scene['recordings']:
                recording = load_trajectory(Path(entry['folder']), piles=data / 'piles', robots=data / 'robot')
                shares[entry['id']] = round(inside(recording, recording.doc['correction']['decision_tick'], scene['target']), 3)
            left = [entry for entry in scene['recordings'] if shares[entry['id']] >= LEAST]
            stays = len({entry['stay'] for entry in left}) == 2
            apart = len(left) > 1 and max(entry['need_deg'] for entry in left) - min(entry['need_deg'] for entry in left) >= 15
            if not (stays if len({entry['stay'] for entry in scene['recordings']}) == 2 else apart):
                leave.append(scene['scene'])
        drop = [key for key, share in shares.items() if share < LEAST]
        Path(out).write_text(json.dumps(dict(least=LEAST, share=shares, drop=drop, leave_out=leave), indent=0))
        print(f"{Path(source).name}: {len(shares)} answers, under 80% inside {len(drop)}, under half {sum(share < .5 for share in shares.values())}; {len(scenes)} scenes, {len(leave)} to leave out")


if __name__ == '__main__':
    main()
