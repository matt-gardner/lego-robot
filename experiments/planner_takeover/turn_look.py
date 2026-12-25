"""Wrist pictures at the decision of the recordings of one turned group, side by side. usage: turn_look.py DATA OUT.png RECORDING_FOLDER ..."""
from pathlib import Path
import sys

from so101.pose_picture import PosePicture
from so101.trajectory_data import load_trajectory
import cv2
import numpy as np

data, out, tiles = Path(sys.argv[1]), sys.argv[2], []
for folder in sys.argv[3:]:
    recording = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot')
    entry = recording.doc['correction']
    frame = int(np.searchsorted(recording.observation_ticks, entry['decision_tick']))
    picture = PosePicture(recording.parts, recording.static_boxes, recording.command['target_index'])
    picture.pose(recording['body_poses_xyz_wxyz'][frame], recording['arm_poses_xyz_wxyz'][frame])
    tile = cv2.resize(np.ascontiguousarray(picture.wrist()), (480, 360))
    cv2.putText(tile, entry['attempt'].split('-')[-1] + ' deg', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2)
    tiles.append(tile)
    picture.close()
cv2.imwrite(out, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
