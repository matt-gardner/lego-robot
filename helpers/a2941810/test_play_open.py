"""The play worker without walls (static_boxes: []): does it render and plan, and does the table fill the picture when the hand looks outward? Pictures to play-open.png. usage: test_play_open.py REQUEST.npz"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import play_worker as p
from so101.trajectory_data import load_trajectory

info, arrays = p.unpack(Path(sys.argv[1]).read_bytes())
info = dict(info, first=True, kind='act')
walls = load_trajectory(p.PLANNER / 'data/trajectories' / info['recording']).static_boxes
print('the recording has', len(walls), 'walls')


def turned(poses, degrees, about=(0., 0.)):
    """Everything given turned about a vertical line."""
    a = np.radians(degrees)
    R, (w0, z0) = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]), (np.cos(a / 2), np.sin(a / 2))
    q = np.asarray(poses, float)
    w, x, y, z = np.moveaxis(q[..., 3:], -1, 0)
    middle = np.array([*about, 0.])
    return np.concatenate([(q[..., :3] - middle) @ R.T + middle, np.stack([w0 * w - z0 * z, w0 * x - z0 * y, w0 * y + z0 * x, w0 * z + z0 * w], -1)], -1)


player, shown = p.Player(p.newest()), []
print('model', player.weights)
for name, own, data in (('with walls', info, arrays), ('open', dict(info, static_boxes=[]), arrays),
                        ('open, hand turned 90', dict(info, static_boxes=[]), dict(arrays, arm_poses=turned(arrays['arm_poses'], 90))),
                        ('open, hand turned 180', dict(info, static_boxes=[]), dict(arrays, arm_poses=turned(arrays['arm_poses'], 180))),
                        ('open, pile 1 m away', dict(info, static_boxes=[]), dict(arrays, body_poses=np.concatenate([np.asarray(arrays['body_poses'], float)[..., :3] + [1., 0, 0], np.asarray(arrays['body_poses'], float)[..., 3:]], -1)))):
    answer, found = player.answer(dict(own), data)
    picture = found['image_wrist']
    grey = (np.ptp(picture.astype(int), axis=-1) < 6)
    print(f"{name:24s} plan {found['targets'].shape} finite {bool(np.isfinite(found['targets']).all())} | brightness top / middle / bottom rows {picture[:20].mean():.0f} / {picture[110:130].mean():.0f} / {picture[-20:].mean():.0f} | {answer['seconds']}")
    shown.append(picture)
Image.fromarray(np.concatenate(shown, 1).astype(np.uint8)).save('play-open.png')
for bad in ([list(b[:3]) for b in walls][:-1],):
    try:
        player.answer(dict(info, static_boxes=bad), arrays)
        print('NOT REFUSED')
    except ValueError as problem:
        print('still refused:', problem)
