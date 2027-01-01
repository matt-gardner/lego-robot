"""Does the play worker show the walls a job tells? usage: test_play_walls.py REQUEST.npz"""
from pathlib import Path
import sys

import numpy as np

import play_worker as p
from so101.trajectory_data import load_trajectory

info, arrays = p.unpack(Path(sys.argv[1]).read_bytes())
info = dict(info, first=True, kind='look')
walls = [list(b[:3]) for b in load_trajectory(p.PLANNER / 'data/trajectories' / info['recording']).static_boxes]
print('walls', len(walls), walls[:1], 'command', info['command'], 'goal', info.get('goal'))
turn, shift = np.radians(25), np.array([.06, -.04, 0])
R = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])


def times(q):
    a, d = np.cos(turn / 2), np.sin(turn / 2)
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([a * w - d * z, a * x - d * y, a * y + d * x, a * z + d * w], -1)


moved = lambda poses: np.concatenate([np.asarray(poses, float)[..., :3] @ R.T + shift, times(np.asarray(poses, float)[..., 3:])], -1)
there = [[(R @ np.asarray(c, float) + shift).tolist(), list(h), times(q).tolist()] for c, h, q in walls]
goal = info.get('goal') and (R @ np.array([*info['goal'][:2], 0]) + shift)[:2].tolist()
all_moved = dict(arrays, arm_poses=moved(arrays['arm_poses']), body_poses=moved(arrays['body_poses']))

player = p.Player(p.newest())
shown = {}
for name, own, data in (('recorded', info, arrays), ('told, the same', dict(info, static_boxes=walls), arrays), ('told, walls elsewhere', dict(info, static_boxes=there), arrays),
                        ('everything moved', dict(info, static_boxes=there, goal=goal), all_moved), ('everything but the walls', dict(info, goal=goal), all_moved), ('recorded again', info, arrays)):
    answer, found = player.answer(dict(own), data)
    shown[name] = found['image_wrist'].astype(float)
    off = np.abs(shown[name] - shown['recorded'])
    print(f"{name:26} from the recorded picture: mean {off.mean():.3f}, pixels off by over 20: {(off.max(-1) > 20).mean():.2%} | {answer['seconds']}", flush=True)
from PIL import Image
Image.fromarray(np.concatenate([np.concatenate([shown[a], shown[b]], 1) for a, b in (('recorded', 'told, walls elsewhere'), ('everything moved', 'everything but the walls'))]).astype(np.uint8)).save('play-walls.png')
for bad in (walls[:-1], [[c, [h[0] * 2, *h[1:]], q] for c, h, q in walls]):
    try:
        player.answer(dict(info, static_boxes=bad), arrays)
        print('NOT REFUSED')
    except ValueError as problem:
        print('refused:', problem)
