"""What the given box says about 3, 5 and 10 mm at the near states, and how much of the piece is inside the picture. CPU. usage: box.py eval|train"""
import json, os, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from scipy.spatial.transform import Rotation
from so101 import wrist_renderer
from so101.arm_planner import surface_points
from so101.control_model.live_amodal import sight
from so101.off_path import robot_of
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory

W = Path(__file__).parent
part = sys.argv[1]
view = SftView(W / f'near-{part}/sft/revisions' / current(W / f'near-{part}/sft'))
with np.load(next(Path(wrist_renderer.__file__).parent.parent.parent.glob('**/dense_arm_visual_v1.npz')), allow_pickle=False) as z:
    rig = json.loads(z['meta'].item())
cam, focal, rows = rig['camera'], 120 / np.tan(np.deg2rad(rig['wrist_fovy']) / 2), []
for rid, entry in list(view.report['corrections'].items())[:400]:
    t = load_trajectory(W / f'near-{part}/trajectories' / view.report['recordings'][rid]['trajectory']); f, i = entry['decision_frame'], t.command['target_index']
    link = t['arm_poses_xyz_wxyz'][f, cam['link']]; turn = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix(); origin, basis = link[:3] + turn @ cam['pos'], turn @ cam['rot']
    body = t['body_poses_xyz_wxyz'][f, i]; r = Rotation.from_quat(np.roll(body[3:], -1)).as_matrix(); cloud = surface_points(t.pile.part_bytes[i]); points, centre = cloud @ r.T + body[:3], r @ ((cloud.min(0) + cloud.max(0)) / 2) + body[:3]
    base = np.array(sight(points, centre, origin, basis)); seen = (points - origin) @ (np.asarray(basis) * [1., -1., -1.]); front = seen[:, 2] > 1e-4
    xy = seen[front, :2] / seen[front, 2:] * focal; inside = (abs(xy[:, 0]) < 160) & (abs(xy[:, 1]) < 120)
    middle = (centre - origin) @ (np.asarray(basis) * [1., -1., -1.]); u = np.r_[origin[:2] / np.linalg.norm(origin[:2]), 0]
    d = dict(distance=np.linalg.norm(centre - origin) * 1e3, inside=inside.sum() / len(points), centre_inside=middle[2] > 0 and abs(middle[0] / middle[2] * focal) < 160 and abs(middle[1] / middle[2] * focal) < 120)
    for way, axis in (('out', u), ('up', np.array([0, 0, 1.])), ('side', np.array([-u[1], u[0], 0]))):
        for mm in (3, 5, 10):
            c = np.array(sight(points, centre, origin + axis * mm * 1e-3, basis)) - base; d[f'{way}{mm}'] = np.abs(c).max(); d[f'{way}{mm}dir'] = np.linalg.norm(c[[0, 1, 5]])
            m = (centre - origin - axis * mm * 1e-3) @ (np.asarray(basis) * [1., -1., -1.]); d[f'{way}{mm}px'] = np.linalg.norm(m[:2] / m[2] - middle[:2] / middle[2]) * focal
    d['box'] = base; rows.append(d)
box = np.array([r['box'] for r in rows]); print(part, len(rows), 'near states; camera to piece', np.percentile([r['distance'] for r in rows], (5, 50, 95)).round(0), 'mm')
print('share of the piece inside the picture frame, 5/25/50/75%:', np.percentile([r['inside'] for r in rows], (5, 25, 50, 75)).round(2), '| centre outside the picture:', np.mean([not r['centre_inside'] for r in rows]).round(2), '| less than half inside:', np.mean([r['inside'] < .5 for r in rows]).round(2))
print('spread of the nine box numbers over these states:', box.std(0).round(3))
for way in ('out', 'up', 'side'):
    print(f'hand {way:4} by 3/5/10 mm: direction number changes by', [round(float(np.median([r[f"{way}{mm}dir"] for r in rows])), 3) for mm in (3, 5, 10)], '; piece moves in the picture by', [round(float(np.median([r[f"{way}{mm}px"] for r in rows])), 1) for mm in (3, 5, 10)], 'pixels of 320x240')
