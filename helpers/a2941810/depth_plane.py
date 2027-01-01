"""Is the distance in what the model is told? Camera pose (from the joints) + told direction, cut with one plane at a fixed height over the table, against the true distance and the model's answer (depth-first-piece-first.jsonl). CPU. usage: depth_plane.py"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import byheart as b
from so101.control_model.seen_scene import wrist_rig

W, rig, loop = Path(__file__).parent, wrist_rig(), b.P / 'loop/plays'
if __name__ == '__main__':
    rows = [json.loads(line) for line in (W / 'depth-first-piece-first.jsonl').read_text().splitlines()]
    lines = {x['attempt']: x for x in map(json.loads, (loop / 'attempts.jsonl').read_text().splitlines())}
    ticks = {x['attempt']: x.get('tick') for x in map(json.loads, (b.P / 'results/first-closing-axes.jsonl').read_text().splitlines())}
    found = []
    for r in rows:
        if not (r['pixels'] or 0) > 200 or r['true_now'] <= 30:
            continue
        with np.load(loop / 'motion' / f"{r['attempt']}.npz") as z, np.load(loop / 'decisions' / f"{r['attempt']}.npz") as d:
            n = int(np.searchsorted(d['time_s'], ticks[r['attempt']] * .002, side='right')) - 1 - r['back']
            at = int(abs(z['time_s'] - d['time_s'][n]).argmin())
            body, link, told = z['body_poses_xyz_wxyz'][at, lines[r['attempt']]['target'], :3], z['arm_poses_xyz_wxyz'][at, rig['link']], d['entity_box'][n][0]
        if told[7] < .5:
            continue
        turn = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix()
        origin, basis = link[:3] + turn @ np.asarray(rig['pos'], float), turn @ np.asarray(rig['rot'], float)
        ray = basis @ (told[:3] * [1, -1, -1])  # Told: x right, y down, z ahead.
        true = basis.T @ (body - origin)
        found.append((r, origin, basis, ray, body, float(np.degrees(np.arccos(np.clip(true @ (told[:3] * [1, -1, -1]) / np.linalg.norm(true) / np.linalg.norm(told[:3]), -1, 1))))))
    print(len(found), 'decisions; told direction against the true one, typical', round(float(np.median([f[5] for f in found])), 1), 'degrees; height of the pieces, mm', np.percentile([1e3 * f[4][2] for f in found], [10, 50, 90]).round(), '; camera looks down by, degrees', np.percentile([np.degrees(np.arcsin(-f[3][2] / np.linalg.norm(f[3]))) for f in found], [10, 50, 90]).round())
    height = np.median([f[4][2] for f in found])
    plane = np.array([1e3 * float(-(((height - o[2]) / ray[2]) * ray) @ basis[:, 2]) if ray[2] < -.05 else np.nan for _, o, basis, ray, *_ in found])
    said, true = np.array([np.mean(f[0]['said'][:3]) for f in found]), np.array([f[0]['true_now'] for f in found])
    good, rank = np.isfinite(plane) & (plane > 20) & (plane < 300), lambda a: np.argsort(np.argsort(a))
    print('usable', good.sum())
    for kind in ('all', 'short', 'otherwise', 'small miss', 'holds', 'over 90 mm'):
        k = good & np.array([kind == 'all' or f[0]['kind'] == kind or kind == 'over 90 mm' and f[0]['true_now'] > 90 for f in found])
        line = lambda v: f"error {np.median((v - true)[k]):6.1f}, size {np.median(abs(v - true)[k]):5.1f}, rank correlation {np.corrcoef(rank(v[k]), rank(true[k]))[0, 1]:5.2f}"
        print(f'{kind:10} {k.sum():3} | the plane: {line(plane)} | the model: {line(said)}')
