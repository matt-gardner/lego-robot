"""What a hand that is held up rests on: own piece, neighbour or table. Geometry only. usage: rests_on.py DATA POSES.json FOLDER_WITH_NPZ

For each attempt of POSES the first moment at which the hand stands (under 0.5 mm in 0.1 s) while its order lies 4 mm or more lower, else the given tick. Distances between the collision shapes of the fingers and everything
else; contact is under 0.4 mm. ``up``: share of the direction from the thing to the finger that points up, 1 for a finger standing on it, 0 for one leaning on its side. ``tip``: how far that spot is above the lowest point of
the fingers. ``top``: how far it is under the highest point of the thing touched.
"""
import json
from pathlib import Path
import sys

import place_error
import numpy as np

from in_picture import View
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

NEAR = .0004


def main():
    data, poses, folder = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    place_error.begin(data)
    arm = place_error.ARM
    rows = poses if isinstance(poses, list) else [dict(row, attempt=key) for key, row in poses.items()]
    for row in rows:
        recording = load_trajectory(data / 'trajectories' / row['trajectory'] if '/' in row['trajectory'] else data / 'trajectories' / row['pile'] / row['trajectory'])
        name = row.get('attempt') or row.get('name') or row.get('id')
        q, body, tick, words = np.asarray(row['joints_reached_rad'], float), np.asarray(row['body_poses_xyz_wxyz'], float), row['tick'], 'middle of the pressing'
        path = folder / f'{name}.npz'
        if path.exists():
            with np.load(path, allow_pickle=True) as file:
                joints, told = file['tick_joint_positions_rad'].astype(float), file['requested_joint_targets_rad'].astype(float)
                bodies, times = file['body_poses_xyz_wxyz'], file['time_s']
            ticks = np.arange(100, min(len(told), len(joints)) - 1, 10)
            high = np.array([arm.site(joints[t])[2] for t in ticks])
            order = np.array([arm.site(told[t])[2] for t in ticks])
            still = np.r_[np.full(5, False), np.abs(high[5:] - high[:-5]) < .0005]
            first = np.flatnonzero(still & (high - order >= .004) & (ticks > tick - 2500) & (ticks <= tick))
            if len(first):
                tick, words = int(ticks[first[0]]), 'first moment'
                q, body = joints[tick], bodies[int(np.searchsorted(times, tick * .002, side='right')) - 1].astype(float)
        scene, target = planner.Scene(recording.pile.part_bytes, body, recording.static_boxes), row['target']
        view = View(arm, scene, target)
        mj, model, state = view.mj, view.model, view.data
        state.qpos[view.joints] = q
        state.mocap_pos[view.mocap], state.mocap_quat[view.mocap] = body[:, :3], body[:, 3:]
        mj.mj_fwdPosition(model, state)
        names = [model.body(int(b)).name for b in model.geom_bodyid]
        fingers = [g for g, n in enumerate(names) if n.startswith(('gripper', 'moving_jaw')) and model.geom_contype[g] | model.geom_conaffinity[g] or n.startswith(('gripper', 'moving_jaw')) and model.geom_group[g] in (0, 1, 2, 3, 5)]
        low = min(cloud[2] for cloud in [arm.site(q)[:3]])
        found = {}
        for g in fingers:
            for h, n in enumerate(names):
                if n.startswith('piece') or model.geom_bodyid[h] == 0:
                    ends = np.zeros(6)
                    away = mj.mj_geomDistance(model, state, g, h, .004, ends)
                    if away < .004:
                        way = ends[:3] - ends[3:]
                        up = float(way[2] / max(np.linalg.norm(way), 1e-9)) * (1 if away >= 0 else -1)
                        what = 'table or wall' if model.geom_bodyid[h] == 0 else 'OWN PIECE' if n == f'piece{target}' else f'neighbour {n[5:]}'
                        side = 'fixed' if names[g].startswith('gripper') else 'moving'
                        if (what, side) not in found or away < found[what, side][0]:
                            found[what, side] = (away, up, ends[2] - planner.TABLE_Z, ends[:2])
        piece = scene.clouds[target]
        hand = arm.site(q)
        print(f"\n{name}  pile {row['pile']}  {len(body)} pieces, {words} (tick {tick}); hand {(hand[2] - planner.TABLE_Z) * 1e3:.1f} mm over the table, own piece {(piece[:, 2].min() - planner.TABLE_Z) * 1e3:.0f} to {(piece[:, 2].max() - planner.TABLE_Z) * 1e3:.0f} mm high; jaws {np.degrees(q[5]):.0f} deg")
        for (what, side), (away, up, height, spot) in sorted(found.items(), key=lambda item: item[1][0]):
            i = None if what.startswith('table') else target if what == 'OWN PIECE' else int(what.split()[1])
            top = '' if i is None else f', {(scene.clouds[i][:, 2].max() - planner.TABLE_Z - height) * 1e3:.1f} mm under its top'
            print(f"   {'CONTACT' if away < NEAR else 'near   '} {side} finger, {what}: {away * 1e3:+.2f} mm, up {up:+.2f}, {height * 1e3:.1f} mm over the table{top}")


if __name__ == '__main__':
    main()
