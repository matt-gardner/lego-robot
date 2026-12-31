"""Prepare what the play page needs beyond the shared data: an index of its piles, and the robot's looks.

usage: prepare_play.py WORKSPACE ASSETS --leave-out FILE ... [--processes 2]

Writes WORKSPACE/play/prepared/index.json and robot.bin; WORKSPACE/data is only read. ASSETS holds the robot's STL
files. Piles reserved for validation or evaluation do not come in, nor do those in the ``--leave-out`` files (one name
per line, or a JSON list). The page itself asks again what is reserved, but it does not know those files, so run this
again when they change. Every pile is shown as one of its training recordings begins, the one with the most pieces in
the arm's reach.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101.play.meshes import pack
from so101.trajectory_data import load_trajectory

FACES = 9000  # Of each robot part, at most.
NEAR, FAR = planner.REACH


def names_in(path):
    text = Path(path).read_text()
    return set(json.loads(text)) if text.lstrip().startswith('[') else set(text.split())


def pile_row(folder, robot_sha256):
    best = None
    for path in sorted(folder.glob('traj_*')):
        try:
            trajectory = load_trajectory(path)
            doc = trajectory.doc
            if not doc['success'] or doc['sft_exclusion'] or doc['robot_sha256'] != robot_sha256 or 'applied_joint_targets_rad' not in trajectory:
                continue
            poses = np.asarray(trajectory['body_poses_xyz_wxyz'][0], float)
        except (OSError, ValueError, KeyError):
            continue
        away, side = np.linalg.norm(poses[:, :2], axis=1), np.abs(np.arctan2(poses[:, 1], poses[:, 0]))
        reach = int(((away >= NEAR) & (away <= FAR) & (side <= planner.AZIMUTH)).sum())
        if best is None or reach > best['reach']:
            best = dict(pile=folder.name, pile_sha256=doc['pile_sha256'], recording=f'{folder.name}/{path.name}', pieces=len(poses), reach=reach, walls=bool(trajectory.static_boxes))
    return best


def robot_message(mjcf, assets):
    """The robot as it looks: every visual mesh in the frame of its link, with fewer triangles and smooth round faces."""
    import fast_simplification
    import trimesh

    links = ['base', 'shoulder', 'upper_arm', 'lower_arm', 'wrist', 'gripper', 'moving_jaw_so101_v1']
    groups, points, normals, corners, first, count = [], [], [], [], 0, 0

    def add(mesh, link, dark, pose):
        nonlocal first, count
        turn = planner.rotation(pose[3:])
        smooth = trimesh.graph.smooth_shade(mesh, angle=np.radians(32))
        points.append((np.asarray(smooth.vertices) @ turn.T + pose[:3]).astype('<f4'))
        normals.append(np.rint(np.asarray(smooth.vertex_normals) @ turn.T * 127).astype('i1'))
        corners.append((np.asarray(smooth.faces) + first).astype('<u4').ravel())
        groups.append(dict(link=link, dark=dark, first=count, count=len(corners[-1])))
        first += len(points[-1])
        count += len(corners[-1])

    def pose_of(geom):
        quat = np.array([float(x) for x in geom.get('quat', '1 0 0 0').split()])
        return np.r_[[float(x) for x in geom.get('pos', '0 0 0').split()], quat / np.linalg.norm(quat)]

    def walk(body, link):
        link = links.index(body.get('name')) if body.get('name') in links else link
        for geom in body.findall('geom'):
            dark = 'sts3215' in geom.get('material', '')
            if geom.get('class') == 'visual' and geom.get('mesh'):
                mesh = trimesh.load(assets / f"{geom.get('mesh')}.stl")
                mesh.merge_vertices()
                if len(mesh.faces) > FACES:
                    mesh = trimesh.Trimesh(*fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=FACES))
                add(mesh, link, dark, pose_of(geom))
            elif geom.get('name') in ('wrist_camera_pcb', 'wrist_camera_lens'):
                size = [float(x) for x in geom.get('size').split()]
                add(trimesh.creation.box(np.multiply(size, 2)) if geom.get('type') == 'box' else trimesh.creation.cylinder(size[0], 2 * size[1], sections=40), link, dark, pose_of(geom))
        for child in body.findall('body'):
            walk(child, link)

    walk(next(body for body in ElementTree.fromstring(mjcf).iter('body') if body.get('name') == 'base'), 0)
    return pack(dict(groups=groups), dict(points=np.vstack(points), normals=np.vstack(normals), corners=np.concatenate(corners)))


def write(path, content):
    partial = path.with_name(f'.{path.name}.partial')
    partial.write_bytes(content)
    os.replace(partial, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('assets', type=Path)
    parser.add_argument('--leave-out', type=Path, nargs='+', required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    data, out = args.workspace / 'data', args.workspace / 'play/prepared'
    out.mkdir(parents=True, exist_ok=True)
    reserved, hashes = reserved_piles(data)
    left_out = reserved.union(*map(names_in, args.leave_out))
    folders = [folder for folder in sorted((data / 'trajectories').glob('pile_*')) if folder.name not in left_out]
    with ProcessPoolExecutor(args.processes) as pool:
        rows = pool.map(partial(pile_row, robot_sha256=ROBOT.removeprefix('robot-').removesuffix('.json')), folders, chunksize=8)
        piles = [row for row in rows if row and row['pile_sha256'] not in hashes]
    write(out / 'robot.bin', robot_message(json.loads((data / 'robot' / ROBOT).read_bytes())['mjcf_source'], args.assets))
    write(out / 'index.json', json.dumps(dict(robot=ROBOT, piles=piles)).encode())
    print(f'{len(piles)} piles of {len(folders)}; {len(left_out)} names left out')


if __name__ == '__main__':
    main()
