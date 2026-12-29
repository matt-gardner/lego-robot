"""Stage the build context of the Studio app `lego-play`: code, training piles, the robot and the physics engine.

usage: build_play_app.py DATA ASSETS THREE OUT --leave-out FILE ... [--token FILE]

DATA is the shared data folder, only read. ASSETS holds the robot's STL files and THREE an unpacked npm package of
three.js. Piles reserved for validation or evaluation, now or later, never come along, nor do those in the
``--leave-out`` files (one name per line, or a JSON list). Every pile comes as one of its training recordings begins,
since that says where it lies before the robot; the recording's motion stays behind.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101.demo_recorder import ENGINE_SHA256
from so101.pile_catalog import digest
from so101.play.meshes import pack
from so101.trajectory_data import load_trajectory

ROOT = Path(__file__).resolve().parents[1]
WHEEL = 'legophys-0.6.23-cp312-cp312-manylinux_2_39_aarch64.whl'
FACES = 9000  # Of each robot part, at most.
NEAR, FAR = planner.REACH


def names_in(path):
    text = Path(path).read_text()
    return set(json.loads(text)) if text.lstrip().startswith('[') else set(text.split())


def pile_record(folder, robot_sha256):
    """The pile as it lies in one recording: the one of this folder with the most pieces in reach. Also its parts' bytes."""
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
        if best is None or reach > best[0]:
            best = reach, trajectory, poses, path
    if best is None:
        return None
    reach, trajectory, poses, path = best
    raws = trajectory.pile.part_bytes
    names = [part.get('provenance', {}).get('description') or part['part_id'] for part in trajectory.parts]
    record = dict(pile=folder.name, pile_sha256=trajectory.doc['pile_sha256'], recording=f'{folder.name}/{path.name}', walls=trajectory.static_boxes, reach=reach,
                  parts=[digest(raw) for raw in raws], names=names, poses=poses.tolist())
    return record, {digest(raw): raw for raw in raws}


def robot_message(mjcf, assets):
    """The robot as it looks: every visual mesh in the frame of its link, with fewer triangles and smooth round faces."""
    import fast_simplification
    import trimesh

    root = ElementTree.fromstring(mjcf)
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

    walk(next(body for body in root.iter('body') if body.get('name') == 'base'), 0)
    return pack(dict(groups=groups), dict(points=np.vstack(points), normals=np.vstack(normals), corners=np.concatenate(corners)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('assets', type=Path)
    parser.add_argument('three', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--leave-out', type=Path, nargs='+', required=True)
    parser.add_argument('--token', type=Path, help='secret that the process with the model shows; without it no model can connect')
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} is there already')
    reserved, hashes = reserved_piles(args.data)
    left_out = reserved.union(*map(names_in, args.leave_out))
    folders = [folder for folder in sorted((args.data / 'trajectories').glob('pile_*')) if folder.name not in left_out]
    robot = args.data / 'robot' / ROBOT
    piles, parts, listed = args.out / 'data/piles', args.out / 'data/parts', []
    piles.mkdir(parents=True)
    parts.mkdir()
    with ProcessPoolExecutor(args.processes) as pool:
        for found in pool.map(partial(pile_record, robot_sha256=ROBOT.removeprefix('robot-').removesuffix('.json')), folders, chunksize=8):
            if found is None or found[0]['pile_sha256'] in hashes:
                continue
            record, raws = found
            (piles / f"{record['pile']}.json").write_text(json.dumps(record))
            for checksum, raw in raws.items():
                if not (parts / f'{checksum}.json').exists():
                    (parts / f'{checksum}.json').write_bytes(raw)
            listed.append(dict(pile=record['pile'], pieces=len(record['parts']), reach=record['reach'], walls=bool(record['walls'])))
    (args.out / 'data/piles.json').write_text(json.dumps(listed))
    (args.out / 'data/robot').mkdir()
    shutil.copy(robot, args.out / 'data/robot' / ROBOT)
    (args.out / 'data/robot.bin').write_bytes(robot_message(json.loads(robot.read_bytes())['mjcf_source'], args.assets))
    wheel = args.data / 'engine' / WHEEL
    shutil.copy(wheel, args.out / WHEEL)
    (args.out / 'data/engine.json').write_text(json.dumps(dict(wheel=WHEEL, native_sha256=ENGINE_SHA256)))
    shutil.copytree(ROOT / 'src', args.out / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.egg-info'))
    vendor = args.out / 'src/so101/play/page/three'
    vendor.mkdir()
    for name in ('build/three.module.min.js', 'build/three.core.min.js', 'examples/jsm/controls/OrbitControls.js', 'examples/jsm/controls/TransformControls.js',
                 'examples/jsm/environments/RoomEnvironment.js', 'LICENSE'):
        shutil.copy(args.three / name, vendor / Path(name).name)
    for name in ('Dockerfile', 'serve.py'):
        shutil.copy(ROOT / 'deploy/play' / name, args.out / name)
    (args.out / 'worker-token').write_text(args.token.read_text().strip() if args.token else '')
    print(f'{len(listed)} piles of {len(folders)}, {len(list(parts.iterdir()))} parts; {len(left_out)} names left out')


if __name__ == '__main__':
    main()
