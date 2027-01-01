"""New staged piles: do they load, does every part have a surface, does the training renderer draw them? USES THE GPU.
usage: new_piles_check.py OUT.png PILE...      The arm (first frame) comes from a recording of an old pile, which is drawn first as a control."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def main():
    from so101.pile_state import load_pile, static_boxes
    from so101.trajectory_data import load_trajectory
    from so101.wrist_renderer import WristRenderer
    data = Path(os.environ['LEGO_ROOT']) / 'data'
    os.environ['LEGO_PILE_CATALOG_STORE'] = str((data / 'catalog').resolve() / 'rust-pile-catalogs')
    staged = Path(os.environ['LEGO_PLANNER']) / 'new-piles/staged'
    path = next(iter(sorted((data / 'trajectories/pile_0228').glob('traj_*/trajectory.json')))).parent
    t = load_trajectory(path)
    print('control', path.name, 'pieces', len(t.parts), 'keys', [k for k in t if 'link' in k or 'poses' in k])
    from scipy.spatial.transform import Rotation
    seen, own = np.asarray(t['body_poses_xyz_wxyz'][0], float), t.pile.poses
    turn, _ = Rotation.align_vectors(seen[:, :3] - seen[:, :3].mean(0), own[:, :3] - own[:, :3].mean(0))  # How recordings lay a pile before the arm.
    shift = seen[:, :3].mean(0) - turn.apply(own[:, :3].mean(0))
    print('pile to arm: turn', np.round(turn.as_rotvec(degrees=True), 1), 'shift mm', np.round(shift * 1e3, 1), 'largest rest mm', np.round(np.linalg.norm(turn.apply(own[:, :3]) + shift - seen[:, :3], axis=1).max() * 1e3, 2))
    print('walls in recording', t.static_boxes[:1], len(t.static_boxes), '| in pile.json', static_boxes(t.pile.doc)[:1], len(static_boxes(t.pile.doc)))
    renderer, rows = WristRenderer(samples=256), []
    arm = np.asarray(t['arm_poses_xyz_wxyz'], float)
    origin, basis = renderer.camera(arm)
    ahead = -basis[:, :, 2]
    middle = seen[:, :3].mean(0)
    beside = np.linalg.norm(np.cross(middle - origin, ahead), axis=1) - .5 * np.minimum(origin[:, 2], .2)  # A frame that looks at the pile's middle from high up.
    frame = int(beside.argmin())
    links = arm[frame]
    print('frame', frame, 'of', len(arm), 'camera height mm', np.round(origin[frame, 2] * 1e3), 'looks past the middle by mm', np.round(np.linalg.norm(np.cross(middle - origin[frame], ahead[frame])) * 1e3))
    every = [json.loads(f.read_bytes()) for f in sorted((data / 'piles').glob('pile_*/pile.json'))]
    print('old piles with walls', sum(bool(static_boxes(x)) for x in every), 'of', len(every), '; wall sizes', sorted({str(np.round(np.asarray(b[1]) * 1e3, 1).tolist()) for x in every for b in static_boxes(x)})[:6])

    def draw(name, parts, poses, walls, key):
        renderer.set_pile(key, parts, walls)
        renderer.pose(poses, links)
        picture = renderer.rgb(1)
        rows.append(picture)
        print(name, 'drawn', picture.shape, 'mean', round(float(picture.mean()), 1), 'capacity', renderer.capacity, renderer.print_capacity)
    draw('pile_0228 (as pile rests)', t.parts, np.asarray(t['body_poses_xyz_wxyz'][0]), t.static_boxes, 'control')
    old = {p['part_id'] for f in sorted((data / 'piles').glob('pile_*/pile.json')) for p in json.loads(f.read_bytes())['plan']} if 'parts' in sys.argv else None
    for name in [x for x in sys.argv[2:] if x != 'parts']:
        pile = load_pile(staged / name)
        poses = pile.poses.copy()
        poses[:, :3] = turn.apply(poses[:, :3]) + shift
        poses[:, 3:] = (turn * Rotation.from_quat(poses[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]
        flat = [renderer.library.hull(p) for p in pile.parts]
        assert all(len(h) >= 4 and np.isfinite(h).all() for h in flat)
        print(name, 'pieces', len(pile.parts), 'walls', len(static_boxes(pile.doc)), static_boxes(pile.doc) == static_boxes(t.pile.doc), 'lowest/highest piece origin mm', np.round(poses[:, 2].min() * 1e3, 1), np.round(poses[:, 2].max() * 1e3, 1), 'x', np.round(poses[:, 0].min() * 1e3), np.round(poses[:, 0].max() * 1e3), 'y', np.round(poses[:, 1].min() * 1e3), np.round(poses[:, 1].max() * 1e3), 'parts no old pile has', None if old is None else sorted(set(pile.ids if hasattr(pile, 'ids') else (p['part_id'] for p in pile.parts)) - old))
        walls = [(turn.apply(b[0]) + shift, b[1], (turn * Rotation.from_quat(np.roll(b[2], -1))).as_quat()[[3, 0, 1, 2]]) for b in static_boxes(pile.doc)]
        print('  wall half sizes mm', [np.round(np.asarray(b[1]) * 1e3, 1).tolist() for b in walls])
        draw(name, pile.parts, poses, [], pile.sha256)
        draw(name + ' with walls', pile.parts, poses, walls, pile.sha256)
    wide = 2
    rows += [np.zeros_like(rows[0])] * (-len(rows) % wide)
    Image.fromarray(np.concatenate([np.concatenate(rows[i:i + wide], 1) for i in range(0, len(rows), wide)])).save(sys.argv[1])


if __name__ == '__main__':
    main()
