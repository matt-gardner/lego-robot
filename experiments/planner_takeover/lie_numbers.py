"""How much do the numbers that tell the lie of a piece change when it is turned? usage: lie_numbers.py DATA AUDIT_DIR LAYERS.npz --out OUT.json [--processes 4]

The policy gets nine numbers for direction and apparent size (live_amodal.sight). They enter its first layer as they are, without scaling. x, y, z tell the direction, number 2 the size; numbers 3, 4, 6, 7, 8 tell the lie
(6 to 8 also where the piece is). Every piece is turned about the upright line through its middle by ANGLES; hand, middle, everything else stays.
States: starts of ordinary recordings, and the from-rest training answers far (100-250 mm) and near (20-80 mm).
share     change of a number over its standard deviation in training, the greatest of the five; the standard deviation over all moments of ordinary recordings and over all corrections, each once
layer     length of the change behind the input layer of the weights (two linear maps with SiLU, before it is added to the role's words), against
          3 deg     the change when the direction moves by 3 degrees (middle of 8 ways)
          others    the middle distance between two random starts
LAYERS.npz: NAME.w0, NAME.b0, NAME.w2, NAME.b2 for each set of weights.
"""
import argparse
from collections import defaultdict
import json
import multiprocessing
from pathlib import Path

import place_error
import numpy as np
from scipy.spatial.transform import Rotation

import height_readable
from height_readable import sight
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

ANGLES = (30, 45, 60, 90)
LIE = [3, 4, 6, 7, 8]


def one(job):
    recording = load_trajectory(Path(job['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    entry, target = recording.doc.get('correction'), recording.command['target_index']
    tick = entry['decision_tick'] if entry else int(np.flatnonzero(recording['tick_phase'] == 'approach')[0])
    k = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
    poses = recording['body_poses_xyz_wxyz'][k].astype(float)
    cloud = planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes).clouds[target]
    turn = Rotation.from_quat(np.roll(poses[target, 3:], -1)).as_matrix()
    own = (cloud - poses[target, :3]) @ turn
    middle = turn @ ((own.min(0) + own.max(0)) / 2) + poses[target, :3]
    link = recording['arm_poses_xyz_wxyz'][k, height_readable.RIG['link']].astype(float)
    frame = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix()
    origin, basis = link[:3] + frame @ height_readable.RIG['pos'], frame @ np.asarray(height_readable.RIG['rot'])
    seen = {}
    for angle in (0, *ANGLES):
        r = Rotation.from_euler('z', angle, degrees=True).as_matrix()
        seen[angle] = [float(v) for v in sight((cloud - middle) @ r.T + middle, middle, origin, basis)]
    away = middle - origin
    moved = []
    for i in range(8):  # The middle 3 degrees aside, seen from the camera; the piece moves along.
        side = np.linalg.svd(away[None])[2][1:]
        way = np.cos(i * np.pi / 4) * side[0] + np.sin(i * np.pi / 4) * side[1]
        shift = np.linalg.norm(away) * np.tan(np.radians(3)) * way
        moved.append([float(v) for v in sight(cloud + shift, middle + shift, origin, basis)])
    level = cloud[:, :2] - middle[:2]
    spans = [np.ptp(level @ np.array([np.cos(a), np.sin(a)])) for a in np.arange(180) * np.pi / 180]
    broad = int(np.argmin(spans))
    return dict(group=job['group'], folder=job['folder'], seen=seen, moved=moved, long=float(spans[(broad + 90) % 180] * 1e3), wide=float(spans[broad] * 1e3), away=float(np.linalg.norm(away) * 1e3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('layers', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        rows = json.loads(args.out.read_text())
    else:
        jobs = [dict(folder=job['folder'], group='start') for job in json.loads((args.folder / 'ordinary.json').read_text())]
        jobs += [dict(folder=job['folder'], group=job['set'].split('-')[3]) for job in json.loads((args.folder / 'corrections-final.json').read_text()) if job['set'].startswith('grasp-from-rest')]
        with multiprocessing.get_context('spawn').Pool(args.processes, height_readable.begin, (args.data,)) as pool:
            rows = pool.map(one, jobs, chunksize=20)
        args.out.write_text(json.dumps(rows))
    train = {name: np.array([row['sight'] for line in (args.folder / f'{name}.jsonl').read_text().splitlines() for row in [json.loads(line)] if 'error' not in row]) for name in ('ordinary', 'corrections')}
    names = ('x', 'y', 'size', '(xx-yy)/2', 'xy', 'z', 'zz', 'xz', 'yz')
    print('standard deviation in training:', *names, sep='\t')
    for name, values in train.items():
        print(f'  {name} ({len(values)} moments)', *values.std(0).round(4), sep='\t')
    layers = np.load(args.layers)
    models = sorted({key.rsplit('.', 1)[0] for key in layers.files})
    silu = lambda v: v / (1 + np.exp(-v))

    def behind(model, sights):
        x = np.zeros((len(sights), layers[model + '.w0'].shape[1]))
        x[:, :9] = sights  # The other six: visible, depth, depth known, camera position; all 0 for a piece out of view.
        return silu(x @ layers[model + '.w0'].T + layers[model + '.b0']) @ layers[model + '.w2'].T
    size = lambda row: 'small, under 20 mm' if row['long'] < 20 else 'medium, 20-40 mm' if row['long'] < 40 else 'large, over 40 mm'
    print('\nshare: greatest change among the five lie numbers, in standard deviations of ordinary moments | of corrections; middle state')
    for group in ('start', 'far', 'near'):
        some = [row for row in rows if row['group'] == group]
        print(f"== {group}: {len(some)} states, camera to piece {np.percentile([row['away'] for row in some], [5, 50, 95]).round().astype(int).tolist()} mm")
        near = np.array([row['seen']['0'] if '0' in row['seen'] else row['seen'][0] for row in some])
        print('   standard deviation among these states', *near.std(0).round(4), sep='\t')
        kinds = defaultdict(list)
        for row in some:
            row['seen'] = {int(key): value for key, value in row['seen'].items()}
            kinds['all'].append(row)
            kinds[size(row)].append(row)
            kinds['near-square (long/wide under 1.25)' if row['long'] < 1.25 * row['wide'] else 'longer than that'].append(row)
        base = {}
        for model in models:
            e = behind(model, near)
            pick = np.random.default_rng(1).integers(len(e), size=(4000, 2))
            base[model] = np.median(np.linalg.norm(e[pick[:, 0]] - e[pick[:, 1]], axis=1))
        for name, chosen in sorted(kinds.items()):
            if len(chosen) < 15:
                continue
            zero = np.array([row['seen'][0] for row in chosen])
            words = []
            for angle in ANGLES:
                step = np.abs(np.array([row['seen'][angle] for row in chosen]) - zero)[:, LIE]
                words.append(f"{angle}: " + ' | '.join(f'{np.median((step / train[which].std(0)[LIE]).max(1)):.2f}' for which in train))
            print(f'  {name:<36} {len(chosen):>5}  ' + '   '.join(words))
            for model in models:
                e = behind(model, zero)
                aside = np.median([np.linalg.norm(behind(model, [row['moved'][i] for row in chosen]) - e, axis=1) for i in range(8)], axis=0)
                parts = []
                for angle in ANGLES:
                    change = np.linalg.norm(behind(model, [row['seen'][angle] for row in chosen]) - e, axis=1)
                    parts.append(f'{angle}: {np.median(change / aside) * 3:.1f} deg, {np.median(change) / base[model]:.0%}')
                print(f"       layer of {model:<8} as much as the direction moved by | of the distance between two of these states:  " + '   '.join(parts))


if __name__ == '__main__':
    main()
