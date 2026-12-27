"""A small test of the end of a place: starts with the piece in the hand, cut from the planner's places of the 29-pile test.

usage: in_hand_starts.py DATA TEST_FOLDER OUT [--seed 1] [--list PROVEN.json]

Each place recording of TEST_FOLDER/TEST.json gives one start; the three kinds take turns within each pile and over all:
  lifted  within 0.3 s after the lift, before the piece has gone 15 % of its way;
  way     40 to 60 % of the way across;
  close   10 to 30 mm level from the goal and still up, before the hand goes down.
OUT/data has links for scripts/serve_episodes.py --mode evaluation, OUT/drawn.json is for prove_starts.py --evaluation, and --list writes OUT/TEST.json, never a second time.
TEST_FOLDER is only read. Never train on any of it, and never correct attempts that were played on it.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

from collect_trajectories import reserved_piles
from planner_starts import link
from so101 import arm_planner as planner
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from test_starts import USE, start_of

KINDS = 'lifted', 'way', 'close'
LIFTED_S, SOON, WAY, CLOSE_MM = .3, .15, (.4, .6), (10., 30.)


def moments(recording):
    """``{kind: ticks}`` of the camera frames that fit, and for every frame how far the piece is from its goal, level, and above the table, in millimetres."""
    ticks, phases, piece, goal = recording.observation_ticks, recording['tick_phase'], recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
    cloud = planner.surface_points(recording.pile.part_bytes[piece])
    points = [cloud @ planner.rotation(pose[3:]).T + pose[:3] for pose in recording['body_poses_xyz_wxyz'][:, piece].astype(float)]
    off = np.array([np.linalg.norm(planner.box_centre(some)[:2] - goal) for some in points]) * 1e3
    up = np.array([some[:, 2].min() - planner.TABLE_Z for some in points]) * 1e3
    begins, ends = (int(np.flatnonzero(phases == phase)[-1 if last else 0]) for phase, last in (('transport', False), ('transport', True)))
    shown = np.flatnonzero((ticks > begins) & (ticks <= ends))
    way = 1 - off / off[shown[0]]
    fits = dict(lifted=(ticks[shown] < begins + LIFTED_S / DT) & (way[shown] < SOON), way=(way[shown] > WAY[0]) & (way[shown] < WAY[1]), close=(off[shown] > CLOSE_MM[0]) & (off[shown] < CLOSE_MM[1]))
    return {kind: ticks[shown[good]] for kind, good in fits.items()}, off, up


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--list', type=Path)
    args = parser.parse_args()
    if 'EVALUATION-ONLY' not in args.out.name:
        parser.error('the name of OUT must say EVALUATION-ONLY')
    if args.list:
        rows = json.loads(args.list.read_text())
        mixed, rng = [], np.random.default_rng(args.seed)
        kinds = {kind: [row for row in rows if row['test_kind'] == kind] for kind in KINDS}
        for kind in KINDS:
            kinds[kind] = [kinds[kind][i] for i in rng.permutation(len(kinds[kind]))]
        while any(kinds.values()):  # In turn, so that a run cut short has as many of each.
            mixed += [some.pop() for some in kinds.values() if some]
        named = [dict(name=f'h{i:03d}a', place=i, seed=args.seed * 1000 + i, **row) for i, row in enumerate(mixed)]
        with (args.out / 'TEST.json').open('x') as file:
            file.write(json.dumps(named, indent=1) + '\n')
        print(Counter(row['test_kind'] for row in named), 'piles', len({row['trajectory'].split('/')[0] for row in named}))
        return
    if (args.out / 'drawn.json').exists():
        raise SystemExit('the list is there already')
    rng, starts, folders, none = np.random.default_rng(args.seed), [], [], Counter()
    names = sorted({row['trajectory'] for row in json.loads((args.test / 'TEST.json').read_text()) if row['command'] == 'place'})
    if wrong := {name.split('/')[0] for name in names} - set(reserved_piles(args.data)[0]):
        raise SystemExit(f'not reserved: {wrong}')
    had = Counter()
    for name in names:
        recording = load_trajectory(args.test / 'data/trajectories' / name)
        found, off, up = moments(recording)
        kinds = [kind for kind in KINDS if len(found[kind])]
        if not kinds:
            none['no moment'] += 1
            continue
        kind = min(kinds, key=lambda kind: (had[kind], KINDS.index(kind)))
        had[kind] += 1
        tick = int(rng.choice(found[kind]))
        k = int(np.searchsorted(recording.observation_ticks, tick))
        starts.append(dict(start_of(recording, tick, kind), off_goal_mm=round(float(off[k]), 1), up_mm=round(float(up[k]), 1), recording_ends_off_mm=round(float(off[-1]), 1)))
        folders.append((args.test / 'data/trajectories' / name).resolve())
    link(args.data, args.out, [(None, folder) for folder in folders], recordings=False)
    (args.out / 'drawn.json').write_text(json.dumps(starts, indent=1) + '\n')
    print(len(names), 'places', dict(had), dict(none), 'marked', USE)
    for kind in KINDS:
        some = [row for row in starts if row['test_kind'] == kind]
        print(kind, 'off goal', np.percentile([row['off_goal_mm'] for row in some], (0, 50, 100)), 'up', np.percentile([row['up_mm'] for row in some], (0, 50, 100)))


if __name__ == '__main__':
    sys.exit(main())
