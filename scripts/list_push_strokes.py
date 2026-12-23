"""List every stroke of each push in an SFT view, with the distance left to the goal when it began.

usage: list_push_strokes.py DATA OUT.jsonl [--revision ID]

One line per push segment. Ranges are half open. A stroke runs from its approach through the lift that ends it;
the return is the move home and the final rest.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from so101.arm_planner import rotation, surface_points
from so101.pile_state import load_pile
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory


def stroke_ranges(phase, home_ticks):
    """``([(start, end), ...], return start)`` in control ticks.

    The recorders end the last ``retract`` with a fixed-length move home, ``home_ticks`` long, just before the
    final rest.
    """
    phase = np.asarray(phase)
    change = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    begins = [int(i) for i in change if phase[i] == 'approach'] or [0]
    rest = next((int(i) for i in change if phase[i] == 'rest'), len(phase))
    retract = max((int(i) for i in change if phase[i] == 'retract' and i < rest), default=rest)
    home = rest - home_ticks if rest - home_ticks > retract else rest
    return [(a, b) for a, b in zip(begins, [*begins[1:], home])], home


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--revision')
    args = parser.parse_args()
    revision = args.revision or current(args.data / 'sft')
    report = SftView(args.data / 'sft/revisions' / revision).report
    held = set(report['validation_segments'])
    with args.out.open('w') as out:
        for key in [*report['train_segments'], *report['validation_segments']]:
            segment = report['segments'][key]
            trajectory = load_trajectory(args.data / 'trajectories' / segment['trajectory'])
            doc = trajectory.doc
            if doc['command']['phrase'] != 'push':
                continue
            index, bodies, ticks = doc['command']['target_index'], trajectory['body_poses_xyz_wxyz'], trajectory.observation_ticks
            pile = load_pile(args.data / 'piles' / doc['pile_id'])
            turn, first = rotation(bodies[0, index, 3:]), bodies[0, index, :3]
            cloud = surface_points(pile.part_bytes[index]) @ turn.T
            middle = turn.T @ ((cloud.min(0) + cloud.max(0)) / 2)  # The box centre at the start, carried with the piece.
            goal = np.asarray(doc['command']['goal_xy'], float)

            def left(tick):
                pose = bodies[min(int(np.searchsorted(ticks, tick)), len(bodies) - 1), index]
                return (round(float(np.linalg.norm(pose[:2] + (rotation(pose[3:]) @ middle)[:2] - goal) * 1e3), 2),
                        round(float(np.linalg.norm(pose[:2] - goal) * 1e3), 2))

            strokes, home = stroke_ranges(trajectory['tick_phase'], round(2 / doc['control_dt_s']))
            row = dict(segment=key, split='validation' if key in held else 'train', recording_id=doc['recording_id'], source=doc['source'],
                       pieces=bodies.shape[1], observation_range=segment['range'], return_ticks=[home, len(trajectory['tick_phase'])],
                       final_left_mm=left(ticks[-1])[0], final_left_origin_mm=left(ticks[-1])[1], strokes=[])
            for low, high in strokes:
                centre, origin = left(low)
                row['strokes'].append(dict(ticks=[low, high], observations=[int(np.searchsorted(ticks, t)) for t in (low, high)], left_mm=centre, left_origin_mm=origin))
            row['return_observations'] = [int(np.searchsorted(ticks, home)), len(bodies)]
            out.write(json.dumps(row) + '\n')
    print(revision)


if __name__ == '__main__':
    main()
