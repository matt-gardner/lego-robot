"""Run the play page's planner again from the start of a kept attempt and write down everything it considers.

usage: trace_planner.py HOME PLAY OUTPUT.json

For each way it tries: the grasps it looked at with what spoke against them, how long choosing and carrying out took, and
the motion at 30 frames a second. scripts/show_planner.py turns the file into a video.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from so101 import all_grasps, arm_planner as planner, demo_recorder, grasp_continuation as grasping
from so101.play import meshes, table as tables
from so101.play.piles import Piles


def rounded(rows, digits=5):
    return np.round(np.asarray(rows, float), digits).tolist()


class Log:
    """Wraps the functions with which the planner chooses a grasp."""

    def __init__(self):
        self.grasps, self.option, self.chosen_at = [], None, None
        fit, way = grasping.fit, grasping.recorded_way

        def watched_list(listed):
            def grasps(*args, **more):
                found = listed(*args, **more)
                self.grasps, self.listed = [], len(found[1])
                return found
            return grasps

        def watched_fit(arm, obstacles, option, *args, **more):
            result = fit(arm, obstacles, option, *args, **more)
            self.grasps.append(dict(site=rounded([*option[1], *grasping.quaternion(option[2])]), verdict='no room' if result is None else 'fits'))
            return result

        def watched_way(*args, **more):
            result = way(*args, **more)
            self.grasps[-1]['verdict'] = 'no way in' if result is None else 'chosen'
            if result is not None:
                self.chosen_at = time.monotonic()
            return result
        grasping.fit, grasping.recorded_way = watched_fit, watched_way
        grasping.recorded_grasps, all_grasps.exposed_first = watched_list(grasping.recorded_grasps), watched_list(all_grasps.exposed_first)  # Of the latter those without room for the fingers are left out already.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('home', type=Path)
    parser.add_argument('play')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    folder = args.home / 'play/plays' / args.play
    doc = json.loads((folder / 'play.json').read_text())
    with np.load(folder / 'motion.npz') as motion:
        joints, bodies = motion['joint_positions_rad'][doc['first']], motion['body_poses_xyz_wxyz'][doc['first']]
    piles = Piles(args.home / 'data', args.home / 'play/prepared/index.json')
    record, ended = piles.record(doc['pile']), doc['ended']
    demo_recorder.engine(demo_recorder.REALTIME_ENGINE, args.home / 'data/engine')
    table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
    table.load(dict(parts=[record['raw'][checksum] for checksum in record['parts']], poses=bodies, walls=[]))
    table.q = np.array(joints, float)
    table._fresh(bodies)
    table.begin(ended['command'], ended['target'], ended['goal'])
    log, tries, told = Log(), [], dict(done=False)
    ways = table._goings(lambda: False)
    while True:
        began, log.chosen_at, log.grasps, log.listed = time.monotonic(), None, [], 0
        report, going = next(ways, (None, None))
        now = time.monotonic()
        if report is None:
            break
        rows, shover = going.recorder.observations[max(0, going.seen - 1):], going.demo.arm.shover
        frames, last = [], None
        for row in rows:
            links, now_bodies = np.asarray(row[3], float), np.asarray(row[4], float)
            moved = range(len(now_bodies)) if last is None else np.flatnonzero(np.abs(now_bodies - last).max(1) > 2e-5)
            frames.append(dict(arm=rounded(links), moved={int(i): rounded(now_bodies[i]) for i in moved}))
            last = now_bodies
        tries.append(dict(report={key: value for key, value in report.items() if isinstance(value, (str, int, float, bool, list, type(None)))}, shoving=shover is not None,
                          listed=log.listed, grasps=log.grasps, choosing_s=(log.chosen_at or now) - began, carrying_out_s=now - (log.chosen_at or now), frames=frames))
        print(len(tries), {key: value for key, value in tries[-1].items() if key not in ('grasps', 'frames', 'report')}, len(log.grasps), report.get('why'), report['success'], flush=True)
    args.output.write_text(json.dumps(dict(play=args.play, command=ended['command'], target=ended['target'], goal=ended['goal'], base=doc['base'], pile=doc['pile'], colors=doc['colors'],
                                           scene=dict(parts=record['parts'], names=record['names'], colors=doc['colors']), tries=tries), default=float))
    args.output.with_suffix('.meshes').write_bytes(meshes.parts_message(record['raw']))


if __name__ == '__main__':
    main()
