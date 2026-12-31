"""Watch the play page for new attempts of a person, review each (so101.play.review) and queue what training should make of them.

usage: watch_plays.py HOME QUEUE [--quiet 150] [--again PLAY ...]

Runs until somebody has played and then been quiet for ``--quiet`` seconds, prints the reviews and ends: whoever started it is told by that.
Per attempt it writes QUEUE/reviews/PLAY.json, and for a failed one QUEUE/PLAY.json, the job for the planners' workers: the moments to correct and the kinds
of fault. Piles in QUEUE/barred.txt are reviewed but never queued, and every third other pile is queued as a test: its like in other piles may be taught, it
never. The planner tries each failed command from its start, to tell what was possible at all.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from so101 import arm_planner as planner, demo_recorder
from so101.play import table as tables
from so101.play.piles import Piles
from so101.play.review import FPS, LESSONS, review

MOMENTS = 8


class Reviewer:
    def __init__(self, home):
        self.home, self.plays = home, home / 'play/plays'
        self.piles = Piles(home / 'data', home / 'play/prepared/index.json')
        demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
        self.arm = planner.Arm(str(self.piles.robot))
        self.table = tables.Table(tables.on_wide_table(self.arm))

    def __call__(self, name):
        folder = self.plays / name
        doc, ended = json.loads((folder / 'play.json').read_text()), None
        ended, first, record = doc['ended'], doc['first'], self.piles.record(doc['pile'])
        with np.load(folder / 'motion.npz') as motion:
            joints, bodies = motion['joint_positions_rad'][first:], motion['body_poses_xyz_wxyz'][first:]
        site, seen = np.array([self.arm.site(q) for q in joints]), []
        for picture in doc['pictures']:
            mask = cv2.imread(str(folder / f"{picture['name']}.mask"), cv2.IMREAD_UNCHANGED)
            seen.append((picture['t'], bool(mask is not None and mask[..., -1].any())))
        found = review(site, joints[:, 5], bodies, ended['command'], ended['target'], ended['goal'], ended['success'], record['names'], seen)
        start = bodies[0]
        near = np.linalg.norm(start[:, :2] - start[ended['target'], :2], axis=1)
        about = dict(play=name, pile=doc['pile'], pieces=len(start), command=ended['command'], target=ended['target'], piece=record['names'][ended['target']], goal=ended['goal'], base=doc['base'], model=doc['model'],
                     weights=doc['weights'], reason=ended['reason'], away_mm=round(float(np.linalg.norm(start[ended['target'], :2])) * 1e3), height_mm=round(float(start[ended['target'], 2]) * 1e3),
                     neighbours=int((near < .03).sum() - 1), from_rest=bool(np.abs(joints[0, :5]).max() < .05))
        if not ended['success']:
            about['planner'] = self.planned(record, start, joints[0], ended)
        return about | found

    def planned(self, record, bodies, q, ended):
        """What the page's planner makes of the same start."""
        table, began = self.table, time.monotonic()
        try:
            table.load(dict(parts=[record['raw'][checksum] for checksum in record['parts']], poses=bodies, walls=[]))
            table.q = np.array(q, float)
            table._fresh(bodies)
            table.begin(ended['command'], ended['target'], ended['goal'])
            told = dict(done=False)
            while not told['done']:
                told = table.plan()
            row = dict(found=bool(told['found']), tries=told['tried'], why=told['why'])
            if told['found']:
                while table.running:
                    state = table.follow()
                row.update(success=bool(state['ended']['success']), robot_s=round(state['time'], 1))
        except Exception as error:  # One odd scene must not end the watch.
            row = dict(found=False, why=f'{type(error).__name__}: {error}')
        return dict(row, thinking_s=round(time.monotonic() - began))


def tests(queue, pile):
    """Whether attempts on this pile stay a test: every third pile that comes up, so that some of what the person really does is never taught."""
    names = (queue / 'test-piles.txt', queue / 'training-piles.txt')
    held, taught = (path.read_text().split() if path.exists() else [] for path in names)
    if pile not in held + taught:
        with names[(len(held) + len(taught)) % 3 != 1].open('a') as file:  # The second of each three.
            file.write(f'{pile}\n')
        return (len(held) + len(taught)) % 3 == 1
    return pile in held


def moments(row):
    """When to correct: shortly before each fault, the first ones above all, at least half a second apart."""
    times = [0.]
    for fault in row['faults']:
        if fault['at'] is not None and LESSONS[fault['kind']].split()[0] != 'nothing':
            time_s = max(0., round(fault['at'] - (0. if fault['kind'] in ('does not let go', 'takes another piece', 'stands still at the piece') else .7), 1))
            if all(abs(time_s - other) >= .5 for other in times):
                times.append(time_s)
    return sorted(times[:MOMENTS + 1])


def told(row):
    """One attempt in a few lines."""
    seconds = lambda value: 'never' if value is None else f'{value} s'
    lines = [f"{row['play']} {row['model']} ({row['weights']}) {row['pile']}, {row['pieces']} pieces: {row['command']} {row['target']} ({row['piece']}; {row['away_mm']} mm away, {row['neighbours']} neighbours within 30 mm)",
             f"  {'WORKED' if row['success'] else 'FAILED'}: {row['reason']}",
             f"  at the piece {seconds(row['arrived_s'])}, holds it {seconds(row['first_hold_s'])}, empty closings {len(row['empty_closings'])}" + (f", at the goal {seconds(row.get('at_goal_s'))}, down {seconds(row.get('down_s'))}" if row['command'] == 'place' else '')]
    lines += [f"  - {fault['kind']}{'' if fault['at'] is None else ' at %.1f s' % fault['at']}: {fault['note']}" for fault in row['faults']]
    if 'planner' in row:
        lines.append(f"  planner from the same start: {row['planner']}")
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('home', type=Path)
    parser.add_argument('queue', type=Path)
    parser.add_argument('--quiet', type=float, default=150.)
    parser.add_argument('--again', nargs='*', default=[], help='review these attempts, whether done before or not, and end')
    args = parser.parse_args()
    done = args.queue / 'reviews'
    done.mkdir(parents=True, exist_ok=True)
    barred = set((args.queue / 'barred.txt').read_text().split())
    plays, reviewer, rows, last = args.home / 'play/plays', None, [], None
    while True:
        fresh = args.again or sorted(path.parent.name for path in plays.glob('[0-9]*/play.json') if not (done / f'{path.parent.name}.json').exists())
        for name in fresh:
            if not args.again and json.loads((plays / name / 'play.json').read_text())['model'] == 'planner':
                (done / f'{name}.json').write_text(json.dumps(dict(play=name, skipped='the planner ran')))
                continue
            reviewer = reviewer or Reviewer(args.home)
            row = reviewer(name)
            row['use'] = None if row['success'] or row['pile'] in barred else 'test' if tests(args.queue, row['pile']) else 'train'
            (done / f'{name}.json').write_text(json.dumps(row, indent=1))
            if row['use']:
                job = args.queue / f'.{name}.json'
                job.write_text(json.dumps(dict(play=str(plays / name), moments=moments(row), kinds=sorted({fault['kind'] for fault in row['faults']}), lessons=sorted({LESSONS[fault['kind']] for fault in row['faults']}),
                                               **{key: row[key] for key in ('use', 'pile', 'command', 'target', 'goal', 'base')}), indent=1))
                job.rename(args.queue / f'{name}.json')
            rows.append(row)
            last = time.monotonic()
            print(told(row), flush=True)
        if args.again or rows and time.monotonic() - last > args.quiet:
            break
        time.sleep(10)
    counts = {}
    for row in rows:
        for kind in {fault['kind'] for fault in row['faults']}:
            counts[kind] = counts.get(kind, 0) + 1
    print(f"{len(rows)} attempts, {sum(row['success'] for row in rows)} worked. Faults: {dict(sorted(counts.items(), key=lambda item: -item[1]))}")


if __name__ == '__main__':
    main()
