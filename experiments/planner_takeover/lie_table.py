"""Per decision of own attempts at a grasp: the turn that is still needed. usage: lie_table.py run DATA OUT.jsonl NAME=FOLDER[:SPLIT] ...     goes on where it stopped
                                                                   lie_table.py join OUT.jsonl lie-table.json

One line for every decision with at least 150 pixels (320x240) of the told piece in the wrist picture, before the jaws are first told to shut and with the piece within 100 mm of the hand. Nothing of a test that must stay neutral.
need       degrees the jaws' closing direction, seen from above, must still turn (counter-clockwise +) to lie along the nearest fitting grasp; that grasp is chosen as in first_error.py (``Judge``: distance and turn together). Half a turn is the same grip.
need_roll  the same as change of the wrist roll joint (its sign against ``need`` is measured at each decision)
away, level, high   from the hand to that grasp, mm
tie        the turn to another fitting grasp at least 15 degrees apart from it whose size differs by less than 15 degrees, if there is one: then either answer is right
plan_roll  what the played model planned: wrist roll at the order that shuts the jaws, or the last of the 50, less the roll now
The pieces count as lying still while the told one has moved under 1 mm and 2 degrees; the grasps that fit are then looked for only once.
"""
import json
import math
from pathlib import Path
import sys
import traceback

import place_error
import numpy as np

from first_error import PIXELS, limited
from from_rest import Judge
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turned_near_piece import closing_way

wrap = lambda angle: (angle + 90) % 180 - 90


class Known(Judge):
    """``Judge`` that also names a second grasp, and keeps what fits while the pieces lie still."""

    def both(self, poses, joints):
        arm, joints = place_error.ARM, np.asarray(joints, float)
        if self.poses is None or np.linalg.norm(poses[self.target, :3] - self.poses[self.target, :3]) > .001 or abs(poses[self.target, 3:] @ self.poses[self.target, 3:]) < math.cos(math.radians(1)):
            self.poses, self.scene = poses, planner.Scene(self.recording.pile.part_bytes, poses, self.recording.static_boxes)
            self.obstacles, self.fits = grasping.Obstacles(self.scene, self.target), {}
        hand, best = arm.site(joints), None
        here = math.degrees(closing_way(planner.rotation(hand[3:])))
        for option in grasping.nearest_grasps(arm, self.scene, self.target, hand, joints):
            need = wrap(math.degrees(closing_way(option[2])) - here)
            if best and (abs(wrap(need - best['need'])) < 15 or abs(abs(need) - abs(best['need'])) > 15 or np.linalg.norm(option[1] - hand[:3]) * 1e3 > best['away'] + 15):
                continue
            key = tuple(np.round(np.r_[option[1] - self.poses[self.target, :3], option[4], option[5]], 3))
            if key not in self.fits:
                self.fits[key] = grasping.fit(arm, self.obstacles, option, joints) is not None
            if not self.fits[key]:
                continue
            if best:
                return dict(best, tie=round(need, 1))
            off = option[1] - hand[:3]
            best = dict(need=need, away=float(np.linalg.norm(off) * 1e3), level=float(np.hypot(*off[:2]) * 1e3), high=float(-off[2] * 1e3), tie=None)
        return best


def study(name, folder, split, line):
    arm, rows = place_error.ARM, []
    recording = load_trajectory(place_error.DATA / 'trajectories' / line['trajectory'], piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    with np.load(folder / 'motion' / f"{line['attempt']}.npz") as motion, np.load(folder / 'decisions' / f"{line['attempt']}.npz") as plans:
        times, poses, told, joints, starts, ways = motion['time_s'], motion['body_poses_xyz_wxyz'].astype(float), motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), plans['time_s'], plans['plan_rad'].astype(float)
    target, ticks = line['target'], [round(float(start) / DT) for start in starts]
    frame = lambda tick: min(len(times) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))
    shut = np.flatnonzero(told[ticks[0]:, 5] < grasping.SHUT)
    until = ticks[0] + int(shut[0]) if len(shut) else len(told)
    known = [k for k, tick in enumerate(ticks) if tick < until]
    seen = planner.WristViewAside(arm, planner.Scene(recording.pile.part_bytes, poses[frame(ticks[0])], recording.static_boxes)).each_pixels([(joints[ticks[k]], poses[frame(ticks[k])]) for k in known], target)
    judge, surface, lost = Known(recording, target), planner.surface_points(recording.pile.part_bytes[target]), 0
    for k, pixels in zip(known, seen):
        now, q = poses[frame(ticks[k])], joints[ticks[k]]
        if pixels < PIXELS or np.linalg.norm(surface @ planner.rotation(now[target, 3:]).T + now[target, :3] - arm.site(q)[:3], axis=1).min() > .1:
            continue
        at = limited(judge.both, now, q, 40.)
        if not at or at == 'slow':
            lost += 1
            if lost > 2:
                break
            continue
        more = q.copy()
        more[4] += .02
        sign = 1 if wrap(math.degrees(closing_way(planner.rotation(arm.site(more)[3:])) - closing_way(planner.rotation(arm.site(q)[3:])))) > 0 else -1
        row = grasping.shut(ways[k])
        rows.append(dict(folder=name, split=split, attempt=line['attempt'], decision=k, pile=line['pile'], target=target, kind=line['kind'], success=bool(line['success']), pixels=int(pixels) // 4, need=round(at['need'], 1), need_roll=round(at['need'] * sign, 1), tie=at['tie'], away=round(at['away'], 1), level=round(at['level'], 1), high=round(at['high'], 1),
                         plan_roll=round(math.degrees(ways[k][-1 if row is None else row, 4] - q[4]), 1), shuts=row is not None))
    return dict(folder=name, attempt=line['attempt'], no_grasp=lost, rows=rows)


def main():
    if sys.argv[1] == 'join':
        lines = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
        rows = [row for line in lines for row in line.get('rows', ())]
        Path(sys.argv[3]).write_text(json.dumps(rows))
        print(len(lines), 'attempts, errors', sum('error' in line for line in lines), ', decisions', len(rows))
        for name in sorted({row['folder'] for row in rows}):
            some = [row for row in rows if row['folder'] == name and row['tie'] is None]
            need, plan = (np.array([row[key] for row in some]) for key in ('need_roll', 'plan_roll'))
            print(f"{name}: {len(some)} without a tie, of {sum(row['folder'] == name for row in rows)}, {len({row['pile'] for row in some})} piles; |need| 25/50/75% {np.percentile(np.abs(need), [25, 50, 75]).round(0)}, over 15 degrees {np.mean(np.abs(need) > 15):.0%}; slope of the played model's plan on need {(need * plan).sum() / (need ** 2).sum():.2f}")
        return
    data, out = Path(sys.argv[2]), Path(sys.argv[3])
    place_error.begin(data)
    done = {(row['folder'], row['attempt']) for line in (out.read_text().splitlines() if out.exists() else ()) for row in [json.loads(line)] if 'error' not in row}
    with out.open('a') as file:
        for item in sys.argv[4:]:
            name, _, folder = item.partition('=')
            folder, _, split = folder.partition(':')
            for line in map(json.loads, (Path(folder) / 'attempts.jsonl').read_text().splitlines()):
                if line['command'] != 'grasp' or (name, line['attempt']) in done or not line.get('motion', True):
                    continue
                try:
                    row = study(name, Path(folder), split or 'training', line)
                except Exception:
                    row = dict(folder=name, attempt=line['attempt'], error=traceback.format_exc()[-400:])
                file.write(json.dumps(row) + '\n')
                file.flush()


if __name__ == '__main__':
    main()
