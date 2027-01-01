"""Which of the two sides (half a turn apart) do grasps take: the one with the smaller turn of the wrist from where the hand is? From the files, no simulation. usage: side_rule.py OUT.json

Three sets: ordinary recordings, corrections (ec55dedf56f8), look-first grasps (use-2). Turn: wrist roll at the first closing order minus the roll at a reference moment. The other side is the same roll plus or minus half a turn;
it counts as reachable if it lies within the wrist's limits with 2 degrees to spare. Whether it is free of neighbours is tried on a sample of those that take the larger turn: the planner's own fit of a grasp with the opposite heading.
Reference moments: the start (ordinary: begin of the approach; corrections: the decision), and the first frame with 150 pixels of the piece (look-first: its seen frame).
Even: the two turns differ by under 20 degrees, so that the rule hardly decides.
"""
from collections import Counter
import functools
import json
import math
from pathlib import Path
import sys

import numpy as np

import continue_commands as commands
import place_error
from look_first_replan import with_engine
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping

E, DT, EVEN = Path('/mnt/data/lego-planner-takeover'), .002, 20.


def roll_at(folder, frames, begin):
    with np.load(folder / 'motion.npz') as file:
        phases, told, times = file['tick_phase'], np.degrees(file['requested_joint_targets_rad'][:, 4].astype(float)), file['time_s']
    if begin is None:
        begin = int(np.flatnonzero(phases == 'approach')[0])
    closes = np.flatnonzero(phases[begin:] == 'close')
    if not len(closes):
        return None
    close = begin + int(closes[0])
    seen = None if frames is None or frames >= len(times) else min(close, max(begin, round(float(times[frames]) / DT)))
    return float(told[max(0, begin - 1)]), None if seen is None else float(told[max(0, seen - 1)]), float(told[close]), begin, close


def verdict(here, end, low, high):
    """``(turn taken, turn to the other side or None)``"""
    others = [end + half for half in (-180., 180.) if low + 2 <= end + half <= high - 2]
    return end - here, min((other - here for other in others), key=abs, default=None)


def other_side_fits(arm, load, folder, close):
    """Whether the planner fits a grasp with the jaws the other way round within 15 mm of this one, on the pile as it lay at the start."""
    recording = load(folder)
    q = recording['tick_joint_positions_rad'][close].astype(float) if 'tick_joint_positions_rad' in recording else recording['requested_joint_targets_rad'][close].astype(float)
    scene, target = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][0].astype(float), recording.static_boxes), recording.command['target_index']
    now, obstacles = arm.site(q), grasping.Obstacles(scene, target)
    seed, options = grasping.recorded_grasps(arm, scene, target, now)
    for option in options:
        apart = math.degrees(grasping.turn_between(grasping.quaternion(option[2]), now[3:]))
        if apart > 150 and np.linalg.norm(option[1][:2] - now[:2]) < .015 and grasping.fit(arm, obstacles, option, seed, True) is not None:
            return True
    return False


def main():
    data = E / 'data'
    place_error.begin(data)
    arm = place_error.ARM
    low, high = np.degrees(np.asarray(arm.world.arm_limits(), float)[4])
    print(f'wrist limits {low:.0f} to {high:.0f}')
    jobs = {job['id']: Path(job['folder']) for job in json.loads((E / 'work/audit/blind/jobs.json').read_text())}
    frames = {store: json.loads((E / f'results/in-picture/blind/frames-{store}.json').read_text()) for store in ('b2f42160517b', 'ec55dedf56f8')}
    use = json.loads((E / 'results/look-first/remake/use-2.json').read_text())
    listed = {'ordinary': [(key, jobs[key], row['seen']) for key, row in frames['b2f42160517b'].items()], 'corrections': [(key, jobs[key], row['seen']) for key, row in frames['ec55dedf56f8'].items()],
              'look first': [(key, E / 'corrections/grasp-look-first-20261227/trajectories' / row['trajectory'], row['seen']) for key, row in use.items()]}
    load = with_engine(functools.partial(commands.load_trajectory, piles=data / 'piles', robots=data / 'robot'))
    out = {}
    for name, some in listed.items():
        rows, missing = [], 0
        for key, folder, seen in some:
            doc = json.loads((folder / 'trajectory.json').read_text())
            found = roll_at(folder, seen, (doc.get('correction') or {}).get('decision_tick'))
            if found is None:
                missing += 1
                continue
            start, at_seen, end, begin, close = found
            rows.append(dict(id=key, folder=str(folder), close=close, kind=(doc.get('correction') or {}).get('kind'), start=verdict(start, end, low, high), seen=None if at_seen is None else verdict(at_seen, end, low, high)))
        out[name] = rows
        print(f'\n{name}: {len(rows)}, without a closing {missing}')
        for moment in ('start', 'seen'):
            known = [row for row in rows if row[moment]]
            both = [row for row in known if row[moment][1] is not None]
            larger = [row for row in both if abs(row[moment][0]) > abs(row[moment][1])]
            clear = [row for row in larger if abs(row[moment][0]) - abs(row[moment][1]) >= EVEN]
            print(f'  from the {moment}: {len(known)}; other side within the limits {len(both)}; takes the smaller turn {len(both) - len(larger)} ({(len(both) - len(larger)) / max(1, len(both)):.1%}); the larger {len(larger)}, clearly (by {EVEN:.0f} or more) {len(clear)}; '
                  f"turn 10/50/90% {np.percentile(np.abs([row[moment][0] for row in known]), [10, 50, 90]).round().tolist()}; larger by kind {Counter(row['kind'] for row in clear).most_common(5)}")
            sample = [clear[i] for i in np.random.default_rng(5).permutation(len(clear))[:60]]
            fits = sum(other_side_fits(arm, load, Path(row['folder']), row['close']) for row in sample)
            print(f'    of {len(sample)} of these at random the other side fits by the planner in {fits}', flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out))


if __name__ == '__main__':
    main()
