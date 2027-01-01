"""lift_replay.py OUT PART PARTS [ATTEMPT...]   Replays loop plays tick by tick in the engine they were played in and lets the checkout's ``PolicyTrial`` judge them, beside what was written when they were played.

CHECKOUT decides the rule. Without names: the plays of lift-missed-22.txt and about 50 others, those nearest to the one centimetre first. Appends a line a play to OUT; changes nothing else.
"""
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.policy_trial import next_frame_tick
from so101.trajectory_data import load_trajectory

B = Path('/mnt/data/lego-planner-takeover')
F = B / 'loop/plays'
MISSED = B / 'results/content-audit/lift-missed-22.txt'


def chosen(rows):
    """{attempt: why it was chosen}."""
    told = {name: 'missed lift' for name in re.findall(r"\('(r[\w-]+)'", MISSED.read_text())}
    rng = random.Random(7)

    def add(why, rows, count, key=None):
        rows = [row for row in rows if row['attempt'] not in told]
        rows = sorted(rows, key=key)[:count] if key else rng.sample(rows, min(count, len(rows)))
        told.update({row['attempt']: why for row in rows})

    def lift(row):
        return row['outcome']['progress']['most_lift_mm']

    places = [row for row in rows if row['command'] == 'place']
    good, bad = [row for row in places if row['success']], [row for row in places if not row['success']]
    add('place done, least lift', good, 12, lift)
    add('place done', good, 10)
    grasps = [row for row in rows if row['command'] == 'grasp']
    add('grasp done', [row for row in grasps if row['success']], 8)
    add('grasp failed', [row for row in grasps if not row['success']], 4)
    add('place failed, lift just short', [row for row in bad if lift(row) < 10], 8, lambda row: -lift(row))
    add('place failed, lifted', [row for row in bad if lift(row) >= 10], 6)
    add('place failed, never touched', [row for row in bad if row['outcome'].get('furthest') == 'never touched the piece'], 2)
    return told


def replay(arm, row):
    trajectory = load_trajectory(B / row['recordings'] / 'trajectories' / row['trajectory'], piles=B / 'data/piles', robots=B / 'data/robot')
    limit = row.get('limit_s') or 1000.  # The first rounds did not note theirs; then the end of what was sent ends the play.
    start = PreparedStart(arm, trajectory, row['late'], limit, build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
    trial = Slot().begin(start)
    with np.load(F / 'motion' / (row['attempt'] + '.npz')) as motion:
        targets, joints = motion['requested_joint_targets_rad'], motion['tick_joint_positions_rad']
    recorder, target, noting = trial.demo.recorder, trial.demo.target, 0.
    began, trace, off = len(recorder.requested), [], 0.
    while len(recorder.requested) < len(targets) and not trial.success and not trial.failure:
        end = min(next_frame_tick(len(recorder.observations)), len(targets))
        for now in range(len(recorder.requested), end):
            trial._tick(targets[now])
            if trial.command == 'push' and recorder.pinched:
                trial.failure = 'pinched the piece instead of pushing it'
        clock = time.perf_counter()
        links, share = recorder.carriers()
        noting += time.perf_counter() - clock
        trial._judge()
        trace.append((len(recorder.requested), float(trial.demo.pose[2]), getattr(recorder, 'lay', None), sorted(map(int, recorder.touching)), round(float(share), 3), trial._lifted()))
    off = float(np.abs(np.asarray(recorder.q[-1]) - joints[len(recorder.requested)]).max())
    old, new = row['outcome'], trial.outcome()
    begin = float(trial.demo.start[2])
    lays = [t[2] for t in trace if t[2] is not None]
    lifted = [t for t in trace if t[5] >= .01]
    return dict(attempt=row['attempt'], command=row['command'], joints_off_rad=off, frames=len(trace), old=bool(row['success']), new=bool(trial.success), old_lift_mm=old['progress']['most_lift_mm'], new_lift_mm=new['progress']['most_lift_mm'],
                furthest=[old['furthest'], new['furthest']], measured=[old.get('measured'), new['measured']], late=new['late_start'], lay_over_start_mm=[round((lay - begin) * 1e3, 1) for lay in (min(lays, default=begin), max(lays, default=begin))],
                lifted_frames=len(lifted), first_lift=None if not lifted else dict(s=lifted[0][0] * DT, over_start_mm=(lifted[0][1] - begin) * 1e3, lay_over_start_mm=None if lifted[0][2] is None else (lifted[0][2] - begin) * 1e3, links=lifted[0][3], share=lifted[0][4]),
                links_while_lifted=sorted({link for t in lifted for link in t[3]}), most_share_while_lifted=max((t[4] for t in lifted), default=None), final_goal_error_mm=new['progress'].get('final_goal_error_mm'), ended_s=[old['progress']['simulated_s'], new['progress']['simulated_s']],
                carriers_us=noting / max(1, len(trace)) * 1e6, tick_us=recorder.spent / max(1, len(recorder.step_seconds)) * 1e6, trace=trace)


def main():
    demo_recorder.ATTEMPT_LIMIT = demo_recorder.SETTLE_LIMIT = 1e9
    demo_recorder.engine(wheels=B / 'results/physics-audit/wheels/rc6')
    out, part, parts, *names = sys.argv[1:]
    rows = [json.loads(line) for line in (F / 'attempts.jsonl').read_text().splitlines() if line.endswith('}')]
    why = {name: 'asked for' for name in names} or chosen(rows)
    rows = {row['attempt']: row for row in rows}
    arm = planner.Arm(str(B / 'data/robot' / ROBOT))
    for name in list(why)[int(part)::int(parts)]:
        clock = time.time()
        try:
            found = replay(arm, rows[name])
        except Exception as error:
            found = dict(attempt=name, error=f'{type(error).__name__}: {error}')
        with open(out, 'a') as file:
            file.write(json.dumps(dict(found, why=why[name], took_s=round(time.time() - clock, 1))) + '\n')
        print({key: value for key, value in found.items() if key != 'trace'}, why[name], round(time.time() - clock), 's', flush=True)


if __name__ == '__main__':
    main()
