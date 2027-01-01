"""Is "closes too high" planned or not reached? Heights of the place between the jaws above the recording's grasp height, in mm, on late and beside starts of the 106.
usage: too_high.py SET ...      told = the joints requested, reached = the joints measured, at the tick the jaw is first told 5 degrees narrower near the piece."""
import json
import os
from pathlib import Path
import sys

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np

from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

ROOT, STEP = Path(os.environ['LEGO_ROOT']) / 'data/trajectories', 1 / 30


def closing(jaw):
    found = np.flatnonzero(jaw < np.maximum.accumulate(jaw) - np.radians(5))
    return int(found[0]) if len(found) else None


for name in sys.argv[1:]:
    rows = []
    for row in map(json.loads, (W / 'validation' / name / 'attempts.jsonl').read_text().splitlines()):
        if row['command'] != 'grasp' or 'whole' in row['kind']:
            continue
        t = load_trajectory(ROOT / row['trajectory'])
        robot, dt = robot_of(t), t.doc['control_dt_s']
        z = lambda q: float(robot.hand(np.asarray(q, float))[2] * 1e3)
        m, d = (np.load(W / 'validation' / name / part / f"{row['attempt']}.npz") for part in ('motion', 'decisions'))
        close = int(np.flatnonzero(np.asarray(t['tick_phase']).astype(str) == 'close')[0])
        asked, there = t['requested_joint_targets_rad'], t['tick_joint_positions_rad']
        ground = z(there[close])
        spot = robot.hand(there[close])
        own = close + (closing(asked[close:, 5]) or 0)  # The same 5 degree rule on the recording.
        q, r, start = m['tick_joint_positions_rad'], m['requested_joint_targets_rad'], int(row['outcome']['late_start']['tick'])
        near = next((k for k in range(start, len(r), 10) if np.linalg.norm(robot.hand(q[k]) - spot) < .04), None)
        shut = None if near is None else closing(r[near:, 5])
        if shut is None:
            continue
        shut += near
        i = int(np.searchsorted(d['time_s'] / dt, shut + 1e-6, side='right') - 1)
        plan, at = d['plan_rad'][i], min(int((shut * dt - d['time_s'][i]) / STEP), 49)
        # From the shut on: where the hand is when the jaw stands still again, that is when it holds or is closed.
        jaw = q[shut:, 5]
        still = next((k for k in range(60, len(jaw) - 25, 5) if abs(jaw[k + 25] - jaw[k]) < np.radians(.15) and jaw[k] < jaw[0] - np.radians(3)), None)
        first = d['plan_rad'][0]
        c0 = closing(first[:, 5])
        side = np.linalg.norm((robot.hand(q[shut]) - spot)[:2]) * 1e3
        rows.append(dict(ok=bool(row['success']), kind='beside' if 'beside' in row['kind'] else row['kind'][6:11], side=side, told=z(r[shut]) - ground, reached=z(q[shut]) - ground, reached_later=np.nan if still is None else z(q[shut + still]) - ground,
                         plan_low=min(z(x) for x in plan[at:]) - ground, plan_at=z(plan[at]) - ground, first_plan=np.nan if c0 is None else z(first[c0]) - ground, first_when=np.nan if c0 is None else c0 * STEP, first_low=min(z(x) for x in first) - ground,
                         rec_told=z(asked[own]) - ground, rec_reached=z(there[own]) - ground, waits=(shut - start) * dt - (close - start) * dt, falling=(z(q[shut]) - z(q[max(shut - 50, 0)])) / .1))
    print('==', name, len(rows))
    for kind in ('1.5 s', '2.5 s', 'beside'):
        for ok in (True, False):
            for high in ((None,) if ok else (True, False)):
                some = [r for r in rows if r['kind'] == kind and r['ok'] == ok and (high is None or (r['reached'] > 4) == high)]
                if some:
                    mid = lambda k: f"{np.nanmedian([r[k] for r in some]):.1f}"
                    print(f"{kind:6} {'works' if ok else 'fails, too high' if high else 'fails, not high':16} {len(some):2} | recording told {mid('rec_told')} reached {mid('rec_reached')} | first plan at its closing {mid('first_plan')} (after {mid('first_when')} s, lowest {mid('first_low')}) | at the closing: told {mid('told')} reached {mid('reached')}, still sinking {mid('falling')} mm/s, that plan's lowest after it {mid('plan_low')} | when the jaw stands {mid('reached_later')} | {mid('waits')} s later than the planner | side {mid('side')}")
    (W / f'too-high-{name}.json').write_text(json.dumps(rows))
