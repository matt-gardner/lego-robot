"""As whole_ways.py, but only what happens after the hand has arrived (40 mm). usage: whole_ways2.py SET ..."""
import json, os, sys
from pathlib import Path
W = Path(__file__).parent
import numpy as np
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory
ROOT = Path(os.environ['LEGO_ROOT']) / 'data/trajectories'
tables = {}
for name in sys.argv[1:]:
    rows = tables[name] = {}
    for row in map(json.loads, (W / 'validation' / name / 'attempts.jsonl').read_text().splitlines()):
        if row['kind'] != 'grasp whole': continue
        t = load_trajectory(ROOT / row['trajectory']); robot, dt = robot_of(t), t.doc['control_dt_s']
        m = np.load(W / 'validation' / name / 'motion' / f"{row['attempt']}.npz")
        phase = np.asarray(t['tick_phase']).astype(str); close = int(np.flatnonzero(phase == 'close')[0])
        there, asked0 = t['tick_joint_positions_rad'], t['requested_joint_targets_rad']
        spot, roll, wide = robot.hand(there[close]), there[close][4], there[close][5]
        q, asked, start = m['tick_joint_positions_rad'], m['requested_joint_targets_rad'], int(row['outcome']['late_start']['tick'])
        ks = np.arange(start, len(asked), 25); off = np.array([robot.hand(q[k]) - spot for k in ks]) * 1e3
        near = np.flatnonzero(np.linalg.norm(off, axis=1) < 40)
        out = dict(ok=bool(row['success']), arrives=None, shut=None)
        if len(near):
            a = near[0]; jaw = asked[ks[a:], 5]; top = np.maximum.accumulate(jaw)
            shut = np.flatnonzero(jaw < top - .15)   # .15 rad: 9 degrees narrower than it has been since the arrival
            wrong = lambda x: float(abs((np.degrees(x - roll) + 90) % 180 - 90))
            out.update(arrives=ks[a] - start, open=float(np.degrees(jaw[0] - wide)))
            if len(shut):
                k = a + shut[0]; opened = np.flatnonzero(np.diff((jaw < top - .15).astype(int)) == -1)
                out.update(shut=(shut[0]) * 25 * dt, side=float(np.linalg.norm(off[k, :2])), high=float(off[k, 2]), roll=wrong(q[ks[k]][4]), later=float(((ks[k] - start) - (close - start)) * dt), reopens=len(opened))
            else:
                j = -1; out.update(side=float(np.linalg.norm(off[j, :2])), high=float(off[j, 2]), roll=wrong(q[ks[j]][4]))
            out['arrives'] = float(out['arrives'] * dt)
        out['jaw_end'] = float(np.degrees(asked[-1, 5])); rows[row['start'][:9], row['seed']] = out
f = lambda x: '-' if x is None else f'{x:.1f}' if isinstance(x, float) else str(x)
for name, rows in tables.items():
    print('==', name, sum(r['ok'] for r in rows.values()), 'of', len(rows))
    for key, r in sorted(rows.items()):
        if not r['ok']: print('  FAIL', *key, {k: f(v) for k, v in r.items() if k != 'ok'})
    for ok in (True, False):
        some = [r for r in rows.values() if r['ok'] == ok]
        mid = lambda k: f(float(np.median([r[k] for r in some if r.get(k) is not None] or [np.nan])))
        print('  works' if ok else '  fails', len(some), {k: mid(k) for k in ('arrives', 'shut', 'later', 'side', 'high', 'roll')}, '| never closes', sum(r['shut'] is None for r in some), '| roll off > 15:', sum((r.get('roll') or 0) > 15 for r in some), '| side > 8:', sum((r.get('side') or 0) > 8 for r in some), '| high > 5:', sum((r.get('high') or 0) > 5 for r in some), '| opens again', sum((r.get('reopens') or 0) > 0 for r in some))
