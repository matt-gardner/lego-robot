"""Which lessons turn the wrist the LONG way (over 90 degrees) although the same grasp the other way round would be the shorter turn? (Matt and the coordinator, Dec 31 20:0xZ)
usage: roll_side.py SET ...    SET below data/: sft-audited-20261226, corrections/round-rl52, corrections/turns-live-3
Writes roll-side-NAME.json {recording id: {first: first frame with 90 degrees or less left, long: frames before it, left: turn left at the beginning, final, twin: "listed" | "not listed" | "not known", ...}} and a table. Reads files only, no GPU."""
from collections import Counter, defaultdict
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
DATA, W, HALF = Path(os.environ['LEGO_ROOT']) / 'data', Path(__file__).parent, 90.


def angle(a, b):
    return np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(a * b, -1)), 0, 1)))


def one(job):
    from so101.trajectory_data import load_trajectory
    rid, folder = job
    try:
        t = load_trajectory(folder)
        roll, phase = np.degrees(np.asarray(t['joint_positions_rad'])[:, 4]), np.asarray(t['phase']).astype(str)
        up = phase == 'lift'
        lift = np.flatnonzero(up & ~np.r_[False, up[:-1]])[-1:]  # The last grasp counts: before it another piece may have been let go.
        if not len(lift) or not lift[0]:
            return rid, dict(why='no approach')
        end = int(lift[0])
        final, (low, high) = float(roll[end]), np.degrees(np.asarray(t.joint_limits)[4])
        left = np.abs(final - roll[:end])
        over = np.flatnonzero(left > HALF)
        twin = final - 180 if final > 0 else final + 180
        out = dict(first=int(over[-1] + 1) if len(over) else 0, end=end, left=float(left[0]), final=final, reachable=bool(low + 2 < twin < high - 2), twin='not known')
        grasps = (t.doc.get('correction') or {}).get('right_grasps')
        if grasps and len(over):  # Is the same grasp turned by half a turn among those the planner accepts? Taught: the accepted one nearest in turn to where the listed twins would leave it, so any pair of twins at one place counts.
            g = np.array([x[:7] for x in grasps], float)
            near = np.linalg.norm(g[:, None, :3] - g[None, :, :3], axis=-1) < .008
            out['twin'] = 'listed' if (near & (angle(g[:, None, 3:], g[None, :, 3:]) > 150)).any() else 'not listed'
            out['accepted'] = len(g)
        return rid, out
    except Exception as error:
        return rid, dict(why=repr(error)[:120])


def main():
    from so101.control_model.rolling_resident import Snapshot
    for name in sys.argv[1:]:
        root = DATA / name
        s = Snapshot(root / 'sft' if (root / 'sft').exists() else root)
        jobs, starts, rows = {}, defaultdict(list), {}
        for segment, (ep, _) in s.segments.items():
            if ep['task'] in ('grasp', 'place'):
                jobs[ep['recording_id']], rows[ep['recording_sha256']] = ep['dense_recording'], ep
        for key in s.data:
            sha, frame = key.split(':')
            if sha in rows:
                starts[rows[sha]['recording_id']].append(int(frame))
        with get_context('spawn').Pool(3) as pool:
            found = dict(pool.imap_unordered(one, jobs.items(), 64))
        report, table = s.view.report.get('corrections', {}), defaultdict(Counter)
        for rid, row in found.items():
            if 'why' in row:
                table['LEFT OUT'][row['why']] += 1
                continue
            at = np.array(starts[rid])
            row['windows'], row['long'] = int((at < row['end']).sum()), int((at < row['first']).sum())
            task = next(ep['task'] for ep in [rows[k] for k in rows if False] or [dict(task='')]) if False else None
            row.update(newest=str((report.get(rid) or {}).get('newest')), moment=str((report.get(rid) or {}).get('moment')))
        task_of = {ep['recording_id']: ep['task'] for ep in rows.values()}
        for rid, row in found.items():
            if 'why' in row:
                continue
            row['task'] = task_of[rid]
            for group in (task_of[rid], f"{task_of[rid]} | {row['newest']} | {row['moment']}"[:70]):
                c = table[group]
                c.update(recordings=1, long=row['first'] > 0, reachable=row['first'] > 0 and row['reachable'], windows=row['windows'], long_windows=row['long'], **{f"twin {row['twin']}": row['first'] > 0})
        out = W / f"roll-side-{Path(name).name}.json"
        out.write_text(json.dumps(found))
        print(f'== {name}: {len(found)} recordings with a grasp or place; left out: {dict(table.pop("LEFT OUT", {}))}')
        for group, c in sorted(table.items(), key=lambda x: -x[1]['recordings'])[:26]:
            print(f"{group:70} recordings {c['recordings']:5}, turn over 90: {c['long']:5} ({c['long'] / c['recordings']:.0%}), other way in reach {c['reachable']:5}; twin listed {c['twin listed']}, not listed {c['twin not listed']}, not known {c['twin not known']} | approach windows {c['windows']}, with over 90 left {c['long_windows'] / max(c['windows'], 1):.0%}", flush=True)


if __name__ == '__main__':
    main()
