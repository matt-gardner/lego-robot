"""Does the arm follow its orders? usage: audit_follow.py LIST.json [LIST.json ...] --out OUT.json [--processes 3]

After the decision (corrections) or from the beginning of the approach (recordings): greatest gap between the order applied and the joint measured at the end of that tick, joints 0 to 4, in degrees; how long it is
over 10 degrees; the greatest commanded speed over 20 ms in degrees a second; and whether the gap grows while the joint stands (blocked) or while it runs behind (too fast).
"""
import argparse
from collections import Counter, defaultdict
import json
import multiprocessing
from pathlib import Path

import numpy as np

JOINTS = ('base', 'shoulder', 'elbow', 'wrist flex', 'wrist roll')


def study(job):
    folder = Path(job['folder'])
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz', allow_pickle=False) as file:
        if 'tick_joint_positions_rad' not in file.files:
            return dict(set=job['set'], folder=str(folder), unmeasured=True)
        applied, asked, measured, phases = (file[key] for key in ('applied_joint_targets_rad', 'requested_joint_targets_rad', 'tick_joint_positions_rad', 'tick_phase'))
    begin = doc['correction']['decision_tick'] if doc.get('correction') else int(np.flatnonzero(phases == 'approach')[0])
    applied, now = np.degrees(applied[begin:, :5].astype(float)), np.degrees(measured[begin + 1:, :5].astype(float))
    n = min(len(applied), len(now))
    applied, now = applied[:n], now[:n]
    gap = np.abs(applied - now)
    worst = gap.max(0)
    joint = int(worst.argmax())
    tick = int(gap[:, joint].argmax())
    whole = np.degrees(measured[:, joint].astype(float))
    end = begin + 1 + tick
    first = max(0, end - 25)  # May lie before the decision: a gap taken over from the policy says nothing about standing still otherwise.
    moved = abs(whole[end] - whole[first]) / max(.002, (end - first) * .002)  # Degrees a second in the 50 ms before the greatest gap.
    close = np.flatnonzero(phases[begin:] == 'close')
    before = gap[:int(close[0])] if len(close) else gap[:0]
    speed = np.abs(applied[10:] - applied[:-10]).max(0) / .02 if n > 10 else np.zeros(5)
    return dict(set=job['set'], folder=str(folder), pile=doc['pile_id'], worst=worst.round(1).tolist(), joint=JOINTS[joint], at_s=round(tick * .002, 2), over_s=round(float((gap.max(1) > 10).sum() * .002), 2), before_closing=round(float(before.max(initial=0.)), 1),
                at_decision=bool(tick < 5), blocked=bool(moved < 20), speed=speed.round().tolist(), clipped=round(float(np.degrees(np.abs(asked[begin:begin + n, :5] - np.radians(applied)).max(initial=0.))), 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('lists', type=Path, nargs='+')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--processes', type=int, default=3)
    args = parser.parse_args()
    jobs = [job for path in args.lists for job in json.loads(path.read_text())]
    with multiprocessing.get_context('spawn').Pool(args.processes) as pool:
        rows = pool.map(study, jobs, chunksize=20)
    args.out.write_text(json.dumps(rows))
    missing = [row for row in rows if row.get('unmeasured')]
    print(f'{len(rows)} recordings; {len(missing)} hold no joint measurement per tick and are not in the table:', dict(Counter(row['set'] for row in missing)))
    rows = [row for row in rows if not row.get('unmeasured')]
    sets = defaultdict(list)
    for row in rows:
        sets[row['set']].append(row)
    print(f"{'':<52}     n  gap over 10 deg   before closing   over 20   blocked / too fast   wrist speed over 180 deg/s   joint")
    for name, some in [('ALL CORRECTIONS', [row for row in rows if not row['set'].startswith('ordinary')]), *sorted(sets.items())]:
        bad = [row for row in some if max(row['worst']) > 10]
        joints = defaultdict(int)
        for row in bad:
            joints[row['joint']] += 1
        print(f"{name:<52} {len(some):>5}  {len(bad):>5} {len(bad) / max(1, len(some)):6.1%}   {sum(row['before_closing'] > 10 for row in some):>5}        {sum(max(row['worst']) > 20 for row in some):>5}     {sum(row['blocked'] for row in bad):>4} / {sum(not row['blocked'] for row in bad):<4}      {sum(row['speed'][4] > 180 for row in some):>5}   {dict(joints)}")
    fixes = [row for row in rows if not row['set'].startswith('ordinary') and max(row['worst']) > 10]
    print('corrections over 10 deg: greatest gap already there at the decision', sum(row['at_decision'] for row in fixes), '; later and standing', sum(row['blocked'] and not row['at_decision'] for row in fixes), '; later and turning', sum(not row['blocked'] and not row['at_decision'] for row in fixes))
    print('standing:', *(f"{row['set']} {row['folder'].split('/')[-2]}/{row['folder'].split('/')[-1][:12]} {row['joint']} {max(row['worst'])} at {row['at_s']} for {row['over_s']}" for row in fixes if row['blocked']), sep='\n  ')
    for row in sorted(rows, key=lambda row: -max(row['worst']))[:12]:
        print(max(row['worst']), row['joint'], 'at', row['at_s'], 's for', row['over_s'], 's', 'blocked' if row['blocked'] else 'too fast', row['set'], row['folder'].split('/')[-2:], 'speed', row['speed'][4])


if __name__ == '__main__':
    main()
