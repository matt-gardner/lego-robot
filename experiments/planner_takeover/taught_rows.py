"""Are the rows a trainer teaches the orders of the recordings? usage: taught_rows.py TAUGHT.npz OUT.json FOLDER [FOLDER ...]

TAUGHT (a2941810): id (traj_...), last_applied_deg (n, 6), taught_deg (n, 50, 6), arm in degrees, the gripper in % of its range. FOLDERs hold trajectories/PILE/ID (sets of corrections; the first one found counts).
Compared: last_applied with the applied order one tick before the decision; every row with the REQUESTED order at its camera frame, 30 a second from the decision on, for shifts of -2 to 2 frames. Rows after the recording's end are left out.
"""
import json
from pathlib import Path
import sys

import numpy as np

DT = .002


def main():
    with np.load(sys.argv[1], allow_pickle=False) as file:
        ids, base, taught = file['id'].tolist(), file['last_applied_deg'], file['taught_deg'].astype(float)
    where = {}
    for root in sys.argv[3:]:
        for path in (Path(root) / 'trajectories').glob('*/traj_*'):
            where.setdefault(path.name, path)
    known = [n for n, name in enumerate(ids) if name in where]
    print(len(ids), 'answers,', len(set(ids)), 'different,', len(known), 'found in the folders')
    bases, gaps, gripper, shifts, lag, wrong = [], [], [], {s: [] for s in range(-2, 3)}, [], []
    for n in known:
        folder = where[ids[n]]
        begin = json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
        with np.load(folder / 'motion.npz') as motion:
            asked, applied = motion['requested_joint_targets_rad'].astype(float), motion['applied_joint_targets_rad'].astype(float)
        bases.append(base[n, :5] - np.degrees(applied[begin - 1, :5]))
        lag.append(np.degrees(asked[begin - 1, :5] - applied[begin - 1, :5]))
        frame = round(begin * DT * 30)
        for shift in shifts:
            ticks = np.rint((frame + np.arange(50) + shift) / 30 / DT).astype(int)
            fits = (ticks < len(asked)) & (ticks >= 0)
            off = np.full((50, 5), np.nan)
            off[fits] = taught[n, fits, :5] - np.degrees(asked[ticks[fits], :5])
            shifts[shift].append(off)
        gripper.append((taught[n, 0, 5], asked[begin, 5]))
    show = lambda values: ' '.join(f'{v:7.2f}' for v in values)
    bases, lag = np.array(bases), np.array(lag)
    print('last applied minus applied order: middle', show(np.median(bases, 0)), '| largest', show(np.abs(bases).max(0)))
    print('requested minus applied, one tick before the decision: middle', show(np.median(lag, 0)))
    for shift, some in shifts.items():
        some = np.array(some)
        print(f'taught minus requested, {shift:+d} frames: middle', show(np.nanmedian(some, (0, 1))), '| mean', show(np.nanmean(some, (0, 1))), '| size 50%', show(np.nanpercentile(np.abs(some), 50, (0, 1))), '| 99%', show(np.nanpercentile(np.abs(some), 99, (0, 1))))
    best = min(shifts, key=lambda s: np.nanmean(np.abs(np.array(shifts[s]))))
    each = np.nanmean(np.array(shifts[best]), 1)
    print(f'best shift {best:+d}; constant offset of an answer (mean over its rows): 99% {show(np.nanpercentile(np.abs(each), 99, 0))} | largest {show(np.nanmax(np.abs(each), 0))}; over 0.3 degrees in any joint: {(np.abs(each).max(1) > .3).sum()} answers')
    a, b = np.array(gripper).T
    fit = np.polyfit(b, a, 1)
    print(f'gripper: % = {fit[0]:.2f} x rad + {fit[1]:.2f}, largest miss {np.abs(np.polyval(fit, b) - a).max():.2f}')
    rows = [dict(id=ids[n], folder=str(where[ids[n]]), offset_deg=[round(float(v), 3) for v in off]) for n, off in zip(known, each)]
    Path(sys.argv[2]).write_text(json.dumps(rows, indent=0))


if __name__ == '__main__':
    main()
