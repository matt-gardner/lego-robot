"""How much the wrist still has to turn once the piece is seen, and when that turn is over. From the files, no simulation. usage: turn_after_seen.py OUT.json

The look-first grasps that are taught (use-2.json) against the ordinary recordings of the same starts. Told (requested) wrist roll and the hand's real height, from the first frame with the piece well in view until the jaws begin to close.
Seen: look-first, their own seen frame; ordinary, the first frame with 150 pixels of the piece (turned_blind.py). Left: roll still to go. Over: the last moment with more than 3 degrees to go. Short or stretched: time for the middle 80% of
what is left, as a share of the time from seeing to closing. A decision's view: at every camera frame from seeing to closing, how far the roll orders of the next 50 frames go at most from the present one.
"""
import json
from pathlib import Path
import sys

import numpy as np
import place_error

E = Path('/mnt/data/lego-planner-takeover')
DT = .002


def study(folder, seen, begin):
    with np.load(folder / 'motion.npz') as file:
        phases, told, times = (file[key] for key in ('tick_phase', 'requested_joint_targets_rad', 'time_s'))
        if 'tick_joint_positions_rad' in file:
            joints = file['tick_joint_positions_rad']
        else:  # The oldest recordings hold the joints at camera frames only.
            joints = np.stack([np.interp(np.arange(len(told) + 1) * DT, times, some) for some in file['joint_positions_rad'].T.astype(float)], 1)
    if begin is None:
        begin = int(np.flatnonzero(phases == 'approach')[0])
    close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
    ticks = np.rint(times / DT).astype(int)
    at = int(ticks[seen])
    if at >= close:
        return None
    roll, up = np.degrees(told[:, 4].astype(float)), lambda t: float((place_error.ARM.site(joints[t].astype(float))[2] - low) * 1e3)
    low = place_error.ARM.site(joints[close].astype(float))[2]
    course = roll[at:close + 1] - roll[at]
    left = float(course[-1])
    row = dict(left=left, whole=float(roll[close] - roll[begin]), seconds=(close - at) * DT, seen_up=up(at))
    to_go = np.flatnonzero(np.abs(course - left) > 3)
    over = at + (int(to_go[-1]) + 1 if len(to_go) else 0)
    row.update(over_before_close=(close - over) * DT, over_up=up(over))
    if abs(left) >= 10:
        done = course / left
        a, b = int(np.argmax(done >= .1)), int(np.argmax(done >= .9))
        level = np.array([place_error.ARM.site(joints[t].astype(float))[2] for t in (at, at + a, at + b, close)])
        row.update(middle_s=(b - a) * DT, share=(b - a) / max(1, close - at), from_up=float((level[1] - low) * 1e3), to_up=float((level[2] - low) * 1e3))
    frames = ticks[(ticks >= at) & (ticks < close)]
    ahead = [np.abs(roll[t:min(close, t + 833) + 1:16] - roll[t]).max() for t in frames]  # 50 frames; the turn of the lift does not count.
    row.update(frames=len(frames), quiet=int(sum(v < 3 for v in ahead)), turning=int(sum(v >= 15 for v in ahead)), quiet_high=int(sum(v < 3 and up(t) > 20 for v, t in zip(ahead, frames))), high=int(sum(up(t) > 20 for t in frames)))
    return row


def main():
    place_error.begin(E / 'data')
    use = json.loads((E / 'results/look-first/remake/use-2.json').read_text())
    old_frames = json.loads((E / 'results/in-picture/blind/frames-b2f42160517b.json').read_text())
    sets = {'look first': [], 'ordinary, same starts': []}
    first = next(iter(old_frames.values()))
    print('fields', first)
    for key, row in use.items():
        folder = E / 'corrections/grasp-look-first-20261227/trajectories' / row['trajectory']
        begin = json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
        sets['look first'].append(dict(study(folder, row['seen'], begin), pieces=row['pieces']))
        seen = old_frames[row['old_id']].get(sys.argv[2] if len(sys.argv) > 2 else 'seen')
        old = None if seen is None else study(E / 'data/trajectories' / row['old'], seen, None)
        if old:
            sets['ordinary, same starts'].append(dict(old, pieces=row['pieces']))
    Path(sys.argv[1]).write_text(json.dumps(sets))
    q = lambda v: np.percentile(v, [10, 25, 50, 75, 90]).round(2).tolist() if len(v) else None
    for name, rows in sets.items():
        left = np.abs([r['left'] for r in rows])
        turns = [r for r in rows if abs(r['left']) >= 10]
        print(f"\n{name}: {len(rows)}\n  left when seen, deg (10/25/50/75/90%) {q(left)}; under 3: {np.mean(left < 3):.0%}, 3-15: {np.mean((left >= 3) & (left < 15)):.0%}, 15-45: {np.mean((left >= 15) & (left < 45)):.0%}, over 45: {np.mean(left >= 45):.0%}")
        print('  seen at mm over the closing height', q([r['seen_up'] for r in rows]), '; seconds from seeing to closing', q([r['seconds'] for r in rows]))
        print(f'  with 10 deg or more left: {len(turns)}')
        for key in ('over_before_close', 'over_up', 'middle_s', 'share', 'from_up', 'to_up'):
            print(f'    {key:<18}', q([r[key] for r in turns]))
        for low, high in ((10, 30), (30, 60), (60, 200)):
            some = [r for r in turns if low <= abs(r['left']) < high]
            print(f'    left {low}-{high}: {len(some)}; over before closing', q([r['over_before_close'] for r in some]), 'at mm', q([r['over_up'] for r in some]), 'share', q([r['share'] for r in some]))
        total, high = sum(r['frames'] for r in rows), sum(r['high'] for r in rows)
        print(f"  camera frames from seeing to closing {total}: next 50 orders keep the roll within 3 deg in {sum(r['quiet'] for r in rows) / total:.0%}, turn 15 or more in {sum(r['turning'] for r in rows) / total:.0%}; while still over 20 mm up ({high}): keep it in {sum(r['quiet_high'] for r in rows) / max(1, high):.0%}")


if __name__ == '__main__':
    main()
