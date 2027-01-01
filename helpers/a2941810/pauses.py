"""Pauses out of the lessons (coordinator, Dec 31 15:1xZ): where the planner's targets stand still, the answer goes on at once with what comes after. One picture, one answer.
``kept(actions, phases)``: which frames of the coming targets stay. Actions in policy units, about degrees for the arm and percent for the jaws, 30 a second.
A pause: three frames or more in which nothing leaves STILL. One frame of it stays. Not touched: the checks at the end (phases hold, rest, and a pause that lasts to the end of the recording), and the grip: with the jaws shut the hand waits GRIP frames before it lifts.
usage: pauses.py SET [COUNT]      counts, before and after: windows in which nothing happens in the first 0.5 s, by command and phase"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

STILL, LEAST, GRIP, CHECKS = .25, 3, int(os.environ.get('GRIP', 9)), {'hold', 'rest', 'done'}


def runs(actions):
    """[(first, last)] of the stretches in which no joint leaves STILL around the first frame."""
    found, at = [], 0
    while at < len(actions) - 1:
        off = np.abs(actions[at + 1:] - actions[at]).max(1) > STILL
        end = at + (int(np.argmax(off)) if off.any() else len(off))
        if end - at + 1 >= LEAST:
            found.append((at, end))
            at = end + 1
        else:
            at += 1
    return found


def kept(actions, phases=None, count=50, shut=None):
    """Numbers of the frames that stay, at most ``count``. ``shut``: per frame, jaws told to be shut."""
    actions, out = np.asarray(actions, float), np.ones(len(actions), bool)
    for low, high in runs(actions):
        if high >= len(actions) - 1 or phases is not None and phases[low] in CHECKS:
            continue
        stay = 1 if shut is None or not shut[low] else GRIP
        out[low + stay:high + 1] = False
    return np.flatnonzero(out)[:count]


def main():
    sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
    from so101.control_model.rolling_resident import Snapshot
    from so101.trajectory_data import encode_joints
    root = Path(os.environ['LEGO_ROOT']) / 'data'
    root = root / 'sft-audited-20261226' if sys.argv[1] == 'ordinary' else root / 'corrections' / sys.argv[1] / 'sft'
    s, table, lengths = Snapshot(root), defaultdict(Counter), defaultdict(list)
    R, keys = s.view.report['recordings'], sorted(s.data)
    pick = np.random.default_rng(1).permutation(len(keys))[:int(sys.argv[2]) if len(sys.argv) > 2 else 4000]
    for i in pick:
        key = keys[i]
        rid = s.segments[s.data[key][2]][0]['recording_id']
        t, f = s.view.trajectory(R[rid]['trajectory']), int(key.rsplit(':', 1)[1])
        ticks = np.asarray(t.observation_ticks)[f:]
        ticks = ticks[ticks < len(t['requested_joint_targets_rad'])]
        a = encode_joints(np.asarray(t['requested_joint_targets_rad'])[ticks], t.joint_limits)
        phases = np.asarray([str(x) for x in t['phase']])[f:]
        idx = kept(a, phases, shut=np.asarray(t['requested_joint_targets_rad'])[ticks, 5] < -.1)
        quiet = lambda rows: np.abs(rows[1:16] - rows[0]).max() <= 1. if len(rows) > 1 else True
        name = R[rid]['command'], phases[0]
        for who in (name, (name[0], 'all')):
            table[who]['windows'] += 1
            table[who]['nothing happens before'] += quiet(a[:50])
            table[who]['nothing happens after'] += quiet(a[idx])
            table[who]['changed'] += bool(len(idx) and idx[-1] > len(idx) - 1)
        lengths[name[0]].append(idx[-1] + 1 - len(idx))
    for who, c in sorted(table.items(), key=lambda x: (x[0][0], x[0][1] != 'all', -x[1]['windows'])):
        if c['windows'] >= 20:
            print(f"{who[0]:6} {who[1]:10} {c['windows']:5} | nothing in the first 0.5 s: before {c['nothing happens before'] / c['windows']:.0%} after {c['nothing happens after'] / c['windows']:.0%} | changed {c['changed'] / c['windows']:.0%}")
    print('frames taken out of a window, mean', {k: round(float(np.mean(v)), 1) for k, v in lengths.items()})


if __name__ == '__main__':
    main()
