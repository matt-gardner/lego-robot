"""How far the hand is tilted off vertical when the jaws close, per grasp recording: the angle between the line from the wrist to the grasp point and straight down. Kept in tilts.json {pile/trajectory: degrees}, so a new set costs only its new recordings.
usage: tilt.py SET [ordinary]     e.g. tilt.py round-rl31"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np

W, D = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
FILE, BANDS = W / 'tilts.json', ((0, 10), (10, 20), (20, 45))
robot = None


def of(joints):
    """Degrees off vertical for joint angles in radians."""
    global robot
    if robot is None:
        from quick import Quick
        robot = Quick().robot
    along = robot.site_offset / np.linalg.norm(robot.site_offset)
    return float(np.degrees(np.arccos(np.clip(-(robot.frames(joints)[4][1] @ along)[2], -1, 1))))


def recording(path):
    with np.load(Path(path) / 'motion.npz', allow_pickle=False) as saved:
        phase, joints = saved['tick_phase'].astype(str), saved['tick_joint_positions_rad']
    close = np.flatnonzero(phase == 'close')
    if not len(close):  # It begins with the piece in the hand.
        return None
    first = close[np.flatnonzero(np.diff(close, prepend=-9) > 1)[-1]]  # The last time it closes is the one that holds.
    return round(of(joints[min(first, len(joints) - 1)]), 1)


def read():
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def update(root):
    current = json.loads((root / 'sft/CURRENT.json').read_text())['revision']
    report = json.loads((root / f'sft/revisions/{current}/collection.json').read_text())
    known = read()
    wanted = sorted({r['trajectory'] for r in report['recordings'].values() if r['command'] == 'grasp'} - known.keys())
    with ProcessPoolExecutor(8) as pool:
        known.update(zip(wanted, pool.map(recording, [str(root / 'trajectories' / name) for name in wanted], chunksize=50)))
    FILE.with_suffix('.part').write_text(json.dumps(known))
    FILE.with_suffix('.part').replace(FILE)
    return report, known, len(wanted)


if __name__ == '__main__':
    report, known, new = update(D / ('corrections/' if sys.argv[2:] != ['ordinary'] else '') / sys.argv[1])
    rows = {}
    for rid, r in report['recordings'].items():
        if r['command'] == 'grasp':
            name = str((report.get('corrections') or {}).get(rid, {}).get('newest') or 'older')
            rows.setdefault(name, []).append(known[r['trajectory']])
            rows.setdefault('ALL', []).append(known[r['trajectory']])
    print('new', new)
    for name, values in rows.items():
        own = np.array([v for v in values if v is not None])
        print(f'{name:32s} {len(values):6d} | in the hand already {len(values) - len(own)} |', {f'{a}-{b}': f'{((own >= a) & (own < b)).mean():.0%}' for a, b in (*BANDS, (45, 181))}, '| middle', np.median(own) if len(own) else None)
