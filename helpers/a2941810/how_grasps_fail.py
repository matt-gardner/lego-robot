"""How grasps from late starts fail: when the jaw closes and where the hand then is, against the recording. usage: how_grasps_fail.py SET..."""
import json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory
R = Path(os.environ['LEGO_ROOT']) / 'data/trajectories'
for name in sys.argv[1:]:
    F = Path('validation') / name; rows = [json.loads(l) for l in open(F / 'attempts.jsonl')]; got = []
    for r in rows:
        if r['command'] != 'grasp': continue
        t = load_trajectory(R / r['trajectory']); robot = robot_of(t); m = np.load(F / 'motion' / f"{r['attempt']}.npz"); p = t['tick_phase']; close = int(np.flatnonzero(p == 'close')[0])
        q, dt, f = t['joint_positions_rad'], .002, t.observation_ticks; at = robot.hand(q[int(np.abs(f - close).argmin())]); start = r['outcome']['late_start']['tick']
        jaw = np.degrees(np.asarray(m['requested_joint_targets_rad'])[:, 5]); mq = np.asarray(m['joint_positions_rad']); mt = np.rint(np.asarray(m['time_s']) / dt).astype(int)
        open_ = jaw[start]; shut = np.flatnonzero((jaw[start:] < open_ - 6)); hands = np.array([robot.hand(x) for x in mq]); far = np.linalg.norm(hands - at, axis=1) * 1e3; after = mt >= start
        k = start + int(shut[0]) if len(shut) else None; i = int(np.abs(mt - k).argmin()) if k is not None else None
        d = dict(kind=r['kind'], ok=r['success'], late=None if k is None else (k - close) * dt, off=None if i is None else float(far[i]), dz=None if i is None else float((hands[i] - at)[2] * 1e3), nearest=float(far[after].min()), lift=((r['outcome'].get('progress') or {}).get('most_lift_mm')), near_s=float((far[after] < 15).sum() / 30), end=str(r['outcome'].get('failure') or r['outcome'].get('ended') or '')[:50], open=float(open_)); got.append(d)
    print(f'== {name}, {len(got)} grasps; outcome keys', sorted(rows[0]['outcome'])[:30])
    for kind in dict.fromkeys(d['kind'] for d in got):
        for ok in (True, False):
            o = [d for d in got if d['kind'] == kind and d['ok'] == ok]
            if not o: continue
            c = [d for d in o if d['late'] is not None]; med = lambda k, z=c: round(float(np.median([d[k] for d in z])), 2) if z else None
            print(f"{kind:34} {'success' if ok else 'failed ':7} {len(o):3} | jaw never closes {len(o) - len(c)} | closes, s after the recording: median {med('late')} | then hand off by {med('off')} mm, height {med('dz')} | nearest ever {med('nearest', o)} mm, seconds within 15 mm {med('near_s', o)}", dict(Counter(d['end'] for d in o)) if not ok else '')
