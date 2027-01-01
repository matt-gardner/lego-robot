"""What the plans of the two weights do differently while the hand closes and lifts: signed height, sideways way and jaw against the recording, per window. CPU only. usage: close_lift.py OUT OLD NEW"""
import json, os, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import decode_joints, load_trajectory
out, names = Path(sys.argv[1]), sys.argv[2:]; R = Path(os.environ['LEGO_ROOT']) / 'data/trajectories'
W = json.loads((out / 'windows.json').read_text()); rows = json.loads((out / 'grasp_windows.json').read_text()); F = {n: np.load(out / f'{n}.npz') for n in names}
part = {(r['recording'], r['tick']): r for r in rows}; got = []
for i, w in enumerate(W):
    r = part.get((w['recording'], w['tick']))
    if not r or r['part'] != 'close and lift': continue
    t = load_trajectory(R / w['trajectory']); robot = robot_of(t); L = np.asarray(t.joint_limits); p = t['tick_phase']; close = r['close_tick']; lift = int(np.flatnonzero(p == 'lift')[0])
    def look(c):
        q = np.clip(decode_joints(np.asarray(c, float), L), L[:, 0], L[:, 1]); h = np.array([robot.hand(x) for x in q]) * 1e3; return h, np.degrees(q[:, 5])
    rec, jaw = look(F[names[0]]['windows_wanted'][i]); d = dict(command=w['command'], pile=r['pile'], phase=r['phase'], since_close=round((w['tick'] - close) * .002, 2), to_lift=round((lift - w['tick']) * .002, 2))
    for n in names:
        h, j = look(F[n]['windows_plans'][0, i]); u = lambda z: next((k / 30 for k in range(50) if z[k] - z[0] > 5), None)
        d[n] = dict(dz=[round(float((h - rec)[k, 2]), 1) for k in (9, 24, 49)], side=[round(float(np.linalg.norm((h - rec)[k, :2])), 1) for k in (9, 24, 49)], jaw=[round(float((j - jaw)[k]), 1) for k in (9, 24, 49)], rises_at=u(h[:, 2]), loss=round(float(F[n]['windows_loss'][0, i]), 3))
    d['recording_rises_at'] = next((k / 30 for k in range(50) if rec[k, 2] - rec[0, 2] > 5), None); d['jaw_rec'] = [round(float(jaw[k]), 1) for k in (0, 9, 24, 49)]; got.append(d)
for c in ('grasp', 'place'):
    for title, test in (('closing', lambda d: d['to_lift'] > 0), ('lifting', lambda d: d['to_lift'] <= 0)):
        own = [d for d in got if d['command'] == c and test(d)]
        if not own: continue
        print(f'{c}, window begins while {title}: {len(own)} windows, begin {sorted({d["since_close"] for d in own})[:8]} s after closing starts')
        for n in names:
            m = lambda k: np.round(np.mean([d[n][k] for d in own], 0), 1).tolist()
            late = [d[n]['rises_at'] - d['recording_rises_at'] for d in own if d[n]['rises_at'] is not None and d['recording_rises_at'] is not None]
            print(f'   {n:6} loss {np.mean([d[n]["loss"] for d in own]):.3f} | height minus recording mm at 0.3/0.8/1.7 s {m("dz")} | sideways {m("side")} | jaw minus recording deg {m("jaw")} | begins to rise {np.mean(late) if late else float("nan"):+.2f} s against the recording ({len(late)}), never rises {sum(d[n]["rises_at"] is None and d["recording_rises_at"] is not None for d in own)}')
worst = sorted(got, key=lambda d: d[names[0]]['loss'] - d[names[1]]['loss'])[:8]
print('\nlargest rise in loss'); [print('  ', d['command'], d['pile'], 'since close', d['since_close'], 'to lift', d['to_lift'], *[f"| {n} loss {d[n]['loss']} dz {d[n]['dz']} side {d[n]['side']} jaw {d[n]['jaw']} rises {d[n]['rises_at']}" for n in names], '| recording rises', d['recording_rises_at'], 'jaw', d['jaw_rec']) for d in worst]
diff = np.array([d[names[1]]['loss'] - d[names[0]]['loss'] for d in got if d['command'] == 'grasp']); print('grasp loss rise: median', round(float(np.median(diff)), 3), 'mean', round(float(diff.mean()), 3), 'windows worse', int((diff > 0).sum()), 'of', len(diff), '| share of the rise from the 3 worst', round(float(np.sort(diff)[-3:].sum() / diff.sum()), 2))
