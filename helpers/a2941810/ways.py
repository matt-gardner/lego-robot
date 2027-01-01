"""Every way in which a grasp fits, at each state of a test view. CPU, geometry only. usage: ways.py OUT.json VIEW...   (VIEW: a folder near-NAME here, or 'ordinary')

way: how the jaws close seen from above, modulo half a turn. left: least angle to any fitting grasp.
"""
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
for n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(n, '1')
T = Path('/tmp/ptakeover')
sys.path[:0] = [str(T / 'src'), str(T / 'scripts')]
import numpy as np
W, D = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'


def study(job):
    from collect_trajectories import ROBOT
    from so101 import arm_planner as planner
    from so101 import demo_recorder
    from so101.trajectory_data import load_trajectory
    from turned_near_piece import between, closing_way, fitting
    view, key, folder, frame = job
    try:
        # Not the recorder's Linux build: geometry only, and this Mac has its own.
        arm = planner.Arm(str(D / 'robot' / ROBOT)); t = load_trajectory(folder, piles=D / 'piles', robots=D / 'robot'); i = t.command['target_index']
        q, tick = t['joint_positions_rad'][frame].astype(float), int(t.observation_ticks[frame])
        scene = planner.Scene(t.pile.part_bytes, t['body_poses_xyz_wxyz'][frame].astype(float), t.static_boxes); hand = arm.site(q)
        found = fitting(arm, scene, i, hand, q); close = np.flatnonzero(t['tick_phase'][tick:] == 'close')
        way = closing_way(planner.rotation(hand[3:])); ways = [w for _, _, w in found]; c = scene.clouds[i][:, :2]; c = c - c.mean(0)
        spread = np.linalg.svd(c, full_matrices=False)[2]; sides = sorted((float(np.ptp(c @ a)) for a in spread), reverse=True)
        out = dict(view=view, key=key, pile=t.doc['pile_id'], way=way, ways=sorted({round(w, 3) for w in ways}), left=math.degrees(min(between(way, w) for w in ways)) if ways else None, piece=[x * 1e3 for x in sides],
                   mm=float(min(np.linalg.norm(s - hand[:3]) for s, _, _ in found) * 1e3) if found else None, centre_mm=float(np.linalg.norm(scene.clouds[i].mean(0) - hand[:3]) * 1e3), height_mm=float(hand[2] - planner.TABLE_Z) * 1e3)
        if len(close):
            end = closing_way(planner.rotation(arm.site(t['tick_joint_positions_rad'][tick + close[0]].astype(float))[3:])); out.update(end=end, end_ok=math.degrees(min(between(end, w) for w in ways)) if ways else None, close_s=float(close[0] * .002))
        return out
    except Exception as e:
        return dict(view=view, key=key, error=repr(e)[:200])


def jobs(view):
    if view == 'ordinary':
        out = []
        for i, w in enumerate(json.loads((W / 'score/windows.json').read_text())):
            if w['command'] == 'grasp':
                out.append(('ordinary', i, str(D / 'trajectories' / w['trajectory']), int(round(w['tick'] * .002 * 30))))
        return out
    sys.path.insert(0, '/Users/matt/lego-robot-play/src')
    root = W / f'near-{view}/sft'; report = json.loads((root / 'revisions' / json.loads((root / 'CURRENT.json').read_text())['revision'] / 'report.json').read_text()) if (root / 'revisions' / json.loads((root / 'CURRENT.json').read_text())['revision'] / 'report.json').exists() else None
    if report is None:
        from so101.sft_view import SftView
        report = SftView(root / 'revisions' / json.loads((root / 'CURRENT.json').read_text())['revision']).report
    return [(view, rid, str((W / f'near-{view}/trajectories' / report['recordings'][rid]['trajectory']).resolve()), e['decision_frame']) for rid, e in report['corrections'].items()]


if __name__ == '__main__':
    work = [j for v in sys.argv[2:] for j in jobs(v)]; print(len(work), 'states', flush=True)
    with multiprocessing.get_context('spawn').Pool(10, maxtasksperchild=40) as pool:
        rows = list(pool.imap_unordered(study, work, chunksize=2))
    Path(sys.argv[1]).write_text(json.dumps(rows)); bad = [r['error'] for r in rows if 'error' in r]
    print(len(rows), 'done;', len(bad), 'errors', bad[:3], '; without a fitting grasp', sum(r.get('left', 0) is None for r in rows))
