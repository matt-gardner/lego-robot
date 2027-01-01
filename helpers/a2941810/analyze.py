"""What score.py found, on the CPU: ranges over piles for the separation, and where the error on ordinary grasps comes from.

usage: analyze.py OUT OLD NEW      writes OUT/grasp_windows.json (one row per grasp window) and prints tables. OLD and NEW are names given to score.py.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import sys

CODE = Path('/Users/matt/lego-robot-play')
sys.path[:0] = [str(CODE / 'src')]
import numpy as np
from so101.off_path import robot_of
from so101.same_state import compare
from so101.trajectory_data import decode_joints, load_trajectory

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
out, names = Path(sys.argv[1]), sys.argv[2:]
rng = np.random.default_rng(0)


def over_piles(values, piles, count=4000):
    """Mean of the piles' means, and its 95% range when whole piles are drawn again."""
    own = defaultdict(list)
    [own[p].append(v) for p, v in zip(piles, values, strict=True)]
    means = np.array([np.mean(v) for v in own.values()])
    if len(means) < 5:
        return f'{means.mean():8.2f} (only {len(means)} piles)'
    drawn = means[rng.integers(len(means), size=(count, len(means)))].mean(1)
    return f'{means.mean():8.2f} [{np.percentile(drawn, 2.5):.2f} to {np.percentile(drawn, 97.5):.2f}]'


# ------------------------------------------------ does it go where it is told
found = {name: np.load(out / f'{name}.npz') for name in names}
kept, meta = pickle.loads((out / 'rendered.pkl').read_bytes()), json.loads((out / 'states.json').read_text())
rest = {f"{r['command']}/{r['state']}" for r in json.loads((W / 'evaluation_rows.json').read_text()) if r['tick'] * .002 <= .7}
piles, states = np.array(meta['piles']), np.array(meta['states'])
one = next((ROOT / 'data/trajectories' / json.loads((out / 'windows.json').read_text())[0]['trajectory']).glob('trajectory.json')).parent
robot = robot_of(load_trajectory(one))  # All recordings here are of this one arm.


def hands(chunk, limits, rows):
    joints = np.clip(decode_joints(np.asarray(chunk, float), limits), np.asarray(limits)[:, 0], np.asarray(limits)[:, 1])
    return np.array([robot.hand(joints[r]) for r in rows])


ROWS = (14, 29, 49)
wanted = np.array([hands(c, l, ROWS) for c, l in zip(found[names[0]]['states_wanted'], kept['limits'], strict=True)])
plans = {name: np.mean([[hands(c, l, ROWS) for c, l in zip(draw, kept['limits'], strict=True)] for draw in found[name]['states_plans']], 0) for name in names}
command, moment = np.array([s.split('/')[0] for s in states]), np.array(['from rest' if s in rest else m for s, m in zip(states, meta['moments'], strict=True)])
print('SEPARATION after 0.5/1.0/1.7 s (1 = as far as the planner); then its 95% range after 1.7 s when whole piles are drawn again')
groups = [('all', np.ones(len(states), bool)), ('near, all', moment != 'from rest'), *[(m, moment == m) for m in sorted(set(moment))], *[(f'{c}, near', (command == c) & (moment != 'from rest')) for c in sorted(set(command))]]
for title, mask in groups:
    line, last = [], {}
    for name in names:
        x = compare(list(states[mask]), plans[name][mask], wanted[mask], piles=list(piles[mask]))
        last[name] = x['by_pile']
        v = np.array(list(x['by_pile'].values()))
        r = np.median(v[rng.integers(len(v), size=(4000, len(v)))], 1) if len(v) else np.array([np.nan])
        line.append(f"{name} {'/'.join('-' if s is None else f'{s:.2f}' for s in x['separation'])} [{np.percentile(r, 2.5):.2f} to {np.percentile(r, 97.5):.2f}] own nearest {x['own_target_nearest'] or 0:.2f}")
    both = [p for p in last[names[0]] if p in last[names[-1]]]
    print(f"{title:22} {mask.sum():4} plans, {len(both):2} piles | " + ' | '.join(line))

# ------------------------------------------------ where the error on ordinary grasps comes from
windows = json.loads((out / 'windows.json').read_text())
rows = []
for i, w in enumerate(windows):
    if w['command'] not in ('grasp', 'place'):
        continue
    t = load_trajectory(ROOT / 'data/trajectories' / w['trajectory'])
    phases = t['tick_phase']
    close = int(np.flatnonzero(phases == 'close')[0])
    centre, turned = robot.hand(t['tick_joint_positions_rad'][close]), robot.frames(t['tick_joint_positions_rad'][close])[4][1]
    path = np.array([robot.hand(q) for q in t['tick_joint_positions_rad'][:close + 1:10]])
    far = np.linalg.norm(path - centre, axis=1) * 1e3
    speed = np.linalg.norm(np.gradient(path, .02, axis=0), axis=1) * 1e3
    around = np.flatnonzero((far > 30) & (far < 80))
    descend = np.flatnonzero(phases == 'descend')
    stop = int(descend[0]) if len(descend) else int(around[speed[around].argmin()] * 10) if len(around) else None  # The hand stands above the piece when it begins to go down.
    carried, let_go = (int(np.flatnonzero(phases == p)[0]) if (phases == p).any() else 10 ** 9 for p in ('transport', 'place'))
    now = float(far[min(w['tick'] // 10, len(far) - 1)])
    phase = str(phases[min(w['tick'], len(phases) - 1)])
    row = dict(command=w['command'], recording=w['recording'], pile=w['recording'].split('-')[0], tick=w['tick'], phase=phase, pieces=w['pieces'], hand_to_closing_point_mm=round(now, 1), close_tick=close, stop_tick=stop, slowest_mm_s=round(float(speed[around].min()), 1) if len(around) else None)
    row['part'] = ('from rest' if w['tick'] * .002 <= .7 else 'before the stop' if stop is not None and w['tick'] < stop - 50 else 'stop and way down' if w['tick'] < close else 'close and lift' if w['tick'] < carried else 'carry' if w['tick'] < let_go else 'set down and after')

    def look(chunk):
        joints = np.clip(decode_joints(np.asarray(chunk, float), t.joint_limits), np.asarray(t.joint_limits)[:, 0], np.asarray(t.joint_limits)[:, 1])
        frames = [robot.frames(q)[4] for q in joints]
        place = np.array([p + r @ robot.site_offset for p, r in frames])
        turn = np.array([np.degrees(np.arccos(np.clip((np.trace(turned.T @ r) - 1) / 2, -1, 1))) for _, r in frames])
        return place, turn
    aim, aim_turn = look(found[names[0]]['windows_wanted'][i])
    row_stop = None if stop is None else round((stop - w['tick']) * .002 * 30)
    inside = row_stop is not None and 2 <= row_stop <= 47
    if inside:
        row['at_stop_recording'] = dict(speed_mm_s=float(np.linalg.norm(aim[row_stop + 2] - aim[row_stop - 2]) * 1e3 / (4 / 30)), height_mm=float((aim[row_stop] - centre)[2] * 1e3), turn_deg=float(aim_turn[row_stop]))
    for name in names:
        draws = found[name]['windows_plans'][:, i]
        error = np.abs(draws - found[name]['windows_wanted'][i])[..., :5].mean((0, 2))
        looked = [look(c) for c in draws]
        row[name] = dict(loss=float(found[name]['windows_loss'][:, i].mean()), arm_deg=float(error.mean()), arm_deg_by_time=[round(float(x), 3) for x in (error[:10].mean(), error[10:25].mean(), error[25:].mean())],
                         hand_mm_at_rows=[round(float(np.mean([np.linalg.norm(p[r] - aim[r]) for p, _ in looked]) * 1e3), 1) for r in ROWS])
        if inside:
            row[name]['at_stop'] = dict(speed_mm_s=float(np.mean([np.linalg.norm(p[row_stop + 2] - p[row_stop - 2]) for p, _ in looked]) * 1e3 / (4 / 30)), height_mm=float(np.mean([(p[row_stop] - centre)[2] for p, _ in looked]) * 1e3), turn_deg=float(np.mean([a[row_stop] for _, a in looked])))
    rows.append(row)
(out / 'grasp_windows.json').write_text(json.dumps(rows, indent=1))
every, old, new = rows, names[0], names[-1]
for of in ('grasp', 'place'):
    rows = [r for r in every if r['command'] == of]
    print(f'\nORDINARY {of.upper()}S, {len(rows)} windows: mean over piles, {old}, {new}, and the difference with its 95% range')
    for part in ('all', 'from rest', 'before the stop', 'stop and way down', 'close and lift', 'carry', 'set down and after'):
        own = [r for r in rows if part in ('all', r['part'])]
        if not own:
            continue
        p = [r['pile'] for r in own]
        print(f'{part} ({len(own)} windows)')
        for label, get in (('loss', lambda r, n: r[n]['loss']), ('arm, degrees', lambda r, n: r[n]['arm_deg']), *[(f'  {s}', lambda r, n, k=k: r[n]['arm_deg_by_time'][k]) for k, s in enumerate(('0-0.3 s', '0.3-0.8 s', '0.8-1.7 s'))], ('hand after 1.7 s, mm', lambda r, n: r[n]['hand_mm_at_rows'][2])):
            print(f"   {label:22} {over_piles([get(r, old) for r in own], p).split('[')[0]} {over_piles([get(r, new) for r in own], p).split('[')[0]} {over_piles([get(r, new) - get(r, old) for r in own], p)}")
    own = [r for r in rows if 'at_stop_recording' in r]
    print(f'\nWHERE THE RECORDED {of.upper()}S STOP ABOVE THE PIECE, {len(own)} plans that reach it')
    for key in ('speed_mm_s', 'height_mm', 'turn_deg'):
        p = [r['pile'] for r in own]
        print(f"   {key:12} recording {np.mean([r['at_stop_recording'][key] for r in own]):7.1f} | " + ' | '.join(f"{n} {np.mean([r[n]['at_stop'][key] for r in own]):7.1f}" for n in names) + f" | {new} minus {old} {over_piles([r[new]['at_stop'][key] - r[old]['at_stop'][key] for r in own], p)}")
