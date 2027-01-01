"""Beyond success: does the hand get to the piece it was told to take, and what then? Paired by start, ranges over piles. usage: reached.py OLD NEW [COMMAND]"""
import json, os, sys
from collections import defaultdict
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory
R = Path(os.environ['LEGO_ROOT']) / 'data/trajectories'; names, only = sys.argv[1:3], sys.argv[3] if len(sys.argv) > 3 else 'grasp'


def look(n):
    out = {}
    for l in map(json.loads, open(f'validation/{n}/attempts.jsonl')):
        if l['command'] != only: continue
        t = load_trajectory(R / l['trajectory']); g = robot_of(t); m = np.load(f"validation/{n}/motion/{l['attempt']}.npz"); i, dt = l['target'], .002
        f = int(np.searchsorted(m['time_s'], l['outcome']['late_start']['time_s'])); b = m['body_poses_xyz_wxyz'][:, :, :3]; h = np.array([g.hand(x) for x in m['joint_positions_rad'][f:]])
        ticks = np.rint(m['time_s'][f:] / dt).astype(int); jaw = np.degrees(m['requested_joint_targets_rad'][:, 5]); jaw = jaw[np.minimum(ticks, len(jaw) - 1)]; d = np.linalg.norm(h[:, None] - b[f:], axis=2) * 1e3; mine = d[:, i]; at = mine < 25
        widest = np.maximum.accumulate(jaw); shut = widest - jaw > 6; p = l['outcome'].get('progress') or {}
        out[l['start']] = dict(kind=l['kind'].split(' ', 1)[1], pile=l['pile'], success=float(l['success']), nearest_mm=float(mine.min()), within_25_mm=float(at.any()), touched=float(p.get('touched_target_ticks', 0) > 0), closed_there=float((shut & at).any()), lifted_5_mm=float(p.get('most_lift_mm', 0) > 5),
                               right_one=float(d.min(0).argmin() == i), stood_open_s=float((at & ~shut).sum() / 30))
    return out


a, b = map(look, names); both = [s for s in a if s in b]; rng = np.random.default_rng(0); print(f'{only}: {len(both)} starts played by both')
for kind in ('from rest', 'near'):
    own = [s for s in both if a[s]['kind'] == kind]
    if not own: continue
    print(f'{kind}, {len(own)} starts')
    for k in ('success', 'touched', 'within_25_mm', 'right_one', 'closed_there', 'lifted_5_mm', 'nearest_mm', 'stood_open_s'):
        piles = defaultdict(list); [piles[a[s]['pile']].append(b[s][k] - a[s][k]) for s in own]; v = list(piles.values()); r = np.percentile([np.concatenate([v[j] for j in rng.integers(len(v), size=len(v))]).mean() for _ in range(4000)], (2.5, 97.5)); x, y = (np.array([z[s][k] for s in own]) for z in (a, b))
        print(f'   {k:13} {names[0]} {np.median(x) if k[-2:] in ("mm", "_s") and k not in ("within_25_mm", "lifted_5_mm") else x.sum():6.1f} | {names[1]} {np.median(y) if k[-2:] in ("mm", "_s") and k not in ("within_25_mm", "lifted_5_mm") else y.sum():6.1f} | mean change {np.concatenate(v).mean():+.2f} [{r[0]:+.2f} to {r[1]:+.2f}] over {len(v)} piles')
st = {x['name']: x for x in json.loads(Path('wide-starts.json').read_text())}; pairs = defaultdict(list); [pairs[st[s]['state']].append(s) for s in both if st[s]['pair']]; pairs = [p for p in pairs.values() if len(p) == 2]
if pairs:
    for n, z in zip(names, (a, b)): print(f"two targets of one state, {len(pairs)} pairs: {n}: the hand gets within 25 mm of the told one in both {sum(all(z[s]['within_25_mm'] for s in p) for p in pairs)}, in one {sum(sum(z[s]['within_25_mm'] for s in p) == 1 for p in pairs)}, in none {sum(not any(z[s]['within_25_mm'] for s in p) for p in pairs)}")
