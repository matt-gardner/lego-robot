# The picked decisions against the place where the recording's hand closes, instead of the piece's centre. Adds grip_* to picked.json.
import json, numpy as np, follow_box as f
rows = json.loads((f.OUT/'picked.json').read_text()); by = {x['attempt']: x for x in f.lines()}
for r in rows:
    t, g, m, d = f.attempt(by[r['attempt']]); ph = t['phase']; c = int(np.flatnonzero(ph == 'close')[0]); grip = g.hand(t['joint_positions_rad'][c]); hand = g.hand(m['joint_positions_rad'][r['frame']]); gap = (grip - hand) * 1e3
    r.update(grip_gap_mm=float(np.linalg.norm(gap[:2])), grip_ahead_mm=float(gap[:2] @ r['ahead']), grip_side_mm=float(gap[:2] @ r['side']), grip_down_mm=float(-gap[2]), grip_from_centre_mm=float(np.linalg.norm(grip[:2] - t['body_poses_xyz_wxyz'][c, by[r['attempt']]['target'], :2]) * 1e3))
(f.OUT/'picked.json').write_text(json.dumps(rows, indent=1))
for g in ('hover', 'late'):
    s = [r for r in rows if r['group'] == g]; print(g, {k: [round(float(v)) for v in np.percentile([r[k] for r in s], (10, 50, 90))] for k in ('gap_mm', 'grip_gap_mm', 'grip_ahead_mm', 'grip_side_mm', 'grip_down_mm', 'grip_from_centre_mm')}, 'grip gap 15 mm or more:', sum(r['grip_gap_mm'] >= 15 for r in s))
