import json, numpy as np, follow_box as f
from scipy.spatial.transform import Rotation
from so101.live_dense_photo import PROFILES
rows = json.loads((f.H/'follow_more/rows.json').read_text()); by = {x['attempt']: x for x in f.lines()}; med = lambda v: f'{np.median(v):.2f} ({np.percentile(v, 25):.2f} to {np.percentile(v, 75):.2f})'; out = []
with np.load(PROFILES/'dense_arm_visual_v1.npz', allow_pickle=False) as rig: camera = json.loads(rig['meta'].item())['camera']
for r in rows:
    p = f.H/'follow_more'/f"{r['group']}-{r['attempt']}-{r['n']}.npz"
    if not p.exists(): continue
    x = by[r['attempt']]; t, g, m, d = f.attempt(x); z = np.load(p); last = f.encode_joints(d['applied_before_rad'][r['n']], t.joint_limits).astype(np.float32); lim = np.array(t.joint_limits); tip = {w: np.array([[g.hand(np.clip(q, lim[:, 0], lim[:, 1])) for q in f.decode_joints(f.decode_actions(c, last, f.norm), t.joint_limits)[[15, 49]]] for c in z[w]]) * 1e3 for w in z.files}
    hand = g.hand(m['joint_positions_rad'][r['frame']]) * 1e3; piece = m['body_poses_xyz_wxyz'][r['frame'], x['target'], :3] * 1e3; row = dict(r); gap = (piece - hand)[:2]; row['closes'] = [float(v) for v in ((tip['base'] - hand)[..., :2] @ gap).mean(0) / (gap @ gap)]; ahead, side = np.array(r['ahead']), np.array(r['side'])
    for w, (a, s) in f.SHIFTS.items():
        if w in tip: row[w] = [float(v) for v in ((tip[w] - tip['base'])[..., :2] @ (a * ahead + s * side)).mean(0) / 30]
    if 'picture' in tip: row['picture'] = float(np.linalg.norm((tip['picture'] - tip['base'])[:, 1, :2].mean(0)))
    # Where the other box says the piece is, for this arm: its direction from this camera, down to the table height of the other piece.
    link = m['arm_poses_xyz_wxyz'][r['frame'], camera['link']]; rot = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix(); org = (link[:3] + rot @ np.array(camera['pos'])) * 1e3; basis = rot @ np.array(camera['rot']) * [1., -1., -1.]
    o = by[r['other']]; od = f.attempt(o)[3]; om = f.attempt(o)[2]; b = od['entity_box'][r['other_n'], 0]; ray = basis @ np.array([b[0], b[1], b[5]]); height = om['body_poses_xyz_wxyz'][0, o['target'], 2] * 1e3; far = (height - org[2]) / ray[2]
    if far > 0:
        there = (org + far * ray)[:2]; s = there - piece[:2]
        if 20 < np.linalg.norm(s) < 400:
            row['moved_by'] = float(np.linalg.norm(s))
            for w in ('both', 'otherbox'): row[w] = float(((tip[w] - tip['base'])[:, 1, :2] @ s).mean() / (s @ s))
    row['both_mm'] = float(np.linalg.norm((tip['both'] - tip['base'])[:, 1, :2].mean(0))); out.append(row)
(f.H/'follow_more/result.json').write_text(json.dumps(out, indent=1))
for group in ('early', 'late', 'hover'):
    s = [r for r in out if r['group'] == group]; print(f'== {group}: {len(s)}; plan closes of the gap to the piece ({np.median([r["gap_mm"] for r in s]):.0f} mm) by row 16 {med([r["closes"][0] for r in s])}, row 50 {med([r["closes"][1] for r in s])}')
    if group == 'early':
        for w in f.SHIFTS: print(f'  {w:5} follows row 50 {med([r[w][1] for r in s])}; as a share of what the plan itself covers {med([r[w][1] / max(r["closes"][1], .05) for r in s])}')
        for n in (0, 1, 2): q = [r for r in s if r['n'] == n]; print('   decision', n, len(q), {w: round(float(np.median([r[w][1] for r in q])), 2) for w in f.SHIFTS}, 'closes', round(float(np.median([r['closes'][1] for r in q])), 2))
        print('  picture alone moves the plan by mm', med([r['picture'] for r in s]))
    q = [r for r in s if 'both' in r]; print(f'  other box and picture, {len(q)} usable, piece elsewhere by {np.median([r["moved_by"] for r in q]) if q else 0:.0f} mm: both {med([r["both"] for r in q]) if q else ""}, box alone {med([r["otherbox"] for r in q]) if q else ""}; both move the plan by {np.median([r["both_mm"] for r in s]):.1f} mm')
