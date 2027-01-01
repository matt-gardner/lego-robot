"""Evaluation of follow_box.py: how far the planned fingertip follows the shifted box. Criteria were fixed before any result was seen."""
import json, numpy as np, follow_box as f
rows = json.loads((f.OUT/'picked.json').read_text()); by = {x['attempt']: x for x in f.lines()}; norm = f.norm; ROWS = (15, 49); table = []
for r in rows:
    path = f.OUT/f"{r['attempt']}-{r['n']}.npz"
    if not path.exists(): continue
    t, g, m, d = f.attempt(by[r['attempt']]); z = np.load(path); last = f.encode_joints(d['applied_before_rad'][r['n']], t.joint_limits).astype(np.float32); lim = np.array(t.joint_limits)
    tip = {w: np.array([[g.hand(np.clip(q, lim[:, 0], lim[:, 1])) for q in f.decode_joints(f.decode_actions(c, last, norm), t.joint_limits)[list(ROWS)]] for c in z[w]]) * 1e3 for w in f.WAYS}  # [seeds, 2, 3]
    ahead, side = np.array([*r['ahead'], 0]), np.array([*r['side'], 0]); row = dict(r); hand = g.hand(m['joint_positions_rad'][r['frame']]) * 1e3; grip = np.array([r['grip_ahead_mm'], r['grip_side_mm']])
    for w, (a, s) in f.SHIFTS.items():
        way = a * ahead + s * side; cross = np.array([-way[1], way[0], 0]); diff = tip[w] - tip['base']
        row[w] = [float(v) for v in (diff @ way).mean(0) / 30]; row[w + ' across'] = [float(v) for v in np.abs((diff @ cross).mean(0)) / 30]; row[w + ' down'] = [float(v) for v in -diff[..., 2].mean(0)]; row[w + ' seeds'] = float((diff @ way)[:, 1].std(ddof=1) / 30)
    for w in ('picture', 'still', 'moving'):
        diff = tip[w] - tip['base']; row[w] = [float(v) for v in np.linalg.norm(diff[..., :2].mean(0), axis=-1)]
    unit = grip / np.linalg.norm(grip); toward = unit[0] * ahead + unit[1] * side
    for w in ('base', 'still', 'moving', 'picture'): row[w + ' closes'] = [float(v) for v in ((tip[w] - hand) @ toward).mean(0) / r['grip_gap_mm']]
    row['base down'] = [float(v) for v in -(tip['base'] - hand)[..., 2].mean(0)]; row['spread'] = [float(v) for v in np.sqrt(np.var(tip['base'][..., :2], axis=0, ddof=1).sum(-1))]
    own = d['plan_rad'][r['n']]; row['sent closes'] = float((g.hand(own[49]) * 1e3 - hand) @ toward / r['grip_gap_mm']); table.append(row)
(f.OUT/'result.json').write_text(json.dumps(table, indent=1)); rng = np.random.default_rng(0)
def mid(values):
    v = np.array(values, float); b = np.median(v[rng.integers(len(v), size=(4000, len(v)))], 1); return f'{np.median(v):6.2f} (middle half {np.percentile(v, 25):.2f} to {np.percentile(v, 75):.2f}; 90% range of the median {np.percentile(b, 5):.2f} to {np.percentile(b, 95):.2f})'
for group in ('hover', 'late'):
    s = [r for r in table if r['group'] == group]
    if not s: continue
    print(f'\n== {group}: {len(s)} decisions from {len({r["attempt"] for r in s})} attempts')
    for w in f.SHIFTS: print(f'{w:6} follows: row 16 {mid([r[w][0] for r in s])}\n{"":15} row 50 {mid([r[w][1] for r in s])} | across {np.median([r[w + " across"][1] for r in s]):.2f} | seed spread {np.median([r[w + " seeds"] for r in s]):.2f}')
    for name, pair in (('out+near', ('out', 'near')), ('left+right', ('left', 'right')), ('all four', tuple(f.SHIFTS))): print(f'{name:10} row 50 {mid([np.mean([r[w][1] for w in pair]) for r in s])}; decisions at 70% or more {sum(np.mean([r[w][1] for w in pair]) >= .7 for r in s)}, at 30% or less {sum(np.mean([r[w][1] for w in pair]) <= .3 for r in s)}')
    for w in ('picture', 'still', 'moving'): print(f'{w:8} moves the plan sideways by mm: row 16 {np.median([r[w][0] for r in s]):.1f}, row 50 {mid([r[w][1] for r in s])}')
    big = [r for r in s if r['grip_gap_mm'] >= 15]
    for w in ('base', 'still', 'moving', 'picture'): print(f'{w:8} closes of the real gap ({len(big)} with 15 mm or more): row 16 {np.median([r[w + " closes"][0] for r in big]):.2f}, row 50 {mid([r[w + " closes"][1] for r in big])}')
    print('the plan really sent closes by row 50', mid([r['sent closes'] for r in big])); print('spread of the unchanged plan over seeds, mm:', [round(float(np.median([r['spread'][k] for r in s])), 1) for k in (0, 1)], '| down by row 50, mm', round(float(np.median([r['base down'][1] for r in s])), 1))
    if group == 'hover':
        for name, some in (('grip ahead (hand short)', [r for r in s if r['grip_ahead_mm'] >= 15]), ('low, under 25 mm above the grip', [r for r in s if r['grip_down_mm'] < 25]), ('high', [r for r in s if r['grip_down_mm'] >= 25])):
            if len(some) >= 5: print(f'  {name}, {len(some)}: out {np.median([r["out"][1] for r in some]):.2f}, near {np.median([r["near"][1] for r in some]):.2f}, left {np.median([r["left"][1] for r in some]):.2f}, right {np.median([r["right"][1] for r in some]):.2f}; closes {np.median([r["base closes"][1] for r in some]):.2f}')
