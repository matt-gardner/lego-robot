"""Second round of the box check. usage: follow_two.py rows | run k|w25 0|1 | show. Four seeds; the earlier spread over seeds was 2% of the shift.
Box and picture of another attempt with this arm's pose and history ('both') is, seen from the other attempt, an exchanged pose and history with its own box and picture. So it answers who decides: 0 = the pose, 1 = box and picture."""
import json, sys, numpy as np, follow_box as f
from pathlib import Path
O = f.H/'follow_two'; by = {x['attempt']: x for x in f.lines()}; SETS = {'i2': f.D/'outputs/original-entity-sft-256-i2/training', 'k': f.D/'outputs/original-entity-sft-256-k/training', 'w25': f.D/'outputs/grasp-rl-1/training/weights-25'}
def make():
    rng = np.random.default_rng(21); old = json.loads((f.H/'follow_more/rows.json').read_text()); used = {r['attempt'] for r in old if r['group'] == 'early'}; rows = [dict(r, group=('first', 'second', 'third')[r['n']]) for r in old if r['group'] == 'early' and not by[r['attempt']]['success']]
    fail = [x for x in by.values() if x['kind'] == 'whole' and not x['success'] and x['attempt'] not in used]
    for i in rng.permutation(len(fail))[:20]:
        r = f.facts(fail[i]); rows += [dict(r[2], group='third')] if len(r) > 2 else []
    for x in by.values():
        if x['kind'] == 'whole' and x['success']: rows += [dict(r, group='success ' + str(r['n'] + 1)) for r in f.facts(x)[:4]]
    hover = [r for r in json.loads((f.OUT/'picked.json').read_text()) if r['group'] == 'hover']; rows += [hover[i] for i in rng.permutation(len(hover))[:24]]
    for r in rows:
        pool = [q for q in rows if q['n'] == r['n'] and q['attempt'] != r['attempt']] if r['group'] != 'hover' else [q for q in rows if q['group'] == 'hover' and q['attempt'] != r['attempt']]; q = pool[int(rng.integers(len(pool)))]; r.update(other=q['attempt'], other_n=q['n'])
    O.mkdir(exist_ok=True); (O/'rows.json').write_text(json.dumps(rows, indent=1)); from collections import Counter; print(len(rows), Counter(r['group'] for r in rows))
def run(name, part):
    f.K = SETS[name]; rows = json.loads((O/'rows.json').read_text()); norm = json.loads((f.K/'metadata.json').read_text())['normalization']; assert norm == f.norm, 'other scaling'; policy = f.model()
    for i, r in enumerate(rows):
        p = O/f"{name}-{i:03}.npz"
        if part < 2 and i % 2 != part or part == 2 and r['group'] not in ('first', 'third', 'hover') or p.exists(): continue
        x = by[r['attempt']]; base = f.sample(f.attempt(x)[3], r['n']); od = f.attempt(by[r['other']])[3]; new = f.boxes(x, r, [(0, 0), *[(f.SHIFT * a, f.SHIFT * s) for a, s in f.SHIFTS.values()]]); assert np.abs(new[0] - base['entity_box'][0]).max() < 1e-6; v = dict(base=base)
        for w, b in zip(f.SHIFTS, new[1:]): c = base['entity_box'].copy(); c[0] = b; v[w] = dict(base, entity_box=c)
        v['otherbox'] = dict(base, entity_box=od['entity_box'][r['other_n']], entity_visibility=od['entity_visibility'][r['other_n']]); v['both'] = dict(v['otherbox'], images=od['images'][r['other_n']])
        np.savez(p, **dict(zip(v, f.plans(policy, list(v.values()), [300 * i + e for e in range(4)])))); f.say(name, i + 1, len(rows), f.split)
def show():
    from scipy.spatial.transform import Rotation
    from so101.live_dense_photo import PROFILES
    with np.load(PROFILES/'dense_arm_visual_v1.npz', allow_pickle=False) as rig: camera = json.loads(rig['meta'].item())['camera']
    rows = json.loads((O/'rows.json').read_text()); out = {}
    for name in SETS:
        for i, r in enumerate(rows):
            p = O/f"{name}-{i:03}.npz"
            if not p.exists(): continue
            x = by[r['attempt']]; t, g, m, d = f.attempt(x); z = np.load(p); last = f.encode_joints(d['applied_before_rad'][r['n']], t.joint_limits).astype(np.float32); lim = np.array(t.joint_limits)
            tip = {w: np.array([g.hand(np.clip(f.decode_joints(f.decode_actions(c, last, f.norm), t.joint_limits)[49], lim[:, 0], lim[:, 1])) for c in z[w]]).mean(0)[:2] * 1e3 for w in z.files}; piece = m['body_poses_xyz_wxyz'][r['frame'], x['target'], :3] * 1e3; hand = g.hand(m['joint_positions_rad'][r['frame']])[:2] * 1e3
            follow = [float((tip[w] - tip['base']) @ (a * np.array(r['ahead']) + s * np.array(r['side'])) / 30) for w, (a, s) in f.SHIFTS.items()]; row = dict(group=r['group'], attempt=r['attempt'], follow=float(np.mean(follow)), depth=float(np.mean(follow[:2])), side=float(np.mean(follow[2:])), miss=float(np.linalg.norm(tip['base'] - piece[:2])), gap=float(np.linalg.norm(piece[:2] - hand)))
            link = m['arm_poses_xyz_wxyz'][r['frame'], camera['link']]; rot = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix(); org = (link[:3] + rot @ np.array(camera['pos'])) * 1e3; basis = rot @ np.array(camera['rot']) * [1., -1., -1.]; o = by[r['other']]; om, od = f.attempt(o)[2:]; b = od['entity_box'][r['other_n'], 0]; ray = basis @ np.array([b[0], b[1], b[5]]); far = (om['body_poses_xyz_wxyz'][0, o['target'], 2] * 1e3 - org[2]) / ray[2]
            if far > 0:
                s = (org + far * ray)[:2] - piece[:2]
                if 20 < np.linalg.norm(s) < 400: row.update(by=float(np.linalg.norm(s)), both=float((tip['both'] - tip['base']) @ s / (s @ s)), otherbox=float((tip['otherbox'] - tip['base']) @ s / (s @ s)))
            out.setdefault((name, r['group']), {})[r['attempt'], r['n']] = row
    med = lambda v: f'{np.median(v):.2f} ({np.percentile(v, 25):.2f} to {np.percentile(v, 75):.2f})' if len(v) else '-'
    for group in ('first', 'second', 'third', 'hover', 'success 1', 'success 2', 'success 3', 'success 4'):
        for name in SETS:
            s = list(out.get((name, group), {}).values()); q = [r for r in s if 'both' in r]
            if s: print(f'{group:10} {name:4} n {len(s):2} follow {med([r["follow"] for r in s])} depth {np.median([r["depth"] for r in s]):.2f} side {np.median([r["side"] for r in s]):.2f} | other box ({len(q)}, {np.median([r["by"] for r in q]) if q else 0:.0f} mm) {med([r["otherbox"] for r in q])} with picture {med([r["both"] for r in q])} | gap {np.median([r["gap"] for r in s]):.0f}, plan ends {np.median([r["miss"] for r in s]):.0f} mm from the piece')
        for one, two in (('i2', 'k'), ('k', 'w25')):
            a, b = out.get((one, group), {}), out.get((two, group), {}); common = np.array([b[c]['follow'] - a[c]['follow'] for c in a if c in b])
            if len(common): draws = np.median(common[np.random.default_rng(0).integers(len(common), size=(4000, len(common)))], 1); print(f'{"":10} {two} minus {one}, same decisions: {med(common)}, 90% range of the median {np.percentile(draws, 5):.2f} to {np.percentile(draws, 95):.2f}')
if __name__ == '__main__': make() if sys.argv[1] == 'rows' else show() if sys.argv[1] == 'show' else run(sys.argv[2], int(sys.argv[3]))
