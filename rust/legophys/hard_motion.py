"""Hard motion check (coordinator, 0.6.6): after the last spawn, any body faster than
1 m/s or 100 rad/s is a hard failure. Post-hoc over the generator's own 30 Hz
recording (generation-poses.npz) plus final_velocities in pile.json.

Frame speeds are averages over 1/30 s, so they underestimate a one-tick spike;
an ejection (displacement >> 33 mm or rotation >> 3.3 rad per frame) is still
caught. A spike fully reversed within one frame would be missed; this is stated
in every report.
usage: hard_motion.py RUN_DIR [RUN_DIR...]   (dirs of live_piles.py, seedNN/)"""
import json, sys
from pathlib import Path
import numpy as np
LIN, ANG = 1.0, 100.0
# Window starts when the generator's final settle phase starts: last spawn + its batch
# settle (generator BATCH_SETTLE_S = 0.6 s). Without it the last-spawned part's legitimate
# tumble off a stack edge is flagged (F4e s15: 2408p02 falls 16 cm at 1.1 m/s, t=13.8-14.07).
GRACE_S = 0.6

def qangle(q1, q2):  # wxyz
    d = np.abs(np.sum(q1 * q2, axis=-1)).clip(0, 1)
    return 2 * np.arccos(d)

def check_attempt(d):
    pj = json.loads((d / 'pile.json').read_text())
    z = np.load(d / 'generation-poses.npz')
    P, T = z['poses_xyzwxyz'], z['time_s']
    t_last = max(p['spawn_time_s'] for p in pj['plan']) + GRACE_S
    i0 = int(np.searchsorted(T, t_last, side='right'))
    worst = dict(lin=0., ang=0., body=None, t=None)
    for i in range(max(i0, 1), len(T)):
        if T[i - 1] < t_last:
            continue
        dt = T[i] - T[i - 1]
        if dt <= 0:
            continue
        a, b = P[i - 1], P[i]
        lin = np.linalg.norm(b[:, :3] - a[:, :3], axis=1) / dt
        ang = qangle(a[:, 3:], b[:, 3:]) / dt
        for k, (v, key) in enumerate(((lin, 'lin'), (ang, 'ang'))):
            j = int(np.nanargmax(v)) if np.isfinite(v).any() else 0
            if np.isfinite(v[j]) and v[j] > worst[key]:
                worst[key] = float(v[j])
                if (key == 'lin' and v[j] > LIN) or (key == 'ang' and v[j] > ANG) or worst['body'] is None:
                    worst['body'], worst['t'] = j, float(T[i])
    fv = np.asarray(pj.get('final_velocities') or [], float)
    if fv.size:
        worst['final_lin'] = float(np.linalg.norm(fv[:, :3], axis=1).max())
        worst['final_ang'] = float(np.linalg.norm(fv[:, 3:6], axis=1).max())
    worst['hard'] = bool(worst['lin'] > LIN or worst['ang'] > ANG or
                         worst.get('final_lin', 0) > LIN or worst.get('final_ang', 0) > ANG)
    if worst['body'] is not None:
        worst['part'] = pj['plan'][worst['body']]['part_id']
    return worst

def classify(seed_dir):
    rows = [json.loads(l) for l in (seed_dir / 'attempts.jsonl').read_text().splitlines()] if (seed_dir / 'attempts.jsonl').exists() else []
    row = rows[-1] if rows else {}
    c = row.get('checks') or {}
    out = dict(seed=row.get('seed'), passed=bool(row.get('passed')), error=bool(row.get('error')) or not row,
               nan=c.get('finite') is False, gt1mm=c.get('deepest_overlap_le_1mm') is False,
               lost=c.get('no_part_below_table') is False or c.get('on_table_region') is False,
               unsettled=c.get('settled') is False, overlap_mm=row.get('deepest_overlap_mm'))
    if row.get('pile'):
        m = check_attempt(seed_dir / row['pile'])
        out.update(motion=m, fast=m['hard'])
    else:
        out.update(motion=None, fast=None)
    out['hard'] = bool(out['error'] or out['nan'] or out['gt1mm'] or out['lost'] or out['fast'])
    out['pass_strict'] = out['passed'] and not out['hard']
    return out

if __name__ == '__main__':
    # args: RUN_DIR (contains seedNN/) or PREFIX* (e.g. live40-f4e/b065sup-) ; results printed,
    # JSON written to ./hard_motion_<name>.json (never into another worker's dir)
    for arg in sys.argv[1:]:
        if arg.endswith('-'):
            p = Path(arg); seeds = sorted((d for d in p.parent.glob(p.name + '*') if d.is_dir()),
                                          key=lambda d: int(d.name[len(p.name):]))
            name = p.parent.name + '_' + p.name.rstrip('-')
        else:
            run = Path(arg); seeds = sorted(run.glob('seed*')); name = run.name
        res = [classify(s) for s in seeds]
        Path(f'hard_motion_{name}.json').write_text(json.dumps(res, indent=1) + '\n')
        run = Path(name)
        n = len(res); f = lambda k: sum(bool(r[k]) for r in res)
        print(f"{run.name}: n={n} pass={f('passed')} pass_strict={f('pass_strict')} hard={f('hard')} "
              f"[error={f('error')} nan={f('nan')} >1mm={f('gt1mm')} lost/ejected={f('lost')} fast(>1m/s|>100rad/s)={f('fast')}] unsettled={f('unsettled')}")
        for r in res:
            if r['hard']:
                m = r['motion'] or {}
                print(f"  seed {r['seed']}: err={r['error']} nan={r['nan']} >1mm={r['gt1mm']}({r['overlap_mm']}) lost={r['lost']} "
                      f"fast={r['fast']} lin={m.get('lin')} ang={m.get('ang')} part={m.get('part')} t={m.get('t')}")
