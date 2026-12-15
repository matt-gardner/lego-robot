"""READ-ONLY friction probe (same-build snapshot): for BODY, every row's normal
load Jn, tangential |Jt| and utilisation |Jt|/(mu*Jn) with mu = pair friction
(max of the two parts' manifest friction), plus body velocity, every 50 ticks.
usage: friction_probe.py PILE_DIR BODY TICKS"""
import json, math, sys, hashlib
from pathlib import Path
import numpy as np
import legophys as l
d = Path(sys.argv[1]); b = int(sys.argv[2]); pile = json.loads((d / 'pile.json').read_text())
assert pile['engine']['native_sha256'] == hashlib.sha256(next(Path(l.__file__).parent.glob('_native*.so')).read_bytes()).hexdigest()
pieces = d.parent / 'pieces'
w = l.World.from_catalog_part((pieces / f"{pile['plan'][0]['part_id']}.json").read_text(), xyz=[0, 0, .1], wxyz=[1, 0, 0, 0])
w.reset((d / 'world.snapshot').read_bytes())
fr = [1.0] + [json.loads((pieces / f"{r['part_id']}.json").read_text())['material']['friction'] for r in pile['plan']]
def rot(q):
    a, b_, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b_*c-a*e), 2*(b_*e+a*c)], [2*(b_*c+a*e), 1-2*(b_*b_+e*e), 2*(c*e-a*b_)], [2*(b_*e-a*c), 2*(c*e+a*b_), 1-2*(b_*b_+c*c)]])
for k in range(int(sys.argv[3])):
    w.step(1)
    if k % 50:
        continue
    P = w.poses(); v = w.velocities()[b - 1]
    out = []
    for r in w.cached_pile_contact_geometry():
        if b not in r['pair'] or not r['solver_eligible']:
            continue
        a = r['pair'][0]
        n = (rot(P[a - 1][3:]) if a else np.eye(3)) @ np.array(r['normal_body1'])
        J = np.array(r['solver_impulse_world_ns']); jn = float(J @ n); jt = float(np.linalg.norm(J - jn * n))
        mu = max(fr[r['pair'][0]], fr[r['pair'][1]])
        out.append((r['pair'][0] if r['pair'][1] == b else r['pair'][1], round(jn * 1e6, 3), round(jt / (mu * jn), 3) if jn > 1e-12 else None,
                    round(math.degrees(math.acos(min(1., abs(n[2])))), 1), mu))
    util = [o[2] for o in out if o[2] is not None]
    print(w.tick, 'v_mm_s', [round(x * 1e3, 3) for x in v[:3]], 'w', [round(x, 4) for x in v[3:]], 'rows', len(out), 'max_util', max(util) if util else None,
          'n_at_cone', sum(u > 0.99 for u in util), sorted(out, key=lambda x: -(x[2] or 0))[:6])
