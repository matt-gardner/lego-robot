"""READ-ONLY friction probe on an explicit same-build snapshot.
usage: friction_probe_snap.py PILE_DIR SNAPSHOT NATIVE_SHA BODY TICKS EVERY"""
import json, math, sys, hashlib
from pathlib import Path
import numpy as np
import legophys as l
d = Path(sys.argv[1]); snap = Path(sys.argv[2]); want = sys.argv[3]; b = int(sys.argv[4]); ticks = int(sys.argv[5]); every = int(sys.argv[6])
got = hashlib.sha256(Path(l._native.__file__).read_bytes()).hexdigest()
assert got == want, f'native {got} != snapshot build {want}'
pile = json.loads((d / 'pile.json').read_text()); pieces = d.parent / 'pieces'
w = l.World.from_catalog_part((pieces / f"{pile['plan'][0]['part_id']}.json").read_text(), xyz=[0, 0, .1], wxyz=[1, 0, 0, 0])
w.reset(snap.read_bytes())
fr = [1.0] + [json.loads((pieces / f"{r['part_id']}.json").read_text())['material']['friction'] for r in pile['plan']]
def rot(q):
    a, b_, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b_*c-a*e), 2*(b_*e+a*c)], [2*(b_*c+a*e), 1-2*(b_*b_+e*e), 2*(c*e-a*b_)], [2*(b_*e-a*c), 2*(c*e+a*b_), 1-2*(b_*b_+c*c)]])
print('start tick', w.tick, 'time', w.time)
for k in range(ticks):
    w.step(1)
    if k % every:
        continue
    P = w.poses(); v = w.velocities()[b - 1]
    out = []; F = np.zeros(3)
    for r in w.cached_pile_contact_geometry():
        if b not in r['pair'] or not r['solver_eligible']:
            continue
        a = r['pair'][0]
        n = (rot(P[a - 1][3:]) if a else np.eye(3)) @ np.array(r['normal_body1'])
        J = np.array(r['solver_impulse_world_ns']); jn = float(J @ n); jt = float(np.linalg.norm(J - jn * n))
        mu = max(fr[r['pair'][0]], fr[r['pair'][1]])
        other = r['pair'][0] if r['pair'][1] == b else r['pair'][1]
        out.append((other, round(jn * 1e6, 3), round(jt / (mu * jn), 3) if jn > 1e-12 else None,
                    round(math.degrees(math.acos(min(1., abs(n[2])))), 1), mu))
    util = [o[2] for o in out if o[2] is not None]
    byo = {}
    for o in out: byo.setdefault(o[0], []).append(o)
    summ = {k_: (len(v_), round(sum(x[1] for x in v_), 2), sum((x[2] or 0) > .99 for x in v_), sorted({x[3] for x in v_})[:3]) for k_, v_ in byo.items()}
    print(w.tick, 'v_mm_s', [round(x * 1e3, 3) for x in v[:3]], 'w', [round(x, 4) for x in v[3:]], 'rows', len(out),
          'at_cone', sum(u > .99 for u in util), 'per_partner(rows,sumJn_uNs,at_cone,tilts)', summ, flush=True)
