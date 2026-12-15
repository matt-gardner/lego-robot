"""s225 wedge formation: restore a regen068 snapshot on its own build (41584d2), step tick by tick,
trace 1126pt0 vs 6881a leaf-pair rows (min gap per leaf pair, eligibility, normal) and 1126pt0 speed.
usage: s225_form.py TICK [N=600]"""
import json, sys, collections
import numpy as np
import legophys

D = '/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/regen068/s225'
t0 = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
w = legophys.World.restore(open(f'{D}/tick{t0}.snapshot', 'rb').read())
names = [p['name'].split('#')[0] for p in w.body_mass_properties()]
a, b = names.index('6881a') + 1, names.index('1126pt0') + 1
print('6881a', a, '1126pt0', b, 'bodies', len(names))
prev = None
for k in range(N):
    w.step(1)
    V = np.array(w.velocities())[b - 1]
    rows = collections.defaultdict(list)
    for r in w.cached_pile_contact_geometry():
        if sorted(r['pair']) == sorted([a, b]):
            rows[tuple(r['subshapes'])].append((r['signed_gap_m'] * 1e3, r['solver_eligible'], r['normal_body1']))
    deep = min((min(x[0] for x in v), k2) for k2, v in rows.items()) if rows else (None, None)
    line = f'{t0 + k + 1} v {np.linalg.norm(V[:3]) * 1e3:7.1f} mm/s w {np.linalg.norm(V[3:]):6.2f} rows {sum(len(v) for v in rows.values()):3d} deepest {deep}'
    rib = rows.get((2, 36)) or rows.get((36, 2))
    if rib:
        g = min(x[0] for x in rib)
        line += f' | rib(2,36) {len(rib)} rows min {g:.3f} mm n {np.round(rib[0][2], 3).tolist()}'
    if rows and (prev is None or deep[0] is not None and deep[0] < -0.05 or rib):
        print(line, flush=True)
    prev = deep
    if deep[0] is not None and deep[0] < -1.3:
        print('wedged at', t0 + k + 1); break
