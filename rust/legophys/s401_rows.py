"""s401_mid_cut: dump the target's contact rows (cached_pile_contact_geometry) on the tick before,
of and after each free-fall tick (target v*dt z < -20 um). usage: s401_rows.py [TICKS=450]"""
import json, os, sys
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract

T = int(sys.argv[1]) if len(sys.argv) > 1 else 450
spec = json.load(open(os.path.join(FT, 'states', 's401_mid_cut.json')))
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [spec['target']], frozen=spec['frozen'], dynamic=spec['dynamic'], keep_velocity=True)
i = ids[spec['target']]
w = sc.build()
w.set_velocities(sc.velocities)
wi = i + 1


def rows():
    out = []
    for r in w.cached_pile_contact_geometry():
        if wi in r['pair']:
            out.append((r['pair'][0] if r['pair'][1] == wi else r['pair'][1], round(r['signed_gap_m'] * 1e6, 2), r['solver_eligible'],
                        r.get('subshapes'), [round(x, 3) for x in r['normal_body1']]))
    return sorted(out, key=lambda x: (x[0], x[1]))


prev = rows(); shown = 0
for t in range(1, T + 1):
    w.step(1)
    V = np.array(w.velocities())[i]
    cur = rows()
    if V[2] * 0.002 < -20e-6 and shown < 3:
        shown += 1
        print(f'=== tick {t}: target vz {V[2] * 1e3:.2f} mm/s')
        print('  rows BEFORE this tick (used by its solve):', len(prev))
        for r in prev:
            print('   ', r)
        print('  rows AFTER:', len(cur))
        for r in cur:
            print('   ', r)
    prev = cur
