"""s401_mid_cut: per-row solver impulses on the target (impulse ledger) for ticks around the first
free-fall tick, plus the net impulse on the target per tick. usage: s401_impulses.py [TICKS=30]"""
import json, os, sys
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract

T = int(sys.argv[1]) if len(sys.argv) > 1 else 30
spec = json.load(open(os.path.join(FT, 'states', 's401_mid_cut.json')))
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [spec['target']], frozen=spec['frozen'], dynamic=spec['dynamic'], keep_velocity=True)
i = ids[spec['target']]
w = sc.build()
w.set_velocities(sc.velocities)
w.configure_impulse_ledger(True)
wi = i + 1
first = True
for t in range(1, T + 1):
    w.step(1)
    V = np.array(w.velocities())[i]
    L = w.impulse_ledger(wi)
    pairs = L.get('pairs', []) if isinstance(L, dict) else []
    if first:
        print('ledger keys', list(L) if isinstance(L, dict) else type(L), 'row keys', list(pairs[0]) if pairs else None)
        first = False
    by = {}
    for r in pairs:
        o = r['b']['body_id'] if r['a']['body_id'] == wi else r['a']['body_id']
        sgn = 1 if r['b']['body_id'] == wi else -1  # impulse on target
        imp = np.array(r.get('impulse', r.get('normal_tangent', [0, 0, 0]))[:3], float) * sgn
        n = np.array(r.get('normal', [0, 0, 0]), float)
        e = by.setdefault(o, [0, np.zeros(3), 0.0])
        e[0] += 1; e[1] += imp; e[2] += float(n @ imp) * sgn
    tot = sum((e[1] for e in by.values()), np.zeros(3))
    tag = ' <-- FREE FALL' if V[2] * 0.002 < -20e-6 else ''
    print(f'{t:3d} vz {V[2] * 1e3:8.3f} mm/s  total imp on target {np.round(tot, 5).tolist()}{tag}')
    for o, (n, imp, nl) in sorted(by.items()):
        print(f'      other {o}: rows {n} imp {np.round(imp, 5).tolist()} normal-load {nl:.5f}')
