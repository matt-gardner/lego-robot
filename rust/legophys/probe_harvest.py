"""Trace a harvested fast-suite pile scene: per tick, max speed of free bodies and
the fastest one, until it exceeds VMAX; then dump that body's rows.
usage: probe_harvest.py SEED [TICKS]"""
import sys, json, os
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract
seed = sys.argv[1]; T = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
spec = [s for s in json.load(open(os.path.join(FT, 'harvested.json'))) if f'failed_attempt_{seed}_' in s['state']][0]
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [spec['target']], frozen=spec['frozen'], dynamic=spec['dynamic'])
w = sc.build()
free = [spec['target']] + spec['dynamic']
inv = {ids[b] + 1: b for b in free}; inv[1] = 'env'; inv[0] = 'table'
print('target', spec['target'], spec['name'], 'dynamic', spec['dynamic'], 'scene ids', {b: ids[b] for b in free})
prev = 0.
for k in range(T):
    w.step(1)
    V = np.asarray(w.velocities())
    sp = {b: float(np.linalg.norm(V[ids[b]][:3])) for b in free}
    wmax = {b: float(np.linalg.norm(V[ids[b]][3:])) for b in free}
    b = max(sp, key=sp.get)
    if k < 5 or k % 50 == 0 or sp[b] > 3 * max(prev, 1e-3):
        print(w.tick, 'fastest', b, 'v_mm_s', round(sp[b] * 1e3, 3), 'w', round(wmax[b], 3))
    if sp[b] > 0.2:
        print('ONSET tick', w.tick, 'body', b, 'v_m_s', round(sp[b], 3), 'w', round(wmax[b], 2), 'all', {k: round(v, 4) for k, v in sp.items()})
        i = ids[b] + 1
        rows = [r for r in w.cached_pile_contact_geometry() if i in r['pair'] and r['solver_eligible']]
        for r in rows:
            o = r['pair'][0] if r['pair'][1] == i else r['pair'][1]
            print('   row other', inv.get(o, o), 'gap_um', round(r['signed_gap_m'] * 1e6, 2), 'J_uNs', [round(x * 1e6, 1) for x in r['solver_impulse_world_ns']])
        break
    prev = sp[b]
