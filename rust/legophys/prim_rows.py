"""primitive after100: run to T0, then per tick print body BID speed and its loaded rows (wheel on PYTHONPATH).
usage: prim_rows.py BID T0 T1"""
import json, os, sys
import numpy as np
import legophys
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
bid, T0, T1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
root = os.path.abspath(os.path.join(FT, '..', '..', '..', 'outputs', 'solid_brick_v1', 'after-100'))
w = legophys.World.primitive_3001()
t = 0
for ev in json.load(open(os.path.join(root, 'drops.json')))['events']:
    target = round(500 * ev['simulation_time_s'])
    w.step(target - t); t = target
    w.add_event(json.dumps(ev['placements']))
w.step(T0 - t)
for t in range(T0, T1):
    w.step(1)
    v = np.asarray(w.velocities())[bid - 1]
    rows = []
    for r in w.cached_pile_contact_geometry():
        if bid in tuple(r['pair']):
            imp = float(np.linalg.norm(r['solver_impulse_world_ns'])) * 1e6
            if imp > 0.5 or (r['solver_eligible'] and r['signed_gap_m'] < 0):
                rows.append((tuple(r['pair']), tuple(r['subshapes']), np.round(r['normal_body1'], 3).tolist(), round(r['signed_gap_m'] * 1e6, 1), round(imp, 1)))
    print(t + 1, 'v %.2f mm/s w %.3f' % (np.linalg.norm(v[:3]) * 1e3, np.linalg.norm(v[3:])), rows[:8])
