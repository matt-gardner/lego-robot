"""s19 probe: harvested scene target trajectory on the wheel in PYTHONPATH, plus Rapier
(Simplified and Coulomb) displacement for the same frozen extraction.
usage: s19_probe.py [SEED_TAG TARGET TICKS]"""
import sys, json, os, subprocess
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract
import oracles

tag = sys.argv[1] if len(sys.argv) > 1 else 's19'
tgt = int(sys.argv[2]) if len(sys.argv) > 2 else 99
ticks = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
spec = [s for s in json.load(open(os.path.join(FT, 'harvested.json'))) if tag in s['state'] and s['target'] == tgt][0]
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [tgt], frozen=spec['frozen'], dynamic=spec['dynamic'])
i = ids[tgt]
dyn = {b: ids[b] for b in spec['dynamic'] if b in ids}
w = sc.build()
P0 = np.asarray(w.poses())
print('legophys', 'tick  target_disp_mm  rot_deg  partners_disp_mm')
for t in range(1, ticks + 1):
    w.step(1)
    if t in (1, 5, 10, 25, 50, 100, 200, 400, 700, 1000) or t == ticks:
        P = np.asarray(w.poses())
        d = np.linalg.norm(P[i, :3] - P0[i, :3]) * 1e3
        q0, q = P0[i, 3:], P[i, 3:]
        ang = np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q0, q))))))
        pd = {b: round(float(np.linalg.norm(P[j, :3] - P0[j, :3]) * 1e3), 3) for b, j in dyn.items()}
        print(f'  {t:5d} {d:9.4f} {ang:8.3f} {pd}')
for fm, extra in (('simplified', {}), ('coulomb', {'friction_model': 'coulomb'}),
                  ('coulomb+1substep', {'friction_model': 'coulomb', 'solver_iterations': 1}),
                  ('simplified+1substep', {'solver_iterations': 1})):
    fr = oracles.rapier_run(sc, ticks, record_every=50, extra=extra)
    R = np.array([[b[:3] for b in f['bodies']] for f in fr])
    print('rapier', fm, 'target max disp mm', round(float(np.linalg.norm(R[:, i] - R[0, i], axis=1).max() * 1e3), 4))
