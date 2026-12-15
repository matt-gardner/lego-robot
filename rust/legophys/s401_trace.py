"""s401_mid_cut trace: target (24299p01) displacement/speed/spin per 50 ticks, legophys (wheel on
PYTHONPATH) vs Lego-scale Rapier, plus the target's contact rows (current_contacts) at chosen ticks.
usage: s401_trace.py [TICKS=1000]"""
import json, os, sys
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
import oracles
from frozen import load_state, extract

T = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
spec = json.load(open(os.path.join(FT, 'states', 's401_mid_cut.json')))
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [spec['target']], frozen=spec['frozen'], dynamic=spec['dynamic'], keep_velocity=True)
i = ids[spec['target']]
dyn = {b: ids[b] for b in spec['dynamic']}
w = sc.build()
w.set_velocities(sc.velocities)
fr = oracles.rapier_run(sc, T, record_every=50, velocities=sc.velocities)
R = np.array([f['bodies'][i] for f in fr])
P0 = np.array(w.poses())[i, :3]
print('target', i, 'dynamic', dyn, 'v0', np.round(sc.velocities[i], 5).tolist())
print(' tick |  L disp mm  L v mm/s  L w rad/s |  R disp mm  R v mm/s  R w rad/s')
cc0 = None
for t in range(0, T + 1, 50):
    if t:
        w.step(50)
    P = np.array(w.poses())[i, :3]
    V = np.array(w.velocities())[i]
    k = t // 50
    r = R[min(k, len(R) - 1)]
    print(f'{t:5d} | {np.linalg.norm(P - P0) * 1e3:10.4f} {np.linalg.norm(V[:3]) * 1e3:9.4f} {np.linalg.norm(V[3:]):10.5f} | '
          f'{np.linalg.norm(r[:3] - R[0][:3]) * 1e3:10.4f} {np.linalg.norm(r[7:10]) * 1e3:9.4f} {np.linalg.norm(r[10:13]):10.5f}')
    if t in (0, 100, 400):
        cs = w.current_contacts()
        mine = [c for c in cs if isinstance(c, dict) and (i + 1) in c.get('pair', [])] if cs and isinstance(cs[0], dict) else cs
        print('   contacts sample:', json.dumps(mine[:12] if isinstance(mine, list) else mine)[:1500])
