"""s401_mid_cut per-tick split of target motion into velocity*dt and non-velocity (position
projection) parts. usage: s401_split.py [TICKS=500]  (wheel with set_velocities on PYTHONPATH)"""
import json, os, sys
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract

T = int(sys.argv[1]) if len(sys.argv) > 1 else 500
spec = json.load(open(os.path.join(FT, 'states', 's401_mid_cut.json')))
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [spec['target']], frozen=spec['frozen'], dynamic=spec['dynamic'], keep_velocity=True)
i = ids[spec['target']]
w = sc.build()
w.set_velocities(sc.velocities)
dt = w.dt() if callable(getattr(w, 'dt', None)) else 0.002
P = np.array(w.poses())
tot_v = np.zeros(3); tot_p = np.zeros(3)
for t in range(1, T + 1):
    w.step(1)
    Q = np.array(w.poses()); V = np.array(w.velocities())
    d = Q[i, :3] - P[i, :3]
    vel = V[i, :3] * dt
    tot_v += vel; tot_p += d - vel
    if t <= 5 or t % 25 == 0 or np.linalg.norm(d) > 2e-6:
        if t <= 5 or t % 25 == 0 or t < 520:
            print(f'{t:4d} step_um {np.round(d * 1e6, 3).tolist()} v*dt_um {np.round(vel * 1e6, 3).tolist()} '
                  f'w {np.round(V[i, 3:], 5).tolist()} | cum vel {np.linalg.norm(tot_v) * 1e3:.4f} mm, cum non-vel {np.linalg.norm(tot_p) * 1e3:.4f} mm')
    P = Q
