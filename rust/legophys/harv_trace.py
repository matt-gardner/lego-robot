"""Harvested-scene target trace (scenes.py harvested extraction): displacement, speed, spin every 25 ticks
over 2 s, plus Rapier for the same extraction. usage: harv_trace.py STATE_SUBSTR TARGET"""
import json, os, sys
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
import numpy as np
import oracles
from frozen import load_state, extract
tag, tgt = sys.argv[1], int(sys.argv[2])
spec = [s for s in json.load(open(os.path.join(FT, 'harvested.json'))) if tag in s['state'] and s['target'] == tgt][0]
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [tgt], frozen=spec['frozen'], dynamic=spec['dynamic'])
i = ids[tgt]
w = sc.build()
P0 = np.array(w.poses())[i, :3]
fr = oracles.rapier_run(sc, 1000, record_every=25)
R = np.array([f['bodies'][i] for f in fr])
print('tick |  L disp  L v mm/s  L w |  R disp  R v  R w')
for k in range(0, 41):
    if k:
        w.step(25)
    P = np.array(w.poses())[i]; V = np.array(w.velocities())[i]
    r = R[min(k, len(R) - 1)]
    print(f'{k * 25:5d} | {np.linalg.norm(P[:3] - P0) * 1e3:7.3f} {np.linalg.norm(V[:3]) * 1e3:8.2f} {np.linalg.norm(V[3:]):6.3f} | '
          f'{np.linalg.norm(r[:3] - R[0][:3]) * 1e3:7.3f} {np.linalg.norm(r[7:10]) * 1e3:7.2f} {np.linalg.norm(r[10:13]):6.3f}')
