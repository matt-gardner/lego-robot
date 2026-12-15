"""s208: per-tick velocity of #6/#8 (indices 5,7) in Rapier vs legophys (current env), first N ticks.
usage: s208_trace.py [N]"""
import sys, json, os
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
os.environ.setdefault('FASTTESTS_RAPIER', '/workspace/target-oracle/release/fasttests-oracle-rapier')
import numpy as np
from frozen import load_state
from lp_scene import Scene
import oracles
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
st = load_state(f'{FT}/states/warm067_s208_t12000.json')
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
fr = oracles.rapier_run(sc, N, fixed=(), record_every=1)
w = sc.build()
P0 = np.asarray(w.poses())[:, :3]
R0 = np.array([b[:3] for b in fr[0]['bodies']])
print('tick | rapier #6 v,d | lego #6 v,d | rapier #8 v,d | lego #8 v,d   (mm/s, um)')
for k in range(1, N + 1):
    w.step(1)
    V = np.asarray(w.velocities()); P = np.asarray(w.poses())[:, :3]
    RB = np.array(fr[k]['bodies'])
    row = [k]
    for i in (5, 7):
        row += [round(float(np.linalg.norm(RB[i, 7:10])) * 1e3, 3), round(float(np.linalg.norm(RB[i, :3] - R0[i])) * 1e6, 2),
                round(float(np.linalg.norm(V[i, :3])) * 1e3, 3), round(float(np.linalg.norm(P[i] - P0[i])) * 1e6, 2)]
    print(*row, flush=True)
