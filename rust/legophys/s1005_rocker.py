"""s1005 rocker: cold rebuild of the failed s1005 pile from its final poses, the 3005pt1 brick (index 22)
given its recorded final velocity; report its |w| envelope per 0.5 s over S seconds (wheel on PYTHONPATH).
usage: s1005_rocker.py PILE_DIR [S=4] [kick=1]"""
import json, sys, os
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import numpy as np
from lp_scene import Scene
d_ = sys.argv[1]
S = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
kick = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
d = json.load(open(os.path.join(d_, 'pile.json')))
pieces = os.path.join(d_, 'pieces') if os.path.isdir(os.path.join(d_, 'pieces')) else os.path.join(d_, '..', 'pieces')
sc = Scene()
for pl, p in zip(d['plan'], d['final_poses_xyzwxyz']):
    sc.add(json.load(open(os.path.join(pieces, pl['part_id'] + '.json'))), p[:3], p[3:])
if os.environ.get('RAPIER'):
    import oracles
    os.environ.setdefault('FASTTESTS_RAPIER', '/workspace/target-oracle/release/fasttests-oracle-rapier')
    vel = [None] * 30; vel[22] = [x * kick for x in d['final_velocities'][22]]
    fr = oracles.rapier_run(sc, int(S / 0.002), fixed=(), record_every=1, velocities=vel)
    w_ = [np.linalg.norm(f['bodies'][22][10:13]) for f in fr]
    print('rapier brick |w| peak per 0.5 s:', [round(max(w_[i:i + 250]), 3) for i in range(0, len(w_), 250)])
    P0 = np.array([b[:3] for b in fr[0]['bodies']]); P1 = np.array([b[:3] for b in fr[-1]['bodies']])
    mv = np.linalg.norm(P1 - P0, axis=1) * 1000
    print('rapier max body move mm %.3f (idx %d)' % (mv.max(), mv.argmax()))
    sys.exit()
w = sc.build()
v = np.zeros((30, 6)); v[22] = np.asarray(d['final_velocities'][22]) * kick
w.set_velocities(v.tolist())
n = int(S / 0.002); env = []; peak = 0.0; drift = 0.0
p0 = np.asarray(w.poses())
for t in range(n):
    w.step(1)
    vv = np.asarray(w.velocities())
    peak = max(peak, float(np.linalg.norm(vv[22, 3:])))
    if (t + 1) % 250 == 0:
        env.append(round(peak, 3)); peak = 0.0
p1 = np.asarray(w.poses())
mv = np.linalg.norm(p1[:, :3] - p0[:, :3], axis=1) * 1000
print('brick |w| peak per 0.5 s:', env)
print('max body move mm %.3f (idx %d)' % (mv.max(), mv.argmax()))
