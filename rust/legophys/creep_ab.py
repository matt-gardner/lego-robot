"""Creep A/B on the triage population (failed + post-accept movers, v11): cold rebuild from
final poses with zero velocities (identical start on every build), S seconds, worst-mover
and pile-wide displacement. usage: creep_ab.py OUT.jsonl [S=2.0] [limit]  (wheel on PYTHONPATH)
SHARD=i/n env to split."""
import json, os, sys, time
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import numpy as np
import legophys
import harvest, triage
from lp_scene import DT, Scene

out = sys.argv[1]
S = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
root, pop = triage.population('v11')
pop = pop[:lim]
if os.environ.get('SHARD'):
    i, n = map(int, os.environ['SHARD'].split('/'))
    pop = pop[i::n]
done = {json.loads(l)['pile'] for l in open(out)} if os.path.exists(out) else set()
with open(out, 'a') as f:
    for c in pop:
        if c['pile'] in done:
            continue
        pj = os.path.join(root, c['pile'], 'pile.json')
        sp = os.path.join(triage.SDIR, 'triage_' + c['pile'].replace('/', '__') + '.json')
        try:
            if not os.path.exists(sp):
                harvest.state_from_pile(pj, sp)
            st = json.load(open(sp))
            sc = Scene()
            for b in st['bodies']:
                p = b['pose_xyz_wxyz']
                sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
            w = sc.build()
            P0 = np.array(w.poses())[:, :3]
            mx = np.zeros(len(P0)); vmax = 0.0; t0 = time.time()
            n = int(S / DT) // 25
            P1 = None; mx2 = np.zeros(len(P0))
            for k in range(n):
                w.step(25)
                P = np.array(w.poses())[:, :3]
                mx = np.maximum(mx, np.linalg.norm(P - P0, axis=1))
                if k + 1 == n // 2:
                    P1 = P
                elif P1 is not None:
                    mx2 = np.maximum(mx2, np.linalg.norm(P - P1, axis=1))
                vmax = max(vmax, float(np.linalg.norm(np.array(w.velocities())[:, :3], axis=1).max()))
            idx = c['body'] - 1
            row = dict(pile=c['pile'], source=c['source'], body=c['body'], L=float(mx[idx] * 1e3),
                       L2=float(mx2[idx] * 1e3), max2_mm=float(mx2.max() * 1e3), median2_mm=float(np.median(mx2) * 1e3),
                       movers2_0p1=int((mx2 > 1e-4).sum()),
                       max_mm=float(mx.max() * 1e3), median_mm=float(np.median(mx) * 1e3),
                       movers_0p1=int((mx > 1e-4).sum()), vmax=vmax, wall=time.time() - t0, n=len(P0))
        except Exception as e:
            row = dict(pile=c['pile'], error=repr(e)[:300])
        f.write(json.dumps(row) + '\n'); f.flush()
