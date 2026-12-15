"""Mid-settle creep A/B (TRIAGE_v11 pass 3 population).
extract (0.6.7 on PYTHONPATH; same build as the snapshots): restore each seed's tick12000.snapshot,
  write poses, velocities and manifest paths to STATE_DIR/<seed>.json.
run (any build with World.set_velocities): rebuild each state cold with its velocities, step 2 s,
  worst-mover motion in the 2nd second (triage_mid.py metric), per seed.
usage: midsettle_ab.py extract ROOT STATE_DIR
       midsettle_ab.py run STATE_DIR OUT.jsonl      (SHARD=i/n)"""
import glob, json, os, sys, time
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import numpy as np
import legophys
from lp_scene import DT, Scene

mode = sys.argv[1]
if mode == 'extract':
    root, sd = sys.argv[2], sys.argv[3]
    os.makedirs(sd, exist_ok=True)
    for d in sorted(glob.glob(os.path.join(root, 'seed_*'))):
        snap = os.path.join(d, 'tick12000.snapshot')
        if not os.path.exists(snap):
            continue
        w = legophys.World.restore(open(snap, 'rb').read())
        man = json.load(open(os.path.join(d, 'run', 'manifest.json')))
        names = [p['name'].split('#')[0] for p in w.body_mass_properties()]
        paths = []
        for nm in names:
            p = man['parts'][nm]['manifest']
            paths.append(p if os.path.exists(p) else os.path.join(d, 'run', 'pieces', nm + '.json'))
        json.dump(dict(seed=os.path.basename(d), names=names, manifests=paths, poses=[list(p) for p in w.poses()],
                       velocities=[list(v) for v in w.velocities()]), open(os.path.join(sd, os.path.basename(d) + '.json'), 'w'))
        print('extracted', os.path.basename(d), len(names), flush=True)
else:
    sd, out = sys.argv[2], sys.argv[3]
    files = sorted(glob.glob(os.path.join(sd, 'seed_*.json')))
    if os.environ.get('SHARD'):
        a, b = map(int, os.environ['SHARD'].split('/'))
        files = files[a::b]
    with open(out, 'a') as f:
        for fn in files:
            st = json.load(open(fn))
            try:
                sc = Scene()
                for p, m in zip(st['poses'], st['manifests']):
                    sc.add(json.load(open(m)), p[:3], p[3:])
                w = sc.build()
                w.set_velocities(st['velocities'])
                n = int(2.0 / DT) // 25
                X = []; t0 = time.time()
                for _ in range(n):
                    w.step(25)
                    X.append(np.array(w.poses())[:, :3])
                X = np.array(X); h = n // 2
                mv = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
                i = int(np.argmax(mv))
                row = dict(seed=st['seed'], body=i + 1, name=st['names'][i], L=float(mv[i]), L_median=float(np.median(mv)),
                           n_moving=int((mv > 0.1).sum()), mv=[float(x) for x in mv], wall=time.time() - t0)
            except Exception as e:
                row = dict(seed=st['seed'], error=repr(e)[:300])
            f.write(json.dumps(row) + '\n'); f.flush()
