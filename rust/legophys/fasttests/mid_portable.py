import sys, json, os, subprocess
sys.path.insert(0, '/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests')
T = '/mnt/dockyard/lego-robot-data/outputs/pile-triage-v11-001'
S = '/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/harvest/states'
mode = sys.argv[1]
rows = [json.loads(l) for l in open('/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage/v11-mid.jsonl')]
rows = [r for r in rows if r['class'].startswith('SOLVER')]
if mode == 'export':  # run with 0.6.7 native
    import legophys
    for r in rows:
        d = os.path.join(T, r['seed'])
        w = legophys.World.restore(open(os.path.join(d, 'tick12000.snapshot'), 'rb').read())
        man = json.load(open(os.path.join(d, 'run', 'manifest.json')))
        names = [p['name'].split('#')[0] for p in w.body_mass_properties()]
        bodies = [{'id': i + 1, 'name': n, 'manifest_path': man['parts'][n]['manifest'], 'pose_xyz_wxyz': list(p), 'vel': list(v)}
                  for i, (n, p, v) in enumerate(zip(names, w.poses(), w.velocities()))]
        json.dump({'schema': 'fasttests-pile-state-v1', 'source': d, 'tick': 12000, 'bodies': bodies},
                  open(os.path.join(S, f"mid12000_{r['seed']}.json"), 'w'))
        print('exported', r['seed'])
else:  # run with set_velocities wheel: cold rebuild poses+vel, motion in 2nd second
    import numpy as np
    from lp_scene import Scene
    for r in rows:
        st = json.load(open(os.path.join(S, f"mid12000_{r['seed']}.json")))
        sc = Scene()
        for b in st['bodies']:
            p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
        w = sc.build(); w.set_velocities([b['vel'] for b in st['bodies']])
        i = r['body'] - 1
        for k in range(40):
            w.step(25)
            if k == 19: p0 = np.array(w.poses())[i, :3]; m = 0
            if k >= 20: m = max(m, np.linalg.norm(np.array(w.poses())[i, :3] - p0))
        print(r['seed'], r['name'], 'warm L', round(r['L'], 3), 'cold+vel L', round(m * 1e3, 3), 'R', round(r['R'], 3), flush=True)
