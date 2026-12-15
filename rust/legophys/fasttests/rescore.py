import sys, json, glob, os
sys.path.insert(0, '/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests')
import numpy as np
import oracles
from frozen import extract, load_state
from lp_scene import DT
H = '/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/harvest'
out = open(f'{H}/rescore_lego_scale.jsonl', 'w')
for f in ['h2a', 'h2b', 'h065a', 'h065b', 'hpf', 'h067', 'hsf']:
    for l in open(f'{H}/{f}.jsonl'):
        r = json.loads(l)
        if 'error' in r or r['lego_mm'] < 0.5:
            continue
        st = load_state(os.path.join(H, 'states', os.path.basename(r['state'])))
        for b in st['bodies']:
            if not os.path.isabs(b['manifest_path']):
                b['manifest_path'] = os.path.realpath(os.path.join(os.path.dirname(H), b['manifest_path']))
        sc, ids, _ = extract(st, [r['target']], frozen=r['frozen'], dynamic=r['dynamic'])
        fr = oracles.rapier_run(sc, 1000, record_every=50)
        i = ids[r['target']]
        R = np.array([[b[:3] for b in fr_['bodies']] for fr_ in fr])
        r['rapier_lego_scale_mm'] = float(np.linalg.norm(R[:, i] - R[0, i], axis=1).max() * 1e3)
        r['run'] = f
        out.write(json.dumps(r) + '\n'); out.flush()
        print(f, os.path.basename(r['state'])[:48], r['target'], r['name'], round(r['lego_mm'], 3), 'old', round(r['rapier_mm'], 3), 'new', round(r['rapier_lego_scale_mm'], 3), flush=True)
