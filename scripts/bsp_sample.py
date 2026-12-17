"""Measure the BSP polyhedral method on parts that failed prism/grid methods.
Usage: bsp_sample.py ROWS.jsonl N OUT.jsonl"""
import json, sys, signal, time, resource, collections
import numpy as np
from pathlib import Path
from so101 import rust_catalog_general as G

resource.setrlimit(resource.RLIMIT_AS, (1800 << 20, 1800 << 20))
SRC = G.Source(Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw'))
rows = [json.loads(l) for l in open(sys.argv[1])]
fails = [r for r in rows if r['status'] in ('needs_curved_body', 'deviates')]
rng = np.random.default_rng(0)
pick = [fails[i] for i in rng.choice(len(fails), min(int(sys.argv[2]), len(fails)), replace=False)]


def alarm(*_):
    raise TimeoutError
signal.signal(signal.SIGALRM, alarm)
c = collections.Counter()
with open(sys.argv[3], 'w') as fh:
    for r in pick:
        pid = r['part_id']; t0 = time.time(); out = {'part_id': pid, 'description': r.get('description')}
        signal.alarm(60)
        try:
            t, p, _ = SRC.flatten_with_cylinders(pid)
            b = G.bsp_bodies(t, min_vol=0) if len(t) else []
            if b is None:
                out['result'] = 'too_complex'
            else:
                m = G.merge_convex(b)
                f, _, _ = SRC.flatten(pid, intercept=False)
                fd = G.fidelity(m+p, f)
                ok = fd['source_to_shapes_max_mm'] < .35 and fd['shapes_to_source_max_mm'] < .35
                vols = [G.ConvexHull(np.array(s['vertices_m'])).volume for s in m] if m else [1]
                out.update(result='exact' if ok else 'deviates', pieces=len(m), natives=len(p),
                           min_piece_mm3=float(min(vols)*1e9), dev=[fd['source_to_shapes_max_mm'], fd['shapes_to_source_max_mm']])
        except Exception as e:
            out['result'] = type(e).__name__
        finally:
            signal.alarm(0)
        out['s'] = round(time.time()-t0, 1)
        key = out['result'] if out['result'] != 'exact' else ('exact<=16' if out['pieces'] <= 16 else 'exact>16')
        c[key] += 1
        fh.write(json.dumps(out)+'\n'); fh.flush()
print(dict(c))
