"""For failing parts, why does no single prism axis work after native interception?
Reports, per part, remaining triangles, face-normal groups, and whether the
non-prismatic faces are curved (many distinct normals) or few oblique planes."""
import json, sys, collections, signal
import numpy as np
from pathlib import Path
from so101 import rust_catalog_general as G

S = G.Source(Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw'))
rows = [json.loads(l) for l in open(sys.argv[1])]
fails = [r for r in rows if r['status'] == 'needs_curved_body']
rng = np.random.default_rng(1)
pick = [fails[i] for i in rng.choice(len(fails), int(sys.argv[2]), replace=False)]
signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError()))
cat = collections.Counter()
for r in pick:
    signal.alarm(30)
    try:
        t, p, _ = S.flatten_with_cylinders(r['part_id'])
        n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); a = np.linalg.norm(n, axis=1); n = n[a > 1e-14]/a[a > 1e-14][:, None]
        dirs = {tuple(np.round(v, 3)) for v in n}
        best = None
        for ax in range(3):
            bad = int(((np.abs(n[:, ax]) > 1e-6) & (np.abs(np.abs(n[:, ax])-1) > 1e-6)).sum())
            best = bad if best is None else min(best, bad)
        kind = ('curved_many_normals' if len(dirs) > 40 else 'few_oblique_planes') if best else 'prism_ok_other_failure'
        cat[kind] += 1
        print(r['part_id'], (r.get('description') or '')[:40], 'tris', len(t), 'natives', len(p), 'normals', len(dirs), 'non-prism faces', best, kind)
    except Exception as e:
        cat['error'] += 1
        if cat['error'] <= 2:
            import traceback; traceback.print_exc()
    finally:
        signal.alarm(0)
print(dict(cat))
