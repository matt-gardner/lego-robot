"""Deviation vs hull count for the approximate tier on a fixed sample."""
import json, subprocess, sys

PARTS = ['3626c', '3624', '973', '4624', '30185c04', '21019bp0d', '3001p0b', '22385p057', '10314']
CODE = r'''
import resource, sys, json, time
resource.setrlimit(resource.RLIMIT_AS, (4500 << 20, 4500 << 20))
from so101 import rust_catalog_general as G
src = G.Source('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw')
pid, hulls, th = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
t = time.time()
tris, prims, _ = src.flatten_with_cylinders(pid)
body, drop = G.approximate_body(tris, max_hulls=hulls, threshold=th)
full, _, _ = src.flatten(pid, intercept=False)
f = G.fidelity(body+prims, full)
print(json.dumps({'part_id': pid, 'max_hulls': hulls, 'threshold': th, 'shapes': len(body+prims), 'dropped_thin': drop,
                  'maxdev_mm': round(max(f['source_to_shapes_max_mm'], f['shapes_to_source_max_mm']), 3),
                  'seconds': round(time.time()-t, 1)}))
'''
for hulls, th in ((16, 0.03), (32, 0.015), (64, 0.008)):
    for pid in PARTS:
        try:
            r = subprocess.run([sys.executable, '-c', CODE, pid, str(hulls), str(th)], capture_output=True, text=True, timeout=400)
            line = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else \
                json.dumps({'part_id': pid, 'max_hulls': hulls, 'error': f'exit {r.returncode}: {r.stderr.strip()[-120:]}'})
        except subprocess.TimeoutExpired:
            line = json.dumps({'part_id': pid, 'max_hulls': hulls, 'error': 'timeout 400 s'})
        print(line, flush=True)
