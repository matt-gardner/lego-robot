"""Probe the approximate tier on a sample of non-exact parts, one subprocess each."""
import json, random, subprocess, sys
from pathlib import Path

rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines()]
need = [r['part_id'] for r in rows if r['status'] == 'needs_curved_body'
        and not (r.get('description') or '').startswith(('~', '=', 'Sticker'))]
random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
sample = random.sample(need, int(sys.argv[2]))
code = r'''
import resource, sys, json
resource.setrlimit(resource.RLIMIT_AS, (4500 << 20, 4500 << 20))
from so101 import rust_catalog_general as G
src = G.Source('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw')
pid = sys.argv[1]
tris, prims, _ = src.flatten_with_cylinders(pid)
body, drop = G.approximate_body(tris)
full, _, _ = src.flatten(pid, intercept=False)
f = G.fidelity(body+prims, full)
print(json.dumps({'part_id': pid, 'shapes': len(body+prims), 'dropped': drop,
                  'maxdev': max(f['source_to_shapes_max_mm'], f['shapes_to_source_max_mm'])}))
'''
for pid in sample:
    try:
        r = subprocess.run([sys.executable, '-c', code, pid], capture_output=True, text=True, timeout=150)
        print(r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else
              json.dumps({'part_id': pid, 'error': f'exit {r.returncode}'}), flush=True)
    except subprocess.TimeoutExpired:
        print(json.dumps({'part_id': pid, 'error': 'timeout'}), flush=True)
