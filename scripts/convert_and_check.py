"""Convert parts with the current converter (env MAX_CLIPS respected) and run
the admission check on a candidate engine in an isolated directory.
Usage: PYTHONPATH=<unpacked>:src:scripts convert_and_check.py OUT_DIR PID..."""
import json, sys, os
from pathlib import Path
import numpy as np
import batch_general as B
import pile_eligible_277 as pe
from so101 import rust_catalog_general as G

out = Path(sys.argv[1]); (out/'results').mkdir(parents=True, exist_ok=True)
B.init(str(out))
pe.OUT = out; pe.RES = out/'results'
summary = {}
for pid in sys.argv[2:]:
    row = B.one({'part_id': pid}, 'rect')
    (out/f'{pid}.row.json').write_text(json.dumps(row, default=float))
    if row.get('status') != 'passed':
        summary[pid] = {'convert': row.get('status'), 'error': row.get('error')}
        continue
    row = json.loads(json.dumps(row, default=float))
    sh = row['shapes']
    ia, ig = G.inertial(sh), G.inertial_grid(sh) if hasattr(G, 'inertial_grid') else None
    r = pe.check(row)
    summary[pid] = {'shapes': len(sh), 'kinds': {k: sum(s['kind'] == k for s in sh) for k in {s['kind'] for s in sh}},
                    'max_clips': max([len(s.get('end_clip_planes', [])) for s in sh] or [0]),
                    'fidelity_max_mm': [round(row['fidelity']['source_to_shapes_max_mm'], 3), round(row['fidelity']['shapes_to_source_max_mm'], 3)],
                    'mass_g_analytic': round(ia['mass_kg']*1e3, 4), 'mass_g_grid': round(ig['mass_kg']*1e3, 4) if ig else None,
                    'import': r.get('import'), 'error': r.get('error'), 'eligible': r.get('eligible'),
                    'upright_settled': r.get('drop_settled'),
                    'tipped_failed': [t['orientation'] for t in r.get('tipped_settle', []) if not t['passed']],
                    'manifest': r.get('manifest') or r.get('rejected_manifest'), 'native_sha256': r.get('native_sha256')}
    print(pid, json.dumps(summary[pid]), flush=True)
(out/'summary.json').write_text(json.dumps(summary, indent=1))
