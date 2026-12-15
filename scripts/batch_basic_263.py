"""#263 batch: minimal primitives for every plain Brick/Plate/Tile W x L part.

Writes one JSON row per part (design, fidelity, inertial) incrementally to a
NEW output; resumable. Pass/fail: both deviation maxima < tol at 0.14 mm
sampling (noise floor ~0.2-0.28 mm). Failures are kept, never repaired.
"""
import json, sys, time, traceback
from pathlib import Path
import numpy as np
from so101.lego_parts_catalog import Library
from so101 import rust_catalog_basic as B

ROOT = Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces')
OUT = Path(sys.argv[1])
TOL_MM = 0.30


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ROOT/'catalog.json').read_text())['parts']
    lib = Library(ROOT/'source/ldraw')
    rows_path = OUT/'rows.jsonl'
    done = set()
    if rows_path.exists():
        done = {json.loads(l)['part_id'] for l in rows_path.read_text().splitlines() if l.strip()}
    todo = [e for e in entries if B.parse(e.get('description', '')) and e['part_id'] not in done]
    print('candidates', len(todo)+len(done), 'todo', len(todo), flush=True)
    with rows_path.open('a') as out:
        for e in todo:
            pid = e['part_id']; t0 = time.time()
            row = {'part_id': pid, 'description': e['description'], 'catalog_status': e.get('status'), 'source': e.get('source')}
            try:
                d = B.design(e['description'])
                tris, deps = lib.triangles(pid)
                shapes, roles, fit = B.fit_missing_boxes(d['shapes'], d['roles'], tris)
                f = B.fidelity(shapes, tris, density=5e7)
                ok = f['source_to_primitive_max_mm'] < TOL_MM and f['primitive_to_source_max_mm'] < TOL_MM
                row.update(status='passed' if ok else 'deviates', shapes=shapes, roles=roles, fitted=fit,
                           fidelity=f, inertial=B.inertial(shapes), source_triangles=int(len(tris)),
                           dependencies=[x['path'] for x in deps],
                           needs_annular_tube=any(s['kind'] == 'annular_tube' for s in shapes))
            except Exception as ex:
                row.update(status='error', error=f'{type(ex).__name__}: {ex}'[:400])
            row['seconds'] = round(time.time()-t0, 1)
            out.write(json.dumps(row)+'\n'); out.flush()
            print(pid, row['status'], len(row.get('shapes', [])), row['seconds'], flush=True)


if __name__ == '__main__':
    main()
