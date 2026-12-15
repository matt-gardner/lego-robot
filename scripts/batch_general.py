"""Catalog-wide pass of the general converter. Resumable JSONL output.

--mode rect : only exact rectilinear bodies (fast); others recorded as
              'needs_curved_body' without running CoACD.
--mode all  : CoACD fallback too (slow).
"""
import argparse, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces')
TOL_MM = 0.35
SRC = None


def init():
    global SRC
    from so101 import rust_catalog_general as G
    SRC = G.Source(ROOT/'source/ldraw')


def one(entry, mode):
    from so101 import rust_catalog_general as G
    import numpy as np
    pid = entry['part_id']; t0 = time.time()
    row = {'part_id': pid, 'description': entry.get('description'), 'catalog_status': entry.get('status'),
           'source': entry.get('source')}
    try:
        tris, prims, deps = SRC.flatten(pid)
        row['native_primitives'] = len(prims)
        body, method = None, None
        if len(tris) == 0:
            body, method = [], 'primitives_only'
        elif G.axis_aligned(tris):
            body = G.grid_boxes(tris, tris)
            method = 'exact_rectilinear_grid_boxes' if body is not None else None
        if body is None and mode == 'all':
            body, method = G.body_hulls(tris), 'coacd'
        if body is None:
            row.update(status='needs_curved_body', seconds=round(time.time()-t0, 2))
            return row
        shapes = body+prims
        full, _, _ = SRC.flatten(pid, intercept=False)
        f = G.fidelity(shapes, full)
        ok = f['source_to_shapes_max_mm'] < TOL_MM and f['shapes_to_source_max_mm'] < TOL_MM
        for s in shapes:
            s.pop('_eq', None)
        row.update(status='passed' if ok else 'deviates', body_method=method, shapes=shapes,
                   shape_count=len(shapes), fidelity=f, dependencies=deps)
    except Exception as ex:
        row.update(status='error', error=f'{type(ex).__name__}: {ex}'[:300])
    row['seconds'] = round(time.time()-t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--mode', default='rect')
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = out/'rows.jsonl'
    done = set()
    if rows.exists():
        done = {json.loads(l)['part_id'] for l in rows.read_text().splitlines() if l.strip()}
    entries = [e for e in json.loads((ROOT/'catalog.json').read_text())['parts'] if e['part_id'] not in done]
    if a.limit:
        entries = entries[:a.limit]
    print('todo', len(entries), 'done', len(done), flush=True)
    n = 0
    with rows.open('a') as fh, ProcessPoolExecutor(a.workers, initializer=init) as ex:
        futs = [ex.submit(one, e, a.mode) for e in entries]
        for fut in as_completed(futs):
            r = fut.result(); fh.write(json.dumps(r)+'\n'); fh.flush(); n += 1
            if n % 200 == 0:
                print(n, flush=True)


if __name__ == '__main__':
    main()
