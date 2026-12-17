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


def init(out_dir):
    global SRC, OUT_DIR
    OUT_DIR = Path(out_dir)
    import resource, signal
    resource.setrlimit(resource.RLIMIT_AS, (1800 << 20, 1800 << 20))

    def alarm(*_):
        raise TimeoutError('part exceeded 120 s budget')
    signal.signal(signal.SIGALRM, alarm)
    from so101 import rust_catalog_general as G
    SRC = G.Source(ROOT/'source/ldraw')


def one(entry, mode):
    import signal
    with open(OUT_DIR/'started.log', 'a') as fh:
        fh.write(entry['part_id']+'\n')
    signal.alarm(120)
    # hard per-part CPU cap: SIGALRM cannot interrupt long C calls (shapely/numpy),
    # so also cap CPU time; exceeding it kills the worker, which the pool-restart
    # loop records as a crashed part and resumes
    import resource, time as _t
    used = int(_t.process_time())+1
    resource.setrlimit(resource.RLIMIT_CPU, (used+180, resource.getrlimit(resource.RLIMIT_CPU)[1]))
    try:
        return _one(entry, mode)
    except BaseException as ex:  # MemoryError/TimeoutError recorded, never fatal
        return {'part_id': entry['part_id'], 'description': entry.get('description'), 'status': 'error',
                'error': f'{type(ex).__name__}: {ex}'[:300]}
    finally:
        signal.alarm(0)


def _one(entry, mode):
    from so101 import rust_catalog_general as G
    import numpy as np
    pid = entry['part_id']; t0 = time.time()
    row = {'part_id': pid, 'description': entry.get('description'), 'catalog_status': entry.get('status'),
           'source': entry.get('source')}
    try:
        tris, prims, deps = SRC.flatten_with_cylinders(pid)
        row['native_primitives'] = len(prims)
        body, method = None, None
        if len(tris) == 0:
            body, method = [], 'primitives_only'
        elif G.axis_aligned(tris):
            body = G.grid_boxes(tris, tris)
            method = 'exact_rectilinear_grid_boxes' if body is not None else None
        if body is None and len(tris):
            axis0 = G.prism_axis(tris)
            if axis0 is not None:
                full0, _, _ = SRC.flatten(pid, intercept=False)
                best = None
                # try every axis: the detected one may not give the simplest body
                # (2422 bracket: x gives 34 shapes, z gives 19)
                for axis in [axis0]+[a for a in range(3) if a != axis0]:
                  if axis != axis0 and best is not None and (time.time()-t0 > 20 or (not best[0][0] and best[0][1] <= 12)):
                      break   # extra axes only when cheap and the detected axis gave a poor body (big baseplates timed out)
                  for arcs in (True, False):
                    G.ARCS_ENABLED = arcs
                    try:
                        b = G.prism_bodies(tris, axis)
                    except Exception:
                        b = None
                    if b is None:
                        continue
                    f0 = G.fidelity(b+prims, full0)
                    good = f0['source_to_shapes_max_mm'] < TOL_MM and f0['shapes_to_source_max_mm'] < TOL_MM
                    key = (not good, len(b))
                    if best is None or key < best[0]:
                        best = (key, b, arcs, int(getattr(G, 'LAST_DROPPED', 0)), axis)
                G.ARCS_ENABLED = True
                if best:
                    body = best[1]; G.LAST_DROPPED = best[3]; axis = best[4]
                    method = f'exact_prism_axis{axis}' + ('_round_sections' if best[2] else '')
        if body is None and len(tris) and not G.axis_aligned(tris):
            try:
                b2 = G.two_prism_bodies(tris)
            except Exception:
                b2 = None
            if b2:
                body, method = b2, 'exact_two_prism_regions'
        if body is None and mode == 'all':
            body, method = G.body_hulls(tris), 'coacd'
        if body is None:
            row.update(status='needs_curved_body', seconds=round(time.time()-t0, 2))
            return row
        shapes = body+prims
        if body:
            shapes = G.merge_convex(body)+prims
            if method == 'exact_two_prism_regions':
                full_m, _, _ = SRC.flatten(pid, intercept=False)
                shapes = G.absorb_slivers(G.merge_within_body(G.merge_convex(body), full_m), full_m)+prims
        row['thin_pieces_dropped'] = int(getattr(G, 'LAST_DROPPED', 0)) if method and method.startswith('exact') else 0
        if not shapes:
            row.update(status='too_thin_no_piece_over_0.3mm', seconds=round(time.time()-t0, 2))
            return row
        full, _, _ = SRC.flatten(pid, intercept=False)
        f = G.fidelity(shapes, full)
        ok = f['source_to_shapes_max_mm'] < TOL_MM and f['shapes_to_source_max_mm'] < TOL_MM
        for s in shapes:
            s.pop('_eq', None)
        thick = []
        for s in shapes:
            if s['kind'] == 'box':
                thick.append(2*min(s['half_extents_m']))
            elif s['kind'] == 'convex_hull':
                from scipy.spatial import ConvexHull
                v = np.asarray(s['vertices_m']); eq = ConvexHull(v).equations
                thick.append(float(min((v @ e[:3]).max()-(v @ e[:3]).min() for e in eq)))
            elif s['kind'] == 'cylinder':
                thick.append(min(2*s['radius_m'], 2*s['half_length_m']))
            else:
                thick.append(min(s['outer_radius_m']-s['inner_radius_m'], 2*s['half_length_m']))
        row['min_piece_thickness_mm'] = round(min(thick)*1e3, 4) if thick else None
        if thick and min(thick) < 3e-4:
            row.update(status='too_thin_piece_under_0.3mm', seconds=round(time.time()-t0, 2))
            return row
        row.update(status='passed' if ok else 'deviates', body_method=method, shapes=shapes,
                   shape_count=len(shapes), fidelity=f, dependencies=deps)
        row['sliver_pieces'] = G.sliver_pieces(shapes)
        import collections as _c
        k = _c.Counter(s['kind'] for s in shapes)
        body_n = len(shapes)-k['cylinder']-k['annular_tube']
        row['over_fragmented'] = bool(body_n > 12 or k['convex_hull'] >= 8)
    except Exception as ex:
        row.update(status='error', error=f'{type(ex).__name__}: {ex}'[:300])
    row['seconds'] = round(time.time()-t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--mode', default='rect')
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids-file', default='', help='only convert part ids listed (whitespace separated) in this file')
    ap.add_argument('--skip-identity', action='store_true', help='record moved/alias/sub-component/non-rigid/sticker entries without converting')
    ap.add_argument('--first-failed-in', nargs='*', default=[], help='rows files; parts not passed there run first')
    a = ap.parse_args()
    from concurrent.futures.process import BrokenProcessPool
    for attempt in range(50):
        try:
            run(a)
            return
        except BrokenProcessPool:
            out = Path(a.out); rows = out/'rows.jsonl'
            done = {json.loads(l)['part_id'] for l in rows.read_text().splitlines() if l.strip()}
            started = {l.strip() for l in (out/'started.log').read_text().splitlines()} if (out/'started.log').exists() else set()
            crashed = sorted(started-done)
            with rows.open('a') as fh:
                for pid in crashed:
                    fh.write(json.dumps({'part_id': pid, 'status': 'error', 'error': 'worker process crashed (OOM/abort) on this part or a concurrent one'})+'\n')
            print('worker pool broke; recorded', len(crashed), 'in-flight parts as crashed; resuming', flush=True)


def run(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = out/'rows.jsonl'
    done = set()
    if rows.exists():
        done = {json.loads(l)['part_id'] for l in rows.read_text().splitlines() if l.strip()}
    entries = [e for e in json.loads((ROOT/'catalog.json').read_text())['parts'] if e['part_id'] not in done]
    if a.ids_file:
        keep = set(open(a.ids_file).read().split())
        entries = [e for e in entries if e['part_id'] in keep]
    if a.skip_identity:
        sys.path.insert(0, str(Path(__file__).parent))
        from pile_eligible_277 import catalog_identity
        skipped = []
        for e in entries:
            ident = catalog_identity(e['part_id'], e.get('description'))
            if ident:
                skipped.append({'part_id': e['part_id'], 'description': e.get('description'),
                                'status': 'catalog_identity', 'identity': ident})
        with rows.open('a') as fh:
            for r in skipped:
                fh.write(json.dumps(r)+'\n')
        sk = {r['part_id'] for r in skipped}
        entries = [e for e in entries if e['part_id'] not in sk]
        print('skipped by catalog identity', len(sk), flush=True)
    if a.first_failed_in:
        passed = set()
        for f in a.first_failed_in:
            for l in open(f):
                if l.strip():
                    r = json.loads(l)
                    if r.get('status') == 'passed':
                        passed.add(r['part_id'])
        entries.sort(key=lambda e: e['part_id'] in passed)   # stable: not-yet-passed first
    if a.limit:
        entries = entries[:a.limit]
    print('todo', len(entries), 'done', len(done), flush=True)
    n = 0
    with rows.open('a') as fh, ProcessPoolExecutor(a.workers, initializer=init, initargs=(str(out),)) as ex:
        futs = [ex.submit(one, e, a.mode) for e in entries]
        for fut in as_completed(futs):
            r = fut.result(); fh.write(json.dumps(r)+'\n'); fh.flush(); n += 1
            if n % 200 == 0:
                print(n, flush=True)


if __name__ == '__main__':
    main()
