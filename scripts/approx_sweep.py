"""#approx-study: CoACD sweep on a stratified sample of organic failing parts.
MEASUREMENT ONLY - never feeds admission. For each (part, hull budget, threshold):
deviation (max, p95; mm and relative to bbox diagonal), hull count, and solo
settles on a given engine under the perturb3-1 protocol (pile_eligible_277.check,
isolated output dir). Resumable JSONL.
Usage: approx_sweep.py OUT_DIR ROWS.jsonl [N_PER_STRATUM]"""
import json, os, re, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

STRATA = [('torso', r'Torso'), ('leg', r'\bLegs?\b|Hips'), ('head', r'\bHead\b'), ('helmet', r'Helmet|Hood|Hat\b|Cap\b'),
          ('animal', r'^Animal|Figure .*(Horse|Dog|Cat|Bird)'), ('tyre', r'Tyre|Tire|Wheel'), ('gear', r'Gear')]
BUDGETS = [8, 16, 32]
THRESHOLDS = [0.03, 0.08]


def pick(rows_file, n):
    import numpy as np
    from pile_eligible_277 import catalog_identity
    rows = [json.loads(l) for l in open(rows_file)]
    fails = [r for r in rows if r['status'] == 'needs_curved_body']
    rng = np.random.default_rng(42)
    out = []
    for name, rx in STRATA:
        c = [r for r in fails if re.search(rx, r.get('description') or '') and not re.search(r'p[0-9a-z]+$', r['part_id'])
             and not catalog_identity(r['part_id'], r.get('description'))]
        rng.shuffle(c)
        out += [(name, r['part_id'], r.get('description')) for r in c[:n]]
    return out


def init():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4500 << 20, 4500 << 20))   # CoACD needs headroom; 2 workers in a 6 GB cgroup


def one(task, out_dir):
    stratum, pid, desc, hb, th = task
    import signal
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError('600 s')))
    signal.alarm(600)
    t0 = time.time()
    rec = {'stratum': stratum, 'part_id': pid, 'description': desc, 'hull_budget': hb, 'threshold': th}
    try:
        from so101 import rust_catalog_general as G
        import pile_eligible_277 as pe
        S = G.Source(Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw'))
        tris, prims, _ = S.flatten_with_cylinders(pid)
        body = G.body_hulls(tris, threshold=th, max_hulls=hb)
        full, _, _ = S.flatten(pid, intercept=False)
        shapes = body+prims
        f = G.fidelity(shapes, full)
        lo, hi = full.reshape(-1, 3).min(0), full.reshape(-1, 3).max(0)
        diag = float(np.linalg.norm(hi-lo))*1e3
        dmax = max(f['source_to_shapes_max_mm'], f['shapes_to_source_max_mm'])
        d95 = max(f['source_to_shapes_p95_mm'], f['shapes_to_source_p95_mm'])
        rec.update(hulls=len(body), natives=len(prims), shapes=len(shapes), size_mm=round(diag, 3),
                   max_dev_mm=round(dmax, 3), p95_dev_mm=round(d95, 3),
                   max_dev_rel=round(dmax/diag, 5), p95_dev_rel=round(d95/diag, 5), fidelity=f)
        # solo settles run in a FRESH subprocess: check() lowers RLIMIT_AS to
        # 1.5 GB, which a process that just ran CoACD can no longer satisfy
        import subprocess, tempfile
        row = {'part_id': pid, 'description': desc, 'tier': 'approximate',
               'shapes': json.loads(json.dumps([{k: v for k, v in s.items() if k != '_eq'} for s in shapes],
                                               default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)))}
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as tf:
            json.dump({'row': row, 'res': str(Path(out_dir)/'check'/f'results-{hb}-{th}')}, tf)
        p = subprocess.run([sys.executable, '-W', 'ignore', __file__, '--check', tf.name], capture_output=True, text=True, timeout=600)
        os.unlink(tf.name)
        r = next((json.loads(l[6:]) for l in p.stdout.splitlines() if l.startswith('CHECK ')), {'error': (p.stderr.strip().splitlines() or ['no output'])[-1]})
        rec.update(settle_eligible=r.get('eligible'), settle_stability=r.get('settle_stability'),
                   mass_honored=r.get('mass_honored'), check_error=r.get('error'), engine_native=r.get('native_sha256'))
        rec['shapes_json'] = row['shapes']
    except BaseException as e:
        import traceback
        rec['error'] = f'{type(e).__name__}: {e}'[:300]
        rec['traceback'] = traceback.format_exc()[-1500:]
    finally:
        signal.alarm(0)
    rec['seconds'] = round(time.time()-t0, 1)
    return rec


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '--check':
    import pile_eligible_277 as pe
    job = json.load(open(sys.argv[2]))
    pe.RES = Path(job['res']); pe.OUT = pe.RES.parent; pe.RES.mkdir(parents=True, exist_ok=True)
    print('CHECK '+json.dumps(pe.check(job['row']), default=float))
    sys.exit(0)

if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '--one':
    init()
    task = json.loads(sys.argv[2])
    print('RESULT '+json.dumps(one(tuple(task), sys.argv[3]), default=float))
    sys.exit(0)

if __name__ == '__main__':
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 9
    parts = pick(sys.argv[2], n)
    (out/'sample.json').write_text(json.dumps(parts, indent=1))
    done = set()
    resf = out/'sweep.jsonl'
    if resf.exists():
        for l in open(resf):
            r = json.loads(l); done.add((r['part_id'], r['hull_budget'], r['threshold']))
    tasks = [(s, p, d, hb, th) for s, p, d in parts for hb in BUDGETS for th in THRESHOLDS if (p, hb, th) not in done]
    print('parts', len(parts), 'tasks', len(tasks), flush=True)
    def run_one(t):
        # one subprocess per task: a CoACD std::bad_alloc abort only loses that task
        try:
            p = subprocess.run([sys.executable, '-W', 'ignore', __file__, '--one', json.dumps(t), str(out)],
                               capture_output=True, text=True, timeout=900)
            for line in p.stdout.splitlines():
                if line.startswith('RESULT '):
                    return json.loads(line[7:])
            err = (p.stderr.strip().splitlines() or ['no output'])[-1]
        except subprocess.TimeoutExpired:
            err = 'subprocess timeout 900 s'
        s, pid, d, hb, th = t
        return {'stratum': s, 'part_id': pid, 'description': d, 'hull_budget': hb, 'threshold': th,
                'error': f'process died: {err}'[:300]}
    with open(resf, 'a') as fh, ThreadPoolExecutor(int(os.environ.get('WORKERS', '3'))) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for k, fu in enumerate(as_completed(futs)):
            r = fu.result()
            fh.write(json.dumps(r)+'\n'); fh.flush()
            if k % 20 == 0:
                print(k, flush=True)
