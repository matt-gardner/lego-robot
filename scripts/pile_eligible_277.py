"""#277 pile-eligible list: exact-fidelity parts that import and survive a 4 mm
drop on legophys 0.6.2 with mass honoured. Incremental and resumable.

python pile_eligible_277.py ROWS.jsonl [ROWS2.jsonl ...]
Later files override earlier ones per part. Writes
  pile-eligible-277/manifests/<id>.json, results/<id>.json, list.json, excluded.json
"""
import hashlib, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

OUT = Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277')
WHEEL = '/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/catalog-clipped-runtime-002/wheels/legophys-0.6.2-cp312-cp312-manylinux_2_35_aarch64.whl'
FRAME = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
APPROX_CAP_MM = 0.5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest(row, inert):
    import numpy as np
    from scipy.spatial.transform import Rotation
    T = np.asarray(inert['tensor_kg_m2'])
    diag, axes = np.linalg.eigh(T)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    shapes = [{k: v for k, v in s.items() if k not in ('source_primitive', '_eq')} for s in row['shapes']]
    return {'schema': 'rust-catalog-part-v1', 'schema_version': 1, 'part_id': row['part_id'],
            'units': {'length': 'm', 'mass': 'kg', 'inertia': 'kg*m^2'},
            'frame': {'up': '+Z', 'handedness': 'right', 'metres_per_ldu': .0004, 'ldraw_to_body': FRAME},
            'inertial': {'mass_kg': inert['mass_kg'], 'center_of_mass_m': inert['center_of_mass_m'],
                         'principal_axes_wxyz': Rotation.from_matrix(axes).as_quat(scalar_first=True).tolist(),
                         'diagonal_kg_m2': diag.tolist(), 'model': 'nominal_uniform_ABS_grid_integrated_not_measured'},
            'material': {'density_kg_m3': 1050., 'friction': .5, 'measured': False},
            'shapes': shapes,
            'provenance': {'source': row.get('source'), 'description': row.get('description'),
                           'tier': row.get('tier', 'exact'), 'body_method': row.get('body_method'),
                           'fidelity': row.get('fidelity'), 'converter_commit': os.environ.get('COMMIT', 'unknown')}}


def check(row):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1500 << 20, 1500 << 20))
    import numpy as np
    import legophys, legophys._native as nat
    from so101 import rust_catalog_general as G
    pid = row['part_id']; t0 = time.time()
    try:
        shapes = [dict(s) for s in row['shapes']]
        inert = G.inertial(shapes, spacing=2e-4 if max(1e-9, max(abs(v) for s in shapes for v in s['pose']['xyz'])) < .03 else 4e-4)
        m = manifest(row, inert)
        text = json.dumps(m, allow_nan=False)
        zs = []
        for s in m['shapes']:
            if s['kind'] == 'convex_hull':
                zs.append(min(v[2] for v in s['vertices_m']))
            else:
                pts = G.surface(s, 2e6, np.random.default_rng(0)); zs.append(float(pts[:, 2].min()))
        table = -.003
        start = [0., 0., table-min(zs)+.004]
        w = legophys.World.from_catalog_part(text, xyz=start, wxyz=[1, 0, 0, 0])
        p = w.body_mass_properties()[0]
        mass_ok = math.isclose(p['mass_kg'], m['inertial']['mass_kg'], rel_tol=1e-9)
        w.configure_settlement(1., max_motion_m=1e-4)
        for _ in range(0, 1500, 25):
            w.step(25)
        pose = np.asarray(w.poses()[0]); st = w.settlement(criterion='path')
        res = {'part_id': pid, 'import': 'passed', 'mass_honored': mass_ok, 'drop_finite': bool(np.isfinite(pose).all()),
               'drop_settled': bool(st['settled']), 'final_pose': pose.tolist(), 'engine': legophys.__version__,
               'native_sha256': sha(nat.__file__)}
        res['eligible'] = mass_ok and res['drop_finite'] and res['drop_settled']
        mpath = OUT/'manifests'/f'{pid}.json'
        if res['eligible']:
            mpath.write_text(text); os.chmod(mpath, 0o644)
            res['manifest'] = str(mpath); res['manifest_sha256'] = sha(mpath)
    except Exception as e:
        res = {'part_id': pid, 'import': 'error', 'eligible': False, 'error': f'{type(e).__name__}: {e}'[:300]}
    res['seconds'] = round(time.time()-t0, 1)
    (OUT/'results'/f'{pid}.json').write_text(json.dumps(res))
    return res


def write_lists(rows):
    items, excluded = [], []
    for pid, row in sorted(rows.items()):
        rp = OUT/'results'/f'{pid}.json'
        ok_geom = row['status'] == 'passed' and (row.get('min_piece_thickness_mm') or 0) >= 0.3 and (row.get('tier', 'exact') == 'exact' or
                  max(row['fidelity']['source_to_shapes_max_mm'], row['fidelity']['shapes_to_source_max_mm']) <= APPROX_CAP_MM)
        if not ok_geom:
            reason = row['status'] if row['status'] != 'passed' else 'piece thinner than 0.3 mm (sticker/film)'
            excluded.append({'part_id': pid, 'reason': f"geometry: {reason}", 'detail': row.get('error') or row.get('fidelity')})
            continue
        if not rp.exists():
            continue  # pending Rust check
        r = json.loads(rp.read_text())
        if r.get('eligible'):
            items.append({'part_id': pid, 'description': row.get('description'), 'tier': row.get('tier', 'exact'),
                          'shape_count': len(row['shapes']), 'max_deviation_mm': round(max(row['fidelity']['source_to_shapes_max_mm'], row['fidelity']['shapes_to_source_max_mm']), 3),
                          'manifest': r['manifest'], 'manifest_sha256': r['manifest_sha256']})
        else:
            reason = r.get('error') or ('mass not honoured' if not r.get('mass_honored') else 'drop not settled/finite')
            excluded.append({'part_id': pid, 'reason': f'rust 0.6.2: {reason}'})
    common = {'engine': {'version': '0.6.2', 'wheel': WHEEL, 'wheel_sha256': sha(WHEEL)},
              'criteria': 'exact fidelity (< 0.35 mm both ways, no piece < 0.3 mm) or approximate <= 0.5 mm; legophys 0.6.2 import with manifest mass honoured; 4 mm upright drop finite and settled within 3 s',
              'material': 'nominal ABS 1050 kg/m3, friction 0.5, unmeasured', 'catalog_parts_total': 24985}
    (OUT/'list.json').write_text(json.dumps({'schema': 'pile-eligible-parts-v2', **common, 'count': len(items), 'parts': items}, indent=1))
    (OUT/'excluded.json').write_text(json.dumps({'schema': 'pile-excluded-parts-v1', **common, 'count': len(excluded), 'parts': excluded}, indent=1))
    for p in (OUT/'list.json', OUT/'excluded.json'):
        os.chmod(p, 0o644)
    return len(items), len(excluded)


def main():
    for d in ('manifests', 'results'):
        (OUT/d).mkdir(parents=True, exist_ok=True)
    os.chmod(OUT, 0o755)
    workers = int(os.environ.get('WORKERS', '3'))
    while True:
        rows = {}
        for f in sys.argv[1:]:
            if Path(f).exists():
                for l in Path(f).read_text().splitlines():
                    if l.strip():
                        r = json.loads(l); rows[r['part_id']] = r
        todo = [r for pid, r in rows.items() if r['status'] == 'passed' and (r.get('min_piece_thickness_mm') or 0) >= 0.3
                and not (OUT/'results'/f'{pid}.json').exists()]
        if todo:
            with ProcessPoolExecutor(workers, max_tasks_per_child=50) as ex:
                futs = [ex.submit(check, r) for r in todo[:400]]
                for f in as_completed(futs):
                    try:
                        f.result()
                    except Exception as e:
                        print('worker error', e, flush=True)
        n, x = write_lists(rows)
        print(time.strftime('%H:%M:%S'), 'eligible', n, 'excluded', x, 'pending', max(0, len(todo)-400), flush=True)
        if not todo and os.environ.get('ONCE'):
            break
        if not todo:
            time.sleep(120)


if __name__ == '__main__':
    main()
