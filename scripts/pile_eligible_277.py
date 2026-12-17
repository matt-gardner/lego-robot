"""#277 pile-eligible list: exact-fidelity parts that import and survive a 4 mm
drop on legophys 0.6.2 with mass honoured. Incremental and resumable.

python pile_eligible_277.py ROWS.jsonl [ROWS2.jsonl ...]
Later files override earlier ones per part. Writes
  pile-eligible-277/manifests/<id>.json, results/<id>.json, list.json, excluded.json
"""
import hashlib, json, math, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

OUT = Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277')
WHEEL = os.environ.get('WHEEL', '/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/catalog-clipped-runtime-002/wheels/legophys-0.6.2-cp312-cp312-manylinux_2_35_aarch64.whl')
FRAME = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
APPROX_CAP_MM = 0.5
RES = OUT/'results2'   # admission v2: upright drop + 3 tipped solo settles
BATCH = int(os.environ.get('BATCH', '100'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest(row, inert):
    import numpy as np
    from scipy.spatial.transform import Rotation
    T = np.asarray(inert['tensor_kg_m2'])
    diag, axes = np.linalg.eigh(T)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    shapes = [{k: v for k, v in s.items() if k not in ('source_primitive', '_eq', '_stud')} for s in row['shapes']]
    for s, src in zip(shapes, row['shapes']):
        # Catalog semantics for the engine's rounded stud top (LDraw stud-logo4):
        # only an unscaled, unmerged p/stud.dat cylinder (local +Z = stud tip).
        if src.get('_stud'):
            s['role'] = 'stud'; s['primitive'] = 'source/ldraw/p/' + src['source_primitive']
    return {'schema': 'rust-catalog-part-v1', 'schema_version': 1, 'part_id': row['part_id'],
            'units': {'length': 'm', 'mass': 'kg', 'inertia': 'kg*m^2'},
            'frame': {'up': '+Z', 'handedness': 'right', 'metres_per_ldu': .0004, 'ldraw_to_body': FRAME},
            'inertial': {'mass_kg': inert['mass_kg'], 'center_of_mass_m': inert['center_of_mass_m'],
                         'principal_axes_wxyz': Rotation.from_matrix(axes).as_quat(scalar_first=True).tolist(),
                         'diagonal_kg_m2': diag.tolist(), 'model': 'nominal_uniform_ABS_analytic_union_not_measured'},
            'material': {'density_kg_m3': 1050., 'friction': .5, 'measured': False},
            'shapes': shapes,
            'provenance': {'source': row.get('source'), 'description': row.get('description'),
                           'tier': row.get('tier', 'exact'), 'body_method': row.get('body_method'),
                           'fidelity': row.get('fidelity'), 'converter_commit': os.environ.get('COMMIT', 'unknown')}}


# Version of the mass-property model; parts whose result was computed with an
# older model are re-checked. clip-exact-1: clipped tube/cylinder moments use
# exact per-(r, theta) axial extents (previously a coarse grid, up to ~0.4% off).
INERTIAL_MODEL = 'union-exact-2'   # clip-exact-1 + exact polyhedral union (disjoint convex split), owned overlaps for round pieces
# Solo-settle protocol: every upright/tipped settle runs unperturbed plus two
# deterministic perturbations (+1e-5 rad about x with +1 um x; -1e-5 rad about y
# with -1 um y). all pass = stable_pass, all fail = stable_fail, mixed = bistable.
SETTLE_PROTOCOL = 'perturb3-1'


def _has_clips(row):
    return any(s.get('end_clip_planes') for s in row.get('shapes', []))


def _shapes_sha(row):
    return hashlib.sha256(json.dumps([{k: v for k, v in s.items() if k not in ('_eq', '_stud')} for s in row.get('shapes', [])],
                                     sort_keys=True).encode()).hexdigest()


def audit(m):
    """Geometry/manifest sanity independent of the engine. Returns list of defects."""
    import numpy as np
    from scipy.spatial import ConvexHull
    from so101 import rust_catalog_general as G
    defects = []
    for i, s in enumerate(m['shapes']):
        k = s['kind']
        q = np.asarray(s['pose']['quat']); xyz = np.asarray(s['pose']['xyz'])
        if not (np.isfinite(q).all() and np.isfinite(xyz).all()) or abs(np.linalg.norm(q)-1) > 1e-6:
            defects.append(f'shape {i+1}: invalid pose')
        if k == 'box':
            t = 2*min(s['half_extents_m'])
        elif k == 'convex_hull':
            v = np.asarray(s['vertices_m'])
            try:
                h = ConvexHull(v)
            except Exception:
                defects.append(f'shape {i+1}: degenerate hull'); continue
            if h.volume < 1e-12:
                defects.append(f'shape {i+1}: near-zero hull volume {h.volume:.2e} m3')
            t = min((v @ e[:3]).max()-(v @ e[:3]).min() for e in h.equations)
        elif k == 'cylinder':
            t = min(2*s['radius_m'], 2*s['half_length_m'])
        else:
            t = min(s['outer_radius_m']-s['inner_radius_m'], 2*s['half_length_m'])
        if t < 3e-4:
            defects.append(f'shape {i+1}: sliver {t*1e3:.3f} mm thick')
        for c in s.get('end_clip_planes', []):
            n = np.asarray(c['normal'])
            if abs(np.linalg.norm(n)-1) > 1e-6:
                defects.append(f'shape {i+1}: non-unit clip normal')
        if len(s.get('end_clip_planes', [])) > int(os.environ.get('MAX_CLIPS', '2')):
            defects.append(f"shape {i+1}: more than {os.environ.get('MAX_CLIPS', '2')} clip planes")
        if k in ('cylinder', 'annular_tube') and s.get('end_clip_planes'):
            pts = G.surface(s, 2e7, np.random.default_rng(2))
            if len(pts) < 50:
                defects.append(f'shape {i+1}: clip planes remove (almost) the whole primitive')
    I = m['inertial']; d = I['diagonal_kg_m2']
    if I['mass_kg'] <= 0 or any(x <= 0 for x in d) or any(d[i] > d[(i+1) % 3]+d[(i+2) % 3]+1e-18 for i in range(3)):
        defects.append('invalid mass/principal inertia')
    try:
        # independent check: coarse voxel integration (different method, ~3% resolution error)
        ref = G.inertial_grid([dict(s) for s in m['shapes']], spacing=2e-4)
        if abs(ref['mass_kg']-I['mass_kg']) > 0.06*I['mass_kg']:
            defects.append(f"mass {I['mass_kg']:.3e} vs geometry {ref['mass_kg']:.3e} kg")
        if np.linalg.norm(np.asarray(ref['center_of_mass_m'])-I['center_of_mass_m']) > 5e-4:
            defects.append('centre of mass > 0.5 mm from geometry centroid')
    except Exception as e:
        defects.append(f'geometry integration failed: {e}'[:120])
    return defects


def check(row):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1500 << 20, 1500 << 20))
    import numpy as np
    import legophys, legophys._native as nat
    from so101 import rust_catalog_general as G
    pid = row['part_id']; t0 = time.time()
    try:
        shapes = [dict(s) for s in row['shapes']]
        inert = G.inertial(shapes)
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
        cloud = np.vstack([G.surface(s, 2e6, np.random.default_rng(1)) for s in m['shapes']])

        def qmul(a, b):
            w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
            return [w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2]

        def settle(q, steps, dq=None, dxyz=(0., 0., 0.)):
            """One solo settle; start lowest point 4 mm above the table."""
            if dq is not None:
                q = qmul(q, dq)
            R = G._rot(q)
            z0 = float((cloud @ R.T)[:, 2].min()) if dq is not None or q != [1, 0, 0, 0] else min(zs)
            xyz = [dxyz[0], dxyz[1], table-z0+.004+dxyz[2]]
            ws = legophys.World.from_catalog_part(text, xyz=xyz, wxyz=q)
            ws.configure_settlement(1., max_motion_m=1e-4)
            for _ in range(0, steps, 25):
                ws.step(25)
            fp = np.asarray(ws.poses()[0]); s2 = ws.settlement(criterion='path')
            Rf = G._rot(fp[3:]); low = float((cloud @ Rf.T)[:, 2].min()+fp[2])
            fin = bool(np.isfinite(fp).all())
            return {'settled': bool(s2['settled']), 'finite': fin, 'start_xyz': xyz,
                    'lowest_point_above_table_mm': round((low-table)*1e3, 3), 'final_pose': fp.tolist(),
                    'passed': bool(fin and s2['settled'] and low > table-5e-4)}

        # each settle runs unperturbed plus 2 tiny deterministic perturbations;
        # mixed outcomes = bistable (marginal balance point), which does not exclude
        e = 1e-5/2
        PERT = [(None, (0., 0., 0.)), ([math.cos(e), math.sin(e), 0, 0], (1e-6, 0., 0.)),
                ([math.cos(e), 0, -math.sin(e), 0], (0., -1e-6, 0.))]

        def classify(q, steps):
            runs = [settle(q, steps, dq, dx) for dq, dx in PERT]
            n = sum(r['passed'] for r in runs)
            return ('stable_pass' if n == len(runs) else 'stable_fail' if n == 0 else 'bistable'), runs

        up_cls, up_runs = classify([1, 0, 0, 0], 1500)
        pose = np.asarray(up_runs[0]['final_pose'])
        res = {'part_id': pid, 'import': 'passed', 'mass_honored': mass_ok, 'drop_finite': up_runs[0]['finite'],
               'drop_settled': up_runs[0]['settled'], 'final_pose': pose.tolist(), 'engine': legophys.__version__,
               'native_sha256': sha(nat.__file__), 'settle_protocol': SETTLE_PROTOCOL}
        stability = {'upright': up_cls}
        # solo settle in tipped orientations: catches parts that rest badly or
        # lose contact (e.g. tube side walls) before they reach piles
        tipped = []
        for name, q in (('tip_x_90', [math.cos(math.pi/4), math.sin(math.pi/4), 0, 0]),
                        ('tip_y_90', [math.cos(math.pi/4), 0, math.sin(math.pi/4), 0]),
                        ('tip_xy_45', [0.8535534, 0.3535534, 0.3535534, -0.1464466])):
            cls, runs = classify(q, 2500)
            stability[name] = cls
            b = runs[0]
            tipped.append({'orientation': name, 'settled': b['settled'], 'finite': b['finite'],
                           'lowest_point_above_table_mm': b['lowest_point_above_table_mm'], 'passed': cls != 'stable_fail',
                           'stability': cls, 'runs_passed': [r['passed'] for r in runs]})
        res['tipped_settle'] = tipped
        res['settle_stability'] = stability
        res['upright_runs_passed'] = [r['passed'] for r in up_runs]
        res['tipped_all_passed'] = all(t['passed'] for t in tipped)
        res['has_annular_tube'] = any(s['kind'] == 'annular_tube' for s in m['shapes'])
        res['eligible'] = mass_ok and up_cls != 'stable_fail' and res['tipped_all_passed']
        bistable = sorted(k for k, v in stability.items() if v == 'bistable')
        res['bistable'] = bistable
        if res['eligible'] and bistable:
            # flag in the manifest itself (provenance is free-form for the loader;
            # verified below by re-importing the flagged text)
            m['provenance']['settle_stability'] = {'bistable_orientations': bistable, 'protocol': SETTLE_PROTOCOL,
                                                   'tested_manifest_text_sha256': hashlib.sha256(text.encode()).hexdigest()}
            text = json.dumps(m, allow_nan=False)
            wchk = legophys.World.from_catalog_part(text, xyz=start, wxyz=[1, 0, 0, 0])
            assert math.isclose(wchk.body_mass_properties()[0]['mass_kg'], m['inertial']['mass_kg'], rel_tol=1e-9)
        if not res['eligible']:
            defects = audit(m)
            res['audit_defects'] = defects
            res['failure_class'] = 'part_defect' if defects else 'engine_defect'
            failing = [t for t in tipped if not t['passed']]
            res['repro'] = {'manifest_text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                            'upright': {'start_xyz': start, 'settled': res['drop_settled'], 'finite': res['drop_finite'], 'final_pose': res['final_pose']},
                            'failing_orientations': failing, 'mass_honored': mass_ok}
        mhash = hashlib.sha256(text.encode()).hexdigest()
        if res['eligible']:
            # content-addressed and write-once: a published list version always
            # pins the exact bytes it names; changed geometry gets a new path
            d = OUT/'manifests-by-hash'/pid; d.mkdir(parents=True, exist_ok=True)
            mpath = d/f'{mhash[:20]}.json'
            if not mpath.exists():
                tmp = mpath.with_suffix('.tmp'); tmp.write_text(text); os.chmod(tmp, 0o444); tmp.replace(mpath)
            assert sha(mpath) == mhash
            res['manifest'] = str(mpath); res['manifest_sha256'] = mhash
        else:
            rej = OUT/'manifests-rejected'; rej.mkdir(exist_ok=True)
            (rej/f'{pid}.json').write_text(text)
            res['rejected_manifest'] = str(rej/f'{pid}.json')
    except Exception as e:
        res = {'part_id': pid, 'import': 'error', 'eligible': False, 'error': f'{type(e).__name__}: {e}'[:300]}
        import traceback as _tb
        res['traceback'] = _tb.format_exc()[-1200:]
        try:
            defects = audit(m)
            res['audit_defects'] = defects
            res['failure_class'] = 'part_defect' if defects else 'engine_defect'
        except Exception:
            res['failure_class'] = 'part_defect'
        try:
            import legophys._native as nat2
            res['native_sha256'] = sha(nat2.__file__)
        except Exception:
            pass
    res['seconds'] = round(time.time()-t0, 1)
    res['shapes_sha256'] = _shapes_sha(row)
    res['inertial_model'] = INERTIAL_MODEL
    (RES/f'{pid}.json').write_text(json.dumps(res))
    return res


LDRAW_PARTS = Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw/parts')
NON_RIGID_CATS = ('Sheet Fabric', 'Sheet Cardboard', 'Sheet Plastic', 'Sticker', 'Hose', 'String', 'Rubber Band')
NON_RIGID_WORDS = re.compile(r'^(Sheet |Cardboard |Sticker |Fabric |Cloth |String |Rubber Band |Cable Flexible)')


def catalog_identity(pid, desc):
    """Return None for a real standalone rigid part, else {'reason', 'resolved_to'?}.
    Moved/alias/sub-component entries are not separate pieces; stickers have no
    collision so a sticker shortcut is its base part; flexible parts are non_rigid."""
    try:
        text = (LDRAW_PARTS/f'{pid}.dat').read_text(errors='ignore')
    except OSError:
        return None
    head = [l.strip() for l in text.splitlines() if l.startswith('0 ')]
    cat = next((l.split(None, 2)[2] for l in head if l.startswith('0 !CATEGORY')), '')
    refs = [l.split()[-1].lower() for l in text.splitlines() if l.startswith('1 ')]
    desc = (desc or (head[0][2:] if head else '')).strip()
    if desc.startswith('~Moved to') or cat == 'Moved':
        return {'reason': 'moved_redirect', 'resolved_to': desc.split('Moved to', 1)[1].strip()}
    if desc.startswith('='):
        return {'reason': 'alias', 'resolved_to': refs[0][:-4] if len(refs) == 1 else None}
    if desc.startswith('~') or desc.startswith('_'):
        return {'reason': 'sub_component' if desc.startswith('~') else 'non_standalone_variant'}
    if cat in NON_RIGID_CATS or NON_RIGID_WORDS.match(desc.lstrip('~')) or \
            re.search(r'k\d\d$', pid) or re.search(r'\b(Flexible|Liana)\b', desc):
        # flexible axles/cables, LDraw "kNN" segments of flexible elements
        return {'reason': 'non_rigid'}
    if cat == 'Sticker Shortcut':
        base = next((r[:-4] for r in refs if (LDRAW_PARTS/r).exists() and
                     '!CATEGORY Sticker' not in (LDRAW_PARTS/r).read_text(errors='ignore')[:600]
                     and not (LDRAW_PARTS/r).read_text(errors='ignore').startswith('0 Sticker')), None)
        return {'reason': 'sticker_shortcut_uses_base_geometry', 'resolved_to': base}
    return None


def write_lists(rows, cur_native=None):
    items, excluded = [], []
    for pid, row in sorted(rows.items()):
        ident = catalog_identity(pid, row.get('description'))
        if ident:
            excluded.append({'part_id': pid, 'reason': f"catalog: {ident['reason']}", 'class': 'catalog_identity', **ident})
            continue
        rp = RES/f'{pid}.json'
        ok_geom = row['status'] == 'passed' and (row.get('min_piece_thickness_mm') or 0) >= 0.3 and (row.get('tier', 'exact') == 'exact' or
                  max(row['fidelity']['source_to_shapes_max_mm'], row['fidelity']['shapes_to_source_max_mm']) <= APPROX_CAP_MM)
        if not ok_geom:
            reason = row['status'] if row['status'] != 'passed' else 'piece thinner than 0.3 mm (sticker/film)'
            excluded.append({'part_id': pid, 'reason': f"geometry: {reason}", 'detail': row.get('error') or row.get('fidelity')})
            continue
        if row.get('body_method') == 'exact_two_prism_regions' and row.get('sliver_pieces'):
            # simplicity rule: new decompositions are admitted only without slivers
            excluded.append({'part_id': pid, 'reason': 'geometry: sliver piece (< 0.5 mm or < 2% of body)',
                             'class': 'part_defect', 'detail': row['sliver_pieces']})
            continue
        if not rp.exists():
            continue  # pending Rust check
        r = json.loads(rp.read_text())
        if cur_native and r.get('native_sha256') != cur_native:
            continue  # tested on an older engine; pending re-check
        if r.get('inertial_model') != INERTIAL_MODEL and 'error' not in r:
            continue  # mass properties pending recompute
        if r.get('settle_protocol') != SETTLE_PROTOCOL and 'error' not in r:
            continue  # pending re-check under the current settle protocol
        if r.get('eligible'):
            items.append({'part_id': pid, 'description': row.get('description'), 'tier': row.get('tier', 'exact'),
                          'shape_count': len(row['shapes']), 'max_deviation_mm': round(max(row['fidelity']['source_to_shapes_max_mm'], row['fidelity']['shapes_to_source_max_mm']), 3),
                          'has_annular_tube': r.get('has_annular_tube'),
                          'bistable_orientations': r.get('bistable', []),
                          'manifest': r['manifest'], 'manifest_sha256': r['manifest_sha256'], 'check': r})
        else:
            reason = r.get('error') or ('mass not honoured' if not r.get('mass_honored') else
                     'upright drop not settled/finite' if not (r.get('drop_settled') and r.get('drop_finite')) else
                     'tipped solo settle failed: '+', '.join(t['orientation'] for t in r.get('tipped_settle', []) if not t['passed']))
            excluded.append({'part_id': pid, 'reason': f"rust {r.get('engine', '?')}: {reason}", 'class': r.get('failure_class', 'part_defect'),
                             'audit_defects': r.get('audit_defects'), 'tested_native_sha256': r.get('native_sha256'),
                             'repro': r.get('repro')})
            continue
    import legophys as _lp
    common = {'engine': {'version': _lp.__version__, 'wheel': WHEEL, 'wheel_sha256': sha(WHEEL), 'native_sha256': cur_native},
              'criteria': 'standalone rigid part only (moved redirects, = aliases, ~ sub-components, non-rigid sheets/fabric/cardboard/stickers/hoses/flexible axles and cables/kNN flexible segments excluded; sticker shortcuts resolve to their base part); exact fidelity (< 0.35 mm both ways, no piece < 0.3 mm); legophys import (engine pinned in this file) with manifest mass honoured; 4 mm upright drop finite and settled within 3 s; solo settle from 3 tipped orientations (90 deg about x, 90 deg about y, 45/45) finite, settled within 5 s and never below the table; each settle run unperturbed and with 2 deterministic perturbations (1e-5 rad, 1 um): a part is excluded only if some settle fails in all 3 runs (stable fail); mixed outcomes are flagged bistable, not excluded',
              'material': 'nominal ABS 1050 kg/m3, friction 0.5, unmeasured', 'catalog_parts_total': 24985}
    (OUT/'list.json').write_text(json.dumps({'schema': 'pile-eligible-parts-v2', **common, 'count': len(items), 'parts': items}, indent=1))
    (OUT/'excluded.json').write_text(json.dumps({'schema': 'pile-excluded-parts-v1', **common, 'count': len(excluded), 'parts': excluded}, indent=1))
    for p in (OUT/'list.json', OUT/'excluded.json'):
        os.chmod(p, 0o644)
    return len(items), len(excluded)


def publish_version(min_growth=100, pending=0):
    """Freeze list.json as list-vN.json when it grew enough; returns (path, sha) or None.
    On an engine change, publish only once every part has been re-checked."""
    import legophys._native as nat
    import numpy as np
    cur = json.loads((OUT/'list.json').read_text())
    versions = sorted((p for p in OUT.glob('list-v*.json') if '.' not in p.stem), key=lambda p: int(p.stem.split('-v')[1]))
    top = int(versions[-1].stem.split('-v')[1]) if versions else 0
    valid = [p for p in versions if not p.with_name(p.stem+'.WITHDRAWN.json').exists()]
    # compare against the latest NON-withdrawn version (what consumers actually use)
    last = json.loads(valid[-1].read_text()) if valid else {'count': 0, 'version': 0, 'criteria': None, 'engine': {}}
    engine_changed = last.get('engine', {}).get('native_sha256') != cur['engine'].get('native_sha256')
    model_changed = last.get('inertial_model') != INERTIAL_MODEL or last.get('settle_protocol') != SETTLE_PROTOCOL
    if engine_changed or model_changed:
        if pending:
            return None
    elif cur['count']-last['count'] < min_growth and last.get('criteria') == cur['criteria']:
        return None
    cur['version'] = top+1
    cur['inertial_model'] = INERTIAL_MODEL
    cur['settle_protocol'] = SETTLE_PROTOCOL
    # changelog against the previous valid version: never change a part silently.
    # PHYSICAL changes (geometry, mass, inertia, COM, settle-stability flags) are
    # listed separately from provenance-only byte changes.
    prev = {p['part_id']: p for p in last.get('parts', [])}
    now = {p['part_id']: p for p in cur['parts']}
    changed = sorted(k for k in now.keys() & prev.keys() if now[k]['manifest_sha256'] != prev[k]['manifest_sha256'])
    physical, provenance_only = {}, []
    for k in changed:
        try:
            ma = json.loads(Path(prev[k]['manifest']).read_text()); mb = json.loads(Path(now[k]['manifest']).read_text())
            a, b = ma['inertial'], mb['inertial']
            d = {'mass_rel_change': (b['mass_kg']-a['mass_kg'])/a['mass_kg'],
                 'com_shift_m': float(np.linalg.norm(np.subtract(b['center_of_mass_m'], a['center_of_mass_m']))),
                 'principal_moment_max_rel_change': float(np.max(np.abs(np.subtract(sorted(b['diagonal_kg_m2']), sorted(a['diagonal_kg_m2'])))/np.array(sorted(a['diagonal_kg_m2'])))),
                 'geometry_changed': ma['shapes'] != mb['shapes'],
                 'bistable_before': prev[k].get('bistable_orientations', []), 'bistable_after': now[k].get('bistable_orientations', [])}
            if (d['geometry_changed'] or abs(d['mass_rel_change']) > 1e-6 or d['com_shift_m'] > 1e-9
                    or d['principal_moment_max_rel_change'] > 1e-6 or d['bistable_before'] != d['bistable_after']):
                physical[k] = d
            else:
                provenance_only.append(k)
        except Exception as e:
            physical[k] = {'error': repr(e)}
    cur['changelog'] = {'from_version': last['version'],
                        'skipped_withdrawn_versions': [int(p.stem.split('-v')[1]) for p in versions if p not in valid],
                        'added': sorted(now.keys()-prev.keys()), 'removed': sorted(prev.keys()-now.keys()),
                        'physical_changes': physical,
                        'physical_change_thresholds': 'mass/inertia rel > 1e-6, COM > 1 nm, any geometry or bistable-flag change',
                        'provenance_only_changes': provenance_only,
                        'engine_changed': engine_changed, 'inertial_model_changed': model_changed}
    cur['engine']['native_sha256'] = sha(nat.__file__)
    cur['note'] = 'Incremental, immutable version; later versions are new files.'
    p = OUT/f"list-v{cur['version']}.json"
    p.write_text(json.dumps(cur, indent=1)); os.chmod(p, 0o444)
    return p, sha(p), cur['count']


def main():
    for d in ('manifests', 'results2'):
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
        import legophys._native as _nat
        cur_native = sha(_nat.__file__)

        def needs(pid):
            rp = RES/f'{pid}.json'
            if not rp.exists():
                return True
            r = json.loads(rp.read_text())
            if r.get('shapes_sha256') != _shapes_sha(rows[pid]):
                return True   # geometry changed in a later converter pass
            if r.get('inertial_model') != INERTIAL_MODEL:
                return True   # mass properties of clipped primitives were recomputed
            if r.get('settle_protocol') != SETTLE_PROTOCOL:
                return True   # settle protocol changed
            # admission always reflects the CURRENT engine build
            return r.get('native_sha256') != cur_native
        todo = [r for pid, r in rows.items() if r['status'] == 'passed' and (r.get('min_piece_thickness_mm') or 0) >= 0.3
                and needs(pid)]
        # engine-defect exclusions first when a new engine arrives
        def prio(r):
            rp = RES/f"{r['part_id']}.json"
            return 0 if rp.exists() and json.loads(rp.read_text()).get('failure_class') == 'engine_defect' else 1
        todo.sort(key=prio)
        if todo:
            with ProcessPoolExecutor(workers, max_tasks_per_child=50) as ex:
                futs = [ex.submit(check, r) for r in todo[:BATCH]]
                for f in as_completed(futs):
                    try:
                        f.result()
                    except Exception as e:
                        print('worker error', e, flush=True)
        n, x = write_lists(rows, cur_native)
        pub = publish_version(int(os.environ.get('MIN_GROWTH', '100')), max(0, len(todo)-BATCH))
        if pub:
            print('PUBLISHED', pub[0], pub[1], pub[2], flush=True)
            with open(OUT/'versions.log', 'a') as fh:
                fh.write(json.dumps({'path': str(pub[0]), 'sha256': pub[1], 'count': pub[2], 'time': time.strftime('%Y-%m-%dT%H:%M:%S')})+'\n')
        print(time.strftime('%H:%M:%S'), 'eligible', n, 'excluded', x, 'pending', max(0, len(todo)-BATCH), flush=True)
        if not todo and os.environ.get('ONCE'):
            break
        if not todo:
            time.sleep(120)


if __name__ == '__main__':
    main()
