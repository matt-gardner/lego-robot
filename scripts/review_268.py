"""#268 review set: exact + approximate tiers, comparison + radial exploded.

Stage 'build' (geometry venv): shapes, tier, fidelity, inertial per part.
Stage 'rust'  (legophys 0.6.1 python): import + 4 mm drop (+stack) per part.
Stage 'render'(geometry venv): 254-style comparison and radial exploded PNGs,
               captions with tier / shapes / max deviation / Rust status, locators.
"""
import json, math, os, sys, hashlib
from pathlib import Path
import numpy as np

OUT = Path(os.environ.get('REVIEW_OUT', '/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/current-review-268'))
LD = '/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source/ldraw'
CAP_MM = 0.5
# (part, intended tier)
PARTS = json.loads(os.environ.get('PARTS_268', '[]'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build():
    from so101 import rust_catalog_general as G
    src = G.Source(LD)
    OUT.mkdir(parents=True, exist_ok=True); os.chmod(OUT, 0o755)
    for pid, want in PARTS:
        tris, prims, deps = src.flatten_with_cylinders(pid)
        body, method = None, None
        if len(tris) and G.axis_aligned(tris):
            body = G.grid_boxes(tris, tris); method = 'exact_rectilinear' if body is not None else None
        if body is None and len(tris):
            a = G.prism_axis(tris)
            if a is not None:
                body = G.prism_bodies(tris, a); method = f'exact_prism_axis{a}' if body is not None else None
        full, _, _ = src.flatten(pid, intercept=False)
        tier = 'exact'
        if body is None:
            body, dropped = G.approximate_body(tris); method = 'approximate_coacd_16'; tier = 'approximate'
        shapes = body+prims
        f = G.fidelity(shapes, full)
        dev = max(f['source_to_shapes_max_mm'], f['shapes_to_source_max_mm'])
        exact_ok = dev < 0.35
        if tier == 'exact' and not exact_ok:
            tier = 'exact_method_deviates'
        status = 'passed' if (tier == 'exact' or (tier == 'approximate' and dev <= CAP_MM)) else 'failed_cap' if tier == 'approximate' else 'failed'
        for s in shapes:
            s.pop('_eq', None)
        inert = G.inertial(shapes, spacing=1.5e-4)
        rec = {'part_id': pid, 'intended': want, 'tier': tier, 'status': status, 'method': method,
               'shape_count': len(shapes), 'max_deviation_mm': round(dev, 3), 'fidelity': f, 'shapes': shapes,
               'inertial': inert, 'source_dependencies': deps}
        (OUT/f'{pid}.build.json').write_text(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)))
        np.save(OUT/f'{pid}.source.npy', full)
        print(pid, tier, status, len(shapes), round(dev, 2), flush=True)


def rust():
    sys.path.insert(0, '/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/simple-primitives-260')
    import legophys, legophys._native as nat
    import check_primitives_260 as H
    for pid, _ in PARTS:
        rec = json.loads((OUT/f'{pid}.build.json').read_text())
        if rec['status'] != 'passed':
            rust = {'tested': False, 'reason': 'not admitted (fidelity)'}
        else:
            part = {'shapes': [{k: v for k, v in s.items() if k not in ('source_primitive', '_eq')} for s in rec['shapes']],
                    'inertial': rec['inertial']}
            try:
                r = H.run(pid, part, legophys)
                rust = {'tested': True, 'engine': legophys.__version__, 'native_sha256': sha(nat.__file__), **r}
            except Exception as e:
                rust = {'tested': True, 'engine': legophys.__version__, 'import_status': 'error', 'error': str(e)[:300]}
        (OUT/f'{pid}.rust.json').write_text(json.dumps(rust))
        print(pid, {k: rust.get(k) for k in ('tested', 'import_status', 'drop_settled', 'stack_settled', 'error')}, flush=True)


def _admission_state(rec):
    """Real admission state: 'admitted (list-vN)' only if the latest published
    pile list contains this part with exactly these shapes; otherwise a candidate."""
    import glob
    lists = sorted((p for p in glob.glob('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v*.json')
                    if '.' not in Path(p).stem and not Path(p).with_name(Path(p).stem+'.WITHDRAWN.json').exists()),
                   key=lambda p: int(p.rsplit('-v', 1)[1][:-5]))
    if not lists:
        return 'CANDIDATE (not admitted)'
    d = json.loads(Path(lists[-1]).read_text())
    want = hashlib.sha256(json.dumps(rec['shapes'], sort_keys=True).encode()).hexdigest()
    for p in d['parts']:
        if p['part_id'] == rec['part_id']:
            if p.get('check', {}).get('shapes_sha256') == want:
                return f"admitted ({Path(lists[-1]).stem})"
            return f"CANDIDATE, not admitted ({Path(lists[-1]).stem} has different geometry)"
    return f"CANDIDATE, not admitted (not in {Path(lists[-1]).stem})"


def render():
    from PIL import Image, ImageDraw, ImageFont
    import importlib.util
    root = Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2')
    ns254 = {}
    exec(compile((root/'current-review-254/render_gallery.py').read_text(), 'r254', 'exec'), ns254)
    ns260 = {'__name__': 'r260'}
    exec(compile((root/'simple-primitives-260/render_radial.py').read_text(), 'r260', 'exec'), ns260)
    ns258 = ns260['r258']
    font = lambda n: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', n)
    items = []
    for pid, _ in PARTS:
        rec = json.loads((OUT/f'{pid}.build.json').read_text())
        rust = json.loads((OUT/f'{pid}.rust.json').read_text())
        src = np.load(OUT/f'{pid}.source.npy')
        meshes = [np.concatenate(ns260['mesh'](s)) for s in rec['shapes']]
        coll = np.concatenate(meshes)
        if not rust.get('tested'):
            rtxt = 'Rust import/drop: NOT TESTED (' + rust.get('reason', '') + ')'
        elif rust.get('import_status') != 'passed':
            rtxt = f"Rust {rust.get('engine')}: import FAILED ({rust.get('error', '')[:80]})"
        elif 'tipped_all_passed' in rust:
            nt = sum(t['passed'] for t in rust.get('tipped_settle', []))
            rtxt = (f"Rust {rust['engine']}: import passed; 4 mm drop {'settled' if rust['drop_settled'] else 'NOT settled'}; "
                    f"tipped solo settles {nt}/{len(rust.get('tipped_settle', []))} passed")
        else:
            rtxt = (f"Rust {rust['engine']}: import passed; 4 mm drop {'settled' if rust['drop_settled'] else 'NOT settled'}; "
                    f"2-copy stack {'settled' if rust['stack_settled'] else 'NOT settled'}")
        tier = {'exact': 'EXACT', 'approximate': 'APPROXIMATE', 'exact_method_deviates': 'EXACT METHOD DEVIATES'}[rec['tier']]
        verdict = _admission_state(rec) if rec['status'] == 'passed' else f"NOT admitted (> {CAP_MM} mm cap)" if rec['status'] == 'failed_cap' else 'NOT admitted'
        if rec['status'] == 'passed' and 'eligible' in rust and not rust['eligible']:
            verdict = f"geometry passed, NOT pile-eligible ({rust.get('failure_class', 'rust check failed').replace('_', ' ')})"
        caption = f"{tier} tier, {verdict}: {rec['shape_count']} shapes, max deviation {rec['max_deviation_mm']:.2f} mm. {rtxt}"
        # --- comparison (254 style)
        pts = np.concatenate([src.reshape(-1, 3), coll.reshape(-1, 3)])
        centre = (pts.min(0)+pts.max(0))/2
        span = float(np.linalg.norm(np.ptp(pts, axis=0)))*1.05   # full 3D diagonal: never crops
        ns254['SPAN'] = max(span, .012)
        canvas = Image.new('RGB', (1280, 1520), 'white'); d = ImageDraw.Draw(canvas)
        desc = next((e['description'] for e in json.loads(Path('/mnt/dockyard/lego-robot-data/lego-canonical/pieces/catalog.json').read_text())['parts'] if e['part_id'] == pid), '')
        d.text((40, 24), f'{pid} - {desc}'[:80], fill='#182331', font=font(27))
        colour = '#1d6b35' if rec['status'] == 'passed' and rust.get('eligible', True) else '#9b2c2c'
        y = 74
        for line in [caption[i:i+110] for i in range(0, len(caption), 110)]:
            d.text((40, y), line, fill=colour, font=font(20)); y += 26
        d.text((40, 158), 'SOURCE - exact original mesh', fill='#24384b', font=font(24))
        d.text((680, 158), f"COLLISION - {rec['shape_count']} shapes ({rec['method']})", fill='#24384b', font=font(20))
        for (name, elev, azim), top in zip(ns254['CAMERAS'], (216, 830)):
            d.text((40, top-28), name+' | identical camera and scale in both panels', fill='#596676', font=font(18))
            for left, tri in ((40, src), (680, coll)):
                canvas.paste(ns254['raster'](tri, centre, elev, azim), (left, top))
                d.rectangle((left, top, left+560, top+560), outline='#d5dbe2')
        d.text((40, 1420), 'Opaque CPU geometry views. Round shapes are native cylinders/tubes (tessellated only for display).', fill='#596676', font=font(18))
        d.text((40, 1448), 'Nominal ABS mass, friction 0.5, unmeasured. No grasp, clutch or hardware claim.', fill='#596676', font=font(18))
        comp = OUT/f'{pid}-comparison.png'; canvas.save(comp); os.chmod(comp, 0o644)
        # --- radial exploded
        com = np.asarray(rec['inertial']['center_of_mass_m'])
        size = float(np.ptp(coll.reshape(-1, 3), axis=0).max())
        moved = []
        for m in meshes:
            c = m.reshape(-1, 3).mean(0); dvec = c-com
            moved.append(m+(dvec*1.2 if np.linalg.norm(dvec) > 1e-6 else np.array([0, 0, .25*size])))
        n = len(meshes)
        colors = [ns258.colorsys.hls_to_rgb((.08+i*.618033988749895) % 1, .59, .65) for i in range(n)]
        rgb = [tuple(round(255*x) for x in c) for c in colors]
        img = Image.new('RGB', (1920, 1200), 'white'); d = ImageDraw.Draw(img)
        d.text((40, 24), f'{pid} - {desc}'[:90], fill='#182331', font=font(28))
        d.text((40, 70), caption[:150], fill=colour, font=font(19))
        d.text((40, 160), 'ASSEMBLED', fill='#24384b', font=font(23))
        ctx, _, _, _ = ns258.raster(meshes, colors, 560, 560); img.paste(ctx, (40, 210))
        d.text((660, 160), 'EXPLODED - radial from centre of mass, one common factor; overlaps allowed', fill='#24384b', font=font(22))
        ex, _, to_px, boxes = ns258.raster(moved, colors, 1220, 900)
        ed = ImageDraw.Draw(ex)
        for i, (lo, hi) in enumerate(boxes):
            ns258.numbered(ed, to_px([(lo[0]+hi[0])/2, hi[1]])+np.array([0, -16]), i+1, rgb[i])
        img.paste(ex, (660, 210))
        for j, s in enumerate(rec['shapes'][:30]):
            d.text((40, 800+j*22), f"{j+1}: {s['kind']}{' (clipped)' if s.get('end_clip_planes') else ''}", fill='#34495c', font=font(15))
        expl = OUT/f'{pid}-exploded.png'; img.save(expl); os.chmod(expl, 0o644)
        items.append({'part_id': pid, 'description': desc, 'tier': rec['tier'], 'status': rec['status'],
                      'component_count': rec['shape_count'], 'component_ids': list(range(1, n+1)),
                      'max_deviation_mm': rec['max_deviation_mm'], 'rust': {k: rust.get(k) for k in
                      ('tested', 'engine', 'native_sha256', 'import_status', 'mass_honored', 'drop_settled', 'stack_settled', 'reason', 'error')},
                      'build_record': str(OUT/f'{pid}.build.json'), 'build_record_sha256': sha(OUT/f'{pid}.build.json'),
                      'images': [{'role': 'comparison', 'path': str(comp), 'sha256': sha(comp), 'caption': caption},
                                 {'role': 'exploded', 'path': str(expl), 'sha256': sha(expl), 'caption': caption}]})
        print(pid, 'rendered', flush=True)
    loc = OUT/'locators.json'
    loc.write_text(json.dumps({'schema': 'catalog-review-locators-v2', 'allocation': '268', 'approximate_cap_mm': CAP_MM,
                               'exact_pass_mm': 0.35, 'items': items}, indent=1)); os.chmod(loc, 0o644)
    for p in OUT.iterdir():
        os.chmod(p, 0o644)
    print('locators', loc, sha(loc))


def build_rows():
    """Review records straight from converter rows + admission results (no re-derivation)."""
    from so101 import rust_catalog_general as G
    src = G.Source(LD)
    OUT.mkdir(parents=True, exist_ok=True); os.chmod(OUT, 0o755)
    rows = {}
    for f in os.environ['ROW_FILES'].split(':'):
        for l in Path(f).read_text().splitlines():
            if l.strip():
                r = json.loads(l); rows[r['part_id']] = r
    res_dir = Path(os.environ.get('RES_DIR', '/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/results2'))
    for pid, _ in PARTS:
        row = rows[pid]
        dev = max(row['fidelity']['source_to_shapes_max_mm'], row['fidelity']['shapes_to_source_max_mm'])
        shapes = [{k: v for k, v in s.items() if k != '_eq'} for s in row['shapes']]
        rec = {'part_id': pid, 'intended': 'random_recent', 'tier': 'exact', 'status': row['status'],
               'method': row['body_method'], 'shape_count': len(shapes), 'max_deviation_mm': round(dev, 3),
               'fidelity': row['fidelity'], 'shapes': shapes, 'inertial': G.inertial([dict(s) for s in shapes])}
        (OUT/f'{pid}.build.json').write_text(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)))
        full, _, _ = src.flatten(pid, intercept=False)
        np.save(OUT/f'{pid}.source.npy', full)
        rp = res_dir/f'{pid}.json'
        if rp.exists():
            r = json.loads(rp.read_text())
            if r.get('shapes_sha256') and r['shapes_sha256'] != hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest():
                rust = {'tested': False, 'reason': 'admission result is for older geometry'}
            else:
                rust = {'tested': True, 'import_status': r.get('import'), **r}
        else:
            rust = {'tested': False, 'reason': 'admission check pending'}
        (OUT/f'{pid}.rust.json').write_text(json.dumps(rust))
        print(pid, rec['shape_count'], rec['max_deviation_mm'], rust.get('tested'), rust.get('eligible'), flush=True)


if __name__ == '__main__':
    {'build': build, 'build_rows': build_rows, 'rust': rust, 'render': render}[sys.argv[1]]()
