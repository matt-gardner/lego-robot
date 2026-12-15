"""READ-ONLY: per-tick table rows for B's tilted solid cylinder (case 1), around a jitter
event: row count, eligible count, min/max gap (um), sum Pn, COM z (um), |v| and |w|.
usage: jitter_cylinder.py START COUNT"""
import json, math, sys
import numpy as np
import legophys as l
m = json.load(open('/mnt/dockyard/lego-canonical/piles-rust-v3/pieces/127.json'.replace('/mnt/dockyard/', '/mnt/dockyard/lego-robot-data/')))
s = m['shapes'][0]
m['shapes'] = [{'kind': 'cylinder', 'pose': s['pose'], 'radius_m': s['outer_radius_m'], 'half_length_m': s['half_length_m']}]
q = [0.69, 0.69, 0.2, 0.1]; n = math.sqrt(sum(x * x for x in q)); q = [x / n for x in q]
w = l.World.from_catalog_part(json.dumps(m), xyz=[0, 0, 0.05], wxyz=q)
w.step(int(sys.argv[1]))
for _ in range(int(sys.argv[2])):
    w.step(1)
    v = w.velocities()[0]; p = w.poses()[0]
    rows = w.cached_pile_contact_geometry()
    gaps = [r['signed_gap_m'] * 1e6 for r in rows]
    el = [r for r in rows if r['solver_eligible']]
    pn = sum(r['solver_impulse_world_ns'][2] for r in rows)
    xs = sorted(round(r['point_body1_m'][1] * 1e3, 2) for r in el)
    print(w.tick, 'rows', len(rows), 'elig', len(el), 'gap_um [%.2f, %.2f]' % (min(gaps), max(gaps)) if gaps else '', 'Pn %.3e' % pn,
          'z_um %.2f' % (p[2] * 1e6), '|v| mm/s %.4f' % (math.hypot(*v[:3]) * 1e3), '|w| %.4f' % math.hypot(*v[3:]), 'elig_y_mm', xs)
