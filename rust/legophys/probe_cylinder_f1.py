"""Per-tick contact probe of helper B's solid-cylinder repro (read-only API).
usage: probe_cylinder_f1.py START END"""
import json, math, sys
import legophys as l
m = json.load(open('/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces/127.json'))
s = m['shapes'][0]
m['shapes'] = [{'kind': 'cylinder', 'pose': s['pose'], 'radius_m': s['outer_radius_m'], 'half_length_m': s['half_length_m']}]
h = math.sqrt(.5)
w = l.World.from_catalog_part(json.dumps(m), xyz=[0, 0, 0.05], wxyz=[h, h, 0, 0])
a, b = int(sys.argv[1]), int(sys.argv[2])
w.step(a - w.tick)
for _ in range(b - a):
    w.step(1)
    pos = w.poses()[0]; v = w.velocities()[0]
    cs = w.cached_pile_contact_geometry()
    rows = [(round(c['point_body1_m'][0] * 1e6, 1), round(c['point_body1_m'][1] * 1e3, 2), round(c['signed_gap_m'] * 1e6, 2),
             c['solver_eligible'], round(c['solver_impulse_world_ns'][2] * 1e6, 3), round(c['solver_impulse_world_ns'][0] * 1e6, 4)) for c in cs]
    print(w.tick, 'x_um', round(pos[0] * 1e6, 2), 'z_um', round(pos[2] * 1e6, 2), 'vx', round(v[0], 5), 'vz', round(v[2], 5), 'wy', round(v[4], 4),
          w.solver_contact_methods(), rows)
