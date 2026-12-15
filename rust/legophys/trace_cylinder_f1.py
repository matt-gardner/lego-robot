"""Read-out of helper B's solid-cylinder repro (unchanged input) at 0.02 s resolution.
Prints t, z, v, w and kinetic+potential energy (manifest inertia as loaded)."""
import json, math, sys
import legophys as l
m = json.load(open('/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces/127.json'))
s = m['shapes'][0]
m['shapes'] = [{'kind': 'cylinder', 'pose': s['pose'], 'radius_m': s['outer_radius_m'], 'half_length_m': s['half_length_m']}]
h = math.sqrt(.5)
w = l.World.from_catalog_part(json.dumps(m), xyz=[0, 0, 0.05], wxyz=[h, h, 0, 0])
p = w.body_mass_properties()[0]; M = p['mass_kg']; I = p['tensor_kg_m2']
print('mass', M, 'tensor', I, 'com', p['center_of_mass_m'])
for k in range(int(sys.argv[1]) if len(sys.argv) > 1 else 75):
    w.step(10)
    pos = w.poses()[0]; v = w.velocities()[0]
    print(round(w.time, 3), [round(x, 5) for x in pos], [round(x, 4) for x in v])
