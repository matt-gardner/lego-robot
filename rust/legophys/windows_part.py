"""Max speed per 1.25 s window for one part/orientation, sweep start pose (z0 + radius).
usage: windows_part.py PART ORIENT SECONDS"""
import json, math, sys
import legophys as l
B = '/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/'
ROT = {'tip_x_90': ([1, 0, 0], 90), 'tip_y_90': ([0, 1, 0], 90), 'tip_xy_45': ([1, 1, 0], 45)}
part, o = sys.argv[1], sys.argv[2]
text = open(B + 'manifests-rejected/%s.json' % part).read()
z0 = json.load(open(B + 'results2/%s.json' % part))['repro']['upright']['start_xyz'][2]
ax, deg = ROT[o]; n = math.sqrt(sum(a * a for a in ax)); s = math.sin(math.radians(deg) / 2)
q = [math.cos(math.radians(deg) / 2)] + [a / n * s for a in ax]
rad = l.World.from_catalog_part(text, xyz=[0, 0, 0], wxyz=[1, 0, 0, 0]).body_mass_properties()[0]['collision_radius_m']
w = l.World.from_catalog_part(text, xyz=[0, 0, z0 + rad], wxyz=q)
out = []
for k in range(int(float(sys.argv[3]) / 1.25)):
    lin = ang = 0.
    for _ in range(625):
        w.step(1); v = w.velocities()[0]
        lin = max(lin, math.hypot(*v[:3])); ang = max(ang, math.hypot(*v[3:]))
    out.append((round((k + 1) * 1.25, 2), round(lin * 1e3, 3), round(ang, 4)))
print(l.__file__, out)
