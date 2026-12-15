"""F4 load probe with plain boxes: k light 32x32x1.6 mm plates (1.7 g each)
stacked on the table under one aligned heavy 32x32x3.2 mm plate of mass ratio r.
After 2 s, reports the worst overlap and the heavy plate's sink below ideal."""
import json, pathlib, sys
import legophys as l
B = json.loads(pathlib.Path("/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/manifests/186.json").read_text())
def box(hx, hy, hz, rho):
    m = json.loads(json.dumps(B))
    m["shapes"] = [{"kind": "box", "pose": {"xyz": [0, 0, 0], "quat": [1, 0, 0, 0]}, "half_extents_m": [hx, hy, hz]}]
    mass = rho * 8 * hx * hy * hz
    m["inertial"].update(mass_kg=mass, center_of_mass_m=[0, 0, 0], principal_axes_wxyz=[1, 0, 0, 0],
        diagonal_kg_m2=[mass/3*(hy*hy+hz*hz), mass/3*(hx*hx+hz*hz), mass/3*(hx*hx+hy*hy)])
    return json.dumps(m), mass
T = -0.003
light, ml = box(0.015, 0.0145, 0.0008, 1050)
bad, res = False, {}
for ratio in (2, 10, 50, 200):
    for k in (1, 2, 3):
        heavy, mh = box(0.016, 0.016, 0.0016, 1050 * ratio / 2)
        w = l.World.from_catalog_part(light, xyz=[0, 0, T + 0.0008], wxyz=[1, 0, 0, 0])
        for j in range(1, k):
            w.add_catalog_part(light, [0, 0, T + 0.0008 + 0.0016 * j], [1, 0, 0, 0])
        ideal = T + 0.0016 * k + 0.0016
        w.add_catalog_part(heavy, [0, 0, ideal], [1, 0, 0, 0])
        w.step(1000)
        worst = max([-g for a, b, g in w.current_contacts()], default=0.)
        sink = ideal - w.poses()[-1][2]
        drift = max(abs(p[0]) + abs(p[1]) for p in w.poses()); who = [round((abs(p[0])+abs(p[1]))*1e3,2) for p in w.poses()]
        bad |= worst > 1e-4
        print(f"ratio={mh/ml:5.0f} lights={k}: worst overlap {worst*1e3:.3f} mm, heavy sink {sink*1e3:.3f} mm, max xy drift {drift*1e3:.3f} mm per body {who}")
print("RED" if bad else "GREEN"); sys.exit(1 if bad else 0)
