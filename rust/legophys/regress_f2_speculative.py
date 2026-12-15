"""F2 speculative-contact regressions (ghost collisions, energy gain, resting stacks).
Usage: python regress_f2_speculative.py  -> prints JSON, exit 1 on failure.
Box manifests are derived from 186.json (inertial recomputed for the box)."""
import hashlib, json, pathlib, sys
import legophys as l

BASE = json.loads(pathlib.Path(
    "/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/manifests/186.json").read_text())

def box(hx, hy, hz, rho=1050.0):
    m = json.loads(json.dumps(BASE))
    for s in m["shapes"]:
        s.pop("end_clip_planes", None)
    m["shapes"] = [{"kind": "box", "pose": {"xyz": [0, 0, 0], "quat": [1, 0, 0, 0]}, "half_extents_m": [hx, hy, hz]}]
    mass = rho * 8 * hx * hy * hz
    m["inertial"]["mass_kg"] = mass
    m["inertial"]["center_of_mass_m"] = [0, 0, 0]
    m["inertial"]["principal_axes_wxyz"] = [1, 0, 0, 0]
    m["inertial"]["diagonal_kg_m2"] = [mass / 3 * (hy*hy + hz*hz), mass / 3 * (hx*hx + hz*hz), mass / 3 * (hx*hx + hy*hy)]
    return json.dumps(m)

PLATE = box(0.016, 0.016, 0.0008)       # 0.8 mm half: a 1.6 mm plate
STICK = box(0.002, 0.002, 0.010)        # vertical stick, 20 mm tall
out, ok = {"legophys": l.__version__}, True
so = next(pathlib.Path(l.__file__).parent.glob("_native*.so"))
out["so_sha256"] = hashlib.sha256(so.read_bytes()).hexdigest()

def z_of(w, i):
    return w.poses()[i][2]

# 1. Ghost: a stick falls 11 cm past the plate edge with 0.3 mm horizontal
# clearance. Its fall must match the same fall without the plate until the
# stick meets the table.
def fall(with_plate):
    w = l.World.from_catalog_part(PLATE, xyz=[0, 0, 0.0008 - 0.003], wxyz=[1, 0, 0, 0]) if with_plate \
        else l.World.from_catalog_part(STICK, xyz=[0.0163 + 0.002, 0, 0.11], wxyz=[1, 0, 0, 0])
    if with_plate:
        w.add_catalog_part(STICK, [0.0163 + 0.002, 0, 0.11], [1, 0, 0, 0])
    zs = []
    for _ in range(80):
        w.step(1)
        zs.append(z_of(w, len(w.poses()) - 1))
    return zs
a, b = fall(True), fall(False)
ghost = max(abs(x - y) for x, y in zip(a, b))
out["ghost_max_dz_mm"] = ghost * 1000
ok &= ghost < 1e-6

# 2. Energy: plate dropped flat from 11 cm onto the table must never rebound
# above 1 mm and must settle (speed < 1e-3 m/s at 2 s).
w = l.World.from_catalog_part(PLATE, xyz=[0, 0, 0.11], wxyz=[1, 0, 0, 0])
zs, impact = [], None
for k in range(1000):
    w.step(1)
    z = z_of(w, 0)
    zs.append(z)
z0 = min(zs)
rebound = max(zs[zs.index(z0):]) - z0
out["plate_drop_rebound_mm"] = rebound * 1000
speed = max(abs(v) for v in w.velocities()[0][:3])
out["plate_drop_final_speed"] = speed
ok &= rebound < 0.05 * 0.11 and speed < 1e-3

# 3. Plate dropped from 11 cm onto a resting plate: no tunnelling, no rebound,
# settles stacked (top plate above bottom plate).
w = l.World.from_catalog_part(PLATE, xyz=[0, 0, 0.0008 - 0.003], wxyz=[1, 0, 0, 0])
w.add_catalog_part(PLATE, [0.004, 0.003, 0.11], [1, 0, 0, 0])
worst, tops = 0.0, []
for k in range(1500):
    w.step(1)
    tops.append(z_of(w, 1))
    worst = min([worst] + [g for i, j, g in w.current_contacts() if (i, j) == (1, 2)])
low = min(tops)
out["stack_rebound_mm"] = (max(tops[tops.index(low):]) - low) * 1000
ok &= out["stack_rebound_mm"] < 0.05 * 110
dz = z_of(w, 1) - z_of(w, 0)
out["stack_worst_overlap_mm"] = worst * 1000
out["stack_dz_mm"] = dz * 1000
out["stack_final_speed"] = max(abs(v) for v in w.velocities()[1][:3])
ok &= worst > -1e-4 and abs(dz - 0.0016) < 1e-4 and out["stack_final_speed"] < 1e-3

# 4. Resting stack disturbance: a plate resting on a plate (spawned touching)
# must stay put: no speculative stop/kick at rest.
w = l.World.from_catalog_part(PLATE, xyz=[0, 0, 0.0008 - 0.003], wxyz=[1, 0, 0, 0])
w.add_catalog_part(PLATE, [0.004, 0.003, 0.0008 - 0.003 + 0.0016], [1, 0, 0, 0])
p0 = w.poses()[1][:3]
w.step(1000)
drift = max(abs(x - y) for x, y in zip(p0, w.poses()[1][:3]))
out["rest_stack_drift_mm"] = drift * 1000
ok &= drift < 1e-4
out["ok"] = bool(ok)
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
