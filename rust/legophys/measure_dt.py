"""dt measurement (report-only). Env: LEGOPHYS_MEASURE_DT, LEGOPHYS_MEASURE_NO_SPEC.
1) F2 two-body repro for 3 s simulated: worst/final pair overlap, wall s per sim s.
2) Tunnelling threshold: a 1.6 mm or 3.2 mm thick plate (0.8 / 1.6 mm half) resting;
   a 2x2x20 mm stick dropped onto it from increasing heights; report the lowest
   impact speed that ends with the stick below/through the plate (final overlap > 0.1 mm)."""
import json, math, os, pathlib, sys, time
import legophys as l

R = json.loads(pathlib.Path("/mnt/dockyard/lego-robot-data/outputs/pile-overlap-repro-003/repro.json").read_text())
B = json.loads(pathlib.Path(R["bodies"][0]["manifest"]).read_text())
out = {"dt": float(os.environ.get("LEGOPHYS_MEASURE_DT", 0.002)), "speculative": "LEGOPHYS_MEASURE_NO_SPEC" not in os.environ}

def run_f2():
    b1, b2 = R["bodies"]
    w = l.World.from_catalog_part(pathlib.Path(b1["manifest"]).read_text(), xyz=b1["xyz"], wxyz=b1["wxyz"])
    w.add_catalog_part(pathlib.Path(b2["manifest"]).read_text(), b2["xyz"], b2["wxyz"])
    assert abs(w.dt - out["dt"]) < 1e-12
    n = round(0.01 / w.dt)
    worst, t0 = 0.0, time.perf_counter()
    for _ in range(300):
        w.step(n)
        worst = min([worst] + [g for a, b, g in w.current_contacts() if (a, b) == (1, 2)])
    wall = time.perf_counter() - t0
    final = min([g for a, b, g in w.current_contacts() if (a, b) == (1, 2)], default=0.0)
    return {"worst_mm": worst * 1e3, "final_mm": final * 1e3, "wall_s_per_sim_s": wall / 3.0}

def box(hx, hy, hz):
    m = json.loads(json.dumps(B))
    m["shapes"] = [{"kind": "box", "pose": {"xyz": [0, 0, 0], "quat": [1, 0, 0, 0]}, "half_extents_m": [hx, hy, hz]}]
    mass = 1050 * 8 * hx * hy * hz
    m["inertial"].update(mass_kg=mass, center_of_mass_m=[0, 0, 0], principal_axes_wxyz=[1, 0, 0, 0],
                         diagonal_kg_m2=[mass / 3 * (hy*hy + hz*hz), mass / 3 * (hx*hx + hz*hz), mass / 3 * (hx*hx + hy*hy)])
    return json.dumps(m)

STICK = box(0.004, 0.004, 0.0008)   # falling 8x8x1.6 mm tile
def tunnels(half, speed):
    plate = box(0.016, 0.016, half)
    h = speed * speed / (2 * 9.81)
    w = l.World.from_catalog_part(plate, xyz=[0, 0, half - 0.003], wxyz=[1, 0, 0, 0])
    top = 2 * half - 0.003
    w.add_catalog_part(STICK, [0.003, 0.002, top + 0.0008 + h + 1e-4], [1, 0, 0, 0])
    w.step(round((math.sqrt(2 * h / 9.81) + 0.4) / w.dt))
    z = w.poses()[1][2]
    over = max([-g for a, b, g in w.current_contacts() if (a, b) == (1, 2)], default=0.)
    return z - 0.0008 < top - 1e-4 or over > 1e-4  # through, or stuck > 0.1 mm inside

speeds = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
out["f2_pair"] = run_f2() if "SKIP_F2" not in os.environ else None
for half in (0.0004, 0.0008):
    hits = [v for v in speeds if tunnels(half, v)]
    out[f"tunnel_speeds_m_s_wall_{half*2e3:.1f}mm"] = hits
print(json.dumps(out))
