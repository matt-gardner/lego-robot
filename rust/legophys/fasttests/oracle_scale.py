"""Oracle-scale validation: Rapier resting sink, stack jitter, analytic slides, and every
Rapier-confirmed scene re-run under a given oracle config. usage: python oracle_scale.py [json-extra]"""
import sys, json, math
sys.path.insert(0, '/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests')
from scenes import *
import scenes
extra = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
_orig = oracles.rapier_run


def patched(*a, **k):
    e = dict(k.pop("extra", None) or {})
    e.update(extra)
    return _orig(*a, extra=e, **k)


oracles.rapier_run = patched
h = [0.008, 0.008, 0.0048]
for n in (3, 10):
    sc = Scene()
    for i in range(n):
        sc.add(box("b", h), [0, 0, TABLE_Z + h[2] * (2 * i + 1)])
    fr = oracles.rapier_run(sc, 2500, fixed=(), record_every=50)
    Z = np.array([[b[2] for b in f['bodies']] for f in fr])
    V = np.array([[np.linalg.norm(b[7:10]) for b in f['bodies']] for f in fr])
    print(f"stack_{n}: max sink {((Z[0] - Z).max()) * 1e3:.4f} mm, drift 1-5 s {(np.abs(Z[20:] - Z[20]).max()) * 1e3:.5f} mm, end max |v| {V[-1].max():.2e}")
for th in (30, 35):
    sc, d = incline_scene(math.radians(th), s=0.2, length=0.24)
    fr = oracles.rapier_run(sc, 250, record_every=5)
    t = np.array([f["tick"] for f in fr]) * DT
    p = np.array([f["bodies"][1][:3] for f in fr])
    mm = (t >= 0.05) & (t <= 0.45)
    a = 2 * np.polyfit(t[mm], (p[mm] - p[0]) @ d, 2)[0]
    ref = -G * (math.sin(math.radians(th)) - 0.5 * math.cos(math.radians(th)))
    print(f"incline {th}: rapier a {a:.4f} analytic {ref:.4f} err {abs(a - ref) / abs(ref) * 100:.2f}%")
for name in ["s203_wedge_partner_dynamic"] + [n for n in SCENES if n.startswith("pile_") or n.startswith("m1_ladder")]:
    r = SCENES[name][0]()
    d = r["details"]
    print(f"{name}: lego {r['metric']:.4g} limit {r['limit']} | rapier {d.get('rapier_target_mm', d.get('rapier_moved_mm'))}"
          f" ingredients {d.get('rapier_legophys_ingredients_mm')}", flush=True)
