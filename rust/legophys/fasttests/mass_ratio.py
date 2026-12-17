"""Analytic heavy-on-light convergence set (report-only). Axis-aligned boxes resting exactly in contact (gap 0),
zero velocity; static contact forces are exact (each interface carries the weight above it; the bridge splits
the beam's weight equally between two symmetric supports).

Kinds (light unit body mass m0; the heavy body has mass r*m0, r in 1, 10, 100, 1000):
  plate  : light plate on the table, heavy box on the plate.
  stack3 : light plate, light plate, heavy box (three high).
  bridge : two light posts on the table, heavy beam spanning both.
Metrics, cold (ticks 1..20) and warm (ticks 181..200):
  penetration_um  = deepest overlap (-min signed gap) over all solver rows in the window.
  force_err       = max over interfaces of |F - F_exact| / F_exact at the window's last tick, F from the solver's
                    per-row impulses (z, summed per pair) / dt.
  sink_um         = largest downward drift of any body from its start pose.
usage (sweep table): python mass_ratio.py table [SWEEPS,...]   (runs each sweep value in a subprocess)
"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from lp_scene import Scene, box, TABLE_Z, G, DT, ABS_DENSITY

RATIOS = (1, 10, 100, 1000)
KINDS = ("plate", "stack3", "bridge")


def _dens(mass, half):
    return mass / (8 * half[0] * half[1] * half[2])


def build(kind, r):
    """Returns (scene, interfaces) with interfaces = [(lower, upper, exact_force_N)], body ids 1-based, table 0."""
    sc = Scene()
    plate = [0.016, 0.016, 0.0016]; m0 = ABS_DENSITY * 8 * plate[0] * plate[1] * plate[2]
    heavy = [0.008, 0.008, 0.0048]
    if kind in ("plate", "stack3"):
        z = TABLE_Z; bodies = []
        for _ in range(1 if kind == "plate" else 2):
            sc.add(box("mr_plate", plate, density=_dens(m0, plate)), [0, 0, z + plate[2]]); z += 2 * plate[2]
            bodies.append(m0)
        sc.add(box("mr_heavy", heavy, density=_dens(r * m0, heavy)), [0, 0, z + heavy[2]]); bodies.append(r * m0)
        n = len(bodies); faces = []
        for i in range(n):  # interface below body i+1 carries everything from i+1 up
            faces.append((i, i + 1, G * sum(bodies[i:])))
        return sc, faces
    post = [0.004, 0.004, 0.0048]; mp = m0
    beam = [0.024, 0.008, 0.0032]
    for x in (-0.016, 0.016):
        sc.add(box("mr_post", post, density=_dens(mp, post)), [x, 0, TABLE_Z + post[2]])
    sc.add(box("mr_beam", beam, density=_dens(r * mp, beam)), [0, 0, TABLE_Z + 2 * post[2] + beam[2]])
    W = G * r * mp
    return sc, [(0, 1, W / 2 + G * mp), (0, 2, W / 2 + G * mp), (1, 3, W / 2), (2, 3, W / 2)]


def measure(kind, r):
    sc, faces = build(kind, r)
    w = sc.build(); P0 = np.array(w.poses())
    out = {}
    for name, (t0, t1) in (("cold", (1, 20)), ("warm", (181, 200))):
        pen = 0.0
        while True:
            cur = int(round(w.time / DT))
            if cur >= t1:
                break
            w.step(1); cur += 1
            if cur < t0:
                continue
            rows = w.cached_pile_contact_geometry()
            pen = max([pen] + [-x["signed_gap_m"] for x in rows if x["solver_eligible"]])
        F = {}
        for x in rows:
            k = tuple(sorted(x["pair"]))
            F[k] = F.get(k, 0.0) + abs(float(np.array(x["solver_impulse_world_ns"])[2])) / DT
        err = max(abs(F.get((a, b), 0.0) - f) / f for a, b, f in faces)
        sink = float(-(np.array(w.poses())[:, 2] - P0[:, 2]).min())
        out[name] = dict(penetration_um=pen * 1e6, force_err=err, sink_um=sink * 1e6)
    return out


def scene_fn(kind, r):
    def fn():
        from scenes import result
        d = measure(kind, r)
        return result(True, d["warm"]["penetration_um"], 5.0, "um warm penetration (report-only; skin 5 um)",
                      **{f"{k}_{m}": v for k, dd in d.items() for m, v in dd.items()})
    fn.__doc__ = (f"REPORT (analytic): mass-ratio {r} '{kind}' heavy-on-light stack resting at gap 0; exact static "
                  "interface forces. Reports penetration, force error and sink, cold (t1-20) and warm (t181-200).")
    return fn


def register(SCENES):
    for k in KINDS:
        for r in RATIOS:
            SCENES[f"massratio_{k}_r{r}"] = (scene_fn(k, r), ("solver", "mass_ratio", "analytic", "report_only"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        print(json.dumps(measure(sys.argv[2], int(sys.argv[3]))))
        sys.exit()
    sweeps = (sys.argv[2].split(",") if len(sys.argv) > 2 else ["default", "4", "16", "64", "256"])
    print("kind ratio sweeps | cold pen um / force err / sink um | warm pen um / force err / sink um")
    for k in KINDS:
        for r in RATIOS:
            for s in sweeps:
                env = dict(os.environ)
                if s != "default":
                    env["LEGOPHYS_SUBSTEP_SWEEPS"] = s
                d = json.loads(subprocess.run([sys.executable, __file__, "one", k, str(r)], env=env, capture_output=True,
                                              text=True, check=True).stdout.strip().splitlines()[-1])
                c, wm = d["cold"], d["warm"]
                print(f"{k} {r} {s} | {c['penetration_um']:.2f} / {c['force_err']:.3f} / {c['sink_um']:.2f} | "
                      f"{wm['penetration_um']:.2f} / {wm['force_err']:.3f} / {wm['sink_um']:.2f}", flush=True)
