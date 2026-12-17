"""Summarise the jaw-mu sweep: grasp_stress JSONs (holding metrics) per mu x part, as a table.
usage: mu_sweep_summary.py DIR"""
import glob, json, os, sys

D = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(D, "mu*_*.json"))):
    mu, part = os.path.basename(f)[2:-5].split("_")
    r = json.load(open(f))
    sp = r.get("slip_per_phase_max_m", {})
    pl = r.get("place", {})
    rows.append((part, float(mu), r.get("status"), r.get("lift_m"), r.get("hold_slip_m"),
                 max((sp.get(k, 0) for k in ("lift", "hold", "transport", "transport_settle", "place")), default=None),
                 r.get("jaw_loads_after_lift"), pl.get("xy_error_mm"), pl.get("tilt_deg"),
                 (r.get("release_check") or {}).get("outcome"), r.get("mass_kg")))
print(f"{'part':>6} {'mu':>5} {'status':>8} {'lift_mm':>8} {'hold_slip_um':>12} {'carry_slip_um':>13} {'jaw_N':>13} {'place_xy':>8} {'tilt':>6} {'release':>18} {'g':>5}")
for p, mu, st, lift, hs, cs, jl, xy, tl, rc, m in sorted(rows):
    f = lambda v, s=1e3, d=2: "-" if v is None else f"{v*s:.{d}f}"
    print(f"{p:>6} {mu:>5} {str(st):>8} {f(lift):>8} {f(hs,1e6,3):>12} {f(cs,1e6,1):>13} "
          f"{('-' if not isinstance(jl, list) else '/'.join(f'{x:.2f}' for x in jl)):>13} {f(xy,1):>8} {f(tl,1):>6} {str(rc):>18} {f(m):>5}")
