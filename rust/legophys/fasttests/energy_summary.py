"""Summarise energy_balance.py json. usage: energy_summary.py FILE.json [EVERY]"""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1])); every = int(sys.argv[2]) if len(sys.argv) > 2 else 20
rows = d["rows"]
E = np.array([r["E"] for r in rows]); z = np.array([r["com_z_mm"] for r in rows]); sp = np.array([r["speed"] for r in rows])
print(f"body {d['body']} mass {d['mass_kg']*1e3:.3f} g, ticks {rows[0]['tick']}..{rows[-1]['tick']}")
print(f"E: start {E[0]*1e6:.3f} uJ  end {E[-1]*1e6:.3f}  max {E.max()*1e6:.3f} @ {rows[int(E.argmax())]['tick']}  min {E.min()*1e6:.3f}")
print(f"COM z: start {z[0]:.3f} mm, max {z.max():.3f} @ {rows[int(z.argmax())]['tick']} (t {rows[int(z.argmax())]['t']}), end {z[-1]:.3f}")
print(f"|v_com|: max {sp.max():.4f} @ {rows[int(sp.argmax())]['tick']} (t {rows[int(sp.argmax())]['t']})")
def g(r, k):
    return r.get(k, 0.0)
if "W_proj" in rows[0]:
    print(f"sum residual_KE {sum(r['residual_KE'] for r in rows)*1e6:.3e} uJ;  sum W_proj (pose corrections) {sum(g(r, 'W_proj') for r in rows)*1e6:+.4f} uJ;"
          f"  sum W_integrator {sum(g(r, 'W_integrator') for r in rows)*1e6:+.4f} uJ;  sum residual_PE {sum(g(r, 'residual_PE') for r in rows)*1e6:+.3e} uJ")
else:
    print(f"(old json, v_avg PE convention) sum residual_KE {sum(r['residual_KE'] for r in rows)*1e6:.3e} uJ;  "
          f"sum dPE+Wg {sum(r['dPE_minus_gravity'] for r in rows)*1e6:+.4f} uJ (projection + integrator term mixed)")
print(f"{'tick':>6} {'t':>7} {'|v|':>7} {'comz':>7} {'KEt':>7} {'KEr':>7} {'E-E0':>8} {'dE_nJ':>8} {'Wrows':>8}  top groups n/f/c nJ")
for k, r in enumerate(rows):
    if k % every and r["dE"] <= 2e-9:
        continue
    gs = sorted(r["groups"].items(), key=lambda kv: -abs(kv[1]["total"]))[:3]
    g = "  ".join(f"{a}: {v['normal']*1e9:+.1f}/{v['friction']*1e9:+.1f}/{v['couple']*1e9:+.1f}" for a, v in gs)
    print(f"{r['tick']:>6} {r['t']:>7.4f} {r['speed']:>7.4f} {r['com_z_mm']:>7.3f} {r['KE_trans']*1e6:>7.2f} {r['KE_rot']*1e6:>7.2f} "
          f"{(r['E']-E[0])*1e6:>8.3f} {r['dE']*1e9:>8.2f} {r['W_rows']*1e9:>8.2f}  {g}")
print("ticks with dE > +2 nJ:", [r["tick"] for r in rows if r["dE"] > 2e-9][:40], "count", sum(r["dE"] > 2e-9 for r in rows))
tot = {}
for r in rows:
    for a, v in r["groups"].items():
        t = tot.setdefault(a, [0.0, 0.0, 0.0, 0.0])
        t[0] += v["normal"]; t[1] += v["friction"]; t[2] += v["couple"]; t[3] += v["total"]
print("cumulative work (uJ) partner|phase: normal friction couple total")
for a, t in sorted(tot.items(), key=lambda kv: -abs(kv[1][3])):
    print(f"  {a:<38} {t[0]*1e6:+.4f} {t[1]*1e6:+.4f} {t[2]*1e6:+.4f} {t[3]*1e6:+.4f}")
pos = {}
for r in rows:
    for a, v in r["groups"].items():
        if v["normal"] > 0:
            pos[a] = pos.get(a, 0.0) + v["normal"]
print("positive normal work only (uJ):", {a: round(x * 1e6, 4) for a, x in sorted(pos.items(), key=lambda kv: -kv[1])})
