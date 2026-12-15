"""Regression: s110 slot squeeze (3070bph1 thin wall between 0904 wall leaves
82/83). From the deterministic tick-15000 snapshot (warm-start squeeze ~65,
physical load ~1e-5) step 200 ticks: body 93 must stay at rest and no row of
body 93 may keep an impulse > 1 (the unfixed engine ejects at tick 15092,
757 m/s). Exit 0 = GREEN."""
import sys, legophys as l
S = '/mnt/dockyard/lego-robot-data/outputs/pile-ejection-f4e-001/pre-onset-tick15000.snapshot'
snap = open(sys.argv[1] if len(sys.argv) > 1 else S, 'rb').read()
try:
    w = l.World.restore(snap)
except Exception:
    w = l.World.restore(snap.decode())
worst_v, worst_j = 0., 0.
for k in range(200):
    w.step(1)
    v = w.velocities()[92]
    worst_v = max(worst_v, sum(x * x for x in v[:3]) ** .5)
    if k >= 20:
        worst_j = max([worst_j] + [sum(x * x for x in r['solver_impulse_world_ns']) ** .5 for r in w.cached_pile_contact_geometry() if 93 in r['pair']])
ok = worst_v < 0.1 and worst_j < 1.
print('GREEN' if ok else 'RED', 'max |v| m/s', round(worst_v, 4), 'max row impulse after 20 ticks', f'{worst_j:.2e}')
sys.exit(0 if ok else 1)
