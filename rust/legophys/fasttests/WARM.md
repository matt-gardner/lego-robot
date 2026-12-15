# Warm extraction (data-helper snapshot reruns, same-build restores only)

`warm_harvest.py` restores a pile snapshot only on the build that wrote it (guarded by the native
sha), runs it for 1 s, and ranks the bodies that move. It then runs the Lego-scale Rapier reference
on the whole pile from the same poses and velocities. Rapier gets no warm-start impulses, because
no portable representation of them exists. `warm_harvest_all.sh` covers outputs/physics-fasttests-001/warm/.

## Results at tick 12000 (mid-settle), 1 s

| build | seed | top legophys movers (mm in 1 s) | Rapier, same bodies (mm) | legophys median / Rapier median (mm) |
|---|---|---|---|---|
| simpf 3fa9166 | 201 | 0.04–0.06 | 0.9–9.3 | 0.009 / 0.79 |
| simpf | 203 | ≤0.013 | 0.03–0.97 | 0.003 / 0.69 |
| simpf | 206 | ≤0.02 | 0.44–0.80 | 0.006 / 0.11 |
| simpf | 207 | ≤0.15 | 0.2–2.3 | 0.008 / 0.11 |
| 0.6.7 | 205 | ≤0.07 | 0.02–0.64 | 0.002 / 0.09 |
| 0.6.7 | 208 | **0.48–0.65** | 0.02–1.7 | 0.17 / 0.14 |
| 0.6.7 | 210 | ≤0.20 | 0.02–1.6 | 0.004 / 0.10 |
| 0.6.7 | 214 | 0.43–0.67 | 0.33–0.54 | 0.03 / 0.06 |

- **simpf piles are quieter warm than the reference.** No body creeps where Rapier holds it.
- **0.6.7 seed 208 has warm creepers that Rapier holds:**
  - #8 6396 moves 0.53 mm (Rapier 0.09);
  - #6 19729p02 moves 0.48 mm (Rapier 0.02).
- **Seed 214** moves together in both engines, so it is not a defect.
- **Cut out cold from the same state, the creep disappears:**
  - #6 moves 0.022 mm (Rapier 0.001);
  - #8 moves 0.6 mm, but Rapier moves 0.37 mm, so it is not clean.
- The 0.6.7 creep therefore needs the warm state: velocities plus warm-start impulses. That is consistent with M1/M2 being collective, and with Physics A's moving-partner finding.

## Implication / API request
A warm scene restored from a snapshot only tests the build that wrote it. A new build reports SKIP.
To make warm creep a build-independent regression test, the engine needs a portable warm-state
interface (an engine change, owned by A/B):
- `World.set_velocities(list[[vx,vy,vz,wx,wy,wz]])`, which would at least carry body velocities into cold
  extractions; and/or
- an export/import of the warm-start contact impulses keyed by (body a, body b, leaf a, leaf b,
  local point), applied when the matching manifold is rebuilt.
