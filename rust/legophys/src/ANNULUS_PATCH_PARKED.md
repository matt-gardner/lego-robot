# Annulus patches: parked, default OFF (branch helper/physics-a2/bore-entry)

These are exact flat-tube-end contact patches. Both are off by default. Opt in per layer:

- `LEGOPHYS_ANNULUS_PATCH=1`: annulus ∩ box/hull face (`Tube::annulus_patch`, `flat_patch::patch_axes`).
- `LEGOPHYS_ANNULUS_CAP_PATCH=1`: annulus ∩ stud cap (`Tube::annulus_cap_patch`).

Tests force both on per thread (`FORCE_ANNULUS`).

## Commits

| Commit | Change |
|---|---|
| cb9f8ff | Box/hull patch, diagonal tube-frame extremes, `ring_edge` kept |
| 84ed3ff | Accept against the exact deepest point; `reduce_axes` |
| 20881af | Stud-cap patch |
| cb7020e | Pass-through test via the far face / far cap |
| (this commit) | Parked: default off |

## Unit evidence

- **Tilt sweep** (800 poses, box + hull, 0–2.56°, 1e-5 rad nudge): max support-point jump 1.94e-2 mm. The motion is continuous (half-nudge test) and the sweep has 0 jumps. The patch is used at every tilt below END_ON.
- **Lobe split/merge** (bar across the bore, 900 offsets): 0 jumps > 0.01 mm.
- **Patch → ring switch** at the onset of pass-through (r4/1976 box): 0.86 mm jump, depth −0.3919 → −0.3992. The step is the deepest point dropped under the band rule.
- **Cap patch:** depth within the band of brute force; max jump 3.2e-5 mm.
- **Completeness survey:** seeds 1430–1434 go from 6 uncovered regions to 0.

## Why parked: --slow regressions

`--slow` vs 0.6.12-baseline on 20881af: 118/130, against a baseline of 123/130. The failing scenes, rerun on cb7020e with each off-switch:

| Scene | Both on | Cap off | Both off |
|---|---|---|---|
| stack_place_3003_on_3003 | FAIL 0.152 | PASS 0.032 | PASS 0.031 |
| stack_place_3003_on_3003_press | FAIL 0.161 | FAIL 0.107 | FAIL 0.110 (base 0.192) |
| arm_with_catalog_brick_identity | FAIL | FAIL | PASS |
| pile_s426_b39_3068bp0k | FAIL 0.383 | FAIL 0.383 | PASS 0.028 |
| ring_tilt_plate_on_two_tubes | FAIL | FAIL | PASS |
| pile_s14_b27 (report) | 16.4 | 16.7 | 8.56 (0.6.13: 4.36) |
| s110 | FAIL 0.112 | FAIL | FAIL (known) |

## Finding (solver side)

Adding exact, equal-depth support points to a flat resting end destabilises PGS. The same effect was seen earlier in s14_b20 with sampled extras.

Wheels and triage logs are in `outputs/physics-a-wheels/annulus-cb7020e/` and `annulus-20881af/`.
