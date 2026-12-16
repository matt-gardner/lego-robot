# s54 thin-slab over-report: before/after (helper/physics-a2/tube-overreport @6cf1795)

Scene: pile_s54_b18_63864px1 harvested extract. Pair (2,3) is 63864px1 (engine 2) against 700b (engine 3).
- The independent oracle is `s54_indep.py`: 4000 points sampled inside each 63864px1 leaf, tested against the exact 700b annulus solid (r_in 2.4, r_out 3.2, h 4.0 mm), giving the max escape depth.
- The engine figure is `current_contacts_with_methods` (native-annular-finite-search). The cached rows equal it one tick later.
- Build: cap-point-reach + fix.
- "Fix off" means `LEGOPHYS_RING_NO_SLAB_BOUND=1`.
- Note: the sampled oracle is a lower bound, ±a few µm per run (random samples).

| Tick | Engine depth, fix off (mm) | Engine depth, fix (mm) | Independent true depth (mm) |
|---|---|---|---|
| 1 | −1.721 | −0.037 | 0.028–0.062 |
| 5 | −1.778 | −0.012 | 0.005–0.078 |
| 356 | (−1.815 on rc-0614)* | −0.010 | 0.002–0.014 |
| 357 | (−1.671 on rc-0614)* | −0.007 | 0.003–0.030 |
| 358 | (−1.752 on rc-0614)* | −0.006 | 0.004–0.059 |

\* The late episodes appear on rc-0614 (with D1). They are taken from s54_over.py on rc-0614 bceab95 before the fix.

Episode counts (ticks with a row deeper than 0.5 mm on pair (2,3), per 1000):

| Build | Count |
|---|---|
| cap-point-reach + fix | 0 |
| cap-point-reach, fix off | 10 |
| rc-0614 + D1 + fix | 0 |
| rc-0614 + D1, fix off | 52 |
| rc-0614 + D1 (bceab95) | 43 |

D1 one-sided fires on rc-0614: 0 with the fix, 18 with it off.

pile_s54_b18_63864px1 on rc-0614 + fix: 0.734 PASS (0.815 with the fix off).

## Root cause
`tube.rs` `ring()` (cuboid) and `ring_hull()` (hull) emitted end-ring samples with `gap = -axis·q - half[i]` and never checked that the sample lies inside the box/hull.
- 63864px1 leaf 2 is a plate, half 11.6 × 0.6 × 0.2 mm. Its 0.6 axis lies along the 700b axis, and it grazes the tube's outer wall.
- The tube end at y = 4.0 is past the plate's far face (2.97 + 0.6), which gave gap −1.63 mm for a point outside the plate.

Fix: a penetrating sample must be inside the slab, i.e. `gap >= -2·half[i]`; for hulls, `contains_local_point`. This is exact geometry with no threshold. The real wall graze goes to tilted_line, about 0.03 mm.

Unit test: `tube::ring_ignores_samples_past_a_thin_slab`, using the exact s54 geometry.
- With the fix: passes; ring is empty and the deepest tube_contacts row is > −0.1 mm.
- Fix off: fails with "past-slab end rows: [-1.63]".
- A genuine in-slab end still gets its ring.

Lib tests: 108/108.
