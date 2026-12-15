# Oracle configuration study and generator replay (Rapier 0.29, f64)

## Solver iteration mapping
In rapier 0.29, `num_solver_iterations` is the SUBSTEP count. `island_solver.rs` divides `dt` by it.
Each substep runs `num_internal_pgs_iterations` (default 1) PGS iterations and
`num_internal_stabilization_iterations` (default 1) stabilisation iterations.

The oracle's "8 solver iterations" therefore means **8 substeps of 0.25 ms**, each with 1 PGS
iteration and 1 stabilisation iteration.

## Geometry fidelity (oracle_geom.py; scene `oracle_geometry_fidelity`)
- **Exact:** boxes, hulls and unclipped cylinders (Rapier's implicit cylinder).
- **Clipped cylinders:** hull of exact-surface points kept by the clip half-spaces (n·x ≤ offset, body frame), including the clip/side intersection curve. The previous oracle IGNORED the clips, which added material.
- **Annular tubes:** N convex sectors with outer vertices on the circle and inner vertices at ri/cos(π/N), so no material lies outside the exact solid. N is chosen so the polygon sag is ≤ 5 µm.
  - 547 distinct primitives: material outside = 0.0 µm, maximum sag 4.93 µm.
  - Not measured: inward truncation where a clip plane cuts the chord edges (inward only, so it never adds material).
- **Internal sector faces:** A found contacts on them (pile_s426). Sector side faces are internal to the compound, so a contact appears there only when the other body has already penetrated the wall. Sectors are ~0.3 mm wide, so EPA can resolve a deep penetration sideways.
  - Option: `FASTTESTS_ANNULUS=trimesh` gives a closed oriented surface mesh with no internal faces (unclipped tubes only). It is volume-free, so deep penetration can tunnel. Not the default.

Re-run of every Rapier-dependent verdict with the fidelity fix (0.6.7 wheel):
- **Changed:** `pile_s16_b104_3070b`. Rapier now moves the body 1.66 mm (was 0.016), so its earlier hold was an oracle artefact. **Removed** from harvested.json.
- **Unchanged:** every other harvested hold. pile_s426 holds at 0.015 mm with inscribed geometry (A confirms a real second contact).
- **depenetrate_s209:** Rapier 0.16 mm.
- **depenetrate_s214:** Rapier 0.19 mm (was 0.48).
- **s203 partner wedge:** Rapier 0.007 mm; with legophys ingredients 10.3 mm.
- **s208 whole pile:** Rapier 0.008 / 0.08 mm.

## Configuration comparison
| config | 3-stack sink | 10-stack | slides | ladders | harvested holds (Rapier < limit) | generator replay s3/s4/s6 |
|---|---|---|---|---|---|---|
| **lu 0.001, 700 Hz** (current) | 0.009 mm | 0.062 mm | exact | hold | all | 0/3 (unsettled 37–59 mm worst path; s3 1.8 mm, s6 4.8 mm overlap) |
| lu 0.001, 700 Hz, corrective cap 100 mm/s | — | — | — | — | — | 0/3 (s4 hard motion; s3 unsettled) |
| lu 0.016, 30 Hz (Rapier defaults) | 3.4 mm | **collapses (87 mm)** | 0.15% | 0.02 mm creep | many lost (s14b27, s52b52, s73, s404, s410 >1 mm) | not run (inadequate) |
| lu 0.016, 100 Hz | 0.35 | **collapses** | ok | hold | most | not run |
| lu 0.016, 300 Hz | 0.082 | 0.455 | 0.01% | hold | all except s7 (1.38) | **2/3**; s6 tunnels to 130 mm overlap |
| lu 0.016, 700 Hz | 0.054 | 0.218 | 0.02% | hold | all except s7 (1.35) | 0/3 (unsettled; s6 2.6 mm overlap) |

Reading:
- Rapier's documented length_unit with its default 30 Hz softness cannot hold a 16 mm stack. A Lego-scale contact frequency (≥ 300 Hz) is required whatever the length_unit.
- No configuration makes Rapier reliably pass the real generator gate on these 30-part piles:
  - typical failures are a part that keeps rolling or sliding (no rolling resistance in Rapier) and deep overlaps from fast drops (1.8–130 mm);
  - lu 0.016 / 300 Hz passes 2/3 but tunnels on s6.
  So "Rapier passes our generator gate" is not an achievable reference behaviour with open-loop replay. The generation scenes therefore stay legophys-only gates on the generator's own criteria.

**Recommendation:** keep lu 0.001 / 700 Hz / 8 substeps as the default oracle for small-scene statics and holds (tightest sink, all analytic checks exact). Treat lu 0.016 / 300 Hz as the "documented-usage" cross-check: it agrees on every hold except s7, and s7 is therefore marked reference-sensitive. Do not use either as a generator-gate reference.
