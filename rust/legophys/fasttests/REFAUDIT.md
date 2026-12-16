# Rapier reference audit

Every stored Rapier reference was re-derived from a fresh oracle run using the scene's own construction, duration
and metric (`audit_refs.py`, `audit_hardcoded_refs.py`; rows with full run parameters in
`outputs/physics-fasttests-001/refaudit/audit_refs.jsonl`). Oracle: Lego-scale Rapier 0.29 (rapier3d-f64),
friction_model=coulomb, default geometry tolerance 5e-6 m, dt 2 ms (0.5 ms for arm scenes), 8 solver iterations.

## coulomb_ref.json (49 entries; these set limits = max(base, 2 x ref))

| kind | n | construction / metric re-run | result |
|---|---|---|---|
| whole_pile (v26_*, c80*, b700/b740, triage_*) | 27 | states/<state> cold, poses + velocities, 2 s, mover motion in the 2nd second | 27/27 reproduce (26 bit-identical; v26_s501 0.0112 vs 0.011 and s536 0.1425 vs 0.142 are rounding of the stored value) |
| live (pile_s* harvested, s203, s401) | 21 | the scene's own live-oracle path with FASTTESTS_ORACLE_EXTRA=coulomb, scene duration | 21/21 bit-identical |
| pile_s208_full_cold_creep | 1 | whole pile, 1 s, max of #6/#8 | 0.0658 (#8) bit-identical |

No limit changes, no gate verdict flips.

## Hard-coded references

| scene | stored | re-derived | note |
|---|---|---|---|
| drop_cube_50mm rest penetration | 0.0015 mm | 0.0015 | matches (400 ticks) |
| drop_rebound_corner_on_brick (REPORT) | 0.0385 | 0.0385 | matches |
| v26_s524 details `rapier_mm` | 0.099 | Coulomb 0.070 (= coulomb_ref) | 0.099 is the Simplified-friction value; renamed `rapier_simplified_mm` |
| pressfit_pair_on_35deg_incline `rapier_transient_max_mm` | 0.21 | slide (225 ticks) 0.0029; impact (750) 18.5 transient / 15.4 final | the 0.21 had no recorded provenance; scene split (slide gated, impact REPORT), both now compute Rapier live. No verdict change (slide gate is legophys rel <= 0.1 mm). |

## Labels corrected (documentation only; gating used coulomb_ref already)

AUTHORITY overrides that quoted Simplified-friction numbers as "Rapier" now give the Coulomb value (and the
Simplified one): s524 0.070 (0.099), s501 0.011 (0.001), s674 0.021 (0.028), s678 0.113 (0.09), s671 0.155 (0.11),
s536 0.142 (0.03), s208 0.066.

Live-oracle scenes (rim, pinch, s14, pressfit, grasp jaw, harvested pile_s*) compute their reference in the same
run, so they cannot drift from the scene's setup.
