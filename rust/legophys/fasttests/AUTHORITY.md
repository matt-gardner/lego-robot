# Oracle authority per scene

What each verdict rests on: **analytic** (closed form / exact LP), **rapier-held** (Lego-scale Rapier, geometry fidelity <= 5 um, holds or separates the identical scene), **invariant** (engine-independent bound or bit identity), **legophys-only** (legophys's own acceptance, no external reference), **report-only**.

| scene | authority | what it checks |
|---|---|---|
| incline_stick_20deg | analytic | Cube μ=0.5 on 20° slope (cone fraction 0.73): Coulomb says it sticks. |
| incline_stick_088cone | analytic | Cube on slope needing 0.88 of the cone (the M1 utilisation level): must stick. |
| incline_stick_095cone | analytic | Cube on slope needing 0.95 of the cone: must stick. |
| incline_slide_gap_sweep | analytic | Cube on a 35° slope (μ 0.5 -> must slide, a = g(sinθ-μcosθ)) started at normal gaps 0, 1 nm, 4.9-6.9 nm, 1 µm, 10 µm and -1 µm (penetration). Analytically every case slides. 0.6.5-0.6.7 and simpf freeze the cube COMPLETE |
| crossed_walls_s10_report | report-only | REPORT-ONLY (B): 65552p01 wall spawned 12.5 mm through 2408p02's thin slab hull (s10_0005 t=5 on 0.6.8). Both bodies free on the real table, 2 s. Reports the pair's overlap; Lego-scale Rapier does not resolve it either ( |
| incline_slide_35deg | analytic |  |
| incline_slide_30deg | analytic |  |
| drop_cube_50mm | analytic |  |
| thin_plate_drop_flat | invariant (overlap bound) |  |
| thin_plate_drop_edge45 | invariant (overlap bound) |  |
| thin_plate_drop_corner | invariant (overlap bound) |  |
| stack_3 | analytic |  |
| stack_10 | analytic |  |
| pyramid_3_2_1 | analytic |  |
| offset_stack_hold_45pct | analytic | COM 5% of length inside the support edge: statics says it holds. |
| offset_stack_topple_55pct | analytic | COM 5% of length beyond the support edge: statics says it topples. |
| m1_ladder_088cone | analytic | Static LP needs 0.88 of the cone (the s203 level) -> must hold, creep ~0. |
| m1_ladder_060cone | analytic |  |
| m1_ladder_infeasible_slides | analytic | Same wedge at phi=40° where the LP needs 2.75x the cone: that pose has no static solution, so the brick must leave it (it slips/rotates ~2° into a nearby face-supported pose; Rapier reference does the same: ~1.5°, 0.5 mm |
| m1_face_wedge_48_76 | analytic | Brick lying flat on the 48° face with its edge against the 76° wall: statically trivial (frictionless equilibrium exists); must rest with zero drift. |
| m1_lone_slope_slides | analytic | Control for the wedge: the same brick on the 48° face alone must slide (tan48 > μ). |
| pressfit_3003_on_3003_rest | legophys-only (rest criterion) | Catalog 2x2 brick seated on another (studs in tube/walls): rests with no drift or sink. |
| pressfit_pair_on_35deg_incline | legophys-only (rest criterion) | Seated 3003 pair on a 35° slope (beyond the 26.6° friction angle): the pair slides, but the studs lock the top brick to the bottom one, so their relative pose must not change (<0.1 mm). |
| edge_plate_1126pt0_on_65559 | legophys-only (rest criterion) | s123 parts: thin 1126pt0 on 65559, overhanging one edge with its COM 30% inside. Must rest. |
| edge_plate_3023_on_3003_yaw30 | legophys-only (rest criterion) |  |
| edge_plate_3020_on_3003 | legophys-only (rest criterion) |  |
| tube_lying_on_table | analytic | Annular tube (r 3.2/2.4 mm, 16 mm) lying on the table: rests, no rolling, no sinking. |
| bar_30374_drop_comes_to_rest | legophys-only (rest criterion) | Catalog bar 30374 (3.2 mm round, 32 mm) dropped lying from 10 mm: must come to rest (speed < 1 mm/s after 2 s) without rolling away (< 5 mm) or sinking (< 0.1 mm). |
| cylinder_rolls_down_10deg | analytic | Solid round bar rolling down a 10° slope (μ 0.5 allows pure rolling). Analytic a = (2/3) g (sinθ - (r_r/R) cosθ), rolling resistance r_r = 1e-5 m nominal. Tolerance 5%. |
| phantom_65559_on_table | invariant (overlap <= 0.1 mm) | B: single 65559 (s123 pieces) on the real table at a logged pose with a 5e-7 rad tilt. On 0.6.7 the tube side-wall fallback reports a phantom table overlap of 175 mm (native-annular-finite-search). Pass: worst current_co |
| arm_pick_primitive_after100 | report-only: legacy primitive pick; does not exercise catalog-pile contact | REPORT-ONLY: legacy primitive pick; does NOT exercise catalog-pile contact and is NOT grasp coverage. Primitive 3001 bricks dropped per outputs/solid_brick_v1/after-100/drops.json (100 bodies), 1300 settle ticks, then th |
| arm_robot_only_identity | invariant (bit-identical to 0.6.6 golden) | Robot-only compiled arm (arm-catalog-append fixture): 8-tick hold then an 800-tick driven move. |
| arm_with_catalog_brick_identity | invariant (bit-identical to 0.6.6 golden) |  |
| pile_s25_b75_30182 | rapier-held | Harvested: live40-066-4afae4c__failed_attempt_s25_0001.json body 75 (30182) + contact partners [46, 65, 72] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.44 mm in 2 s). [limit |
| pile_s14_b20_4864ap12 | rapier-held | Harvested: live40-066-4afae4c__failed_attempt_s14_0001.json body 20 (4864ap12) + contact partners [2, 10, 24] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.18 mm in 2 s). [lim |
| pile_s49_b56_3009p17 | rapier-held | Harvested: live41-80-066-4afae4c__failed_attempt_s49_0001.json body 56 (3009p17) + contact partners [21, 44, 52] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.22 mm in 2 s). [ |
| pile_s52_b39_24299p01 | rapier-held | Harvested: live41-80-066-4afae4c__failed_attempt_s52_0001.json body 39 (24299p01) + contact partners [1, 4, 7] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.43 mm in 2 s). [li |
| pile_s54_b18_63864px1 | rapier-held | Harvested: live41-80-066-4afae4c__failed_attempt_s54_0001.json body 18 (63864px1) + contact partners [17] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.26 mm in 2 s). [limit = |
| pile_s65_b69_u8004d | rapier-held | Harvested: live41-80-066-4afae4c__failed_attempt_s65_0001.json body 69 (u8004d) + contact partners [38, 57, 64] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.38 mm in 2 s). [l |
| pile_s210_b58_3069bpzi | rapier-held | Harvested: v22-067-s200-279__failed_attempt_s210_0001.json body 58 (3069bpzi) + contact partners [44, 53] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.28 mm in 2 s). [limit = |
| pile_s214_b60_26603px0 | rapier-held | Harvested: v22-067-s200-279__failed_attempt_s214_0001.json body 60 (26603px0) + contact partners [46] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.08 mm in 2 s). [limit = max |
| pile_s7_b71_3001p03 | rapier-held (CONFIG-SENSITIVE: lu 0.016/300 Hz cross-check moves it 1.38 mm) | Harvested: live40-066-4afae4c__failed_attempt_s7_0001.json body 71 (3001p03) + contact partners [47, 113, 122] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s). [li |
| pile_s14_b27_3070bp0s | Coulomb-PHYSICAL (Coulomb Rapier moves 1.73 mm > 1.0 limit; Simplified 0.15) | Harvested: b065__failed_attempt_s14_0001.json body 27 (3070bp0s) + contact partners [24, 46] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.15 mm in 2 s). [limit = max(base, 2  |
| pile_s3_b118_7567 | rapier-held | Harvested: b065__failed_attempt_s3_0001.json body 118 (7567) + contact partners [68, 127] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.07 mm in 2 s). [limit = max(base, 2 x C |
| pile_s52_b52_60237 | rapier-held | Harvested: live41-80-065-release__failed_attempt_s52_0001.json body 52 (60237) + contact partners [7, 71, 95, 101] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s). |
| pile_s73_b80_2408 | rapier-held | Harvested: live41-80-065-release__failed_attempt_s73_0001.json body 80 (2408) + contact partners [38, 50, 51, 77, 89, 95, 101, 102, 114, 120, 125] free, contact ring frozen, real table, cold from final poses. Rapier refe |
| pile_s19_b99_3622p06 | rapier-held | Harvested: live40-f4e-patchf-65f558f__failed_attempt_s19_0001.json body 99 (3622p06) + contact partners [16, 21, 40] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s |
| pile_s426_b39_3068bp0k | rapier-held | Harvested: v11_seed_00426__failed_attempt_s426_0001.json body 39 (3068bp0k) + contact partners [11] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s). [limit = max(b |
| pile_s410_b25_2408p04 | rapier-held | Harvested: v11_seed_00410__failed_attempt_s410_0001.json body 25 (2408p04) + contact partners [14, 40, 41, 57, 69] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s). |
| pile_s404_b68_3068bpx9 | rapier-held | Harvested: v11_seed_00404__failed_attempt_s404_0001.json body 68 (3068bpx9) + contact partners [36, 82, 99] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.00 mm in 2 s). [limit |
| pile_s433_b60_3069bp0j | rapier-held | Harvested: v11_seed_00433__failed_attempt_s433_0001.json body 60 (3069bp0j) + contact partners [34] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.00 mm in 2 s). [limit = max(b |
| s203_wedge_3005p07 | analytic (A's 3D static LP: 0.86 of cone) | s203 tick 14000 body 21 (3005p07) between 88393 and 30145p01, neighbours frozen. Physics A's static_lp.py: static solution needs 0.86 of the cone -> must hold. |
| s203_wedge_partner_dynamic | Coulomb-PHYSICAL (Simplified-friction Rapier holds 0.007 mm; Coulomb Rapier moves 10.25 mm, like legophys) | s203 tick14000: 3005p07 (#21) plus its 76° wall partner 30145p01 (#9) dynamic; #9's and #21's other contacts (#2 88393, #6, #32) frozen, real table. Physics A: #9 tips on sparse support and releases #21 (pile creep 0.6 m |
| s110_squeeze_warm_snapshot | legophys-only (cross-build snapshot; SKIP if unrestorable) | B's s110 tick-15000 WARM snapshot (warm-start squeeze ~65 on the 0904 slot rows, written by F4e native fecdd1c7). Mirrors rust/legophys/regress_s110_squeeze.py: 200 ticks, body 93 must stay below 0.1 m/s (unfixed engines |
| s123_edge_plate_1126pt0 | legophys-only (Rapier also jitters: NOT reference-confirmed) | s123 end state (v8-065, dumped on 0.6.5): thin 1126pt0 (#44) plate hull overhanging the top edge of 65559 (#19) box leaf. #44 free, its contact ring (incl. #19) frozen, real table, cold. Must rest: drift < 0.05 mm, tilt  |
| pile_s208_full_cold_creep | rapier-held | 0.6.7 v22 seed 208 at tick 12000 (data-helper snapshot rerun, exported on 3f3901f3), WHOLE pile (141 bodies) rebuilt cold from poses, 1 s. 6396 (#8) and 19729p02 (#6) creep 0.52/0.48 mm in legophys 0.6.7 — the same as th |
| perf_ms_per_tick_s203_pile | report-only | REPORT-ONLY (always passes): wall ms/tick for 300 ticks of the s203 tick-14000 pile (88 bodies) rebuilt cold from poses, after 50 warm-up ticks. Machine load average is recorded alongside; compare wheels only at similar  |
| generation_v22_s3_30parts | legophys-only (GROSS gate: finite, overlap <= 1 mm, on table, no hard_motion; settled report-only) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 3, settle 10.0 s, from scratch on this wheel; GROSS gate = finite, deepest overlap <= 1 mm, on table, no pa |
| generation_v22_s4_30parts | legophys-only (GROSS gate: finite, overlap <= 1 mm, on table, no hard_motion; settled report-only) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 4, settle 10.0 s, from scratch on this wheel; GROSS gate = finite, deepest overlap <= 1 mm, on table, no pa |
| generation_v22_s6_30parts | legophys-only (GROSS gate: finite, overlap <= 1 mm, on table, no hard_motion; settled report-only) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 6, settle 10.0 s, from scratch on this wheel; GROSS gate = finite, deepest overlap <= 1 mm, on table, no pa |
| generation_sample_v22_s1000 | legophys-only (SMOKE, not a pile-rate predictor: generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 1000, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on |
| generation_sample_v22_s1001 | legophys-only (SMOKE, not a pile-rate predictor: generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 1001, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on |
| generation_sample_v22_s1002 | legophys-only (SMOKE, not a pile-rate predictor: generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 1002, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on |
| generation_sample_v22_s1003 | legophys-only (SMOKE, not a pile-rate predictor: generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 1003, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on |
| generation_sample_v22_s1004 | legophys-only (SMOKE, not a pile-rate predictor: generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 1004, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on |
| generation_sample_v22_s1005 | legophys-only (SMOKE, not a pile-rate predictor: generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 1005, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on |
| generation_sample_v22_s1006 | legophys-only (SMOKE, not a pile-rate predictor: generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 1006, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on |
| generation_sample_v22_s1007 | legophys-only (SMOKE, not a pile-rate predictor: generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 1007, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on |
| depenetrate_s209_925p08_3068bp35 | rapier-held | Deep end-state overlap pair from B's rapier-mode smoke smoke22-rapier-cd400bf__failed_attempt_s209_0001.json: ['925p08', '3068bp35'] start 1.25 mm overlapped; must push apart below 0.5 mm in 2 s (Lego-scale Rapier reache |
| depenetrate_s214_34103_3001p0b | rapier-held | Deep end-state overlap pair from B's rapier-mode smoke smoke22-rapier-cd400bf__failed_attempt_s214_0001.json: ['34103', '3001p0b'] start 1.16 mm overlapped; must push apart below 0.5 mm in 2 s (Lego-scale Rapier reaches  |
| oracle_geometry_fidelity | invariant (oracle geometry check) | Every curved catalog primitive used by the suite's states, converted for the Rapier oracle (oracle_geom.convert): (a) no oracle hull vertex lies outside the exact legophys solid (radius, hole, half-length, clip planes),  |
| solo_drop_60602_v24_mass | report-only: bistable ~6.9 deg lean; settle verdict flips with 1e-5 mass/inertia changes in BOTH legophys and Rapier | Catalog helper's 4 mm upright solo drop of 60602 (60602-v24-clip-exact-1.json): World.from_catalog_part at z=0.026993825417262685 (lowest point 4 mm above the table), configure_settlement(1 s, 0.1 mm), 3 s, settlement(pa |
| solo_drop_60602_v22_mass | report-only: bistable ~6.9 deg lean; settle verdict flips with 1e-5 mass/inertia changes in BOTH legophys and Rapier | Catalog helper's 4 mm upright solo drop of 60602 (60602-v22-old-mass.json): World.from_catalog_part at z=0.026993825417262685 (lowest point 4 mm above the table), configure_settlement(1 s, 0.1 mm), 3 s, settlement(path)  |
| triage_solver_s423_6636p06 | rapier-held | Root-cause triage case seed_00423/failed_attempt_s423_0001 worst mover 6636p06 (body 105), class SOLVER: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 11.42 mm; Lego-scale Rapier (8 |
| triage_solver_s402_87079px9 | rapier-held | Root-cause triage case seed_00402/pile_0001 worst mover 87079px9 (body 31), class SOLVER: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.48 mm; Lego-scale Rapier (8 substeps) 0.064 |
| triage_solver_s405_60601p01 | rapier-held | Root-cause triage case seed_00405/failed_attempt_s405_0001 worst mover 60601p01 (body 86), class SOLVER: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.22 mm; Lego-scale Rapier (8  |
| triage_solver_s416_4345a | rapier-held | Root-cause triage case seed_00416/failed_attempt_s416_0001 worst mover 4345a (body 73), class SOLVER: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.19 mm; Lego-scale Rapier (8 sub |
| triage_solver_s401_3846 | rapier-held | Root-cause triage case seed_00401/failed_attempt_s401_0001 worst mover 3846 (body 1), class SOLVER: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.18 mm; Lego-scale Rapier (8 subst |
| triage_solver_friction_s426_3068bp0k | rapier-held | Root-cause triage case seed_00426/failed_attempt_s426_0001 worst mover 3068bp0k (body 39), class SOLVER_FRICTION: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.29 mm; Lego-scale R |
| triage_physical_s420_3001pt2 | rapier-held | Root-cause triage case seed_00420/failed_attempt_s420_0001 worst mover 3001pt2 (body 109), class PHYSICAL: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.74 mm; Lego-scale Rapier ( |
| triage_physical_s400_3008p0c | rapier-held | Root-cause triage case seed_00400/failed_attempt_s400_0001 worst mover 3008p0c (body 83), class PHYSICAL: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.58 mm; Lego-scale Rapier (8 |
| triage_physical_s431_3068bpg7 | rapier-held | Root-cause triage case seed_00431/failed_attempt_s431_0001 worst mover 3068bpg7 (body 66), class PHYSICAL: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.46 mm; Lego-scale Rapier ( |
| triage_physical_s436_43723a | rapier-held | Root-cause triage case seed_00436/failed_attempt_s436_0001 worst mover 43723a (body 92), class PHYSICAL: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.38 mm; Lego-scale Rapier (8  |
| triage_physical_s437_3622p01 | rapier-held | Root-cause triage case seed_00437/failed_attempt_s437_0001 worst mover 3622p01 (body 88), class PHYSICAL: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.28 mm; Lego-scale Rapier (8 |
| triage_solver_mid_s430_u8003d | rapier-held | Root-cause triage case seed_00430/tick12000 worst mover u8003d (body 69), class SOLVER_mid: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.88 mm; Lego-scale Rapier (8 substeps) 0.0 |
| triage_solver_mid_s401_24299p01 | rapier-held | Root-cause triage case seed_00401/tick12000 worst mover 24299p01 (body 89), class SOLVER_mid: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 3.85 mm; Lego-scale Rapier (8 substeps) 0 |
| triage_solver_mid_s418_825ap06 | rapier-held | Root-cause triage case seed_00418/tick12000 worst mover 825ap06 (body 11), class SOLVER_mid: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.11 mm; Lego-scale Rapier (8 substeps) 0. |
| triage_solver_mid_s419_4162p0a | rapier-held | Root-cause triage case seed_00419/tick12000 worst mover 4162p0a (body 12), class SOLVER_mid: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 4.01 mm; Lego-scale Rapier (8 substeps) 0. |
| triage_solver_mid_s405_3010pzl | rapier-held | Root-cause triage case seed_00405/tick12000 worst mover 3010pzl (body 56), class SOLVER_mid: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.23 mm; Lego-scale Rapier (8 substeps) 0. |
| triage_solver_mid_s426_3004p12 | rapier-held | Root-cause triage case seed_00426/tick12000 worst mover 3004p12 (body 3), class SOLVER_mid: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 0.85 mm; Lego-scale Rapier (8 substeps) 0.0 |
| triage_solver_friction_mid_s427_3070bpf3 | rapier-held | Root-cause triage case seed_00427/tick12000 worst mover 3070bpf3 (body 135), class SOLVER_FRICTION_mid: whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it 1.85 mm; Lego-scale Rapier (8 s |
| hard068_v12s6_annular_phantom_41539 | GATE, invariant (overlap bound): no phantom annular overlap | 0.6.8 combined (41584d2) hard failure v12 seed 6: generator reported deepest overlap 10.8 mm. The pile is still; the overlap is a single-tick phantom from native-annular-finite-search on table vs 41539 (annular tubes), a |
| hard068_v22s225_1126pt0_formation | GATE, invariant (overlap bound): wedge must not FORM (needs set_velocities) | GATE (formation). 0.6.8 combined (41584d2) hard failure v22 seed 225: 1126pt0 (spawned at 10.8 s) lands and wedges ~1.6 mm into 6881a (a thin rib). Whole pile (114 bodies), cold from the tick-5405 state (10.81 s; poses + |
| hard068_v22s225_1126pt0_wedged | report-only TARGET: depenetrate an existing 1.5 mm thin-rib wedge | REPORT-ONLY target: depenetrate an existing 1.5 mm thin-rib wedge. 0.6.8 combined (41584d2) hard failure v22 seed 225 (1126pt0 overlap 1.61 mm, 28.7 rad/s at 13.87 s). 1126pt0 (spawned 10.8 s) is already wedged 1.45-1.61 |
| hard068_v22s259_19727_ejection_warm | report-only, WARM-ONLY 0.6.8 regression record (SKIP off 41584d2) | WARM-ONLY 0.6.8 regression record (41584d2, native 51a1223a): v22 seed 259 tick-3665 snapshot (all parts spawned) restored on its own build and run to tick 4100. 19727 (spawned 7.2 s) is thrown at 1.8 m/s to y = 0.31 (of |
| v26_s524_5259_whole_pile_creep | rapier-held (Rapier 0.099 mm vs legophys ~7 mm) | F1-reference (ecb9252) list-v26 seed 524 at tick 12000, mid-settle triage class SOLVER. Whole pile (67 bodies) rebuilt cold from poses + velocities. ecb9252 moves 5259 (#36) 7.2 mm in the 2nd second, and ef210c0 (final 0 |
| v26_s501_3245cpz8_projection_creep | rapier-held (Rapier 0.001 mm) | ef210c0 list-v26 seed 501, tick 12000, mid-settle class SOLVER. Whole pile (141 bodies) cold from poses + velocities: ef210c0 moves 3245cpz8 (#3) 0.164 mm and 790c9d2 0.16 mm in the 2nd second; Lego-scale Rapier 0.001 mm |
| v26_s536_2431pt6_tube_dropout_creep | rapier-held (Rapier 0.03 mm) | ef210c0 list-v26 seed 536, tick 12000, mid-settle class SOLVER. Whole pile (138 bodies) cold from poses + velocities: ef210c0 0.25 mm, 790c9d2 0.62 mm, no-projection diag 0.79 mm (so NOT the projection); Lego-scale Rapie |
| ring_tilt_plate_on_two_tubes | analytic | Box plate (24x12x1.6 mm) resting on the end rings of two upright annular tubes (r 2.4/1.6 mm, 16 mm apart, heights differ) so the plate sits tilted at 0.7, 0.78, 0.82, 0.85 and 1.0 deg (the s536 skirt-on-tube geometry: A |
| c80_s674_3069bph_creep | rapier-held (Rapier 0.028 mm) | check80 eb43428 seed 674, tick 12000, SOLVER. Whole pile cold: eb43428 1.08 mm (warm 2.29), Lego-scale Rapier 0.028 mm; B's no-projection diag 0.002 mm. contact_scan: 3069bph:box <-> 2454b:convex_hull load-bearing dropou |
| c80_s678_18671_creep | rapier-held (Rapier 0.09 mm) | check80 eb43428 seed 678, tick 12000, SOLVER. Whole pile cold: eb43428 0.73 mm, Rapier 0.09 mm, no-projection diag 0.000 mm; no contact dropouts/flips. Pure projection case (like s524/s501). [limit = max(base, 2 x Coulom |
| c80_s671_925_cylinder_dropout | rapier-held (Rapier 0.11 mm) | check80 eb43428 seed 671 end state (pile rejected: 896<->925 overlap 1.54 mm, persistent real f32-parry-manifold wedge, phantom_check). Whole pile cold: 925 moves 0.87 mm, Rapier 0.11 mm, no-projection diag 0.000 mm. con |
| drop_rebound_corner_on_brick | report-only | REPORT (limits not agreed): 3008 and 3245a dropped corner-first from 0.2 and 0.45 m onto a resting 3001, 4 mm off-centre. Metric (corrected per B's audit): translational energy ratio at the first free-flight tick after t |
| u151_sunk_in_table_solo | invariant (overlap bound) | Production batch_700 s731: thin belt u151 lying flat, sunk ~1.2 mm into the table (annular_tube vs table, native-annular-finite-search), alone, cold. Gate: u151-table overlap at tick 50 <= 0.1 mm. 0.6.9 and 0.6.10 4b480c |
| u151_sunk_in_table_pile | invariant (overlap bound) | Same s731 end state, whole pile (cold, poses + velocities): neighbours hold u151 down and it stays 1.22 mm in the table on 0.6.9 and 4b480c1 for 500 ticks (the production overlap rejection). A ring-owns 1628ec4: 0.005 mm |
| b700_s713_3187_tube_flip_creep | rapier-held (Rapier Coulomb 0.169 mm) | Production batch_700 seed 713, tick 12000, SOLVER. Whole pile cold: 0.6.9 moves 3187 (#2) 3.8 mm in the 2nd second; Lego-scale Rapier 0.169 mm (Coulomb ref, limit -> 2x = 0.34). contact_scan: 3187:annular_tube <-> 7452:a |
| b740_s758_u151_annular_dropout | rapier-held (Rapier Coulomb 0.16 mm) | Production batch_740 seed 758 end state, SOLVER/producer. Whole pile cold: 0.6.9 moves u151 2.05 mm in the 2nd second; Rapier Coulomb 0.16 mm (limit -> 0.32). contact_scan: load-bearing u151:annular_tube <-> 3009p01:cyli |
| c80b4_s614_6565_creep | rapier-held (Rapier Coulomb 0.598 mm) | check80 4b480c1 seed 614 end state, SOLVER. Whole pile cold: 4b480c1 moves 6565 5.14 mm in the 2nd second; Rapier Coulomb 0.598 mm (limit -> 1.2); B's no-projection diag 0.025 mm (projection -> B). contact_scan: small 65 |
| c80b4_s606_3068bpz2_creep | rapier-held (Rapier Coulomb 0.11 mm) | check80 0.6.10 candidate 4b480c1, seed 606, tick 12000, SOLVER. Whole pile cold: 4b480c1 moves 3068bpz2 9.1 mm in the 2nd second; Rapier Coulomb 0.11 mm (limit -> 0.22); B's no-projection diag 0.000 mm. No contact flags. |
| c80b4_s618_2422_creep | Coulomb-PHYSICAL (oracle annulus faceting damps it: Rapier 0.009/0.006/0.29/0.60 mm at 52/100/196/392 segments; legophys 1.72) | check80 4b480c1 seed 618, tick 12000, SOLVER. Whole pile cold: 2422 moves 1.72 mm (pile median 0); Rapier Coulomb 0.009 mm. NOT projection: no-projection diag still 1.38 mm; ring-owns 1628ec4 1.72 mm. contact_scan spikes |
| c80b4_s637_wedge_formation | invariant (overlap bound) | GATE (formation). check80 4b480c1 seed 637: 3497 wedges 1.6 mm into u9386 at ~3.3 s. Whole pile cold from the tick-1560 state (3.12 s; poses + velocities from a bit-identical 4b480c1 rerun), 300 ticks. Gate: final 3497-u |
| c80b4_s637_3497_u9386_overlap | report-only: end-state wedge, Rapier also keeps it at 1.63 mm (formation variant gates) | check80 4b480c1 seed 637 end state (pile rejected on overlap): 3497 <-> u9386 1.58 mm, native-annular-finite-search, persistent over 200 ticks while still (phantom_check: real). Whole pile cold, 100 ticks. Gate: pair ove |
| s1009_3024ptc3_stud_wobble | legophys-only (rest criterion) | A's s1009 attempt: 3024ptc3 (upside-down 1x1 plate) wobbling on its stud, cold from pile.json final poses + velocities, 1000 ticks. Gate: target KE+PE over 1-2 s never exceeds E(0) + 0.01 uJ. A: 79c5d55 fluctuates +-0.25 |
| s1003_3005pt4_stud_rock | legophys-only (rest criterion) | A's s1003 attempt: 3005pt4 balanced on its stud (rim 6.6 deg, exact single row verified), cold from pile.json final poses + velocities, 1000 ticks. Gate: KE+PE over 1-2 s <= E(0) + 0.01 uJ. A: +0.4 uJ/s on 267dafb; no-pr |
| clip4_wall_cell_rests | legophys-only (rest criterion) | #282 (ported from scenes_primitives.py on helper/catalog/legophys-prims-279-282 2cf34d92): one holed-wall cell (annulus r 1.6 mm hole, clipped by 4 end_clip_planes to an 8 x 9.6 mm rectangle, 1.6 mm thick) lying flat on  |
| s401_mid_cut_24299p01 | rapier-held | Root-cause triage SOLVER case, minimal: v11 s401 at tick 12000 (0.6.7 snapshot, exported portable with velocities). 24299p01 (#89) + 2 contact partners free with their recorded velocities, the contact ring (10 bodies) fr |
| s110_squeeze_3070bph1 | invariant (no ejection: speed bound) | s110 tick 15000 (F4e build state) target 93 (3070bph1) clamped by 0904 walls, cold start. Must not build up and launch: max speed bounded, small displacement. |

## Gate rules (coordinator decisions)

### Reference-backed limits (Coulomb oracle)
The oracle's default is Rapier's Simplified friction model, a per-axis box clamp that allows up to sqrt(2)·mu·lambda
on diagonals. That is looser than Coulomb, and legophys is Coulomb. So every rapier-held scene is also checked against
Lego-scale Rapier with `friction_model=coulomb` (`coulomb_ref.json`). Two rules follow:
- **Coulomb-PHYSICAL:** Coulomb Rapier also moves the part past the limit. The scene is labelled Coulomb-PHYSICAL, shows
  status REPORT, and is not gating. Cases so far: `s203_wedge_partner_dynamic` (Coulomb 10.25 mm) and `pile_s14_b27_3070bp0s` (1.73 mm).
- **Limit:** limit = max(base limit, 2 × Coulomb-Rapier motion of the same quantity). A gate never demands more than the
  reference achieves, with a 2× margin. The applied limit, `base_limit` and `coulomb_ref_mm` appear in each result's details.

Flips under this rule on 0.6.9: `v26_s536_2431pt6_tube_dropout_creep` FAIL → PASS (0.20 < 0.284) and
`triage_physical_s400_3008p0c` FAIL → PASS (0.368 < 6.39). Still failing with a wider limit: `c80_s678` (0.73 vs 0.226),
`c80_s671` (0.87 vs 0.31) and `triage_solver_mid_s419` (0.41 vs 0.21).

### generation_v22_s3/s4/s6_30parts: GROSS gate, settled is report-only
These three seeds were selected to catch GROSS formulation failures: rapier mode cd400bf produced 1–2.7 mm
overlaps on them. The gate is: finite, deepest overlap <= 1 mm, on the table region, no part below the table, and
no hard_motion. The generator's `settled` check is reported (`settled`, `settle_worst_path_mm`) but does not gate.
Reason: a marginal settle miss on an end state that Lego-scale Rapier also moves is chaos, not the defect these
scenes were picked for. Settle rate is judged by the `generation_sample_*` counts and by pile runs.

| scene | 6fd0d59 settle_worst_path_mm (limit 0.1, report-only) | gross gate |
|---|---|---|
| generation_v22_s3_30parts | 0.000001 | PASS |
| generation_v22_s4_30parts | 0.003 | PASS |
| generation_v22_s6_30parts | **0.140 (not settled)** | PASS |

### 0.6.8 hard cases (41584d2, bit-identical generator reruns, portable poses + velocities)
- `hard068_v22s225_1126pt0_formation`: **GATE**. The 1126pt0 wedge into the 6881a rib must not form; the run starts
  from tick 5405 (10.81 s), just after 1126pt0 spawns. Reference (worst / final mm): d4d7cdd 1.83 / 1.61, ecb9252
  1.81 / 1.60, 6fd0d59 0.23 / 0.005. Needs `set_velocities`; otherwise SKIP.
- `hard068_v22s225_1126pt0_wedged`: **report-only TARGET**. Depenetrate an existing 1.5 mm thin-rib wedge
  (tick 6835). 6fd0d59 still fails at 1.6 mm.
- `hard068_v12s6_annular_phantom_41539`: **GATE**. Single-tick phantom table↔41539 overlap from
  native-annular-finite-search (41584d2 42 mm, 0.6.7 25 mm, 6fd0d59 0.016 mm).
- `hard068_v22s259_19727_ejection_warm`: **report-only, warm-only** 0.6.8 regression record. 19727 is thrown off
  the table; this reproduces only from the 41584d2 snapshot (warm-start impulses) and SKIPs on every other build.
