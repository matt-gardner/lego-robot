# Oracle authority per scene

What each verdict rests on: **analytic** (closed form / exact LP), **rapier-held** (Lego-scale Rapier, geometry fidelity <= 5 um, holds or separates the identical scene), **invariant** (engine-independent bound or bit identity), **legophys-only** (legophys's own acceptance, no external reference), **report-only**.

| scene | authority | what it checks |
|---|---|---|
| incline_stick_20deg | analytic | Cube μ=0.5 on 20° slope (cone fraction 0.73): Coulomb says it sticks. |
| incline_stick_088cone | analytic | Cube on slope needing 0.88 of the cone (the M1 utilisation level): must stick. |
| incline_stick_095cone | analytic | Cube on slope needing 0.95 of the cone: must stick. |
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
| arm_robot_only_identity | invariant (bit-identical to 0.6.6 golden) | Robot-only compiled arm (arm-catalog-append fixture): 8-tick hold then an 800-tick driven move. |
| arm_with_catalog_brick_identity | invariant (bit-identical to 0.6.6 golden) |  |
| pile_s25_b75_30182 | rapier-held | Harvested: live40-066-4afae4c__failed_attempt_s25_0001.json body 75 (30182) + contact partners [46, 65, 72] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.44 mm in 2 s). |
| pile_s14_b20_4864ap12 | rapier-held | Harvested: live40-066-4afae4c__failed_attempt_s14_0001.json body 20 (4864ap12) + contact partners [2, 10, 24] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.18 mm in 2 s). |
| pile_s49_b56_3009p17 | rapier-held | Harvested: live41-80-066-4afae4c__failed_attempt_s49_0001.json body 56 (3009p17) + contact partners [21, 44, 52] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.22 mm in 2 s). |
| pile_s52_b39_24299p01 | rapier-held | Harvested: live41-80-066-4afae4c__failed_attempt_s52_0001.json body 39 (24299p01) + contact partners [1, 4, 7] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.43 mm in 2 s). |
| pile_s54_b18_63864px1 | rapier-held | Harvested: live41-80-066-4afae4c__failed_attempt_s54_0001.json body 18 (63864px1) + contact partners [17] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.26 mm in 2 s). |
| pile_s65_b69_u8004d | rapier-held | Harvested: live41-80-066-4afae4c__failed_attempt_s65_0001.json body 69 (u8004d) + contact partners [38, 57, 64] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.38 mm in 2 s). |
| pile_s210_b58_3069bpzi | rapier-held | Harvested: v22-067-s200-279__failed_attempt_s210_0001.json body 58 (3069bpzi) + contact partners [44, 53] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.28 mm in 2 s). |
| pile_s214_b60_26603px0 | rapier-held | Harvested: v22-067-s200-279__failed_attempt_s214_0001.json body 60 (26603px0) + contact partners [46] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.08 mm in 2 s). |
| pile_s7_b71_3001p03 | rapier-held (CONFIG-SENSITIVE: lu 0.016/300 Hz cross-check moves it 1.38 mm) | Harvested: live40-066-4afae4c__failed_attempt_s7_0001.json body 71 (3001p03) + contact partners [47, 113, 122] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s). |
| pile_s14_b27_3070bp0s | rapier-held | Harvested: b065__failed_attempt_s14_0001.json body 27 (3070bp0s) + contact partners [24, 46] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.15 mm in 2 s). |
| pile_s3_b118_7567 | rapier-held | Harvested: b065__failed_attempt_s3_0001.json body 118 (7567) + contact partners [68, 127] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.07 mm in 2 s). |
| pile_s52_b52_60237 | rapier-held | Harvested: live41-80-065-release__failed_attempt_s52_0001.json body 52 (60237) + contact partners [7, 71, 95, 101] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s). |
| pile_s73_b80_2408 | rapier-held | Harvested: live41-80-065-release__failed_attempt_s73_0001.json body 80 (2408) + contact partners [38, 50, 51, 77, 89, 95, 101, 102, 114, 120, 125] free, contact ring frozen, real table, cold from final poses. Rapier refe |
| pile_s19_b99_3622p06 | rapier-held | Harvested: live40-f4e-patchf-65f558f__failed_attempt_s19_0001.json body 99 (3622p06) + contact partners [16, 21, 40] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s |
| pile_s426_b39_3068bp0k | rapier-held | Harvested: v11_seed_00426__failed_attempt_s426_0001.json body 39 (3068bp0k) + contact partners [11] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s). |
| pile_s410_b25_2408p04 | rapier-held | Harvested: v11_seed_00410__failed_attempt_s410_0001.json body 25 (2408p04) + contact partners [14, 40, 41, 57, 69] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.01 mm in 2 s). |
| pile_s404_b68_3068bpx9 | rapier-held | Harvested: v11_seed_00404__failed_attempt_s404_0001.json body 68 (3068bpx9) + contact partners [36, 82, 99] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.00 mm in 2 s). |
| pile_s433_b60_3069bp0j | rapier-held | Harvested: v11_seed_00433__failed_attempt_s433_0001.json body 60 (3069bp0j) + contact partners [34] free, contact ring frozen, real table, cold from final poses. Rapier reference holds it (0.00 mm in 2 s). |
| s203_wedge_3005p07 | analytic (A's 3D static LP: 0.86 of cone) | s203 tick 14000 body 21 (3005p07) between 88393 and 30145p01, neighbours frozen. Physics A's static_lp.py: static solution needs 0.86 of the cone -> must hold. |
| s203_wedge_partner_dynamic | rapier-held (+ Rapier with legophys ingredients reproduces failure) | s203 tick14000: 3005p07 (#21) plus its 76° wall partner 30145p01 (#9) dynamic; #9's and #21's other contacts (#2 88393, #6, #32) frozen, real table. Physics A: #9 tips on sparse support and releases #21 (pile creep 0.6 m |
| s110_squeeze_warm_snapshot | legophys-only (cross-build snapshot; SKIP if unrestorable) | B's s110 tick-15000 WARM snapshot (warm-start squeeze ~65 on the 0904 slot rows, written by F4e native fecdd1c7). Mirrors rust/legophys/regress_s110_squeeze.py: 200 ticks, body 93 must stay below 0.1 m/s (unfixed engines |
| s123_edge_plate_1126pt0 | legophys-only (Rapier also jitters: NOT reference-confirmed) | s123 end state (v8-065, dumped on 0.6.5): thin 1126pt0 (#44) plate hull overhanging the top edge of 65559 (#19) box leaf. #44 free, its contact ring (incl. #19) frozen, real table, cold. Must rest: drift < 0.05 mm, tilt  |
| pile_s208_full_cold_creep | rapier-held | 0.6.7 v22 seed 208 at tick 12000 (data-helper snapshot rerun, exported on 3f3901f3), WHOLE pile (141 bodies) rebuilt cold from poses, 1 s. 6396 (#8) and 19729p02 (#6) creep 0.52/0.48 mm in legophys 0.6.7 — the same as th |
| perf_ms_per_tick_s203_pile | report-only | REPORT-ONLY (always passes): wall ms/tick for 300 ticks of the s203 tick-14000 pile (88 bodies) rebuilt cold from poses, after 50 warm-up ticks. Machine load average is recorded alongside; compare wheels only at similar  |
| generation_v22_s3_30parts | legophys-only (generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 3, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on ta |
| generation_v22_s4_30parts | legophys-only (generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 4, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on ta |
| generation_v22_s6_30parts | legophys-only (generator acceptance + hard_motion) | GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile of 30 parts, seed 6, settle 10.0 s, from scratch on this wheel; gate = the generator's own acceptance (finite, settled, on ta |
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
| s110_squeeze_3070bph1 | invariant (no ejection: speed bound) | s110 tick 15000 (F4e build state) target 93 (3070bph1) clamped by 0904 walls, cold start. Must not build up and launch: max speed bounded, small displacement. |
