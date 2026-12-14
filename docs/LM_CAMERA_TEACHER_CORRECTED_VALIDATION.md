# Actual005 — genuine new-family corrected-HOLD VALIDATION recording

**All motor work complete and stopped at19 decisions /tick26200 /13.1s. Do not execute more actions.** No transport, release, regrasp or rejected motor request. This is the new actual record, delivered before any inventory/wrist derivative expansion or readiness promotion.

Root: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/lm-camera-teacher-v1/attempt-005-corrected-hold-validation/`.

- Manifest `manifest-teacher-validation-005.json` SHA `0f4d3d88f071bc06b0a62955bbdd6bd5f028429b4f4dd5fcf38ed9a8d026f20e`.
- Original qualification `qualification-teacher.json` SHA `5300a14240e0add5be3b095d6b9668e409b3f657e7a5d002f2d356fe9f63a98d`.
- Complete131-transition tape SHA `334c568ea83373dcbbedae6fafa50ec2aa003ba12777f8061013ebf2071795d6`.
- Family freeze SHA `804e77901df4cb9c752eeffe84fffae2ee3445fea4088f790f404fbe3d4d8b3f`.
- Raw load distributions SHA `19bc9a921d717e3738b7c3934f2765b0de9f71e5adb26e9ffe303a68a44d828a`.
- Original-image review: `observation-slideshow.html`; inspection attestation: `teacher-observation-audit.json`.

## Pre-motion family freeze, not VAL relabeling

New family `69254ee3776b15ac0a6ac08f3d236c2a1b91f6378334700ed0ea24170098b021`, seed25, frozen VALIDATION using **unchanged** `rust_curriculum.lineage(seed,robot_template_sha256)` and family split `salt=rust-v1`, validation_fraction0.2. Template SHA192dc9… is unchanged from the earlier curriculum lineage. Before target placement, world initialization, rendering or motion, the freeze logged:

|Seed|Family ID|Hash-only split / disposition|
|---|---|---|
|23|2add0fa725fd1243660941ee6832cd4c637849c02795a97f5e342ac52d3cb2cd|TRAIN; coordinator's arbitrary example, not Matt's required seed; discarded before any collection|
|24|5a23456ee0e2ec38b069c7362706c0c447e6ee314309b2e4a7dce0ea9d6d3b94|TRAIN; first allowed search integer|
|25|69254ee3776b15ac0a6ac08f3d236c2a1b91f6378334700ed0ea24170098b021|First integer≥24 hashing VAL, explicitly authorized substitution; frozen before initialization|

No namespace/salt change, physical-outcome selection or retroactive change to003/004 historical family formulas. Family is disjoint from001/002/003/004.

Part3005 is the supported release007 square Brick1x1, exact6 explicit cells, manifest SHA `9aa591c17144bb6f2ebcb1618653b2771f05a487ebd02ec43b6faae24263b53a`. No annular/native05 geometry, altered physics settings or force semantics. Original runtime Linuxaarch64 CPython3.12.3 legophys0.4 native `a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`.

Robot begins at the same **independent fixed workspace standby** point `[.205,-.015,.065]`, vertical tool yaw90°, gripper1.2rad—not an object-relative expert pregrasp. Target XY/yaw is independently sampled privately for a meaningfully different placement/view. Robot-only reset q is fixed independently of that realization. The preparation source `prepare-scene.py` and full freeze are manifest-hashed. Original template contributes only robot/table geometry, not historical task actions or success labels.

## Actual inspected teacher sequence

All wrist and fixed-side observations000–019 were actually opened between individually selected actions; overview additionally000/019. Tick0 images opened before any native tick. This is a historical session inspection attestation, not merely an inference that rendering means inspection.

1. Actual constant open-arm preparation HOLD1.5s, initial settlement=true.
2–6. Independently selected orange pixels385,251 →378,258 →369,267 →360,279 →348,291, each one bounded≤10mm calibrated RGB-D approach. Approximate visually chosen4.5mm fixed-side offset and10mm surface hover; no auto detection/snap/object-pose grasp oracle.
7. Partial closure−0.24rad, inspect.
8. Fresh selected pixel333,304, reduce hover10→6mm, inspect.
9–10. Separately observed closures−0.24 each.
11. Image-chosen3mm downward height correction.
12–14. Individually observed closures−0.24 /−0.20 /−0.10.
15. Image-chosen2mm downward correction at partial gap, before any probe.
16. Tiny closure−0.04, inspect actual enclosure without declaring a grip.
17. Only3mm diagnostic lift: fresh side showed brick following; wrist stayed finger-relative.
18. Only one additional7mm test lift after inspecting017: brick again followed.
19. Actual **1.2s corrected constant-command HOLD**, then final wrist/side/overview inspection and STOP. No extra action, release or lateral transport.

No regrasp was needed.19≤24 decision cap. No scripted command trajectory/external teacher API/optimizer. Per-decision intents/plans/actions/native-tick commands/images/snapshots all retained. The final stop is written both in `terminal-stop.json` and as terminal event: ordinary teacher `_load` now refuses further actions.

### Preserved non-motor tick0 I/O failure

Initial wrist/overview/scene/snapshot were correctly created at tick0. The preparation script mistakenly passed `observation-000` rather than `observation-000-side-contact` to the side renderer; `write_new` refused to overwrite existing observation000 metadata. Extra `observation-000.png` is preserved, as is `initial-side-render-name-collision.json`. No motor intent/safety refusal occurred. The exact same initial snapshot was restored (same original build/platform) only to render the uniquely named side review; **no reset/reinitialization, native time advancement, overwrite or new placement**. Initial wrist/overview/collision sources remain manifest-hashed.

## Independent outcomes — deliberately separate scopes

131 complete untrimmed transitions /26200 native ticks:15 preparation +116 graded task transitions. Qualification explicitly records the task-row range `[15,131)` and uses pinned pure grader SHA `dc1fedadb3afe80d5f50aae4dfad2092c344bb1707ebcd6a2b662d4e8831782b` on separate documented grasp-window versus lift projections. It does not rename the original task or claim old consumer-layout/grader compatibility.

- **Numerical grip/HOLD passes**: continuous2.7895s; max relative-position slip0.141469mm; body-origin rise10.339922mm;29 bilateral action frames; worst cold overlap overall/static11.632686µm.
- **Actual final corrected HOLD019**: all6 prior commanded targets exactly identical on all12 recorded intervals and2400 actual native ticks23801–26200. No encoder-to-command ramp. Same recording wrapper source asdb45149 / future-only HOLD fixc255956.
- **Final native whole-scene observer passes**: actual last1s window24200–26200, settled=true, worst accumulated path3.1857265µm, worst envelope1.8717203µm, budget100µm. These values are actual—not a counterfactual or substitute for an unobserved window.
- **Generic unsupported lift/full-task fails** with sole reason `unsupported_lift_force_evidence_unavailable`. No validated mixed-scene support-force interpretation, hardware force certification, human/Matt approval or admission inferred. Teacher-declared full success=false.

## Raw jaw-load peaks versus held-window distribution

Units: **N as reported by native jaw_loads; unvalidated solver impulse/dt estimates, not calibrated tactile sensors.** All26200 samples, zeros/signs/extrema and per-decision/interval timing retained in `raw-jaw-loads.csv`. Summary contains min/mean/population-std/max, zeros, linear p0/1/5/25/50/75/95/99/100 quantiles and first-peak timing for all19 decisions and named windows. No filtering/clipping.

|Window|Samples /ticks|Jaw0 min /mean /median /p95 /max|Jaw1 min /mean /median /p95 /max|
|---|---|---|---|
|Entire record|26200 /1–26200|0 /6.880356 /0 /32.614995 /32.622059|0 /6.943623 /0 /32.909768 /32.917871|
|Task after prep|23200 /3001–26200|0 /7.770057 /0 /32.615058 /32.622059|0 /7.841505 /0 /32.909798 /32.917871|
|Actual HOLD019|2400 /23801–26200|32.611746 /32.614666 /32.614670 /32.615171 /32.615262|32.907143 /32.909658 /32.909658 /32.909797 /32.910616|

Global maxima occur during additional lift018, **not** final HOLD: jaw0 tick23669 /11.8345s,32.62205858384332N; jaw1 tick22470 /11.235s,32.917871190725265N. Final HOLD maxima: jaw0 tick26197 /13.0985s; jaw1 tick23834 /11.917s. Entire-record zero counts20609/20543; final HOLD zero counts0/0. Asymmetry and every extremum remain recorded; no force grade override.

## Separate same-build offline replay/contact-gap evidence

`/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual005-offline-validation/replay.json`
SHA `14f7767049aa636054d53bd19d1825325f98bc2d9effa3ce06c6649ce1a8c8cf`, reproducible `replay.py` alongside. Separate offline world, not a teacher action or new dataset/grade.

All131 pre/post states matched **exactly**; all26200 native jaw-load pairs and target heights matched **exactly**. All numerical/status observer fields reproduced exactly. Full observer dictionary equality initially failed only because continuous offline world's registration epoch=3 versus actual per-action-restored observer epoch=2; that strict first check is preserved in `strict-observer-first-check.json`. Difference remains explicit, not falsified as byte/full-dictionary equality.

During all2400 actual final-HOLD ticks, exact orientation-transformed source-cell table gap minimum6.9707006mm (already reduced by0.1µm conservative margin). Cold pile/static, nonjaw/other-body arm, self and nonzero cached support-impulse query results empty. These geometry/query facts are **not complete SI support evidence** and do not repair the generic force/lift grade.

## Verification and handoff boundary

New scoped actual-record test audits every artifact hash/readability, frozen seed traversal/rule, all131 transitions, both independent scope grades, exact2400 commands, original observer, complete rawCSV/distributions, actual inspection metadata, preserved I/O failure and immutable/stopped guards. Separate optional replay test verifies exact states/tick evidence and explicit epoch difference. Combined actual005 + existing wrist candidate/scope/rectangular/HOLD producer suite: **49 passed,0 skipped**, all actual fixture flags enabled.

Finalizer: `src/so101/teacher_validation_record.py`; tests: `tests/test_teacher_validation_record.py`. Finalization contains no action/render/dynamics call. Existing inventory001 SHA41f660… and wrist candidate002 remain untouched; their TRAIN12/VAL0 and readinessfalse are not silently changed. Actual005 supplies new independently checkable source evidence only. Any aggregate eligibility/wrist derivative revision or consumer bridge requires a separate assignment after independent checks.
