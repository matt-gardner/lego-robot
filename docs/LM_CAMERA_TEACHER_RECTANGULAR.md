# Actual camera teacher004 — rectangular TRAIN3001 (stopped)

Root: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/lm-camera-teacher-v1/attempt-004-rectangular-train/`.
Entry: `manifest-teacher-rectangular-004.json`. Review: `observation-slideshow.html`.
No further motor action is authorized by this report. Actual world stopped at tick32600 /16.3s after24 decisions; no release or post-transport hold.

## Provenance and actual decisions

Frozen TRAIN family `cae7734946274b53d568189fa304be73825979568454cef2ca24ef4e34bd19f5`, independently selected seed17 before physics/outcomes. Part3001 Brick2x4 is exact release007 geometry (61 mesh/box cells), not a0.5 annular substitution. Parent independently validated its0.4 upright drop; this does not promote the old0.3 failed drop or general catalog grasp metadata.

Initial robot reset was independent workspace standby `[.205,-.015,.065]`, vertical tool yaw90°, gripper1.2rad—not an object-relative exact pregrasp. Target placement/yaw independently sampled. Tick0 images opened before any native tick. Initial side image was occluded by the base; teacher changed only the review camera to the opposite side.

Actual LM inspection of original wrist and side images occurred at checkpoints000–024, with overview additionally000/023/024. The audit is a historical session attestation of actual image openings, not an inference that rendering implies inspection. Slideshow references original files, browser display scaling only. These are640x480 software-EGL MuJoCo raster review RGB/depth; they are **not**320x240 live-photoreal training RGB. No resizing/retagging is permitted. The separate intended wrist training contract still needs an explicit live-render label revision.

Individually observed choices: preparation constant hold1.5s;5mm camera-right alignment; bounded selected-pixel approaches (camera_pixel decisions3,4,5,6,7,9,19); partial closures;3mm height correction; diagnostic lift017 failed visually. All failed017 tape/images remain. Explicit reopen018, image/RGB-D corrected lower approach019 and reclose020 preceded the final diagnostic lift021 (3mm), additional lift022 (8mm), actual constant hold023 (1.2s), and only then one5mm camera-right transport024 (0.8s), after actual023 wrist/side/overview inspection. No bulk scripted trajectory, object-pose snap, or external teacher billing.

163 untrimmed transitions =15 preparation +148 task;32600 per-tick records;24 decisions;0 rejected requests. `teacher-events.jsonl` has a terminal stopped event. `scene.json` retains its construction wrapper pin1e3a5c9. All motor decisions carry authoritative source_sha256 from wrapperdb45149; manifest records that distinction instead of rewriting scene lineage.

Runtime: legophys0.4.0 Linux aarch64 CPython3.12.3, native SHA `a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`. Initial XML SHA `ba990625c2c5149ed2d5b1442ba2fd3076af8f8854f6a487ff9608d96db6b964`. Portable body/arm/q/qd initial state, asset hashes, target_0 bodyID1/static0 and dt0.0005s are in episode metadata. Native ABI04 snapshots cannot be loaded across builds/platforms; use XML+portable state+recorded commands for independent reconstruction.

## Independent evidence, narrow interpretation

- Limited HOLD passes:3.412s continuous, max relative slip36.508µm, body-origin rise11.183mm, worst cold overlap7.854µm.
- Actual023: all6 prior commanded targets exactly constant on all2400 native ticks28601–31000. Native final-one-second observer ends31000, settled=true; worst path27.159nm, envelope14.579nm. This is actual corrected producer evidence, not the earlier counterfactual hold study.
- Offline separate world replayed all163 recorded commands with exact pre/post states; reproduced actual023 observer numerically. This is verification, not new teacher collection.
- Exact orientation-transformed mesh/box table gap during hold+transport4000 ticks: minimum10.536312mm, already reduced by0.1µm conservative margin. Static/pile, nonjaw/other-body arm, self and nonzero cached support-impulse query results empty. `intended_target_jaw_contact_records` in the audit is0; do not pretend this query enumerated positive jaw contacts. Bilateral jaw-load estimates are a separate channel, not validated SI wrench evidence.
- Actual024 horizontal translation5.007533mm; target-relative-fixed-jaw drift0.577026µm; bilateral solver-load estimates1600/1600 ticks. Fresh final images were inspected and collection stopped.
- **Post-transport settlement was NOT measured.** The passing023 observer is not a final024 settlement result.
- Generic unsupported lift/full-task remains false: `unsupported_lift_force_evidence_unavailable`. No grade override, human approval, admission, placement/release success, general force certification or all-part grasp validation.

## Raw jaw-load peaks versus held windows

Units below: **N as reported by native jaw_loads; unvalidated solver impulse/dt estimates, not calibrated tactile sensors.** No hidden filtering, clipping, zero exclusion or extrema removal. `raw-jaw-loads.csv` contains all32600 samples. `raw-jaw-load-distributions.json` records min/mean/population-std/max, zero counts, linear p0/1/5/25/50/75/95/99/100 quantiles, first-peak tick/time/decision, every decision plus named windows.

|Window|Ticks (inclusive), seconds|Jaw0 min / mean / p50 / p95 / max|Jaw1 min / mean / p50 / p95 / max|
|---|---|---|---|
|All32600|1–32600,0.0005–16.3|0 /7.979256 /0 /37.370338 /131.726437|0 /7.971459 /0 /37.370224 /131.093121|
|Task29600|3001–32600,1.5005–16.3|0 /8.787965 /0 /37.370520 /131.726437|0 /8.779377 /0 /37.370359 /131.093121|
|Failed017,1200|21001–22200,10.5005–11.1|all0|all0|
|Reclose020,1200|24601–25800,12.3005–12.9|0 /4.958712 /0 /40.048831 /131.726437|0 /4.800811 /0 /39.165066 /131.093121|
|Actual hold023,2400|28601–31000,14.3005–15.5|37.369916 /37.369984 /37.369985 /37.369985 /37.370125|37.369888 /37.369941 /37.369940 /37.369941 /37.370059|
|Transport024,1600|31001–32600,15.5005–16.3|37.307433 /37.369197 /37.369230 /37.417835 /37.473351|37.328349 /37.369157 /37.369372 /37.392582 /37.443549|

**Both global peaks occur once at tick25633,12.8165s, decision020 reclose, transition128**, not during the settled hold. Values131.72643725384367 and131.09312050820589N are preserved verbatim. Actual023 maxima occur at28605/14.3025s (jaw0) and28604/14.302s (jaw1). Transport maxima occur31006/15.503s and31007/15.5035s. Full record zero counts25592/25623; hold and transport zero counts0/0. These statistics do not resolve engine force semantics or certify hardware forces.

## Reproduction and tests

`PYTHONPATH=src .venv-legophys04/bin/python -m so101.teacher_record_audit ROOT` publishes trace/distributions/inspection audit/slideshow/manifest from the stopped tape only, importing no physics. Original tape, decisions, snapshots, images and grades are never rewritten. Manifest hashes all attempt files except itself. The command expects the specific complete stopped004 record.

`LEGO_CAMERA_TEACHER_RECTANGULAR=ROOT PYTHONPATH=src .venv-legophys04/bin/python -m pytest -q tests/test_teacher_record_audit.py tests/test_teacher_hold_command.py tests/test_rust_camera_teacher.py tests/test_rust_camera_teacher_continuation.py tests/test_rust_camera_teacher_recovery.py tests/test_rust_camera_teacher_new_family.py`

Actual run:9 passed,6 skipped (optional historical native/record integration fixtures unset); the requested004 immutable-record audit **ran**, as did exact HOLD regression. No new dynamics in this publication/test phase. Before publication the offline163-command replay and4000-tick contact/gap audit completed separately; their evidence JSONs are manifest-hashed.

Aggregate actual teacher history now has3 independent families,4 segments,65 decisions,445 unique transitions,44.5 native motor seconds; failed001 prefix is counted once within combined002. Old scripted examples remain excluded. Historical summary001 is not overwritten. Next work is a read-only RustStateCorpus/wrist-input compatibility gap audit, not adapter implementation, admission changes, performance-code edits or new collection.
