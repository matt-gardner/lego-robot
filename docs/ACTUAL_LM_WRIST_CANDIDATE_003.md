# Candidate wrist revision003 — exact TRAIN/VAL constant-HOLD windows

**Candidate checkpoint only; consumer readiness and admission remain false.** No new task/motion, source physics/geometry/material/group edit, cross-build snapshot, old-revision mutation, consumer/performance change, Metal/GPU proof, normalization or optimizer.

Root: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/revision-003/`.

- `manifest.json` SHA `c472c864cb892d6e76a94e653ca45ed5a6069d8a5c05aba665a0cadb1ab4f754`.
- `candidate.json` SHA `1f84b45efac38954a660c0b528439f77d806f71ac6aa3bb8a5368d90df9e0462`.
- Producer `src/so101/teacher_wrist_candidate_v3.py` SHA `cdfc95227dbf307d9088e24e436fa7468283d0370c1b75174ddafc5c2a978176`.
- Separate no-render recomputation receipt: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/wrist-candidate003-validation/validation.json`, SHA `db7951bef84aa1a0952999c1da35db3659e2e62799d8c6791f919f9dcd9131ca`; reproducible `validate.py` alongside.

## Exact input and recomputed population

Scope inventory002 SHA `bc4fb7f5fdb410299a756b60110eb3b4bc68d54d1983731d30a29c0ded2f7082` is required. Its exact inventory001 parent remains41f660… . Independently validated scope002 prerequisite receipt is pinned SHA `ed34cbb5735d404b8ba52b3e89c19926756555cd6da6ae68414001ec63fb5601` at `scope-inventory002-parent-validation/validation.json`.

Producer validates the entire scope extension/source graph and selects **only the already masked rows**, with exact allowed window/split identities:

|Original window|Split /family|Original indices|Endpoint ticks|Transitions /states|
|---|---|---|---|---|
|004:23|TRAIN /cae773…|`[143,155)`|28600,28800,…,31000|12 /13|
|005:19|VAL /69254…|`[119,131)`|23800,24000,…,26200|12 /13|
|**Recomputed total**|**2 families**|No gaps/padding/extra rows|Separate windows|**24 /26**|

Original001/002 failure/recovery lineage,003 defective numeric-retention scope,004 failed probe017 and005 tick0 review-I/O failure/terminal ancestry stay in the referenced complete576-row source graph. The selected24 transition entries each contain an exact copy of their inventory row, including role/mask, family, original clock/index, temporal group, negative or IO ancestry and evidence hash. There is no new mask or whole-positive-episode eligibility policy.

History/targets must all be masked and inside the same original decision group. No004 lift022 history/transport024 targets,005 lift018 history/outside019 targets, inter-family joins or invented terminal commands. The first HOLD pre-state can equal the preceding lift's terminal pose; it does not license that lift action/history as HOLD supervision.

## Versioned producing-layer schema

Revision003 uses explicit schema `actual-lm-candidate-wrist-fk-v2` / manifest suffix `-manifest`, not an old RustWristCorpus facade. Output-generated artifact paths are **relative to this candidate root**; original source locations remain explicit and are interpreted under `original_source_root` where source refs are relative. This keeps output location honest and avoids metadata hashes depending on the fresh output directory.

Global metadata pins inventory002, its independent parent-validation receipt, preserved historical inventory001/002 and wrist candidate002, all helper/producer source hashes, full original source graph/grade references, original frozen family split, intended future live renderer/profile and explicit readiness blockers.

Each original-window entry contains:

- Original episode/task/scene/native identity, source catalog and every file-backed asset hash; explicit native body/joint/free-qpos mapping; full compiled body/geom names/IDs/types/groups. Native target bodyID1 and MuJoCo compiled IDs are kept in their separate explicit mappings, never conflated.
- All13 endpoint **exact portable states** (body/arm poses and velocities, joint positions/velocities, original tick/time), canonical state digests, independently recomputed FK camera/target labels. No native restore or physics integration; FK does not alter source state.
- Actual320x240 wrist calibration, model-derived61° vertical FOV, intrinsic matrix/local attachment/clipping/pixel convention and dynamic per-state camera position/right/up/forward. Labels include separate body origin/COM/world/camera coordinates, optical depth, UV, geometric frustum bounds and roundtrip/FK errors. Geometric validity does not establish unsampled pixel visibility.
- Original640x480 review endpoint metadata/calibration/dynamic extrinsics/RGB/depth refs and hashes, separately from original intended320 source contract. No `source_static_camera` fabrication and no source640 raster resizing/retagging.
- Every source geom’s material/RGBA/visibility map and separate intended future roughplastic/linear-RGB/profile mapping. The orange color is original producer-selected appearance, not measured plastic certification.
- Exact source inventory window/checkpoint and original-grade references; all24 transition mappings remain unchanged. No force/full-task/admission claim is created.

## Identity-visible geometry/appearance gate before proof rendering

All assets/compiler dependencies/catalog pins and complete camera/FK states for **both** sources are checked before any proof renderer is constructed. Both emitted model XMLs are byte-identical to their respective original physical XMLs, and **587 public compiled array/scalar/name-buffer fields per model** match each corresponding source model exactly. No cross-model identity assumption:

- TRAIN3001:61 original explicit cells, source XML `ba990625c2c5149ed2d5b1442ba2fd3076af8f8854f6a487ff9608d96db6b964`.
- VAL3005:6 original explicit cells, source XML `7cb49ef88545415e14ac3518f57ae80920965da84099c5b951e257915f93e9af`.

Target geoms are already group2. The identity-visible path requires **zero group/color/visibility changes**, not an invented3→2 repair, primitive substitution or circularization. Physics/mesh/inertia/contact/actuator arrays, source RGBA/groups/materials and camera arrays remain exact. Any source/model/camera/asset failure stops dependent proof rendering; it is not repaired by editing a source field or relaxing tolerances.

A separate proof model per source uses the same disclosed renderer-allocation override as before: offscreen MSAA4→0 for unmixed geom segmentation IDs. The source XML, verified identity models/physical/material arrays and future Metal profile are untouched. This is explicit raster label-proof sampling, not a training appearance-quality change.

## Exactly six bounded actual software-EGL sensor proofs

Fixed ordinal selection **0/6/12 in each window**, before visibility outcomes. Exactly6 fresh320 RGB proof frames,6 raw optical-depth arrays,6 raw two-channel segmentation arrays and6 binary target masks. No other state was rendered or selected to pass. All six RGBs were actually opened/inspected: unchanged held rectangular TRAIN brick versus much smaller held square VAL brick. This is **not bulk RGB** or Metal/Mitsuba appearance qualification.

|Window /ordinal|Tick|Target pixels|Target ray identity|Maximum ray–rendered optical-depth error|
|---|---:|---:|---:|---:|
|TRAIN0|28600|4244|16/16|1.8318347866363993e-8m|
|TRAIN6|29800|4244|16/16|2.9497076767248664e-8m|
|TRAIN12|31000|4244|16/16|3.6446023990444054e-8m|
|VAL0|23800|849|16/16|2.299644673298129e-8m|
|VAL6|25000|849|16/16|2.465362271275584e-8m|
|VAL12|26200|849|16/16|2.3387084893689014e-8m|

All96 fixed-sample calibrated rays hit actual target geoms. Raw depth/segmentation and every ray/zero/occlusion/status value are retained; zero masks would remain zero with no replacement state. Ray sampling is deterministic row-major evenly spaced target-mask entries. Rays start at the actual near plane to match camera-housing clipping; depth is optical forward, not Euclidean range. Raster depth agreement tolerance remains0.1mm, distinct from existing floating calibration tolerance1e-12. Neither tolerance was changed in this phase.

Only six renders-of-state proofs were generated. The separate verification script forbids **both** `mj_step` and `Renderer`, recomputes all26 portable/FK/camera/target/material metadata plus all96 nearest-ray/depth values exactly against saved raw arrays, and checks all artifact hashes. It also confirms all12 TRAIN sensor artifacts (RGB/depth/seg/mask×3) are byte-identical to original wrist candidate002. No extra six-proof rendering pass was done by this helper.

## Pending matching Mac/consumer proof, not an implicit waiver

Declared future FrameRenderer profile remains pinned320x240 /64spp /threads1 /intended `metal_ad_rgb`; source/profile/dependency hashes, BSDF/light/camera contract remain explicit. No Metal or GPU ran. Current readiness is **false** because consumer bridge and matching Mac live sensor/appearance proof for **both source models on this exact revision** remain pending.

The original Mac candidate002 continuation covered the TRAIN-only source, not automatically the new VAL model or this revision. Parent-requested Linux empty `plugin_attr` receipt and original ord0 projection-operand receipt are diagnostic evidence only. They authorize no dtype exemption, projection/camera epsilon change, label/source rewrite, Mac proof continuation or GPU/training action. Exact Linux-derived values remain in candidate003; no discrepancy was silently normalized away.

## Reproduction and tests

```
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 PYTHONPATH=src \
  .venv-legophys04/bin/python -m so101.teacher_wrist_candidate_v3 \
  --inventory /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-scope-inventory-v1/revision-002/inventory.json \
  --output /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/FRESH_CANDIDATE
```

Existing output directory refuses; files0644/new directories0755. CLI installs a failing `mj_step` tripwire. This recipe documents parent reproduction; helper generation was bounded to the six fixed states above. No-render recomputation is available via `wrist-candidate003-validation/validate.py`.

`tests/test_teacher_wrist_candidate_v3.py`:20 passed with actual inventory/candidate flags enabled. Covers exact two-window/full26-state selection, boundary masking, all metadata/model/source/sensor hashes, raw segmentation counts, complete portable pose equality and meaningful negatives: mask/partial-window/history/outside-target/family/split changes; dynamic camera pose/FOV/resolution/portable pose/state digest/cross-model/missing state; source hash; material color/group/mesh-vertex changes; one-ULP calibration behavior under unchanged tolerance; unreviewed ordinals/existing output; and failed preflight causing **zero dependent proof calls/output creation**.

Combined new candidate003 + existing inventory002/actual005/wrist002/inventory001/rectangular/HOLD suite: **97 passed,0 skipped**, with no extra proof rendering. No old inventory, candidate, qualification, mask or native source was rewritten. Parent audit is the next gate before any further phase.
