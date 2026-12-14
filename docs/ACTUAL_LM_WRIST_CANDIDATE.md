# Candidate-only actual-LM wrist FK/appearance contract (no release/admission)

**Final candidate for independent validation:**
`/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/revision-002/manifest.json`
SHA256 `bd187ce07d8beba4472215bb03c1b35427d9554cda2d18a20072a1644f3caa79`.

`candidate.json` SHA256 `f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18`.
Producer module `src/so101/teacher_wrist_candidate.py` SHA256 `18e37fe2cd9011a97c6a6e2b4d19859ec3a38388aa753ed897ca7013488d3a7c`.

This is a new standalone **producing-layer candidate contract**, not an adapter to the old RustWristCorpus schema or a production RGB dataset. No training-owned bridge/dataset/input/performance file was edited. No new collection, native restore, MuJoCo dynamics, normalization, optimizer, admission, mask promotion or readiness upgrade. Missing corrected-HOLD VAL and pending consumer/Metal proof keep readiness **false**.

## Fixed input population and exact source chain

Input is immutable scope inventory001 SHA `41f660e62614f9824d860d58ce1c1b6bf70378c8cc30ca61c57c7e1c67b18c27`. Producer checks that hash, validates inventory roles/masks/negative lineage, and verifies all referenced source files for all four original segments. Original inventory and all sources remain unchanged.

Only actual004:23 corrected constant-HOLD candidate rows143–154 inclusive are derived: **12 TRAIN transitions,13 unique endpoint states,0 VAL transitions**. Endpoint ticks28600,28800,…,31000. The first state is the actual HOLD pre-state shared with022's terminal pose; it is not permission to import022's preceding action/history. No024 transport action/target or later observation enters the labels. Every transition copies its original mask, family, source index, tick interval, temporal group and negative ancestry reference. No new eligibility policy is introduced.

The full inventory retains445 source rows /65 decisions /3 frozen families, including failed001 and004 prefixes, rejected001 zero-motion request and exact001→002 continuous lineage. Candidate metadata references that complete original source graph and original grade references without converting failed or other-scope rows into labels.003 remains defect-tagged numeric retention, **not corrected-HOLD validation**. Counterfactuals are never teacher data.

Physical source remains Linuxaarch64 CPython3.12.3 legophys0.4 native `a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`. FK here uses the exact recorded states, not snapshot restoration or new dynamics. Original unsupported-lift/fulltaskfalse grades are untouched; this contract does not certify force/support semantics.

## Versioned contract: `actual-lm-candidate-wrist-fk-v1`

`manifest.json` pins `candidate.json`, byte-identical model XML and bounded sensor artifacts by SHA/size; has inventory SHA, benchmark_only=true, admitted=false, ready=false, TRAIN12/VAL0 and Metal-proof-pending. It is not a canonical admission/pointer file.

`candidate.json` contains:

- Inventory, producer/helper source hashes and full original source-graph file references; unchanged family split/masks; source native pin, task and explicit body/joint/free-qpos mapping.
- Original source XML/asset list/catalog part reference with hashes. Every file-backed compiler dependency must appear in the pinned assets; catalog convex vertices are inline in the hashed XML. Catalog manifest also rechecked after deriving. No geometry substitution/circularization.
- `identity_visible_proof`: exact source/output XML byte equality and all587 public ndarray/scalar/name-buffer compiled fields equal, with per-field digests and complete fingerprint. Includes mesh vertices/faces, inertia/contact/actuator arrays, material colors, groups and cameras. Output XML SHA is unchanged `ba990625c2c5149ed2d5b1442ba2fd3076af8f8854f6a487ff9608d96db6b964`. All61 target cells are originalgroup2; **zero3→2 edits**. No invented visual twin delta.
- Body/geom identity mapping for every compiled geom: IDs/names, body IDs/names, geom type/group. Future material mapping for every geom: source material/RGBA/visibility, source RGB, intended linear RGB, roughplastic/GGX/IOR/roughness and table override, derived from the exact compiled source and pinned intended profile.
- `camera_contract`: actual `wrist_cam`320x240, model-derived61° vertical FOV, focal203.71957431913071px, actual local pose/near/far/crop/distortion/pixel convention and OpenGL right/up/back convention. No camera is called static.
- `labels`: complete13 endpoint metadata, each with original-state canonical SHA, tick/time, full dynamic per-state FK camera position/right/up/forward, target body origin and COM, target camera XYZ, optical depth, UV, geometric frustum validity, exact-cell geometric projected bounds, link-FK error and projection roundtrip error. Geometry-only labels explicitly **do not infer pixel visibility**; only three fixed states have measured segmentation proof.
- `transitions`: exactly12 original intervals and pre/post label ordinals, unchanged mask/split/family/group/negative ancestry; terminal tick31000 is a state, not an extra action target. No action/state-unit conversion or normalization occurs.
- True original640 review provenance and separate original intended320 contract; three bounded software sensor proofs; separately pinned **future** Metal renderer/profile settings; explicit pending Metal appearance/consumer bridge and missing VAL blockers.

### True640 review provenance versus derived320 sensor

`source_original_review` pins original observation022/023 metadata, original wrist RGB and raw depth hashes, **actual640x480 camera matrices and dynamic extrinsics**, original inspection-audit hash, review-only flag and software-EGL renderer. It references originals; no review PNG/depth is copied, resized or retagged. Original640 focal is407.43914863826143px. The source scene's intended training calibration is separately named `source_intended_training_camera_contract`, with provenance `extrinsics_source` retained there. It is not misrepresented as the original640 review calibration or passed into the strict derived camera keys.

There is no `source_static_camera` facade. The new320 labels are recomputed from each eligible recorded state and actual wrist attachment. Per-state source hashes and dynamic pose must independently match on verification.

## Bounded actual software-EGL sensor evidence

Fixed endpoint ordinals **0/6/12**, ticks **28600/29800/31000**, chosen before visibility results. Each has one actual320x240 RGB PNG, binary target-mask PNG, unfiltered raw optical-depth float array and raw two-channel segmentation array. **Only3 RGB proofs**, not a bulk image dataset. The three RGBs were actually opened/inspected: rectangular orange brick remains between visible robot fingers on a white raster background; no visible transport/motion is claimed from near-identical hold views.

Segmentation needs deterministic unmixed geom IDs. A **separate** software-proof model sets offscreen multisamples4→0 at renderer allocation. The source XML, verified compiled identity model, physics/material arrays and future Metal profile remain unchanged. This raster label-proof setting is explicit, not a training appearance/quality change.

|Ordinal / tick|Target segmentation pixels|Target ray identity|Maximum ray-vs-rendered optical-depth error|
|---|---:|---:|---:|
|0 /28600|4244|16/16|1.8318347866363993e-8m|
|6 /29800|4244|16/16|2.9497076767248664e-8m|
|12 /31000|4244|16/16|3.6446023990444054e-8m|

Ray sample selection is deterministic row-major evenly spaced target-mask entries, max16; every result retained. Calibrated pixel-center rays start at optical near plane to match camera-housing clipping, query the actual nearest geom and compare optical forward depth. Raster depth tolerance is explicitly0.1mm, **not** the calibration-equivalence tolerance. No state was reselected for visibility/ray success. Zero/occluded masks would remain in the output with zero status and false proof flags, not be filtered or replaced. Here all three fixed samples happened to have4244 target pixels. No visibility claim is made for unsampled endpoint states beyond geometric projection.

### Not Metal/Mitsuba appearance proof

Future intended renderer pins FrameRenderer source, profile and dependency hashes separately. Effective film320x240 /64spp /threads1 /intended `metal_ad_rgb`, tent RGB film and original material/light parameters. These are **declared future training settings**, not an assertion that Metal ran here. MuJoCo raster images cannot certify the future BSDF/light/camera implementation. `metal_live_appearance_proof` remains PENDING; consumer bridge/identity-visible path still separately required. No training readiness inferred from the three passing software sensor checks.

## Reproduction and bounded verification

Generate a **fresh** output only (existing output directory refused):

```
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 PYTHONPATH=src \
  .venv-legophys04/bin/python -m so101.teacher_wrist_candidate \
  --inventory /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-scope-inventory-v1/revision-001/inventory.json \
  --output /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/FRESH_CANDIDATE
```

CLI replaces `mj_step` with a failing tripwire before derivation. Only FK/kinematics/ray queries and3 renders occur. Output paths are explicit metadata, so a reproduction under a different directory has distinct candidate JSON hash while its physical labels/sensor arrays should match; do not falsify file hashes for cross-host relocation. Files0644/new directories0755.

`tests/test_teacher_wrist_candidate.py`: **15 passed** with actual revision002 fixture. Meaningful FOV/resolution/dynamic camera pose/type changes, model color/group changes, nonidentical XML, asset/source hash mutation, mask promotion, source-pose mutation, missing label and history022/transport024 substitutions reject. Floating1ULP camera differences within abs1e-12 allowed; resolution/type changes and nonfinite calibration are not. Existing role/mask/boundary checks remain intact.

Combined new wrist + scope inventory + actual004 record + exact HOLD regression suite: **47 passed,0 skipped**, all actual fixture flags enabled. No optimizer/native dynamics required for tests.

## Preserved preliminary revision

Preliminary revision001 remains untouched (manifest SHA `f065671c8e1a2de874c0b5c95fbf61d34b7dbd7d72d2ca017215c3087a155646`, candidate SHA `8ab4fce1b6c02d37a29e4a5d90a7f3b4a46d0fb943e66233de081e6c5d6dd842`). Exact exporter source preserved by commit1e9d9b3. It already had correct320 FK/software proofs, but nested the source scene's intended320 calibration under review provenance rather than independently pinning actual640 endpoint observations. Revision002 supersedes it for **candidate contract inspection** by explicitly separating these sensors. No old file, role, mask, physical grade or image was rewritten. Both remain unadmitted/non-ready; no canonical pointer was created.
