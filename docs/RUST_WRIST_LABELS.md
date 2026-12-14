# Actual wrist calibration and FK-derived labels for Rust state tapes

The original physical tapes declared an auxiliary static 640x480 / 45-degree
camera. They **must not** be consumed as labels for the actual training renderer's
moving `wrist_cam` film. Changing a focal number, resizing an old image or
stretching an old box does not fix that mismatch.

`so101.rust_wrist_labels` publishes a new immutable view/label revision from the
complete recorded Rust joint/body states. It never resets or steps a dynamics
engine, changes a physical qualification, admits an episode, or generates bulk
RGB. The source static tapes, qualifications, hashes and family assignments stay
unchanged.

## Authoritative revision

`DATA/outputs/rust-demonstrations-v1/wrist-labels-v1/revision-002/manifest.json`

SHA256: `ad3bf0c511b751854b1262760ba360b7cd8e149c0a739b652c4776c0f600786c`

- Source physical subset: `simple-scenes-002/collection-001/benchmark-subset-04a096dfd825e101.json`,
  SHA256 `db9e32d9eee2cdc7ad458013abace6b75a75edd70895b80e04130a04ef39b512`.
- 4 original attempts / 440 action intervals / **880 pre/post wrist state views**.
- Positive training and validation IDs/families remain unchanged: respectively
  `5c520b6b88e1c1208df044d4` and `ab4605ff63109bcdc1c550c1`.
- Both original failed attempts remain in the population, not positive labels.
- Revision 001 remains immutable as a preliminary schema/profile artifact;
  revision 002 is the reviewed implementation using the renderer's exact shared
  linear-color helper and explicit label-validity/compiler provenance.

## Exact renderer contract

The source of truth is `FrameRenderer.render/_update_scene` in
`src/so101/pathtrace_recordings.py`, SHA256
`e21b5da17e249fd3dd55b223fecbe257f48b22d39b3a605a18ac44ca1f6f6af8`.
This was checked against the published checkout, without editing it.

- Actual film: **320x240**, RGB, tent filter; no crop or distortion.
- Camera name: **`wrist_cam`**.
- Vertical field of view is read from the compiled model's `cam_fovy`, **not**
  assumed to be 61. These fixtures actually declare 61 degrees, giving
  `fx=fy=203.71957431913071`, principal point `(160,120)`.
- Per-state world camera comes from `cam_xpos` and `cam_xmat`: columns are
  right/up/back, optical forward is negative column 2. Local attachment pose,
  camera-body name, intrinsic matrix and near/far clips are also recorded.
- Clips follow the actual renderer: near `min(znear*extent,0.02)`, far
  `zfar*extent`. These models have near approximately 0.0137528024 m.
- The profile is the actual `pile_pathtrace_v1.json`, SHA256
  `0ec54982c6b94be11281a283018bac9394e27fc7ad070aefb263cd4d0f0fcc79`,
  with the training bridge's explicit overrides: samples 64, threads 1, width
  320, height 240; intended variant `metal_ad_rgb`. Full profile and hash,
  material mappings, original colors, shared `linear_rgb` results, roughness,
  IOR and implementation dependency hashes are retained. The geometry is the
  verified 64-cell representation, **not an original-CAD photoreal identity**.

## Explicit visual twin, no physical delta

The initial scene producer put every target cell in group 3. MuJoCo's default
render visibility used by `FrameRenderer.visible_geoms` excludes group 3, so
those originals would render **no target**. Existing tapes therefore get a
separately hashed `visual_model.xml` that changes **only** the 64 target cell
`group="3"` attributes to `group="2"`.

A structural verifier reverses those exact declared group changes and requires
XML identity. Tests also compile both models and require identical geometry
vertices/faces/transforms/colors/materials, body mass/COM/inertia, contact flags,
friction, body/joint/camera mappings, actuator gains and timestep. The original
physics XML is never edited. No CAD substitution, new collision hull or body
origin adjustment is allowed.

**Future producer root fix:** new simple scenes now emit the same exact cells in
render-visible group 2 with unchanged `contype=1, conaffinity=1`, and explicitly
declare their shared render/collision role. No whole-part hull is added. Their
source camera metadata declares actual wrist calibration; the static overview is
only an explicitly named auxiliary camera. Already-correct target groups require
no visual repair in the sidecar producer. This fix does not rerun or requalify
any existing trajectory or adopt the future physics 0.4 runtime.

## Files and label semantics

The manifest pins original physical subset and all derived per-episode metadata,
visual XML and JSONL labels. Each metadata file additionally pins original
episode/frames/qualification/snapshot artifacts, source XML and assets, original
static calibration, source visual mapping, exact native physics identity,
unchanged family/task identity, derived wrist contract, material map and precise
visual-only operations.

Every `labels.jsonl` row contains `index`, `phase`, and `pre` / `post`:

- native tick/time, full wrist camera world pose/calibration;
- exact target body identity, body-origin world position and world COM;
- `target_camera_xyz_m`: **OpenGL right / up / back** coordinates;
- `depth_m = -target_camera_xyz_m[2]`, not Euclidean range;
- `center_uv_px`, `center_uv_normalized`, and `center_valid` for finite geometric
  projection inside the declared frustum only;
- unoccluded projected geometry bounds, optionally clipped to the image. Near/
  far-plane crossing is explicitly marked rather than inventing a box;
- FK link consistency and pixel/depth/world round-trip residuals.

These are **not segmentation or occlusion labels**. `visibility` is explicitly
`not_established_without_live_segmentation`; geometric bounds or an in-frustum
center never claim an actually visible target. The training bridge must use its
actual wrist renderer and production segmentation label path, verifying target
pixels/reprojection under this exact visual/calibration contract. No static
camera image/box is reused, resized or retagged.

## Verification

The focused data suites pass **30 tests**. New regressions cover static-versus-
wrist / 640-versus-320 / 45-versus-61 rejection, actual alternate-MJCF FOV 47
rather than an assumed constant, OpenGL/UV sign conventions, round-trip world
reprojection, complete visual-twin identity except declared groups, real tape FK
consistency and `mj_step` patched to throw during derivation. No OSMesa library
is available in the data helper container, so actual rendered target-pixel and
segmentation/reprojection checks are explicitly coordinated with the training
bridge; these CPU checks are not misreported as rendered visibility evidence.

Physical qualification remains numerical **hold-only** under the original
same-build 0.3 runtime. No unsupported lift/full-task success, general engine
certification, hardware transfer, human review or admission is implied.

### Additional actual rendered check (software EGL)

OSMesa is absent, but container-local **software EGL** was available with
`MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1`. The expanded
focused suites passed **31 tests**, including actual 320x240 wrist segmentation
of a hold state for **both** positive episodes. The original source groups yield
zero target pixels; each derived visible twin yields actual target pixels.
Rendered target bounds lie inside the independently projected mesh bounds.
Sixteen rendered target pixels per episode were independently ray-cast through
the declared wrist calibration and actual near plane; every nearest hit matched
the requested target geometry. Camera housing closer than the declared near
plane is correctly excluded, as in the actual renderer.

The immutable evidence is
`DATA/outputs/rust-demonstrations-v1/wrist-labels-v1/egl-render-reprojection-001.json`.
This verifies actual raster segmentation/projection, **not** Mitsuba material/
appearance identity. The training bridge's actual `FrameRenderer` check remains
separate. No physics was advanced and no image batch was generated.
