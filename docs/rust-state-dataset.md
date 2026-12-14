# Strict state-first Rust training consumption

`so101.rust_state_dataset.RustStateCorpus` reads an **explicit immutable producer
subset revision and full SHA256**, never a guessed latest file or directory of
all attempts. It imports with only NumPy/stdlib; putting it under the old
`control_model` package would inadvertently require Torch/OpenCV before a CPU
manifest audit. Producer collection code is not duplicated: the exact pinned
`so101.rust_demonstrations` source performs independent PURE physical regrading.
The producer module must be available from its corresponding published commit.

## Fail-closed boundaries

- Supported scope is explicitly `approach_closure_hold` for native-tick
  `grasp_window` evidence. `unsupported_lift` and `full_grasp` are refused.
  Numerical hold evidence is not force closure, unsupported-lift certification,
  human/Matt admission, or a full task-success claim.
- The full manifest and producer grader source must match their pinned hashes.
  Every frozen attempt's episode, frames, original qualification and snapshot
  artifact paths/hashes are checked, including failed/preflight sources.
  Relative paths cannot traverse or symlink outside the pinned root.
- Positives cannot overlap failed, preflight-rejected, quarantined or excluded
  IDs; nonexistent positives and cross-episode artifact substitutions fail.
  Failures remain in the audit population, never silently become SFT labels.
- Original qualification **and** independent regrade must pass and agree on all
  outcomes and metrics. Disagreement requires quarantine, not promotion. All
  sources remain explicitly benchmark-only/unadmitted.
- Frozen family IDs must be disjoint, match each episode and cover the declared
  population. Identical scene XML content across the holdout also fails even
  if someone renames a family ID. Positive train AND positive validation are
  required by `require_train_validation()` before any training experiment.
- Initial snapshot ABI and hash, first pre-action state, complete state mapping,
  joint units, integer action ticks, dt/index/clock/state continuity and the
  producer's native-tick evidence are checked. Nonfinite JSON is refused.
- `kinematic_rows()` produces explicit pre-action qpos and absolute-radian
  action targets only. It does not invent images, labels, accepted demonstrations
  or newly stepped local dynamics. Caller must independently measure matching
  scene XML/assets, body/free-joint mapping, visual geom identity and camera.
  Labels/images must use that exact visual contract at consumption.
- `restore_native()` is a separate operation. It requires exact package version,
  native-extension SHA256 and machine, then rechecks snapshot hash, mapping,
  initial clock and physical state. Linux 0.3 does NOT reset on Mac 0.3, and
  neither is compatible with 0.2. Fresh local Rust initialization is a new
  episode, not a way to inherit the recorded episode's hold qualification.
  Settlement history resets on native restore and must be reobserved.

## Explicit numeric camera equivalence

Content hashes and original camera JSON are never rewritten to force a match.
Exact camera keys, types, pinhole model, dimensions, strings and integer matrix
leaves are required. No bool-as-number, coercion, missing/extra fields or nonfinite
values are accepted. Only floating leaves in these declared calibration fields
allow an absolute delta of **1e-12 in the field's native units**:

| Field | Units |
|---|---|
| position_m | metre |
| right/up/forward | dimensionless |
| fovy_deg | degree |
| intrinsic_matrix | pixel |

Every accepted difference returns its field path/delta/units and both distinct
canonical camera JSON hashes. On the actual Linux→Mac mixed fixture, only the
two focal entries differed: 579.4112549695428 vs 579.4112549695427, delta
1.1368683772161603e-13 pixel. All other camera values, mapping, geom names/colors,
XML and asset hashes matched. This is cross-OS transcendental roundoff, not
permission to change a camera. Static-vs-wrist, 45-vs-61-degree FOV or
640×480-vs-320×240 remain real mismatches and cannot use this tolerance.

The original data camera is a static 640×480 pinhole. The intended production
policy uses actual `wrist_cam`, 320×240, with `model.cam_fovy` and FK camera pose.
Do not feed the original static metadata into that policy and call it matched.
A separate hash-linked wrist visual/label revision is being produced from the
complete recorded Rust states without rerunning physics. Physical source
qualification is retained as provenance, not relabeled as new native dynamics.
New catalog target cells are group 3 (hidden by default renderer groups): the
new visual twin must explicitly pin/verify only target-cell group 3→2 changes,
not silently replace CAD, colors or collision geometry. No GPU run has occurred
on these new hold data yet.

## Reproducible CPU audit

After merging the corresponding producer source, from this checkout:

```sh
PYTHONPATH="$PWD/src" /Users/matt/lego-robot/.venv/bin/python \
  scripts/audit_rust_state_dataset.py \
  --manifest "$DATA/outputs/rust-demonstrations-v1/simple-scenes-002/collection-001/benchmark-subset-04a096dfd825e101.json" \
  --manifest-sha256 db9e32d9eee2cdc7ad458013abace6b75a75edd70895b80e04130a04ef39b512 \
  --scope approach_closure_hold --benchmark-only-allow-unadmitted \
  --output "$PWD/outputs/rust-state-reader-NEW-NAME"
```

The CLI refuses existing output directories and anything outside repository
`outputs/`. It writes benchmark-only audit artifacts, not checkpoints/admission.
Exit 2 means the audited population is valid but positive TRAIN/VAL are missing;
other invalid provenance raises before nominally usable output is created.
The reader alone never launches inference, rendering, optimization or physics.

### Verified artifact results

1. Mixed pilot subset `7aaf96dd3df1adc8`, SHA
   `3f6dce1b08959f75aa9d522c09287d379c6fdfc743ae67a11c511941634fffab`,
   producer grader SHA `4abef2c7ce25f71a30fb20382229b145b47151a7c9b337983d77d0d6903da986`:
   full artifact audit and independent original/regrade agreement passed.
   100 positive kinematic transitions converted with independently compiled
   local XML/assets/mapping/visuals and the explicit camera-equivalence evidence.
   Campaign gate correctly returned **BLOCKED (train 1 / validation 0)**.
   Linux snapshot reset was refused on the isolated Mac 0.3 runtime.
2. Fresh simple catalog hold subset `04a096dfd825e101`, SHA above,
   producer source `fcfdc2d` / SHA
   `0cd85c72b49e52631c0eb737840aa62c27cdf62bf93f64ed4bdc5f37f62d702a`:
   independent regrade and every artifact/internal-provenance/family check passed.
   Positives train `5c520b6b88e1c1208df044d4`, validation
   `ab4605ff63109bcdc1c550c1`, each 110 transitions. Limited numerical hold
   5.165 / 5.1615 seconds; broader unsupported lift/full-task outcomes false.
   Two failed attempts excluded. `require_train_validation()` passed for this
   limited numerical scope only. Both native Linux snapshot resets were refused
   on Mac. Wrist-derived visual/label identity is a separate prerequisite.

Original producer sources for these audits were fetched from the verified data
bundles and loaded from isolated scratch files at exactly their pinned SHA; no
shared checkout or environment was modified to import them. After normal parent
integration the ordinary package import supplies the identical producer source.

## Isolated native Mac 0.3 adoption

Native build source: trusted `origin/main`
`338f17b90c1ae1fdf55cac2bc1e9438bbb0b6556`, independently cloned into
`/tmp/lego-training-engine03`. Native-only environment:
`/tmp/lego-training-engine03/.venv`, CPython 3.12.16 / arm64, NumPy 2.2.6,
MuJoCo 3.17.0, legophys 0.3.0. No Torch/MPS stack was installed there.
Maturin 1.12.6, locked release build with two jobs; Cargo home copied into
`/tmp/lego-training-cargo`, separate uv cache `/tmp/lego-training-uv-cache`.
The existing Rust toolchain was read via command-local RUSTUP_HOME; no global
configuration or shared Python environment was changed.

- Native extension SHA256:
  `3e18a57f0bf2edab9e72f1104209b15ec31feb953203fb8d886baaf64ae512e6`.
- Wheel SHA256:
  `3f23ed4b90c12dc3c5892aa36d3e020898110832acc2691b89ca99ecd579f0de`.
- `cargo test --locked --release ... --lib`: **20 passed**.
- Actual mixed `check_api.py`, `check_settlement.py`, scene option guards,
  inertia guards and `check_mjcf.py`: passed. Initial combined command omitted
  the required trace argument for scene guards (usage error only); rerun with
  the trace completed all remaining guards successfully.
- A fresh local mixed snapshot replayed three 200-tick commands with exact
  object/joint/arm poses, velocities, clock and cold-contact equality.
  Fresh snapshot SHA
  `a5c9f6837e9c2bf17384e21639ce025955f08a6ba01a20c569d51f3959c94168`.
- Shared native 0.2 explicitly rejected that 0.3 snapshot and remained 0.2.

**This is API/reset validation, NOT cold-scene physics certification.** At source
338f17b a known f32 cold static contact defect can produce a false ~30 mm row and
actually kick a newly initialized body; it is not merely a display/query issue.
Warm snapshot continuation can differ from a cold solve. Later query-only fixes
would not by themselves repair bad solver-row generation. No depth clipping,
post-response requery, relaxed threshold or inherited qualification is used to
mask this limitation. Do not start a new qualified campaign on that basis.

Wheel, identity JSON and fresh snapshot are archived under
`$DATA/outputs/rust-native03-training-adoption-338f17b/`.
Focused consumer/online tests: **36 passed** before the wrist-derived bridge
phase (`test_rust_state_dataset.py`, `test_rust_online.py`, `test_live_rust_input.py`).
These are scoped CPU checks, not a claim that the entire suite or a GPU campaign
ran. The prior eight-state proof and committed closed-loop mechanics run remain
separate evidence; neither is counted again as progress on task learning.
