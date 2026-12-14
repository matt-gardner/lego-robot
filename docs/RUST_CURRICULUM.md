# Deterministic catalog-general curriculum preparation

`so101.rust_curriculum` prepares **recipes and FK geometry only**. It has no
production collection command. The new artifacts are not physical episodes,
qualified grasps, admissions or permission to launch training.

## Exact source and scope

The authoritative input is the catalog helper's immutable
`rust-catalog-v1/release-007-scoped-index.json`, SHA256
`f0ebefb99db595456ccf577bc6e3ca8750da892d4a8dff1f42c2632928931f5f`.
It pins release-007 coverage (SHA256
`ecd7dcd6bd4fbf73cdc848d8a2f480a95a310ab678878658ec1f7b400a1e3eae`)
and the exact manifest, receipt and Rust-check file for each of **15** checked
geometry/upright-drop candidates. The producer verifies all those hashes,
identities, SI units, sampled geometry status, drop status, finiteness,
settlement, runtime-version consistency and receipt-to-part identity.

Those receipts are one-part low-energy upright **0.3** drop evidence, not mixed
scene/grasp qualification or automatic **0.4** qualification. Generic `3001` and
`2705` are not checked members and cannot be selected through a fallback. The
full catalog is not treated as ready.

Every source entry explicitly says `grasp_strategy.status=unsupported_unproven`.
That remains true in the recipes. Bounds compatible with a small upright
brick/round pinch can create an **unvalidated geometry candidate** using the
experimental fixed-tip IK template; they never become proven graspability.
Other geometries have explicit `unsupported_missing_grasp_strategy` results.
No thin-tile, slope, large-part or hole-aware strategy is silently invented.

## Bounded recipe generation

```sh
PYTHONPATH=src .venv/bin/python -m so101.rust_curriculum \
  --catalog-index DATA/outputs/rust-catalog-v1/release-007-scoped-index.json \
  --expected-index-sha256 f0ebefb99db595456ccf577bc6e3ca8750da892d4a8dff1f42c2632928931f5f \
  --template-xml /absolute/canonical/robot-scene/model.xml \
  --assets /absolute/robot-model/assets \
  --output DATA/outputs/rust-demonstrations-v1/curriculum-preparation-v1/NEW-REVISION \
  --seed 0 --seed 7 --target 3062b --target 3005 \
  --distractor 3024 --distractor 3068b
```

Use the actual absolute DATA path in a shell; `DATA` above is descriptive.
The CLI is capped at two independent seeds and currently prepares one- and
three-object stages, at most four task recipes. The internal stage contract also
supports two objects. The complete layout is generated once per seed; stage
prefixes and every target/controller retry retain **one family lineage**. The
family identity excludes stage, target choice, controller version and catalog
release, so related layouts cannot leak across train/validation after a recipe
change. Different independent seeds have different lineage IDs. Family hashing
and selection happen before any dynamic outcomes.

Native box cells remain **box** geoms with exact half extents. Explicit convex
cells remain individual convex meshes with their exact local transforms. No
whole-part hull, filled hole, arbitrary tube, origin recentering or duplicated
mass is substituted. Body mass, COM, principal axes, inertia and friction are
copied from the exact source manifest, including the declared historical
bounding-box inertia approximation. Both cell types are render-visible group 2
with unchanged active contact masks and explicit shared rendering/collision roles.

Placement uses composed body/cell geometry bounds, not assumed centered origins.
Each new body starts at a constructive 4 mm table gap. Distractors are placed
with a bounded deterministic search and >=8 mm separated XY bounding boxes.
Failure to place a layout is an explicit unsupported outcome, not a resampled
successful episode. The wrist contract is the actual named 320x240 camera and
compiled FOV/local pose, not a static overview or hardcoded FOV.

The shared FK/IK planner prepares new approach/descent/close/hold/test-lift
commands. All 110 planned waypoints are checked with the full robot geometry:
actual table-plane clearance, enabled self contacts, arm/distractor contacts and
nonjaw arm/target contacts. Planned closing jaw/target command overlap is recorded
separately: it is **not** evidence of bilateral loads or a predicted successful
hold. Geometric checks use an explicitly labelled upright support-plane reference,
not a fabricated physically settled state. No dynamics is advanced.

## Recipe contract and hard collection gate

Each recipe contains:

- original independent family/seed, stage and exact target/object identities;
- composed placements/bounds and hash-pinned catalog/check/receipt provenance;
- scene XML/hash, source robot hash and actual wrist/render/collision contract;
- complete initial qpos, absolute-radian commands, phases, action rate and dt;
- numeric physical grading rules, required cumulative-motion settlement,
  state-tape and wrist-label schema versions;
- FK preflight measurements, intended-target-overlap caveat and compiler version;
- `physical_qualification: not_run`, `collection_ready: false`, `admitted: false`;
- `collection_gate.blocked: true`, including pending independently validated
  version-pinned engine, actual wrist training bridge proof, measured Rust
  settlement/per-tick grading and unqualified candidate strategy.

The existing `collect_trace_seed` path rejects a blocked recipe **before creating
an episode or loading a native world**. The generator provides no automatic
unblock mechanism. New production collection must wait for the coordinator's
validated pinned runtime/bridge path and create fresh same-build snapshots with
actual motion-based settlement and per-tick grading. No old 0.3 result is promoted
by the coming 0.4 static-row fix.

## Current readiness and tests

The small prepared curriculum targets **3062b and 3005**, with **3024 and 3068b**
as few-piece distractors. Both single and three-piece stages have independent
train and validation seed lineages. This is diversity of **prepared geometry**,
not more qualified training data. The previous physical hold pair, its failed
attempts/quarantine and wrist-label revision remain immutable and separate.

The focused suites pass **41 tests**, including exact/noncentered transformed box
bounds, native-box preservation, unsupported geometry/strategy refusal, family
sibling leakage prevention, catalog hash mismatch rejection, deterministic
multi-shape scene/command reproduction with `mj_step` forbidden, blocked recipe
collection refusal and a deliberate gripper/distractor overlap that the geometric
preflight correctly rejects. Prior actual software-EGL wrist segmentation and
calibrated ray checks remain passing. No additional RGB or optimizer work is
part of this preparation.

## Authoritative prepared artifact

`DATA/outputs/rust-demonstrations-v1/curriculum-preparation-v1/revision-004/manifest.json`

SHA256: `290b2bd1eabc550068e3afbe63459525c4021d9318cc240f250ba09e018a2262`

This revision pins the producer **and all shared geometry/planner/wrist/table
preflight implementation hashes**, catalog source, each full recipe and its scene
XML. Earlier numbered preparation drafts are retained, not used as authority.

Actual bounded outcome:

| Target | Stage | FK geometric status | Minimum complete-arm table clearance | Self/distractor overlap |
|---|---|---|---:|---:|
| 3062b | 1 object | prepared geometry candidate | 0.600 mm | 0 / 0 |
| 3062b | 3 objects | prepared geometry candidate | 0.600 mm | 0 / 0 |
| 3005 | 1 object | prepared geometry candidate | 0.600 mm | 0 / 0 |
| 3005 | 3 objects | prepared geometry candidate | 0.600 mm | 0 / 0 |

Seed 0 has one train family containing both stages; seed 7 has one validation
family containing both stages. The fixed split has two **recipes** in each split,
not two collected episodes. These seeds were selected by deterministic family
hash before any dynamic outcome. All four recipes remain `collection_ready:
false`; **0 physical rollouts, 0 qualified new episodes**. All 15 catalog grasp
strategies retain `unsupported_unproven`: 2 only fit an unvalidated geometric
experiment template, and 13 are explicitly missing a strategy.

Next collection readiness still requires deliberate adoption of a separately
validated version/binary-pinned engine, training bridge proof, fresh same-build
worlds/snapshots, actual cumulative-motion settlement and unchanged per-native-
tick grading. The physics helper's announced 0.4 source fix is not silently
installed or used by these artifacts. Old 0.3 physics examples, qualifications,
quarantines and original/derived camera revisions are untouched.
