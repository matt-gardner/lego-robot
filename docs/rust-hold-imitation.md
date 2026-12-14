# Wrist-calibrated numerical HOLD imitation diagnostic

This phase uses real, hash-pinned **numerically qualified approach/closure/HOLD**
demonstrations with family-disjoint positive training and validation episodes.
It is state-only supervised imitation over recorded Rust 0.3 dynamics, not
online RL, a full-grasp qualification, unsupported-lift certification, or proof
that the trained policy can hold an object. The earlier real closed-loop Rust
policy test remains separate evidence; no new local physics is stepped here.

## Source and derived identity

Physical subset:
`$DATA/outputs/rust-demonstrations-v1/simple-scenes-002/collection-001/benchmark-subset-04a096dfd825e101.json`

- Full subset SHA256:
  `db9e32d9eee2cdc7ad458013abace6b75a75edd70895b80e04130a04ef39b512`.
- Pure physical producer grader SHA256:
  `0cd85c72b49e52631c0eb737840aa62c27cdf62bf93f64ed4bdc5f37f62d702a`.
- Positive TRAIN `5c520b6b88e1c1208df044d4`, positive VALIDATION
  `ab4605ff63109bcdc1c550c1`, each 110 new Rust action transitions.
- Original two failed attempts remain excluded. Source numerical hold durations
  5.165 / 5.1615 seconds. Unsupported-lift and full-task outcomes remain false.
- The reader independently regraded all positive evidence, checked original
  qualification agreement and every pinned source artifact, and refused both
  Linux snapshots on Mac. Qualification is not borrowed for new local resets.

The original tapes declared a static 640×480/FOV45 camera, which is **not** the
intended production wrist observation. In addition, the new catalog target's
64 solid cells were in group 3, invisible to production renderer groups 0/1/2.
Neither mismatch was excused by numerical calibration tolerance.

Explicit derived revision:
`$DATA/outputs/rust-demonstrations-v1/wrist-labels-v1/revision-002/manifest.json`

- Full SHA256:
  `ad3bf0c511b751854b1262760ba360b7cd8e149c0a739b652c4776c0f600786c`.
- Original static metadata, physical XML, source states, dynamics qualification,
  failures and family split are retained unchanged and hash-linked.
- New `visual_model.xml` changes **only** each named target cell's render group
  3→2. XML structure/attributes and independently compiled geometry, transforms,
  RGBA/materials, body mass/COM/inertia, joints, actuator and contact flags must
  otherwise match. Renderer group filters are not globally relaxed.
- Target appearance is the **verified 64-cell solid representation**, not a
  covert substitution of original CAD or a claim of photoreal original geometry.
- Future scene production must emit an explicitly declared visible appearance
  at source rather than routinely repairing groups after collection.

`RustWristCorpus` verifies the physical/derived chain, all local mesh and catalog
manifest dependencies, effective material/linear-RGB mapping (118 geoms/model),
renderer/profile source SHA, and per-state FK camera/target projections. Failed
attempts are audited but never presented as positive training examples.

## Actual camera and visibility checks

Production `FrameRenderer` is kept unchanged. It uses actual `wrist_cam`, actual
`model.cam_fovy`, actual FK camera pose, 320×240 film, no crop/distortion, y-FOV,
tent RGB filter and declared near/far clips. This revision's actual FOV is 61°,
focal length 203.71957431913071 pixels and near plane ~0.01375280242 m.
No fixed-61 assumption is retained in the training adapter's camera-point input:
`camera_point_from_calibration` uses the declared intrinsics at every row.

The source renderer SHA is
`e21b5da17e249fd3dd55b223fecbe257f48b22d39b3a605a18ac44ca1f6f6af8`.
Profile source `pile_pathtrace_v1.json` SHA is
`0ec54982c6b94be11281a283018bac9394e27fc7ad070aefb263cd4d0f0fcc79`.
Effective override is **64 spp**, threads 1, 320×240, `metal_ad_rgb`; effective
profile SHA is `ffc83b63cc612bd25c175de957c9b5ffbdfd89af00f601f4c420ac9cb468cbc4`.
64 spp still shows visible grain and is not claimed noise-free.

Independent Mac FK validation covered both positives' 110 pre + 110 post views:
max calibration delta 5.55e-16 in declared units, target camera xyz delta
7.29e-17 m. Exact string/type/dimension and camera model checks reject static
views, 640×480, 45° FOV, cropping/distortion and meaningful pose/intrinsic changes.
Only explicitly declared floating calibration leaves permit abs<=1e-12; original
values/hashes are retained and differences reported.

Actual production GL segmentation established visibility, not a projected-box
assumption: all 110 pre-observations in each positive have visible target pixels.
Original group-3 targets had zero pixels in all six sampled original/twin checks;
derived pose-74 target masks had **749 train / 759 validation** pixels. Production
box center, depth and camera xyz matched the independent FK labels.

Before loading the policy or optimizing, actual Metal film dimensions and
**eight actual Metal sensor rays per family** were checked at segmented interior
pixel centers. Their directions matched the declared calibration, and CPU
geometry queries from those actual sensor-ray origins/directions hit the target
for all **8/8 + 8/8** rays. The declared near plane is essential: a camera-housing
intersection before the near plane must not be mistaken for an image ray hit.
Both actual Metal proof previews and pose/profile/ray evidence are retained.

## Graphics ownership, not a hidden interoperation claim

First attempt `rust-hold-wrist-sft-v1-20261213-222233` failed **before policy load,
zero optimizer updates**: a GL segmentation callback after switching to Metal
returned a bad segmentation ID (`621` outside the 89-entry mapping). The failure
and original receipt remain intact. No bad segmentation ID was clipped, masked,
or relabeled as visibility.

Repository context helpers (`sim_skills.activate`,
`train_trajectory_rl.activate_render_context`) establish that GL ownership needs
both make-current **and offscreen FBO rebind**, not make-current alone. The memory
pointer `simulation.md` was not present in the checkout; the actual repository
helpers were inspected rather than inventing their behavior.

The chosen recorded-state architecture finishes **every** pose-keyed segmentation
label and the exact pose-74 sensor-check mask in an explicit GL phase. It restores
context + offscreen FBO when switching GL renderers, hashes the labels/mask/pose,
then closes the phase. Any later segmentation/render callback raises. Only Metal
RGB and CPU FK/ray queries run afterward. This is not cached RGB and does **not**
claim that interleaved online GL/Metal rendering is now validated.

## One bounded six-update result

Completed managed run:
`$DATA/outputs/rust-hold-wrist-sft-v1-20261213-222457/`

- Six real batch-2/history-4 production SmolVLA/AdamW updates, fixed schedule,
  no extra freezing, no feature cache, no stored-image input or CPU fallback.
- 103,491,801 trainable / 350,165,184 frozen parameters: production freeze policy
  unchanged, not full-backbone fine-tuning.
- All six gradients finite/nonzero (19.77–46.05); action-output weights changed
  each update (max absolute per-update delta 9.46e-6–1.007e-5).
- Training total losses: 4.004, 4.307, 3.542, 3.041, 3.031, 2.801. These use
  different scheduled states, so they are not a controlled learning curve.
- Fixed held-out states/flow noise, before/after only, no validation-dependent
  hyperparameter or step selection. Mean total loss **64.8413→62.9422**;
  mean action loss **61.7327→60.2164** (−2.46%).
- High absolute held-out loss remains a warning, not a success. CPU distribution
  audit found validation shoulder-pan target −15.44 training standard deviations
  and wrist-roll −10.71: these joints have essentially no variation in the lone
  training family and use the train-only 1-degree std floor. The two-family set
  does not support a generalization claim. Statistics were not refit to held-out
  data, and no retry/hyperparameter tuning was performed to improve the score.
- No local dynamics, physics queue, native reset, policy control rollout or
  unsupported-lift/task-success evaluation occurred during this SFT run.
  `policy_task_success=null` is intentional, not omitted evidence of success.
- No checkpoint/admission record was exported.

Managed launcher exit 0 in **26.38 s**, instrumented total 24.37 s. First mirror
refresh succeeded; 20.18 s heartbeat was during preparation/evaluation, terminal
mirror recorded six actual updates. No trainer remains active. Before this
experiment, a separate managed preflight-only run `...222021` completed in 4.37 s
with zero optimizers, validating source/calibration/actual segmentation.

Median of five post-first-update batches:

| Stage | Time |
|---|---:|
| Total batch | 799.1 ms |
| Data, live rendering + preprocessing | 495.1 ms |
| Fresh render component | 483.1 ms |
| Scene update component | 177.4 ms |
| Path trace component | 297.8 ms |
| Readback component | 5.63 ms |
| Forward incl. audited preprocessing/transfers | 213.0 ms |
| Backward | 53.9 ms |
| Clip + AdamW | 25.8 ms |

Every batch demanded eight fresh history images; no cross-update reuse. Queue
0 (serial); physics during training exactly 0. Startup including source/FK/GL
preparation, Metal ray proof, model loading and held-out-before probe was 17.11 s.
GL/FK/source preparation itself was 2.13 s. Final MPS driver allocation 5.11 GB,
not a sampled peak. Shared GPU competition was not independently measured.
Rendering dominates this workload; lowering spp would be a quality tradeoff,
not a free optimization. No throughput scaling claim is made.

### Exact-preview evidence limitation

Historical files named `consumed_train_wrist.png` and
`consumed_validation_wrist.png` are **pose-74 Metal sensor-proof renders**, not
persisted tensors from a subsequent `forward_entity` call. Their normalized
pixel hashes did not match later same-pose live-render hashes (Metal sampling
was not bitwise deterministic); they are NOT labeled as exact consumed input.
Actual training batches did pass image hash checks at the MPS tensor boundary
and actual `forward_entity`, with pose/camera/render IDs retained.

Latest code adds a tested `persist_batch_preview` at the actual batch boundary,
with exact tensor roundtrip/hash and render/state IDs; future sensor-proof files
are named distinctly. That telemetry enhancement is CPU-tested, not falsely
claimed present in this completed run. No optimizer experiment was repeated
merely to fill the missing historical preview artifact.

## Launch and recovery

Use `scripts/train_rust_hold_imitation.py` only via the existing managed launcher:

```sh
/Users/matt/lego-robot/.venv/bin/python scripts/sync_gpu_dashboard.py --local \
  --output "$DATA/outputs/FRESH-RUN" --job-id FRESH-RUN \
  --launch-command "$DATA/outputs/FRESH-RUN/prepared.json"
```

Prepared commands for the exact runs are archived beside their receipts/logs.
All four source files recorded by the completed run were independently checked
against the logged SHA256 and copied byte-for-byte into `runtime_source_snapshot/`
next to its durable mirror. This preserves the actual runtime implementation,
separately from the later CPU-tested exact-preview telemetry enhancement.
They pin the physical/derived manifest hashes, output benchmark guard, inspected
preflight proof SHA, six-update bound, offline cached model and explicit own-src
PYTHONPATH. They run as an owned persistent background job with automatic
20-second mirrors, never a bare/detached trainer. Before retrying, reconcile
PID/command identity; retain failures and use a new versioned output directory.

The shared Mac 0.2 environment was not modified. Runtime used its cached
Torch/MPS/Mitsuba stack plus explicit isolated 0.3 site-packages ahead of it for
native/NumPy identity, and this checkout's `src` first. The exact archived PURE
physical grader (SHA above) was loaded in a small prepared-command bootstrap,
not replaced with a newer producer source or a stale shared checkout import.
No Linux snapshot was deserialized on Mac.

The known 0.3 cold-start static manifold defect remains visible: it can generate
a spurious ~30 mm solver row and kick a freshly initialized body. Warm continuation
and a later accurate cold query do not repair that prior response. This state-only
experiment does not certify fresh cold scenes or implicitly adopt the upcoming
0.4 solver/snapshot ABI. Original recorded-source qualification remains limited.

Focused bridge/consumer/online validation: **50 CPU tests passed**. It covers
allowlisted visual changes, actual calibration vs hardcoded FOV, invalid camera
views/types, terminal post-state label vs dummy action padding, GL context + FBO
ownership, rejection of late GL callbacks, and exact future batch-preview
capture. Actual dataset hashes/FK/segmentation/Metal sensor evidence are separate
runtime artifacts, not represented as unit-test coverage of all physics.

## Reproducible CPU joint-domain audit

`scripts/audit_rust_training_domain.py` reproduces the normalization/support-gap
finding from the completed run without rendering, resetting, stepping physics or
optimizing. It reuses the pinned physical reader, verifies actual XML/assets and
joint limits, encodes the recorded radians in production degree/gripper-percent
units, and requires the recorded means/stds to match an exact **TRAIN-only** fit.
A fit contaminated by validation rows fails rather than silently being repaired.
Terminal post-only states are not valid command targets and are excluded.

The report includes raw train/validation ranges, constant training columns,
std-floor application, fraction outside the training range, held-out normalized
ranges and a descriptive train-mean target RMSE. The latter is **not comparable
to the policy's stochastic flow-matching action loss**. This auditor is expressly
informational: it adds no admission/readiness threshold, changes no normalization,
and does not authorize validation-driven retuning or another campaign.

Actual output: repository `outputs/rust-joint-domain-audit-v1/domain_audit.json`,
also archived with the completed HOLD run. It independently confirmed exact
TRAIN-only scaling, constant shoulder-pan/wrist-roll training actions, and
held-out maxima 15.4388 / 10.7091 standard deviations on those axes. The natural
next data question is predeclared independent TRAIN pose coverage, not another
optimizer replay on this tiny set. Existing held-out data/splits remain frozen.

Example after loading the exact pinned producer grader as for the original run:

```sh
PYTHONPATH="$PWD/src" "$PYTHON" scripts/audit_rust_training_domain.py \
  --manifest "$DATA/outputs/rust-demonstrations-v1/simple-scenes-002/collection-001/benchmark-subset-04a096dfd825e101.json" \
  --manifest-sha256 db9e32d9eee2cdc7ad458013abace6b75a75edd70895b80e04130a04ef39b512 \
  --run-log "$DATA/outputs/rust-hold-wrist-sft-v1-20261213-222457/live_input_training.json" \
  --data-root "$DATA" --output "$PWD/outputs/FRESH-DOMAIN-AUDIT" \
  --benchmark-only-allow-unadmitted
```

The seven new pure-CPU domain tests bring the combined focused set to **57 passed**;
the completed GPU experiment and its recorded source implementation are unchanged.
