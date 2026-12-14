# New-family camera-driven LM teacher task: square brick 3005

## Actual scene and interaction

Record root:
`DATA/outputs/rust-demonstrations-v1/lm-camera-teacher-v1/attempt-003-new-family`

This is a genuinely new scene/family, not another reset of the round-part task:

- Supported explicit mesh/box catalog part **3005**, an orange square brick.
- Frozen validation family
  `2f9ddc598589ebabc307c32156780f8f185ee648a0e0db645d76a79606a545e5`.
- Fresh pinned Rust 0.4 world/snapshot ABI 04; native SHA256
  `a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`.
- The recipe supplied only scene geometry and a disclosed prepositioned initial
  robot reset. No prepared/scripted command sequence was used.

The LM opened the actual wrist and side images **at tick zero before any motion**.
The square shape was visibly distinct from the earlier round part. Every later
move followed a freshly opened wrist and side image, with exact frame IDs/SHAs,
public rationale, raw bounded skill arguments and actual executed joint targets
stored separately. No object pose selected a grasp; private geometry was used
only by rendering, FK/IK safety and the independent grader.

The observed sequence was: open-arm settlement hold; image-chosen 10/8/6 mm
approach increments; partial closure to inspect the finger arc; further 4/3 mm
visual height corrections; separately observed smaller closures; 3 mm diagnostic
lift; an observed 8 mm test lift; and a final 1.2 s requested hold. Unlike the
round-part recovery, these actual side images showed near-level toes and a
centered square body, so the teacher did **not** copy its wrist tilt or lateral
correction. The part visibly followed the fingers in the fixed side camera and
remained finger-relative in the wrist view. The actor then stopped for grading.

## Independent recorded outcomes

- **16 executed LM decisions, 113 actual state/action transitions**, 11.3 s native
  motor time. All 15 preparation and 98 task transitions remain in the record.
- **0 rejected/unsafe actions** in this task.
- Limited relative **HOLD scope passes**: 2.788 s continuous bilateral hold,
  0.03314 mm maximum relative-position slip, 28 bilateral action frames.
- Measured body-origin rise: **11.3683 mm**.
- Worst executed cold overlap: **6.09 µm**, below the unchanged limits.
- Generic unsupported-lift/force and full-task grades remain **false** because
  the support-force interpretation remains unvalidated; no admission exists.
- Peak jaw loads: approximately **34.11 / 34.11 N solver estimates**, not measured
  tactile/hardware forces.
- Recorded final whole-scene motion budget **fails**: 0.383884 mm path /
  0.164339 mm envelope versus 0.1 mm. Its actual command stream was affected by
  the now-proven HOLD interpolation defect; the original failure is retained.
  See [LM_TEACHER_HOLD_DEFECT.md](LM_TEACHER_HOLD_DEFECT.md). The future-only
  producer fix does not repair or relabel this historical tape.

A separate offline same-build replay matched every recorded pre/post state for
all **113** transitions. That verification is not another teacher attempt.

## Factual air-gap/other-contact evidence

`single-part-air-gap-contact-evidence.json` records:

- Final exact mesh/box table clearance: **10.9458 mm**.
- Conservative all-orientation table gap throughout all **2400 final-hold native
  ticks**: at least **9.2977 mm**.
- No other dynamic pieces, static/pile contacts, nonjaw arm contacts, self
  contacts or nonzero cached raw support impulses during that window.
- 4800 intended target-jaw contact records (two jaws per tick).

These are factual geometric/contact-query observations, **not** a silent change
to the generic force/lift grade or a general engine certificate.

## Data contract and limits

`scene.json`, per-decision intent/plan/frames/results, observation metadata,
`full-actual-frames.jsonl`, `episode-teacher.json`, `qualification-teacher.json`,
`teacher-observation-audit.json` and replay/contact evidence remain hash-linkable.
The observation slideshow is chronological review imagery, not continuous video.
Its side crop is explicit and posthoc; full raw views were the actual LM inputs.

Review images remain **640x480 software-EGL raster** observations. The separate
intended training view is actual 320x240 wrist live photoreal rendering; nothing
is resized or retagged into training RGB. No optimizer, hardware, cloud teacher
billing, normalization refit or production admission was performed. The family
split remains frozen; round and square families do not leak across it.

Together with the retained failed round-part prefix and its explicit recovery,
this yields **two independent LM-teacher families / 41 executed decisions /
282 unique state-action transitions**, plus the retained zero-motion rejected
request. The failed prefix is included in the round family's combined tape and
is never double-counted or silently removed. These are small, scoped benchmark
records, not a bulk or generally qualified training collection.

## Immutable handoff pins

- New-family manifest: `attempt-003-new-family/manifest-teacher-new-family-003.json`,
  SHA256 `ca1dc1927513fdafc33510dd2abd97d92a9293f72c6481dd0368f5e2e98059f8`.
- Aggregate family/count descriptor: `lm-camera-teacher-v1/teacher-families-summary-001.json`.
  The first 105-transition failure prefix is included in the round family's
  combined 169-transition tape and is not double-counted.
- Known actual recording defect: `known-producer-defect-hold-ramp.json` explicitly
  binds affected decision 16 to the causal offline comparison and future-only fix.
- Exact old recording source: `code-handoff/teacher-recording-source-22374cb.tar.gz`,
  SHA256 `7d386fc84bebb474589523a126f2f07fbf1bb2d60b312753e2075410a222c2ca`.
  A checkout of the future fixed producer is not misrepresented as the code that
  executed these historical holds.

All original observer failures, qualifications, control commands and actual
images remain unchanged; no counterfactual diagnostic state becomes teacher data.
