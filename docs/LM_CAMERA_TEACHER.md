# Actual camera-driven LM teacher — first attempt

## Approach switch and honest result

The scripted candidate job had already completed before the coordinator's
redirection arrived; `stop_command` confirmed no active owned process. That run
remains historical **SCRIPTED** data and is never relabelled as LM teacher data.
No further scripted pass was launched.

The first real LM-teacher attempt is:

`DATA/outputs/rust-demonstrations-v1/lm-camera-teacher-v1/attempt-001`

**Result: failed grasp/test lift.** The independent native-tick grader found zero
bilateral contact frames, zero stable hold and effectively zero target rise.
The teacher noticed the unsuccessful diagnostic lift from fresh images,
reopened, and proposed a small lower correction. Whole-arm table-clearance
preflight rejected that request **before any motion**. The attempt was stopped,
not forced through the table and not declared successful.

- 16 executed LM decisions; 105 actual 10 Hz state/action transitions.
- 10.5 seconds of simulated motion; model thinking/tool pauses advanced no ticks.
- 15 preparation-hold transitions retained, plus all 90 later task transitions,
  including the failed lift and reopening. No retry prefix was trimmed away.
- Request 17 rejected with native tick **21000 -> 21000**, zero executed motion.
- All physical states are continuous across same-build interactive restores.
- No unsafe executed overlap was observed; support/force/geometry limitations
  remain explicit and no unsupported-lift/full-task success or admission exists.

## What the teacher actually observed and decided

Before **any** native physics tick or motor action, the assistant rendered and
opened both `observation-000-wrist.png` and `observation-000-overview.png` using
`read_file`. The orange round part was visibly present and below the open raised
fingers. Its identity/alignment was selected visually, not from an object pose.
The initial robot posture is an explicitly prepositioned task reset; it is not
an LM-generated reach and no old task command sequence was used.

The teacher then inspected a fresh actual image before every subsequent motion:

1. Hold the arm still/open for 1.5 s to let the new spawn settle; measured
   cumulative-motion settlement passed.
2. Approach in separately chosen 8, 8, 6, 4 and 3 mm increments as the part grew
   and moved relative to the fingers in the images.
3. Begin partial closure; the overview still showed a height gap, so make one
   visually chosen 3 mm correction rather than execute a fixed waypoint list.
4. Continue separately observed closure increments, reducing them from 0.24 to
   0.20, 0.10 and 0.06 radians as the actual image gap narrowed.
5. Perform a diagnostic 3 mm upward move, preserving the last commanded gripper
   position. The part shifted relative to the fingers instead of following them;
   the teacher explicitly recognized that this was not a secure hold.
6. Reopen by 0.18 rad, inspect, request a bounded correction; stop at the safety
   refusal. Independent grading subsequently confirmed the visual failure.

The helper performs only the requested bounded skill's IK/interpolation and
safety checks. It does not choose a grasp from exact object poses, auto-snap to
an object, replay a scripted seed, call an external teacher API or advance a
background simulation. Full object states are recorded privately for rendering,
physical grading and provenance, not returned as the teacher's grasp-selection
input. The optional teacher-selected camera-depth pixel skill was **not used**
for any motion in this first attempt.

## Exact records and reproducibility

- `scene.json`: native 0.4 build identity, source geometry/reset provenance,
  body/joint mapping, initial zero-tick state and exact initial snapshot hash.
- `teacher-events.jsonl`: each executed decision's native time, output snapshot,
  next observation and terminal stop event.
- `decision-NNN/decision.json`: actual inspected image ID/SHA, public LM rationale,
  chosen skill and raw skill arguments. These are distinct from the resulting
  absolute-radian joint commands.
- `decision-NNN/frames.jsonl`: actual pre/post body/joint/link states and signed
  velocities, every executed command, native dt/ticks and per-tick contact/load/
  relative-motion/depth evidence.
- `rejected-decision-017.json`: rejected intent, safety reason and unchanged time.
- `full-actual-frames.jsonl`: hash-linked derived concatenation retaining every
  preparation/task transition and source decision/local-frame identity.
- `episode-teacher.json`, `qualification-teacher.json`: task scope, measured
  preparation checkpoint, exact population and independent failed outcome.
- `teacher-observation-audit.json`: which views the LM actually inspected, image
  hashes, depth units/clipping provenance and camera-resolution distinction.
  An image ID by itself is **not** software proof that an LM inspected it; the
  actual `read_file` observations remain visible in the Dockyard conversation.
- `implementation-lineage.json`: exact wrapper commits/source hashes used for
  decisions 1–14 and 15–16. The later grip-command preservation fix is not
  misrepresented as having existed earlier.
- `teacher-observations-slideshow.gif`: compact chronological **observation
  slideshow**, not continuous-time video. SHA256:
  `a3e6fffb16dc40cc53f73baf166d850469ad8c3504108fb9ef5605e0dd20e1ba`.

Runtime is the validated Linux aarch64 `legophys 0.4.0`, native SHA256
`a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`,
with snapshot ABI 04. Old 0.3 snapshots are not restored or requalified. The
recording preserves complete same-build snapshots between interactive calls;
there is no physical time advancement during model pauses.

Review images are 640x480 MuJoCo **software-EGL raster** observations. Their
actual image hashes/calibration are retained. The intended live photoreal
training camera is a separately declared 320x240 wrist contract; these images
are not silently resized/retagged as training RGB. Native jaw loads are solver
estimates, not measured sensors, and mixed-scene support-force interpretation
remains unvalidated.

## Side observation and bounded recovery

After grading/stopping, `observation-016-side-contact.png` was rendered from a
fixed-workspace side camera and actually opened. No physics tick advanced. It
shows the part still on the table and the fingers at asymmetric heights with
visible side gaps. This provides a concrete reason to inspect fingertip
attitude/contact geometry before another approach, rather than insist on planar
XYZ lowering at an unsuitable attitude. Any next bounded camera-driven recovery
must link this failed attempt, retain the same family lineage and record its
initial source snapshot/reset or continuation explicitly. There is no silent
clean-success reset and no bulk expansion.

## Actual camera-driven recovery result

The single bounded recovery is `lm-camera-teacher-v1/attempt-002`. It is an
**explicit continuation at tick 21000**, not a reset. Its source manifest pins
the unchanged failed attempt; both segments retain the same family. The teacher
opened the fresh actual side and wrist images before each decision.

The side view showed unequal toe heights, so the teacher selected a small
`-0.07 rad` local-Y wrist tilt about the fixed fingertip. A new side image
actually showed the lower toe rise. The teacher then chose a 3 mm approach,
small separately observed closures, and a 1.5 mm camera-right lateral correction
when the images showed an off-center pinch. Only the known camera basis converted
that visually chosen direction to the world-frame skill; no object pose selected
it. A further small closure was followed by an observed 3 mm diagnostic lift,
then a 7 mm test lift and 1.2 s hold. Side images showed the part rise with the
fingers; wrist images showed nearly unchanged finger-relative position. The
teacher stopped for independent grading rather than declaring success.

There were **9 recovery decisions / 64 new state-action transitions / 6.4 s** of
additional motor time. The combined untrimmed history has **169 transitions** and
ends at tick 33800 / 16.9 s. Every transition was checked for continuity, and a
separate offline same-build replay matched every recorded pre/post state exactly.
That audit replay is not additional teacher actions or dataset collection.

Independent numerical outcomes, with the original first failure unchanged:

- Limited bilateral **HOLD scope passes**: 2.7955 s continuous hold, 0.1391 mm
  maximum relative-position slip, 29 bilateral action frames.
- Measured body-origin rise: **10.5299 mm**.
- Worst executed cold overlap: **5.10 µm** overall, **1.22 µm** against static
  geometry, below the unchanged numeric limits.
- The generic unsupported-lift/full-task grade remains **false** because the
  support-force interpretation is not validated. There is no admission or
  teacher-declared full success.
- The final whole-scene cumulative-motion observer is **false**: 0.3760 mm path
  and 0.1612 mm envelope versus its separate 0.1 mm budget. The worst path belongs
  to the gripper arm link, followed by the moving jaw. This evidence is retained
  verbatim; a relative-hold pass is not falsely called whole-scene settlement.
- Peak jaw loads are approximately **33.90 / 33.95 N solver estimates**, not
  measured force sensors or validated hardware contact forces.

Separate factual geometry evidence is in `single-part-support-geometry-v2.json`:
exact source cells have 9.9806 mm final table clearance, and an all-orientation
cell-radius bound proves at least 9.5361 mm table gap for every one of the final
hold's 2400 native ticks. There are no other dynamic pieces. Final native current
pile/static contacts and cached raw support impulses are empty. This is a
constructive **table/neighbor geometry** statement, not an unannounced replacement
of the generic force/lift grade or a general engine certificate.

All original and recovery decisions, inspected image hashes, raw bounded skill
arguments, actual joint commands, snapshot hashes, rejected intent and final
outcomes are preserved. `visual-recovery-observations-slideshow.gif` is an actual
chronological review slideshow (not continuous-time video); its side closeup is
a declared fixed image crop for review only. Raw full camera images remain the
actual teacher inputs. The first failed record is never relabelled as successful
or removed from the denominator.

The wrapper now records requested intent **before** IK/geometric preflight, so
future rejected skills get immutable zero-motion result/events automatically.
Continuation also preserves the last commanded grip rather than relaxing it to
a blocked encoder position; bounded attitude moves have an explicit 0.10 rad
limit, fresh auxiliary-image hashes and the same full-arm/native-tick guards.
