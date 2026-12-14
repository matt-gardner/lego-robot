# Prospective camera-driven Rust command trajectories (v2)

`so101.rust_behavior_collection` records a **new** population, not a relabel of
actual-teacher001–005 or their HOLD masks. Four phrases remain authoritative in
`control_model/command.py`: grasp(object), push(object,destination), view(targets),
place(destination,object when visible). This initial scene producer supports one
catalog object; it rejects unknown/multiple view targets rather than grading the
wrong object. It does not claim general scene/task coverage.

## Run the actual interactive tool

Use an isolated Python3.12 environment with numpy/scipy/opencv-python-headless,
MuJoCo3.17.0 utilities, pytest and the published original Rust0.4 wheel:

```
DATA=/mnt/dockyard/lego-robot-data
# Use a container-local checkout and environment, never a host-mounted .venv.
ENV=/home/claude/.dockyard-venvs/lego-behavior-collection
uv venv "$ENV"
uv pip install --python "$ENV/bin/python" numpy==2.2.6 scipy==1.18.1 \
  mujoco==3.17.0 opencv-python-headless pytest \
  "$DATA/outputs/physics-static-source-04/legophys-0.4.0-cp312-cp312-manylinux_2_35_aarch64.whl"
export PYTHONPATH=src MUJOCO_GL=egl EGL_PLATFORM=surfaceless
PY="$ENV/bin/python"
RUN="$DATA/outputs/rust-lm-behavior-v2/seed-NEW"
$PY -m so101.rust_behavior_collection --root "$RUN" prepare --seed NEW \
  --part-id 3005 --standby-offset-m 0 -.06 .015
```

The native binary must hash to
`a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`.
MuJoCo performs compilation/FK/raster/labels only, **never mj_step**. Runtime
pauses do not advance the Rust world. Family/split/source pins are frozen before
world construction and target placement. Fixed standby offsets are independent
of object pose/outcome; they are not robot trajectories or scripted experts.

1. Actually open full-resolution `observation-000-wrist.png` (and useful side/
   overview views). Create a valid BaseCommand JSON from that image, using the
   returned family as scene_id, wrist_cam and the actual image timestamp. A
   destination is an LM-selected RGB-D pixel region, not a private object pose.
2. `begin --command command-input.json` freezes the command group and bounded
   decision budget before motor actions. VIEW freezes an initially unmet goal:
   visible target >=100pixels, center within normalized radius0.08 of image
   center. Independent initial/final segmentation verifies the falsifier.
3. For **one freshly inspected image**, choose one skill/arguments/public reason:
   `act --observed-frame observation-NNN --skill cartesian_delta --arguments
   '{"delta_world_m":[0,.01,0],"duration_s":1.0}' --reason 'actual visual reason'`.
   This is an example of tool syntax, **not an action plan**. Open the returned
   new image before choosing another action. Never run canned per-seed decisions.
   Cartesian/RGB-D/attitude IK controls the mean of fixed_jaw_sph_tip2/3,
   **not the pinch midpoint**: the LM must choose any side offset from actual
   images/calibration, not target the object center blindly. Bounded plans and
   rejected intents retain the limiting robot body/geometry/fraction clearance
   checks. `scripts/inspect_behavior_robot_geometry.py` can render a declared
   robot-only collision-geometry calibration view without changing object
   appearance/state or advancing physics; it is never training RGB.
   Optional `so101.rust_camera_pixel_support` measures an explicitly LM-selected
   actual RGB-D pixel against the frozen destination; it never chooses a pixel,
   motor action or private object pose. NEW calls use support schema v3: integer
   pixel indices are converted to their actual raster centers `[i+.5,j+.5]`
   BEFORE continuous-UV unprojection. V1/V2 had a half-pixel index/center
   approximation and remain immutable under their original math. General
   `unproject_pixel` is unchanged; direct `camera_pixel` callers use normalized
   continuous sample centers themselves. Teacher act rehashes required
   camera-metadata, wrist, depth and destination-command pins before publishing
   intent, and requires the destination reference to be the one unambiguous
   CURRENT open command (not a valid older command). Missing pins, changed
   files, wrong/ambiguous commands, bad center coordinates and legacy support
   are rejected. Historical first PLACE decision025 predates the binding
   hook (wrapper from8004287); its manual support has tool-history provenance,
   NOT a creation-time software hash binding. Later026–028 bind support-file SHA
   under aa3e944 but predate full-input rechecks (as does initial PUSH032).
   Those records stay unchanged; no later-version pins or center coordinates
   are retroactively invented for them.
4. Enable `record_release_geometry:true` in arguments for **all PUSH decisions**
   and the final sustained GRASP/PLACE verification decisions. This read-only
   observer records actual compiled-cell/table-plane gap and conservative
   collision-cell AABB separation lower bounds at every native tick. Overlapping
   bounds are inconclusive, never proof of contact or release. No private target
   poses/distances are returned as teacher-selection inputs.
5. After actually opening the terminal image, run `finish --folder command-NNN
   --terminal-frame observation-NNN --reason 'actual outcome'`, adding
   `--visually-confirmed` only for a visually achieved command. Failures and missing
   evidence remain failures/unresolved. A rejected request has zero ticks and
   stays in the denominator. Whole-arm table and native overlap limits are unchanged.

Multiple independent worlds may be observed in the same LM turn and their
**separate already-chosen** actions executed concurrently. No dependent action
may be chosen before its world's fresh image has actually been inspected.

## Completion and consumer scope

- GRASP: >=10mm rise, >=1s geometrically unsupported by the actual table, native
  gap verification, bilateral solver-contact evidence and stable relative
  position. Solver loads are not calibrated force sensors; generic force grade
  remains unresolved/false. A diagnostic lift without follow-through is failure.
- PUSH: real >=5mm table motion toward the frozen measured destination, final
  <=10mm planar destination error, resting verification, and per-native-tick
  no-lift evidence. This does not claim calibrated forces or all push tasks.
- VIEW: the prospectively frozen meaningful framing/acquisition goal must fail
  initially and pass finally, with actual camera motion and terminal LM image
  confirmation. Merely moving a camera around an already satisfied target is
  smoke evidence, not a useful command success.
- PLACE: must start at the exact end of a new independently successful grasp,
  transport/lower to destination, rest on the actual table, and establish >=1mm
  conservative clearance from both physical jaw populations at every final
  verification tick. Missing/inconclusive separation stays unresolved.

`export-consumer --folder ... --output NEW_DIRECTORY` emits exact portable state/
command records for the **unchanged history4/action50** contract. Each history
state has its actual preceding command, inside the same prospective command
trajectory; no measured-state bootstrap, padding, history borrowing or changing
model horizons. A minimum54 real transitions yields one start. Each target is a
full50x6 sequence although the current actor executes only the first predicted
six-axis action at a fresh-feedback barrier. These are structural contracts, not
training admission. RGB must still be rendered **live** at original training
quality from those states; review640x480 raster PNGs are not training inputs.

Do not extend naturally short commands with forced holds to manufacture50-target
samples. Peripheral/offscreen acquisition tasks can naturally need six or more
separately inspected bounded moves. Keep genuinely short completions with zero
compatible starts. `summary` enumerates **all opened command attempts**, including
open, failed and smoke-only records; rows/decisions/windows are never trajectories.

A stopped/rejected world can only continue explicitly into a NEW root with
`continue --parent OLD_ROOT --expected-scene-sha256 SHA`. It restores the exact
last actual snapshot, same family/split/time and actual prior command; no reset,
physics prefix replay, original edits or retroactive success. Finish parent
attempts first. Continuation begins a new attempt whose failures count separately.

## Evidence available now

- seed100/command001 is image-guided camera-motion **smoke only**, not useful
  success. Parent independently regenerated the immutable actual-table-frame
  correction byte-identically; the original goal was already satisfied.
- seed100/command002: failed real grasp,20executed decisions/114transitions;
  both3mm diagnostic failures and visual corrections are retained.
- seed100/command003: failed PUSH,3requested/2executed decisions plus1zero-tick
  preflight refusal,14transitions. Parent checked actual events against the
  immutable count-correction receipt; the wrong original receipt is unchanged.
- seed100-segment002 begins at the exact last actual state/snapshot/previous
  command at tick28400, same TRAIN family, with no reset or prefix replay.
- seed101/command001: meaningful complete VIEW,6decisions/60transitions,
  seven structural full50 starts; parent replayed all12000native ticks exactly.
- seed102/command001 TRAIN: meaningful complete VIEW,8decisions/80transitions,
  27structural full50 starts. seed103/command001 frozen validation family:
  meaningful complete VIEW,7decisions/70transitions,17structural starts.
  Parent independently replayed all30000new native ticks and150pre/post rows,
  regenerated actual FK/raster measurements and every sample exactly, and
  opened both start/final wrist image pairs. Intermediate actualLM inspections
  remain helper/tool-history provenance, not parent collection.

- seed102/command002: first complete GRASP geometry task,16actualimage-guided
  decisions/114rows/22800native ticks independently replayed exactly;61structural
  full50 starts. Objectorigin rose10.872921mm and retained at least10.834579mm
  actual table clearance across all2400ticks of true1.2s verification HOLD.
  Parent independently recomputed every hold-tick release geometry record and
  the complete seven-body/arm settlement report. Small3.1474986e-10m hold slip
  reproduces in all2400distinct relative positions and an independent inverse-
  quaternion calculation (maxcomponent difference4.17e-17m). It is a native
  model measurement, not hardware/force accuracy or general grasp reliability.
- seed102/command003: first complete PLACE geometry task from the exact qualified
  GRASPheldstate,7actualimage-guided decisions/55rows/11000native ticks exactly
  replayed, including all releasegeometry observations. Transport25.658467mmXY,
  final destinationerror7.062340mm vs frozen10mm limit, finaltablegap-4.997367um;
  all2400finalholdticks have conservative jawseparation lower bounds of at least
  4.713565mmfixed/13.356066mmmoving. Exact whole-scene settlement; two structural
  starts from ONEtrajectory, never borrowing GRASP history.

- seed102-segment003/command001: first full nonprehensile PUSH,7actualimage-guided
  decisions/56rows/11200native ticks independently replayed exactly, including
  every release-geometry observation and all six full-pin/current-command V2
  RGB-D choices. Objectorigin moved26.584500mmXY and ended1.365764mm from its
  frozen destination. Maximum actual table gap over ALL11200ticks4.986387um;
  opposite jaw separation lower bound at least17.877399mm, with its recorded
  solver load identicallyzero. This is table sliding, not a bilateral carry.
  True2400tick constant-command rest verification and exact seven-body/arm
  settlement report; three structural starts from ONEtrajectory. Exact parent
  snapshot/prior command/sameTRAINfamily continuation at tick52600, no reset,
  prefix replay, failed-history borrowing or earlier failure deletion.

This initial development qualification population is **three useful VIEWs in
four VIEW attempts, one GRASP in two attempts, one PLACE in one attempt and one
PUSH in five attempts**: six successful geometry-scope trajectories among12
prospective attempts,435positive rows/117structural full50 starts, not117trajectories.
The four preceding PUSH failures and old VIEWsmoke remain in the denominator.
New scaling worlds are a separate evolving population; use `summary` for all
current open/closed attempts rather than treating12 as a fixed global count.
Training-ready remains0: consumer contracts contain no review RGB and do not
establish qualified live sensor/consumer integration, optimizer consumption,
calibrated forces, generalization or learned sorting. Original missing
support pins remain explicit above; parent independently recomputed the actual
preserved RGB-D inputs, without claiming creation-time immutability for the
first manual auxiliary support file.

The parent passed42scoped tests without skips at556cec8, including real historical
teacher/newfamily/HOLD, newv2continuation/export/pixel fixtures, four changed-input
and four missing-pin cases, legacy support, and valid-but-wrong/ambiguous command
rejection. An independent parent control with copied actual RGB-D accepts fresh
current V2support and rejects every input mutation and valid old command.
The merged integration checkout additionally passed128combined data/catalog
checks without skips (42data and86catalog controls, not128new trajectories).
Historical qualifiers remain bound to actual ancestor sources, not relabeled as
the current producer. All old packets/manual support/failed attempts remain exact.
The collector additionally disclosed collateral initial target-XYZ exposure when
an early table-plane search printed a long inline XML line for FAILEDseed100.
Nonuse of those coordinates is a collector claim, not software-proven zero
exposure. That family remains failed/smoke-only with no positive mask; its history
and denominator are retained. The successful packets above are separate source
families, and action-selection image provenance remains distinguished from
post-completion private-state qualification/export work.

Parent evidence under `DATA/outputs/rust-lm-behavior-v2/parent-validation/`:
`table-frame-correction002/`, `view101-checkpoint003/`,
`view102103-checkpoint007/`, `grasp102-checkpoint008/`, and
`place102-checkpoint009/{validation.json,future-v2-guards-validation.json}`, and
`push102-segment003-checkpoint011/validation.json`.
The first newer-packet audit wrongly expected shorthand split `val`; actual
scene/freeze/command/receipt consistently say `validation`. Only that parent
assertion was corrected, with the original audit failure retained; no split or
data changed. The earlier parent cross-clone snapshot-byte assertion failure is
also preserved in the seed101 evidence: a no-observer control reproduces it,
while public physical fields and same-instance observer snapshot bytes match.
No internal serialization cause is claimed.

Publication changes opt-in offline collection/qualification source only; no
service restart, native runtime adoption, canonical-data replacement, old-mask
rewrite or automatic admission occurs.

## Frozen-cohort independent replay

`python -m so101.rust_behavior_validation --base POPULATION_ROOT --freeze FILE
--freeze-sha256 SHA --inventory FILE --inventory-sha256 SHA --output NEW_DIRECTORY`
validates every world in the explicitly frozen population, not an outcome-selected
subset. The pinned inventory is rehashed before and after the audit. It checks
family identity/split, producer/native/scene pins, all command groups and fresh
image hashes, every native tick's actual command/diagnostics/relative poses,
compiled release geometry, endpoint FK/raster measurements, completion checks,
PLACE's exact immediately preceding successful GRASP ancestry, whole-world hold
settlement, and every real history4/full50 exported sample. Failed attempts stay
failed and in the denominator; naturally short successes may have zero starts.
MuJoCo step/step1/step2 are tripwired; only Rust integrates dynamics.

This is replay for qualification, never new scripted collection. It follows the
producer's actual restore-between-CLI-decisions lifecycle. The cross-instance
snapshot-byte limitation already observed above is preserved as per-decision
original/replay hashes, not hidden or called identical. Original saved snapshot
hashes and their restored portable states must match; same-instance observer
before/after bytes must also match exactly. No causal explanation of internal
serialization differences or equality of all hidden fields is claimed.

### Independently qualified batch003B

The frozen seeds2000..2003 batch has15 successful complete geometry-scope command
trajectories among16 prospective attempts: VIEW4/4, GRASP4/4, PLACE4/4 and PUSH3/4.
The failed seed2001 PUSH still fails `at_destination`; all54rows and its original
goal remain unchanged, with no positive export. Parent replayed236200 native
Rust ticks across1181 actual rows/145 recorded LM choices, recomputed98000 native
release-geometry observations, and matched every one of371 structural samples.
All12 verification holds are exactly2400ticks of their actual prior command.
All1720 inventoried input files rehash identically before and after the audit.
Each successful PLACE has the exact immediately preceding own-GRASP ancestry.
Naturally short PLACE/PUSH successes have zero full50 starts; nothing was padded.

This batch contributes1127positive rows/371starts. Together with the initial
six independently qualified successes above, parent-qualified successful coverage
is **21trajectories:7VIEW,5GRASP,5PLACE,4PUSH**,1562positive rows/488structural starts.
That combined successful subset is NOT the whole global attempt denominator:
use `summary` to retain open/failed/smoke outcomes and still-unqualified producer
cohorts. Training-ready remains0/admittedfalse; useful learned sorting is unproved.
The extra bounded collector was retain-stopped only after its complete handoff;
all four primary stream helpers continue, with no deletion or next batch implied.

Evidence is `parent-validation/batch003B-cohort001/{validation.json,parent-notes.json}`
under the same DATA output population. The exact auditor/tests,65combined passing
integration checks0skip, full replay log and two validator-only harness failures
are retained there. The first audit used integer rather than producer-float offset
serialization for family identity; only the validator was fixed. The second
repeated the already documented cross-instance snapshot-byte assumption above:
all145 original/replayed snapshot hash pairs differ, while original hash/restored
portable-state checks, every recorded tick/measurement and same-instance observer
byte invariance pass. The differences are retained, not relabeled equality or
assigned an internal cause. Parent opened original start/end wrist views for all16
commands; intermediate LM inspection/nonexposure remains tool-history provenance.

The validator also accepts the original per-world-offset population schema
`rust-lm-independent-batch-population-v1`, preserving its original producer commit
and each world's own standby offset. A separately named
`rust-lm-postcompletion-prefix-audit-v1` inventory may select completed initial
command prefixes while collection proceeds in later commands. This inventory is
explicitly POST-completion, not a replacement prephysics freeze: it pins the
original prospective population hash, all four control sources, every consumed
immutable file and a separately copied event prefix per frozen world. Every
frozen world and all initial command/decision IDs must be covered. Copied events
must equal the original journal's firstN events before AND after replay; a later
appended suffix is neither pinned as immutable nor counted as qualified.
Reports explicitly identify prefix-only scope, never a global denominator.

The parent-qualified batch002 prefix covers seeds104..107, first VIEW and GRASP
only:8 successful trajectories/100actual LM choices/812rows/162400native ticks.
Each GRASP has17choices/127rows/74structural starts and a true2400tick constant
verification hold. The four VIEWs contribute304rows/92starts; combined388starts.
All63200 recorded release-geometry samples and every exported sample recompute
exactly. All1180 original source files,4copied prefixes and the ORIGINAL prospective
freeze (1185files total) rehash unchanged before/after replay. The first25/26/24/25
original journal events match their copied prefixes; later collection may append
without being silently included in this qualification. All100 cross-instance
snapshot-byte differences remain recorded under the same explicit limitation.
Original per-world offsets/splits, earlier pixel inputs and all data stay unchanged.

Together with the prior21 independently qualified successes, this brings the
qualified successful subset to **29trajectories:11VIEW,9GRASP,5PLACE,4PUSH**,
2374positive rows/876structural history4/full50 starts. This is not the complete
global attempt denominator or qualification of later PLACE/PUSH actions. Use
`summary` for all opened attempts. Training-ready remains0/admittedfalse; live
training RGB/sensor-consumer integration and useful learned sorting remain unproved.
Evidence: `parent-validation/batch002-view-grasp-prefix001/{validation.json,parent-notes.json}`;
75combined integration tests pass0skip with actual historical fixtures. Parent
opened original start/end wrist views for all8commands; intermediate LM inspection
and zero-exposure claims are not software-proven by this audit.

Current support is deliberately fail-closed for fresh-world v2 packets without
optional auxiliary support. Open/rejected/unsafe attempts INSIDE the selected
scope, continuation ancestry and historical optional-support math require explicit
versioned adapters rather than being silently skipped or reinterpreted. A new
output directory outside the input worlds receives counts/hashes, not private
pose traces for an action selector. Training-ready and admission stay false;
review PNGs are not live training RGB. Validator coverage is in
`tests/test_rust_behavior_validation.py`.

Use the live `summary` command for current counts rather than this checkpoint
list. Tests: `PYTHONPATH=src .venv/bin/python -m pytest -q
 tests/test_rust_behavior_collection.py tests/test_rust_release_observer.py`.
These include transformed-table support/air controls, no-dynamics geometry,
initially-satisfied VIEW rejection, actual previous commands/full50 shapes, and
missing native release/air-gap evidence. Parent publishes commits/bundles; this
helper does not push main, deploy, train, or alter canonical datasets.
