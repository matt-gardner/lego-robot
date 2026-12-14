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
uv venv .venv
uv pip install --python .venv/bin/python numpy scipy opencv-python-headless pytest \
  "$DATA/outputs/physics-static-source-04/legophys-0.4.0-cp312-cp312-manylinux_2_35_aarch64.whl"
export PYTHONPATH=src MUJOCO_GL=egl EGL_PLATFORM=surfaceless
PY=.venv/bin/python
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
   underaa3e944 but predate full-input rechecks (as does initial PUSH032).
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
  success. Original table-z0 qualification error and count error are preserved;
  immutable correction receipts identify the corrected actual plane and counts.
- seed100/command002: failed real grasp,20executed decisions/114transitions;
  both3mm diagnostic failures and visual corrections are retained.
- seed101/command001: one meaningful complete VIEW,6decisions/60transitions,
  seven structural full50 starts. Consumer contract contains no review RGB;
  training-ready count is0, pending live-renderer integration/qualification.

Use the live `summary` command for current counts rather than this checkpoint
list. Tests: `PYTHONPATH=src .venv/bin/python -m pytest -q
 tests/test_rust_behavior_collection.py tests/test_rust_release_observer.py`.
These include transformed-table support/air controls, no-dynamics geometry,
initially-satisfied VIEW rejection, actual previous commands/full50 shapes, and
missing native release/air-gap evidence. Parent publishes commits/bundles; this
helper does not push main, deploy, train, or alter canonical datasets.
