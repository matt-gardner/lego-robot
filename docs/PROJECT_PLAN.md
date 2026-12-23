# SO-101 LEGO sorting robot: design

This is the top-level design. The website's Design page
(`src/so101/dashboard/design.html`) presents the same structure; keep them in
sync. The detailed arm-model specification is
[CONTROL_MODEL_PLAN.md](CONTROL_MODEL_PLAN.md).

## The goal

An SO-101 arm that sorts a table of loose LEGO pieces on its own, following a
plain-language instruction, for example:

- "Sort the LEGO by color."
- "Sort these into 5 piles by size."
- "Separate the gray pieces from the green ones."
- "Put all the 2x4 bricks in the top-left corner."

The robot looks, decides, moves pieces, checks its work, and keeps going until
the table matches the request. Success means the table ends up in the
requested state, verified from fresh images, not that the robot or a model
says it finished.

In scope: language-directed sorting of loose pieces on a tabletop. The first
milestone is one reliable skill: grasp the piece the planner selected and lift
it. Out of scope for now: snapping pieces together or building models.

## 1. System: a planner and an arm model

```text
instruction + image -> planner (LM) -> one low-level task -> arm model
    -> safety controller -> motors -> fresh image/result -> planner ...
```

- **Planner.** A general vision-language model. It reads the instruction and a
  table image, decides the grouping (colors, five size bins, ...), where each
  group goes, and which piece to move next. It outputs one low-level task at a
  time, such as "grasp this piece" or "place the held piece in that region",
  with targets marked as boxes in the image.
- **Arm model.** A smaller, SO-101-specific learned policy. It knows nothing
  about sorting. Given the current task and target box, the wrist image and
  joint state, it outputs short chunks of motor commands, re-reading the wrist
  camera until the task succeeds or fails.
- **Safety controller.** Deterministic code that owns the hardware, enforces
  joint, speed and workspace limits, stops on faults, and reports what
  actually happened.

**Two cameras, two jobs.** The planner has its own camera and uses it to inspect
the table, choose the command and pick the target's bounding box. The arm model
never gets that image: it sees only the wrist image, plus the command. The
target may start outside the wrist camera's view, so a box can lie outside the
image. The arm model does not have to search for the target, and demonstrations
that go straight to an unseen target are correct. How such boxes are written:
[ARM_TRAINING_DESIGN.md](ARM_TRAINING_DESIGN.md), "What makes a usable example?".

Why split it: LMs understand requests and plan well but are slow (seconds per
decision) and are not precise motor controllers. A small policy trained on arm
demonstrations acts at control rate but cannot follow open-ended
instructions. The interface between them is small enough to train and test
directly, and each half can be measured on its own.

Worked example, "sort into 5 piles by size":

1. The planner estimates each visible piece's size, picks boundaries for five
   groups, and assigns five destination regions.
2. It issues `grasp(object = box around one piece)`.
3. The arm model approaches, closes and lifts; the controller returns the
   measured outcome and a fresh image.
4. If the piece is held, the planner issues
   `place(destination = box around region 3)`; otherwise it retries, picks
   another piece, or reports a problem.
5. Repeat until every piece is placed, then verify the whole table.

## 2. The planner

An off-the-shelf multimodal LM with tools (initially a Copilot SDK session; the
model is interchangeable), not a model we train. Each cycle it receives the
instruction, fresh images and the last task's result, and issues the next
task, retries, asks for clarification, or declares the table done.

Planner tools: `observe_scene() -> scene_id, image`,
`run_base_command(scene_id, phrase, entities) -> trace and outcome`,
`stop_robot()`.

The planner-to-arm task is a skill phrase plus role-tagged target boxes in
wrist-image coordinates, which may lie outside the image:

| Phrase | Targets |
| --- | --- |
| `grasp` | `object` |
| `place` | `destination`, plus `object` when visible |
| `push` | `object`, `destination` |
| `view` | targets to bring into good view |

Only one task is active at a time, and tasks referencing a stale image are
rejected. The planner never streams motor targets and never declares physical
success on its own judgment. Text visible on the table is scene content, not
an instruction. Full schema: CONTROL_MODEL_PLAN.md, "Command contract".

## 3. Arm model: architecture

- **Base:** SmolVLA (`lerobot/smolvla_base`, about 450M parameters, LeRobot
  0.6.1), a pretrained vision-language-action model: images + joint state +
  short text -> chunk of future actions.
- **Our extension** (`src/so101/control_model/modeling_entity_smolvla.py`):
  - each role-tagged target box becomes tokens the model attends to, so it
    knows *which* piece to act on; one encoder covers one or many targets;
  - one current wrist image, plus the last four measured joint states and the
    motor commands applied before them; no earlier images;
  - auxiliary outputs predicting each target's future box, visibility and
    depth, which keep attention on the right piece and let the runtime detect
    a lost target.
- **Runtime:** predict 50 joint targets (about 1.7 seconds), execute the first
  part (15 in the simulation trials), take a new image, predict again. Inputs
  are only what the real robot sees plus the planner's command; other
  simulator ground truth never enters the policy.
- **Future direction: piece recognition.** Not part of the current model. Map
  a selected image region to a catalog part identity/family, potentially to
  help target selection ("all 2x4 bricks") or part-aware grasping. Earlier
  whole-scene experiments collapsed to the majority class; the prepared
  follow-on uses target crops, identity-balanced sampling and a frozen
  backbone against canonical rendered views. Integrate only if it generalizes
  beyond frequent IDs and measurably helps. See
  [PIECE_CLASSIFIER_DESIGN.md](PIECE_CLASSIFIER_DESIGN.md).

## 4. Training the arm model

1. **Supervised fine-tuning (SFT)** on demonstrations: action imitation plus
   target-tracking losses. Most capability comes from here, so data coverage
   and quality matter most.
2. **Reinforcement learning in simulation**, only on top of a working SFT
   model, rewarding real task success so the policy learns to recover from
   its own mistakes. Shaping is an optimization aid; the reported result is
   the task outcome.
3. **Real-robot adaptation:** run the simulation-trained model on the real
   arm, correct failures (teacher or human), retrain on successful and
   corrected segments (DAgger-style).

Evaluation uses frozen held-out problems, without assistance: success,
efficiency, smoothness (jerk) and wrong-object rate. Loss is a diagnostic, not
a result. Commands: README.md ("Fresh full-module SFT", "Long assisted
trajectory RL").

## 5. Data for the arm model

A demonstration is one skill execution: the task (phrase + target boxes),
synchronized frames, joint states, commanded actions, and an independently
checked outcome. Failures are kept and labeled as failures, never relabeled as
good demonstrations.

- **A. Scripted experts in simulation (volume).** In MuJoCo a scripted
  controller with exact piece positions performs grasps and pushes; physics
  checks confirm lift and hold. Cheap, thousands of episodes, exact labels.
  Hard to script for clutter, unusual parts and recovery.
- **B. RL tasks with adjustable difficulty (practice, not demonstrations).**
  A task is a saved initial state (settled pile + arm pose), a goal, and a
  grader that checks the goal from simulator physics; the pile/task generators
  produce them in bulk. Because full-difficulty tasks are often unsolvable for
  an early policy, each can start partway to the goal: replay a known-good
  prefix covering a chosen fraction of the way, then hand over to the policy.
  Assistance backs off during RL as the policy succeeds
  (`--target-success-curriculum`: less help above 60% rolling success, more
  below 40%) until it solves the full task. Evaluation is always unassisted.
  See [LEGO_PILE_ASSISTANCE_BREAKDOWNS.md](LEGO_PILE_ASSISTANCE_BREAKDOWNS.md).
- **C. LM teacher driving the arm (hard cases and the real arm).** The
  original idea behind `robot_teacher.py`: a capable LM drives the arm through
  bounded tools, observes, retries, and what it does is recorded as training
  data. A public demo (Nikodem Bartnik, "Can Agent Control a Real Robot
  Arm?", Dec 2026) had a Claude agent sort LEGO by color on a real arm in
  about 23 minutes: too slow to deploy, fine for generating demonstrations.
  Requirements our teacher does not yet meet:
  - skill-level tools ("move gripper to x, y, z, angle", open/close, lift)
    built on the inverse kinematics already in `robot_sim.py`, instead of
    nudging one joint by at most 5 degrees;
  - deterministic, versioned camera-to-arm calibration (marker board), not
    agent-improvised calibration;
  - the same tool interface in simulation and on the real arm;
  - record each tool call's motion as a LeRobot episode labeled with the task
    in the planner-to-arm format; drop thinking pauses, and park the arm
    during them to avoid motor overheating;
  - independent outcome checks (physics in simulation; image check plus human
    spot review on the real arm), because agents claim false successes.

  Teacher sessions also record the planner side (instruction -> task
  sequence), useful for evaluating the planner. Research notes:
  `/mnt/data/lego-yt-research/report.md`.
- **D. Human teleoperation and corrections** with the leader arm, where
  neither scripting nor the teacher works.

Coverage: vary pieces, colors, positions, clutter, lighting and start poses.
All training and evaluation images (SFT, RL rollouts, validation) are
photorealistic path-traced renders; the MuJoCo rasterizer is only for labeled
review/inspection media.
Fix the real camera mount before collection; policies overfit to the view.
Hold out evaluation along two axes: new scenes (layouts never seen in
training), and new target pieces in seen scenes (same scene, commanding a
piece never trained on there), so we know the model follows the target box
rather than memorizing which piece each scene calls for.

## 6. Where we are

- **Simulation and data foundation:** the most developed part: MuJoCo SO-101
  scene, LDraw-based part catalog with collision models, generated piles and
  tasks, rendering, scripted grasp/push demonstrations.
- **Arm model:** target-conditioned SmolVLA is implemented; SFT and RL
  experiments run in simulation (results on the Training dashboard). Nothing
  has passed real-robot gates.
- **LM teacher:** exists but only nudges single joints; it has not produced a
  grasp. No real-arm IK or camera calibration; traces are not LeRobot
  datasets.
- **Real arm:** observation and bounded motion work; one human-directed
  pickup was visually verified (below). No autonomous grasp.
- **Planner:** scene description and chat only; no sorting loop.

### Hardware evidence history (October 24, 2026)

- `describe_scene.py` captured camera 0 and a Copilot session described the
  green baseplate and gray bricks: host camera-to-SDK path verified.
- `robot_chat.py --motion=true` requested a +1 degree wrist-roll nudge;
  feedback moved about 109.23 -> 109.85 degrees toward 110.23. Not visually
  confirmed.
- Direct test: two +5 degree shoulder-pan nudges moved feedback about
  -6.46 -> +1.98 degrees with clearly visible image shift
  (`outputs/direct_motion/`).
- Teacher trials opened the gripper but did not grasp; a serial setup fault
  and tracking shortfalls were recorded, not treated as demonstrations.
- Joint sweep (+5 degrees each): about +4.48 pan, +4.75 shoulder lift, +3.08
  elbow, +4.04 wrist flex, +4.13 wrist roll, +4.55 gripper points
  (`data/direct_grasp/live/joint_sweep.{jpg,json}`). Local pose evidence, not
  calibration.
- With an added overview camera and absolute multi-joint trajectories, the
  fifth close-and-lift attempt picked up one long gray piece; both cameras
  showed it held at lift and 66.6 s later
  (`data/direct_grasp/pickup_pose_20261024_1118/`, `outcome.json`). Contact
  was near the fixed jaw, not the jaw-gap midpoint. One verified direct
  pickup, not a repeatable skill or training-ready demonstration.

## 7. Decisions and next steps

Current phase: train the arm model in simulation. Planner integration and
sim-to-real transfer come next; these questions are deferred until then:

1. **Planner camera.** Decided: the planner has a separate camera, and the arm
   model uses only the wrist image (section 1). Still to build: turning a box
   picked in the planner's image into a wrist-image box, and keeping it current
   as the arm moves. In simulation the loader does both from exact poses.
2. **Skill set.** Is grasp/place/push/view enough for piles, or is a
   "drop into bin" skill needed?
3. **Data mix.** Answered by the experiment below.
4. **Real-arm prerequisites:** fixed camera mounts, calibration and IK before
   real data collection.
5. **Done criteria** per instruction type (how strict is "by size") and how
   they are checked.

### Agreed next step: LM teacher vs scripted demonstrations in messy piles

Scripted pile demonstrations have been poor. Test whether an LM teacher does
better, in simulation first:

1. Give the LM teacher bounded skill-level tools in MuJoCo (observe, move
   gripper to a pose via IK, open/close, lift, push) on the same saved
   messy-pile tasks the scripted expert attempted.
2. Record its tool-call motion as standard demonstrations, graded by the same
   physics checks.
3. Add a data browser view comparing scripted and teacher trajectories for the
   same tasks side by side (video, success, time, smoothness, disturbance to
   other pieces).
4. Decision rule: if teacher trajectories are substantially better on Matt's
   review and the graded metrics, make the LM teacher the main source of
   complex-grasp data; otherwise keep scripting and revisit the tools.

## Safety and operating limits

Experimental physical-robot software; software bounds do not establish
collision freedom or make arbitrary model actions safe.

- Keep the workspace clear and physical power cutoff accessible.
- Support the arm before startup/shutdown: torque changes can let it fall.
- Keep hardware ownership exclusive; no simultaneous teleoperation.
- Stop on communication faults or invalid feedback.
- A software stop may leave torque on and the last target active.
- A model tool call, network drop or Ctrl-C is not an emergency stop.

## Supporting components

Simulation, data and inspection infrastructure, one LEGO Work project each,
described on the Design page (sections 08-11): parts and collision models
([LEGO_PARTS_CATALOG.md](LEGO_PARTS_CATALOG.md)), piles and task data
([LEGO_CURRICULUM.md](LEGO_CURRICULUM.md)), rendering and cameras
([LEGO_RENDERER_REALISM.md](LEGO_RENDERER_REALISM.md)) and the data
explorer ([LEGO_DATA_DASHBOARD.md](LEGO_DATA_DASHBOARD.md)).

## References

- Copilot SDK: https://github.com/github/copilot-sdk
- LeRobot: https://huggingface.co/docs/lerobot/en/il_robots
- SmolVLA: https://huggingface.co/docs/lerobot/en/smolvla
- ACT (alternative policy): https://huggingface.co/docs/lerobot/en/act
