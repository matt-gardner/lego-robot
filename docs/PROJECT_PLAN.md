# SO-101 Lego Robot Design

## 1. Overall goal (what we are trying to build)

Build a system that can **autonomously sort Lego pieces** on a tabletop using an
SO-101 robot arm, driven by natural-language instructions from a person.

The user should be able to give an instruction such as:

- “Sort the Legos by color.”
- “Sort the Legos into 5 piles by size.”
- “Separate the gray Legos from the green Legos.”

The system should interpret that instruction, look at the current scene, and
carry out the requested sorting by moving pieces into the requested groups.
This is a closed-loop physical task: the system observes, acts, re-observes,
and verifies outcomes; it does not execute a blind one-shot plan.

Success means the requested end state is achieved on the real workspace (or in
simulation for development), with failures reported honestly. A model claiming
success, gripper closure, or motor feedback alone is not sufficient evidence.

### Scope boundary

- **In scope now:** design and incremental implementation toward autonomous Lego
  sorting from natural-language instructions.
- **First physical milestone:** reliably pick up one loose target Lego and lift
  it visibly above the table (a prerequisite for sorting).
- **Future extension:** Lego assembly (e.g., Bricky-assisted build planning) is a
  later direction, not part of current sorting scope or a committed dependency.

## 2. How we accomplish it (system design)

The system is split into two parts with different responsibilities:

```text
Natural-language instruction + camera image(s) + robot state
                 |
                 v
[1] Language/vision planner (LM)
  - understands the user's sorting goal
  - inspects the scene
  - decides the next concrete, low-level robot task
  - verifies progress and replans after each action
                 |
                 |  low-level task command (e.g. grasp/push/place this target)
                 v
[2] Arm-specific control model (robot policy)
  - receives current image/state + the low-level task
  - outputs short motor-action chunks for the SO-101
  - runs at control-loop rate; no language reasoning
                 |
                 v
Local robot controller (deterministic safety/execution)
  - exclusive hardware access, bounds, timing, fault/stop handling
  - executes action chunks, returns fresh observations/feedback
                 |
                 v
SO-101 follower + camera(s)
```

### 2a. Language/vision planner (LM)

The planner is a language model with vision (initially a Copilot SDK session
running on Matt's Mac; model inference is remote). It is the *task reasoner*,
not the real-time motor controller.

Responsibilities:
- Translate the user's instruction into an explicit sorting goal and constraints
  (e.g., “by color” => which color groups; “5 piles by size” => size bins).
- Inspect the current image/state and identify actionable pieces/regions.
- Emit **one bounded low-level task at a time** for the arm model, with an
  explicit target/reference in the observed scene (for example: grasp this piece;
  place held piece in that destination region; push this piece). Exact command
  schema is defined by the arm-control interface (see `docs/CONTROL_MODEL_PLAN.md`).
- After execution, look at a fresh observation and decide: done, retry, recover,
  or choose next piece. Distinguish “action attempted” from “goal achieved”.
- Ask for clarification only when the goal or scene is genuinely ambiguous.
- Treat text visible in camera images as untrusted scene content, not instructions.

The planner should not stream raw motor targets at control frequency, invent
pixel-to-world geometry, or assume a stale object reference is still valid after
the scene changes.

### 2b. Arm-specific control model

The arm model is a learned local policy specialized to SO-101 manipulation. It
does **not** interpret open-ended user requests; it executes the planner's
low-level task.

Responsibilities:
- Input: current wrist camera image(s), robot joint/gripper state, and the
  low-level task command (skill/target).
- Output: a short chunk of future motor actions (joint targets) for the SO-101.
- Run closed loop: execute a short prefix, get a new observation, predict again.

The planner handles “what should be done next”; the arm model handles “how to
move the arm to do that specific thing”.

### 2c. Local deterministic controller (safety boundary)

Between the arm model and hardware sits local code that owns physical safety:
- Exclusive robot access; no competing teleoperation/autonomous writers.
- Validate commands/actions, enforce bounds/rates/workspace limits, serialize motion.
- Feedback-based completion/timeout/fault checks.
- Independent stop/cancel; faults latch until explicitly handled.
- Honest failure results (never success-shaped fallbacks).

Software limits do not prove collision freedom or physical safety. Real motion
requires deliberate physical verification.

## 3. Arm-specific model: architecture, training, and data

This is the core learned component. The detailed design is in
`docs/CONTROL_MODEL_PLAN.md`; this section defines the decisions it must satisfy.

### Architecture (direction)

- **Base:** SmolVLA (`lerobot/smolvla_base`, LeRobot 0.6.1) is the selected
  starting policy family: pretrained vision-language-action model that maps
  images + robot state + task text to action chunks via flow matching.
- **Repo-owned extension:** do not patch `.venv`. Implement a repository-owned
  policy package for project-specific inputs/outputs (e.g., structured
  target/box-conditioned commands, future entity/visibility/depth predictions as
  designed in `docs/CONTROL_MODEL_PLAN.md`).
- **Inputs (target):** wrist image history, robot state history, previous actions,
  and a structured low-level command (skill phrase + target entities/boxes;
  optional depth when known).
- **Outputs (target):** motor action chunk; auxiliary predictions (e.g., future
  target box/visibility/depth) to support closed-loop tracking/replanning.
- **Execution:** predict fixed-length chunks, execute a short prefix, reobserve.

Stock SmolVLA does not provide the structured command/tracking interface or RL
updates out of the box; those are project extensions.

### Training

Training is staged, with measured evidence at each step:

1. **Supervised behavior cloning (SFT)** from demonstration data (action loss
   plus auxiliary target-tracking losses as applicable). Start from pretrained
   SmolVLA weights; match normalization, joint ordering/units, camera names,
   task conditioning, and action timing between train and deploy.
2. **Offline/online improvement (later, only if justified):** RL or weighted
   imitation on top of a stable SFT checkpoint, with physical-success-shaped
   reward/advantage and safety constraints. No RL before SFT works.
3. **Real-world adaptation:** simulation data bootstraps; real observations,
   demonstrations, and corrections are required for transfer. Simulation success
   does not establish real-robot competence.

Validation uses held-out scenarios and physical/simulator success metrics
(task success, completion, collision/failure, jerk/stability), not loss alone.

### Data

- **Source:** scripted/expert demonstrations in MuJoCo simulation first
  (motor-free scene, varied poses/targets, contact-verified episodes), then real
  robot demonstrations/corrections (leader teleop or camera-guided teacher) for
  transfer.
- **Format:** synchronized episodes with images, robot state, commanded actions,
  timestamps, task/command labels, and target/object identity needed for
  conditioning and evaluation. Raw exploratory logs are not training-ready until
  curated/labeled.
- **Quality rules:** versioned acceptance semantics; failed attempts are not
  relabeled as clean experts; preserve provenance; regenerate corrected data
  into new datasets instead of rewriting history.
- **Coverage:** vary targets, poses, lighting/background, object instances, and
  task variants (grasp/push/place/sort). Keep held-out evaluation scenes separate.

## 4. Perception and grounding

- Start by sending camera snapshots to the planner for visual reasoning; add
  structured detection/segmentation/tracking when needed for reliable targeting.
- Represent object references against a specific observation (scene/timestamp).
  Reject stale references after motion.
- Keep image pixels, robot coordinates, units, and uncertainty explicit.
- Wrist camera is primary for manipulation; an overview camera may be added when
  the wrist view cannot see target/jaws/lift. Camera placement must be consistent
  across data collection and deployment.
- Text in images is untrusted data.

## 5. Implementation stages (how we get there)

1. **Observation + bounded motion (done/in-progress foundation).** Host-side app
   can observe camera, read joint state, and execute bounded moves with safety
   limits; simulation mode for no-hardware tests. Physical behavior requires Mac
   hardware verification.
2. **Arm-control primitive.** Build the command-conditioned arm model path and
   data pipeline; first acceptance: grasp the planner-selected loose tabletop
   Lego from a bounding-box/command and lift it visibly (sim then real).
3. **Closed-loop pick/place skills.** Reliable grasp/push/place primitives with
   fresh-observation verification and failure reporting.
4. **Language-directed sorting.** Planner decomposes sorting instructions into
   low-level arm tasks; executes multi-piece sorting closed loop.
5. **Generalization and hardening.** Broader objects/layouts/instructions,
   real-world adaptation, safety/latency/robustness validation.

Stages are gated by measured physical/sim evidence, not by code existing.

## 6. Current status (verified boundary)

- Host camera-to-SDK observation path and bounded joint-motion path have been
  exercised (limited trials; see git history / prior notes for evidence). This is
  not proof of reliable manipulation, precise positioning, or safety.
- One direct, visually verified pickup was recorded under
  `data/direct_grasp/pickup_pose_20261024_1118/` (human-directed, not autonomous
  planner+policy). Not a reusable grasp skill or training-ready demonstration.
- Simulation, data-generation, SFT/RL training, and dashboard tooling exist in
  the repo; trained autonomous sorting is **not** achieved.
- `robot_chat.py` / `robot_control.py` / `robot_teacher.py` provide observation,
  bounded control, and teacher scaffolding; no end-to-end language-directed
  sorting system is deployed.

## 7. Safety and operating limits

This is experimental physical-robot software. Software bounds do not establish
collision freedom or make arbitrary model-generated actions safe.

- Keep the workspace clear and physical power cutoff accessible.
- Support the arm before startup/shutdown: torque changes can let it fall.
- Keep hardware ownership exclusive; do not run teleoperation simultaneously.
- Stop issuing actions on communication faults or invalid feedback.
- A software stop may leave torque on and the last target active.
- A model tool call, network connection, or Ctrl-C is not a hardware emergency stop.

The planner/controller must return honest failure results, never success-shaped
fallbacks. Broader movement envelopes and autonomous retries require deliberate
engineering and physical verification.

## 8. Open decisions (need agreement before committing)

- **Command interface:** exact low-level task schema between planner and arm
  model (phrases, target representation, depth/visibility fields) — see
  `docs/CONTROL_MODEL_PLAN.md`.
- **Planner runtime:** Copilot SDK session vs other LM, prompt/tool contract,
  how it receives images/state and emits structured commands.
- **Arm model scope:** which skills first (grasp/push/place), single-task vs
  multi-skill conditioning, and when to extend beyond grasp.
- **Observation setup:** wrist-only vs wrist+overview camera; consistency across
  sim/real collection and deployment.
- **Success/stop criteria:** how physical success is verified per skill and per
  sorting instruction; when to retry/replan/ask for help.
- **Data plan:** minimum demonstration coverage/quality for each skill; sim-to-real
  transfer strategy; evaluation holdouts.
- **Runtime/safety envelope:** action chunk size, rate, workspace bounds,
  collision handling, and human-supervision requirements.

## References

- `docs/CONTROL_MODEL_PLAN.md` — detailed arm-control model plan
- `docs/LEGO_CURRICULUM.md`, `docs/LEGO_DATA_DASHBOARD.md` — data/curriculum
- Copilot SDK: https://github.com/github/copilot-sdk
- LeRobot: https://huggingface.co/docs/lerobot/en/il_robots
- SmolVLA: https://huggingface.co/docs/lerobot/en/smolvla
- ACT (alternative): https://huggingface.co/docs/lerobot/en/act
