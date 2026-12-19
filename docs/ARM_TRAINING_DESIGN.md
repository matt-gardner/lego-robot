# How the LEGO arm learns from recorded motion

**Design for review · one wrist image · simulated planner commands · December 19, 2026**

The job is to teach the arm to execute a command such as **“grasp this brick”**, not to teach it which brick to choose. We replay the recorded scene *at a pose*, render what the wrist camera would see, and ask the existing entity controller to predict the demonstrator’s next 50 motor commands. The controller also predicts what will happen to the commanded entities. No physics steps are taken to prepare a sample.

## 1. Who sees what?

**At deployment:** the planning LLM can use the wall and wrist cameras. Its interface to the arm is a phrase and one or more role-tagged, oriented boxes in the **wrist camera’s coordinates**. The actor is the arm controller. It sees one current wrist image, recent motion, and that structured command. It does not see the wall image, an image with a box drawn on it, or a simulator object ID.

**In this training phase:** the data loader stands in for the planner. It knows which recorded brick and destination the original command meant, and projects them into the wrist view. This supplies an idealized command, not a purported LLM prediction. The distinction matters: an arm that succeeds given the right box may still fail when an actual planner selects the wrong brick or estimates a poor box.

![Real example: original wall selection, clean current wrist image, and a review-only overlay](figures/one-decision.png)

**Figure 1 — Pile 1802, GRASP.** Left: the original wall-camera selection at tick 0. Middle: the clean live 320×240 wrist render at decision tick 1834. Right: an independently annotated box over that same wrist view, drawn **for this explanation only**. These panels are not three actor inputs or three simultaneous cameras. Only the middle panel is actor RGB. The right panel illustrates the command; it is not the training label source, and this figure is not evidence that this tick was optimized.

## 2. What is on disk, and what is not a loader input?

| Read when loading | Construct at sample time | Never substitute |
|---|---|---|
| Immutable Rust recordings: timestamps, brick and link poses, measured joint state, requested and previously applied controls; original command identity, role bindings and declared goal | Current wrist RGB; current full box and visibility for each role; next-observation tracking targets | Archived camera PNGs as training RGB, or an external image as the actor’s second camera |
| Actual part CAD, prints, materials, calibrated wrist camera and robot geometry | Scene at the sampled pose, calibrated wrist projection, first-hit visibility queries | A visible-pixel rectangle as the full command box, or the wall box copied into wrist coordinates |
| Versioned recording IDs/hashes, continuous segment bounds, eligible **offsets**, split, train-only normalization, model and optimizer checkpoints | The minibatch tensors, target validity masks, and losses | Precomputed per-frame box coordinates or a disk cache of RGB or labels in training **or** validation |

An offset says **where to look**, not what the pixels or box values are. Archived photos, original selections, grade receipts, human-readable overlays and old feasibility exports can exist as evidence without being loader inputs. The earlier feasibility pass did write projected boxes to disk; **that is not the production data path**. The raw trajectories and original grades are not edited. A warm renderer may keep geometry and a recorded rendering calculation in memory. It still applies the current poses, camera and seed and produces a fresh image; it does not return the previous frame.

## 3. One call to the data loader

1. **Choose a decision.** From the training split, sample a command, a recording/segment and an eligible observation row `t` using the run’s sampler. A window is not a recording and adjacent windows are not independent demonstrations. Keep a pile family, retries and linked pickup prefixes on one side of the split. Do not earn extra pickup credit from a PLACE recording that begins with the same GRASP.
2. **Check continuity and read causal motion.** Use four observation rows ending at `t` in a single pause-free span. At each row, load the measured joint state and the last command actually applied **before** that observation. Do not substitute the requested action from that row. Map five joint angles from radians to degrees and the gripper into its calibrated 0–100 units. Normalize each channel with statistics fitted only on training data. Never fill across a pause or join the tail of one recording to the next.
3. **Render one image.** Load or reuse the scene; set the recorded arm/link/brick transforms and wrist camera at `t`. Render with actual geometry and prints, Mitsuba Metal, 320×240 RGB, 1,024 samples per pixel. Convert RGB bytes to channel-first floating-point values in [0,1] at the dataset boundary. There is one render, not four copies of the same image. During training the scene advances only by loading a recorded pose.
4. **Build the command at `t`.** Project the target’s full transformed CAD outline, or the full declared goal region for a destination, through the calibrated wrist camera. Fit the oriented box to that projection **without cutting away occluded pixels**. Separately compute visibility from nearest surface hits in the complete scene. For an unmarked tabletop goal, use its declared region, not a search for colored pixels. The loader uses private geometry to manufacture a 2-D planner command; it does not pass world pose, object identity, optical depth or the future target trajectory to the actor.
5. **Build the answer key.** Read the 50 expert requested setpoints starting at `t`. At the *next* 50 observation rows recompute geometric tracking labels and validity. This takes 51 label poses including the current row, but **only one photoreal RGB render**. Future measurements are supervision only. Use stable role correspondence between inputs and targets, including when padding or permuting entity slots.
6. **Return a batch to `so101.train_entity_sim`.** The original trainer runs its entity-conditioned model on Studio MPS, computes the supervised losses, backpropagates, and updates the weights with AdamW. A successful data read or forward pass alone does not count as an update.

![Time alignment of image, state, expert actions and future tracking targets](figures/window.png)

**Figure 2 — Timing convention.** The 50 labels are shifted one observation after the corresponding actions. `t` is an observation row, not a 2 ms Rust physics tick. For example, an actual qualification sample from pile 1802 used decision row 146, tick 2434, and tracking rows 147 through 196. That is a different decision from Figure 1.

## 4. Exact actor and target contracts

| At one decision, batch size 1 | Meaning |
|---|---|
| Wrist RGB `[1, 1, 3, 240, 320]` | Batch, one current image, channels, height, width. No visual history. |
| Measured states `[4, 6]`; prior applied actions `[4, 6]` per sample | Four causal motion observations. Six channels: five joints plus gripper. Neither is the next requested action. |
| Phrase + entity slots | GRASP identifies the object. PUSH/PLACE use object and destination roles in this collection. Slots have a presence mask; padding is not an invisible brick. |
| Box, box validity and wrist visibility per role | Center `(x/W, y/H)`; major/minor extents divided by image diagonal; orientation modulo π. Model shape features use mean extent and anisotropy times `cos(2θ)` and `sin(2θ)` so swapping rectangle axes does not cause a jump. |
| Current depth | Blind. Unknown has an invalid bit; a numeric padding zero does not mean “on the camera.” No raw simulator pose, part number, world coordinates, or privileged depth is an actor feature. |
| Expert actions `[50, 6]`; per-step/per-role tracking targets | Supervise future actions, box center/shape, visibility, and depth where the trainer has a valid future depth target. Future depth supervision does not make current depth an input. |

![Schematic of the same box at three levels of occlusion](figures/occlusion.png)

**Figure 3 — Known and visible are different questions.** The outline is a review overlay. With camera and target fixed, a moving jaw leaves the full box unchanged. Fully hidden means `visible=false`, not a zero-size box. Moving the wrist or the brick can change the box. A behind-camera or otherwise unrepresentable projection is **unknown geometry**, not a known hidden box. Missing measurements mask the corresponding loss; they should not teach a fabricated coordinate. In the initial broad launch, a stricter complete-window index excludes samples with unavailable future projections; relaxing that restriction is distinct from changing the box definition.

## 5. What the model optimizes

`EntityVLAFlowMatching` is the repository’s entity-conditioned SmolVLA controller with the original attached entity modules, initialized from the pinned pretrained base for the broad phase. Image and phrase supply visual/language context; motion and role-tagged entity features condition action generation. The primary objective is flow matching on the expert’s action chunk: during training, noise and the expert action sequence provide a supervised flow target. During execution, the policy generates actions without seeing that sequence. Auxiliary tracking heads predict future box features and visibility, with log-depth supervision where valid. The combined loss is not a probability that the command will succeed.

**Current launch settings:** batch size 1, AdamW learning rate `1e-5`, validation and checkpoint intervals of five updates, configured target of 1,000 updates. These are configuration values, not achieved progress. Preserve optimizer/RNG on a true resume; do not silently reuse the five-record pilot optimizer or its normalization for a different cohort. Log the recording and tick, component losses, gradient health, wall time and saved checkpoint step/hash. A heartbeat means started; a changed parameter and a verified checkpoint demonstrate a durable update.

## 6. Which data, and what a score means

**Initial simulated-command cohort:** 34 staged recordings provided 6,733 candidate windows. Projection was representable for all current roles in 4,878. The initial complete-horizon index contains **4,464 starts from 18 recordings and 16 pile families**: 917 GRASP, 764 PLACE and 2,783 PUSH. There are **zero VIEW windows in this launch**, not zero successful VIEW demonstrations. On these VIEW clips the target becomes projectable too late for the eligible horizon, or falls outside the current projection convention. This launch cannot establish VIEW control. Counts are coverage, not optimizer updates or independent successes.

**Held-out prediction:** preserve the frozen 20 raw recordings, including failures and their family/prefix exclusions. Earlier held-out examples are tracked separately. The current evaluation candidate index lists 3,450 possible starts from 15 recordings; that does not mean 3,450 were scored, or that those 15 are the frozen 20. Report actual scored IDs, command mix, pose count, validation version and wall time at each evaluation. Do not compare a loss before and after a membership change as if the sets were identical.

**Command execution:** evaluate on held-out Rust scenes with the learned policy driving the arm. Generate a chunk, execute a short prefix in the simulator, observe again, update the command in the new wrist frame and repeat. Distinguish two tests: (a) controller with ideal simulated planner commands; (b) full planner + controller with boxes obtained from actual wall/wrist observations. Using a fresh simulator-derived box every decision is test (a), never test (b). The shorter execution prefix is a rollout setting, not an instruction to execute all 50 predictions open-loop.

Score VIEW by sustained held visibility; GRASP by sustained named-jaw hold and lift off other support; PUSH by moving the named piece to the declared goal through contact without grasping; PLACE by a declared destination and intended resting face, jaw clearance, withdrawal, and stable supported rest. Use signed contact impulses for support, not overlap alone. A starting lean is not a requested landing angle. Scripted demonstration success, replay equivalence, supervised held-out loss, learned simulator success and physical-arm success are separate results.

## 7. Measured costs and implementation status

One-image qualification on four real Studio samples (one per command, all cold): scene load **12.4–21.0 s**, one RGB render **12.3–23.0 s**, 51 label queries **1.34–3.17 s**. Total sample verification, collation and no-gradient forward **28.7–47.6 s**. Those trials used the earlier visible-box provider and do not measure the new live full-box optimizer step. With a warm scene and reusable rendering calculation, six advancing frames across wrist motion, jaw motion and brick motion took **0.15–0.26 s per RGB**. This is not a mixed-pile update time. Count build, re-record, warm render, labels, model update, checkpoint and validation separately. The measured two-worker scene-isolation and material-sharing trials are not assumed active in training.

The managed broad run is **`original-entity-real-simulated-planner-20261219-b`**. Its launch heartbeat and first dashboard refresh were observed. Its catalog identifies recordings and eligible offsets, not per-frame box files. The phase uses one-image, first-hit label and graph-reuse switches. **First durable update:** trainer revision `327c6ded`, recording `C-000-1798-push`, tick 4034. Step 1 used one fresh RGB and 51 live label poses. The logged loss was 3.26656; the update took 47.29 s (45.78 s data preparation). The published checkpoint has 172 Adam states, a nonzero action-head change of 1.00×10⁻⁵ and SHA-256 `a78d62090a9e7ebaddf7e3d8842c5ec98adb40077f0a7f69b7c454b64d687146`. This demonstrates actual training on a new recording, not convergence or learned command success. Read `sft_training.json`, validation history and `checkpoint_receipt.json` for later results. The historical five-record step 25 is a separate run.

### Evidence and implementation references

- Architecture: `docs/CONTROL_MODEL_PLAN.md`; original entry point `src/so101/train_entity_sim.py`; sample indexing `src/so101/control_model/simulation_dataset.py`; wrist provider `src/so101/control_model/dense_wrist.py`. The older plan’s visual history is superseded here by **one** current RGB image.
- Under `/mnt/dockyard/lego-robot-data/outputs/`: `entity-current-rgb-qualification-20261219-a/qualification.json` (one-image forward/timing); `entity-simulated-planner-feasibility-20261219-b/summary.json` (offline feasibility only); `original-entity-real-simulated-planner-20261219-b/{prepared.json,simulated-phase.json,remote_status.json}` (launch, split, settings).
- Figure 1: original `overnight-20261218/C/C-000-1802-grasp/public_source.png` and `entity-planner-observations-v1/C-000-1802-grasp/f110/live-registration-b/` (clean render and annotated review). These saved examples are for readers, not an alternate data loader. Figures 2 and 3 are explanatory schematics.
