# How the arm learns from recorded motion

One example is a decision, not a movie. Imagine the wrist approaching a brick. Given what the arm could know *now*, what should it tell the motors to do next?

## What the model sees

- **One wrist picture**, rendered at the selected moment with the actual brick geometry, materials and prints. No earlier images, no wall view, no painted box.
- **A command:** a phrase and oriented boxes in wrist coordinates. Roles distinguish the selected object from a destination. During training the loader stands in for the planner by projecting the commanded object and goal. At deployment a separate planner inspects the table with its own camera, picks the command and the box, and sends them to the arm. Its image never reaches the arm model, and a selection in its view must first be converted to a wrist box. That box may be outside the wrist image when the command starts.
- **Four sets of numbers:** the current and three previous measured arm/gripper states, each paired with the motor command actually applied before the measurement. Five joints are converted to degrees and the gripper uses calibrated 0–100 units. No measured current depth is assumed. The actor never receives part IDs, world poses or future observations.

![Wall selection, current wrist picture, and explanatory overlay](figures/one-decision.png)

Only the middle picture goes into the arm model. The overlay on the right illustrates a command, not extra pixels in the input.

The answer key is 50 recorded motor requests (about 1.7 seconds at 30 Hz) and what happens to the commanded entities at the next 50 observations. Predicting a chunk does not require executing the whole chunk before looking again.

## What makes a usable example?

Reserve whole pile families, including retries and shared pickup prefixes, for training or testing, never both. Prefer demonstrations with evidence of the intended behavior on the intended brick. A verified pickup used as the start of a placement is not a second independent grasp. Within the training set select a command type, a recording, then an eligible moment; preserve the sampler's configured weighting and focus rules. The motion history and answers must come from the same uninterrupted segment.

**Design rule: train the approach, not just the finish.** Being invisible does not disqualify an object. Project the whole selected CAD hull or goal disk without clipping to visible pixels. If a valid center is 1.2 image widths from the left edge, the arm gets 1.2, not 1.0. Project a fully behind-camera hull with signed depth when the resulting box is finite and representable; this is a geometric command, not a claim that the camera can see through its back. No actor front/behind flag. Estimate visibility separately by testing what surface each wrist ray hits first.

If geometry crosses the lens plane or cannot be expressed inside the command schema, keep the role present but mark the unsupported box unknown. Do not invent a center, disguise it as a hidden known box, or turn the role into padding. Use action, visibility, and any independently valid tracking targets. Do not discard an otherwise usable sequence because one future rectangle cannot be scored. A known destination can remain a command even when the wrist points elsewhere. Whether this teaches reacquisition must be measured by executing the policy from out-of-sight starts, not by inspecting a training loss.

![Known box, varying visibility](figures/occlusion.png)

### Direction and apparent size instead of an image box (`--box-sights`)

The image box above fails exactly when a command starts: in the home pose the piece is usually beside or behind the camera, where a flat image has no usable coordinates. With `--box-sights` the arm gets the same information in a form that exists everywhere (`live_amodal.sight`):

- the unit direction from the wrist camera to the centre of the piece or goal, three numbers;
- how large it looks and how that size is oriented, as a symmetric tensor across the line of sight, six numbers.

Nothing jumps at the image border, at the lens plane or behind the camera, and in front differs from behind. That is the sign of the forward part, not an extra flag. Nothing is unknown for geometric reasons. Training, validation and closed-loop trials all call this one function.

What the planner must supply for each piece and goal: its centre, and its size and orientation, in the robot's frame. The planner has **its own camera** looking at the table, so it can locate a piece the wrist camera does not see. The robot's joint angles give the wrist camera's pose, and `sight` turns the planner's estimate into these numbers. Nothing relies on remembering what the wrist saw earlier. The simulation uses exact poses; how much error in the planner's estimate the arm tolerates has not been measured.

`stage_rolling_continuation.py --box-sights` continues trained weights this way. Predictions for pieces near the image centre stay close; for pieces out of view they have to be learned again.

## From recording to optimizer: who owns each step?

| When | Code and inputs | Result and dependency |
|---|---|---|
| Trainer setup | `so101.train_entity_sim` builds `EntityTrajectoryDataset` (`control_model/simulation_dataset.py`) using the collection, split and train-only scaling statistics. Reads segment `episode.json` and `frames.jsonl`, including the mapping to native recording ticks. | Motion rows and an in-memory index: `(segment, offset)`. Disk may hold eligible offsets, not per-frame box coordinates or rendered sequences. |
| Sample selection | The trainer chooses indices; `dataset[index]` resolves the recording and decision row `t`. | History rows `t−3…t`; requested actions `t…t+49`; tracking answers `t+1…t+50`. No simulator step and no label from the future available to the actor. |
| Scene lookup | `DenseProvider.prepare` (`dense_wrist_provider.py`) checks the recording hash against the resident scene. On a miss it releases that scene, verifies `episode.npz`, loads link/body poses, opens `RecordedPhotoRenderer`/`ReplayWristScene`, and binds the calibrated wrist camera, CAD hull and goal. | Meshes, materials, printed textures and a ray-tracing scene owned by one renderer. A miss is not a cheap lookup; a hit avoids this whole open path. |
| Live geometry | `LiveAmodal.boxes` transforms the selected hull/goal and fits their projected outlines. `DenseWristScene.wrist_labels` applies each recorded pose and uses nearest surface hits for object visibility and occlusion of the goal disk. | One current command plus 50 sets of future tracking answers. These are geometry queries, **not 51 RGB renders**. A jaw can hide an unmoving brick without changing its full projected box. |
| Live image | After `prepare`, the dataset asks the provider for the image at **t**. The scene must return from its last label pose to the decision pose. Apply current transforms and a frame-specific seed. `render_wrist` produces fresh 320×240 RGB at 1,024 samples per pixel on Metal. | One clean image. Reusing the renderer's recorded calculation (its graph) reuses work, not pixels. Changing scene resources can force a new graph capture even if the Python scene is still resident. |
| Packing and update | `__getitem__` makes channel-first floats, normalizes motion and builds the role-aligned tensors and masks. `default_collate` stacks samples; `supervised_batch_losses` runs the model on MPS. Backpropagation and AdamW update the weights. | One image `[1,3,240,320]` per example, two `[4,6]` motion histories, `[50,6]` action targets and per-role tracking targets. When batching, add a leading batch dimension. Slots must be permuted consistently across all targets. |

![Input and answer-key time alignment](figures/window.png)

## Why the loader can dominate an update

The reference path calls `default_collate([dataset[i] for i in indices])` directly in the training process. There is no `DataLoader(num_workers=…)` or live producer queue in that path. No next example is being prepared while the current model step runs. A recording change evicts the one resident scene. Hashing and decompressing a recording, building the pile and its materials, and capturing the first RGB calculation then recur. The render kernel alone is not the whole cost; constructing and dispatching the computation on the host counts too. Reuse depends on both **scene residence** and **graph compatibility**. Measure each separately.

| Reuse scope | Keep | Redo / invalidate |
|---|---|---|
| Dataset | Immutable segment rows, offsets, split, train-only scaling and calibration. | Re-index on recording, bounds, split or schema change. Never derive normalization from held-out rows. |
| Resident recording | Verified immutable poses, meshes, print assignments, materials, calibrated rig, object hull and goal shape. | On each needed pose update moving bodies, jaw, wrist and camera; use current transforms for projection and intersections. Never advance physics to render. |
| Rendering graph | Compatible scene resources, compiled operations and image dimensions. | Fresh RGB, pose and seed per decision. Resource changes may require capture; a scene hit does not guarantee a graph hit. |
| Fixed validation panel | `DenseValidationPanel` prepares identified examples live once and holds tensors in RAM. | Rerun the model for every evaluated checkpoint. Rebuild the panel after restart or an input/set change. No disk RGB/box cache. Report preparation separately from model evaluation. |

## Parallel loading design — proposed, not implicit in PyTorch

**Choose the work before parallelizing it.** The trainer owns the sampler. Give each request a sequence number, recording hash, row, role order and random seeds. A bounded look-ahead queue lets preparation work ahead of the optimizer without changing which samples train the model. Consume in original order even if workers finish out of order. On checkpoint, record the *consumed* position and RNG state; queued work can be discarded and regenerated.

1. **Keep the expensive scene resident.** Compare a one-scene baseline to preparing already-selected requests for the same recording together within a bounded look-ahead window, then returning tensors in original training order. If the sampler seldom repeats recordings in that window, this cannot help much. Alternatively route by recording to a small pool of persistent scene-owning processes. Holding every pile open is not the design: use a memory budget, explicit eviction and backpressure. Distinguish fewer scene opens from fewer graph recaptures.
2. **Offload immutable work first.** A CPU producer can verify/decompress the next archive, decode reusable geometry/print data, slice the numeric histories and targets, and calculate projected boxes from pose arrays while the renderer or optimizer works on another request. A pure projection does not need a picture, ray hits or model weights. Transfer bounded CPU buffers or shared immutable data, not a native Metal scene. Count decode, copies and any duplication when deciding whether offload pays.
3. **Keep each mutable renderer with one owner.** Visibility needs the whole scene at the label pose; current RGB needs the scene at `t`. A single owner must serialize pose changes. Separate workers may process independent scenes, or the renderer may produce RGB before future labels while CPU projection proceeds independently. The batch cannot be consumed until its matching image, labels, masks and motion are complete. Never pair a just-finished RGB with whichever labels happen to be ready.
4. **Overlap only what improves end-to-end throughput.** Metal ray tracing, first-hit queries, and PyTorch MPS share GPU and unified memory. Independent processes are not independent GPUs. Start with one prefetched request; increase the queue or add a resident worker only if measured data wait and scene captures fall without excessive memory pressure or slower updates. Merely overlapping loading with a very short model update can hide only that short update. Preserve concurrent workloads and measure real memory headroom instead of relying on their process names.

**How to compare alternatives:** use the same preselected recording/row/seed sequence and training order. Time scene open (hash/read/decode/build), fresh graph capture versus warm replay, geometry and visibility, RGB transfer, queue wait, batch packing, model update, checkpoint and validation separately. Under overlap, durations from different workers can overlap: do not sum them as speedup. Compare observed mixed-scene wall time per durable update, online latency per fresh decision and combined peak process memory. Test motion, occlusion and scene returns for stale pixels or labels against stock repeats. A warm single-pile renderer benchmark is not an end-to-end training measurement.
