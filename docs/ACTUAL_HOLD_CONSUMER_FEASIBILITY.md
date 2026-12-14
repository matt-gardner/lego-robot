# Read-only consumer feasibility — actual 2×12 HOLD windows

**Conclusion: zero eligible production chunks. Do not start a default training run.** The source proofs passed, but the finite windows and current one-decision grouping cannot satisfy actual history/chunk defaults. No adapter, model/weights, optimizer, normalization fit, renderer, dynamics, settings/default change or readiness/grade/mask change occurred.

Final evidence: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/consumer-feasibility-audit-v2/evidence-with-motor-cap.json`, SHA `801d93f4ee7d548920e8e69f2baf9d0e02b35c643001e48956ca08c814ce36a9`.
Reproducer: `src/so101/teacher_consumer_feasibility.py`;13 tests in `tests/test_teacher_consumer_feasibility.py`. Evidence records full inspected source/config hashes and every allowed start for horizons1–12/50. Initial count-only `evidence.json` (cfe1c5…) is preserved; final evidence additionally includes the authoritative motor cap.

## Inspected actual defaults

- Actual cached `lerobot/smolvla_base` snapshot `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/config.json`, SHA `650584b56c104720f7a3c91d1ec6bec9e8de8ac11e60c92ba2fa82d93eda147d`: **chunk_size50 /n_action_steps50**, flow num_steps10, max_state/action_dim32, n_obs_steps1, STATE/ACTION MEAN_STD, delta-ALOHA=false, model image resize-with-padding512×512. Fifty was inspected, not assumed.
- Current published HOLD trainer33f797… extracted and verified from commit385ce49 patch: line199 explicitly `EntityModelConfig(history_steps=4)`; lines206–207 pass `policy.config.chunk_size` into both datasets. The later instrumented817319… runtime snapshot was not substituted as this exact current source.
- Current entity model538178… and installed LERobot configuration2fb637… /implementation37b1d56… independently inspected from published source copies. No model import/instantiation or weight read. Custom entity history4 is distinct from base `n_obs_steps=1`.
- Base datasetdd24e14…; live input0009a8…; HOLD adapter82b689…; loss/trainingd29117…; unit conversion robot67cbfb…; live renderer e21b5d… . Full SHAs/paths are in evidence. RustStateCorpus c613b3… and old wrist bridge/dataset contracts were inspected.

## Exact counts: separate rules, no fabricated compatible chunk

Enumerated **all576 retained source starts**, selecting only24 masked rows in two separate12-row windows:004:23TRAIN /005:19VAL,26 endpoint states. No concatenation, old scripted substitute, terminal action, mask expansion or padding.

|Action horizon, history4|Existing `chunk_allowed`, TRAIN /VAL|Also require each historical image’s *preceding action* inside the same eligible window, TRAIN /VAL|
|---|---:|---:|
|**50 actual production**|**0 /0**|**0 /0**|
|1 positive control|9 /9|8 /8|
|4|6 /6|5 /5|
|8 diagnostic counterfactual|2 /2|1 /1|
|9 diagnostic counterfactual|1 /1|0 /0|
|10–12|0 /0|0 /0|

Guard-only totals independently match the coordinator: H50=0,H1=18,H8=4,H9=2. Zero is a real length/boundary mismatch, not incorrect population selection.

The existing guard was **not changed**. The stricter column reports another actual consumer dependency: `EntityTrajectoryDataset.__getitem__` (around232–247) uses history indices `index−3..index`, then actions from those indices minus1. At window state0 it otherwise clamps and substitutes `initial_history_action`, initialized by LiveRustDataset from **measured state**, not an actual prior command. Measured q differs from the held command in both windows. Borrowing the preceding lift action, repeating action0 or inventing an initializer would change history semantics and is not authorized.

H8 with all preceding actions inside-window has only starts TRAIN147 and VAL123: TRAIN image history144–147/prior actions143–146/targets147–154; VAL history120–123/prior actions119–122/targets123–130. Last post-state supplies next-frame labels, never an extra target.

## Motor limit makes longer single-decision windows impossible too

One H50 chunk requires **53 rows** under guard-only counting (`T+H−1`), or **54 rows** with actual prior-action history (`T+H`). At0.1s/row,54 rows is5.4s of genuine eligible commands—not current1.2s.

Critically, actual `rust_camera_teacher.py205–208` caps **each decision0.1..1.5s**, with `ceil(duration*10)` recorded intervals: maximum **15 rows in one original decision group**. Thus even a new maximal single HOLD cannot satisfy production50 under the unchanged grouping contract. Suggesting a6s action would violate current motor limits; collecting more separate HOLD decisions alone would still leave separate groups that cannot be joined by the present guard. No limit/group/horizon/padding policy was changed.

A *future separately scoped* evidence-backed continuous constant-HOLD segment could retain original separately inspected bounded decisions and motor caps, but would require a **new versioned temporal-grouping contract**. The theoretical54-row bound needs at least four bounded decisions; that is a feasibility lower bound, not an execution plan or collection authorization. Such a future contract must prove all-six-command constancy and state/tick/checkpoint/grip continuity across boundaries, retain every original decision/inspection/failure and define scene-motion evidence across per-decision observer resets. It cannot infer an aggregate motion budget from separate reset observers, silently merge historical windows, or relabel old masks.

## A shorter dataset horizon alone is NOT model-compatible

H8 is only a data-compatible diagnostic counterfactual. LERobot `embed_suffix646–686` produces action embeddings/pad masks of input-action length but sets `att_masks += [1] * self.config.chunk_size`. Passing8 actions with config50 creates8-versus50 suffix lengths. Entity forward also slices by config.chunk_size; inference allocates that length.

A short-H8 model diagnostic would require separately authorized matching chunk configuration and `n_action_steps<=8` (configuration rejects50>8), actual shape/source preflight and all remaining gates. No such setting or run is recommended/authorized now. H9’s guard-only start additionally needs the unauthorized bootstrap. Neither is a successful training path.

## Required adapter interfaces — no implementation

1. **Versioned source audit.** Old RustStateCorpus requires its v1 layout, `grasp_window` scope/flattened qualification; RustWristCorpus expects old derivative/static-source fields and nonempty3→2 repair. Neither accepts inventory002/candidate003 directly. A separately assigned schema-aware reader must preserve the full failure/grade/family graph while selecting only masked rows. Do not forge aliases, task kinds, grade agreement, static cameras or group changes.
2. **Per-window kinematic/action IR.** Carry original state/action hashes, six joint names, separate native/compiled body maps, nq13 offsets, physical tick/time/dt/action tick count, window/checkpoint and negative/IO ancestry. Pre-state at t has an absolute target applied over `(t,t+200]`; post-state supplies next labels. Keep raw radians and actual commands, not relaxed encoders. Portable FK needs no native restore or dynamics. Do not treat BeamSimulation construction as a side-effect-free encoder: robot_sim.py306 halves the local model’s gripper actuator force range. A future identity-preserving adapter should use pure unit/label operations or explicitly isolated verified models, not silently change pinned model arrays.
3. **Live labels/rendering.** One verified original-identity-visible model/material/asset/camera per window; exact pose restoration and FK only. Actual wrist320 calibration/dynamic pose must drive fresh FrameRenderer RGB—not proof PNGs or resized640 reviewRGB. Verify tensor/pose/model/camera/profile provenance for every history slot; isolate per-model caches or key by model/scene/camera/profile too. Existing LiveRustDataset rejects stored-image fallback; preserve it.
4. **Entity-label interface.** Consumer requires command boxes (normalized center plus shape representation), visibility, depth/depth-valid/center-valid, roles/entity masks and next-state tracking labels. Candidate003 supplies geometric labels plus six software samples, not all26 live visibility labels or matching Mac appearance proof. A future scoped preflight must preserve zeros/occlusions and check both models. Keep existing max_entities4 masked slots and camera-to-XYZ convention; no fabricated unmasked entities.
5. **Explicit allowed-start sampler and masks.** Do not reuse all-row sampling, history clip0, future clip-last or fixed old110-row train/eval schedules. Loss uses `valid=~action_is_pad`, first6 of32 action dimensions, denominator6×valid count; auxiliary tracking/depth/visibility masks reuse validity. Future masks cannot repair disallowed history already consumed. Default50 must yield an empty sampler/error, not silent padding. Terminal post-state is not a command target.
6. **Units and TRAIN-only normalization.** BeamSimulation.encode maps first five absolute radian angles to degrees and gripper to percent using that source model’s actual limits; no delta conversion, delta-ALOHA=false. Preserve inverse/range/finite checks and clocks. No fit occurred here. A future fit must use a declared permitted TRAIN domain once and remain fixed for VAL; no old scripted stats may be advertised as actual-LM fits. Current WristHoldDataset calls a base constructor that transiently computes per-dataset means/stds before replacing them with fixed TRAIN overrides. Final consumed stats are TRAIN overrides—not proof of old input leakage—but a strict future no-VAL-fit interface should avoid that transient computation entirely.
7. **Platform/source-quality gates.** Keep numerical constant-HOLD scope, original force/fulltaskfalse grades and all failure/IO/terminal ancestry. Matching Mac proof for both candidate003 models and numerical contracts remains pending. Old TRAIN-only002 continuation and Linux operand receipts are not waivers or VAL coverage. No epsilon changed. Production512 resize/pad of fresh320 live images is downstream preprocessing, not permission to retag640 source reviewRGB.

## Recommendation, alternative, minimal next scope

Each split has **one distinct target vector** and one window/family;24 rows are not24 independent skills. Extending an identical hold would resolve a length bound, not create dynamic approach/grasp/transport diversity. A future TRAIN action normalization would be degenerate and reach std≥1 floors; this is a logical consequence of constant targets, not a fit performed here. Held-out flow/tracking loss would not establish policy control or force/task success.

**Recommendation:** fail closed at the production allowed-start gate. Minimal next scope is a report/design or audit-only bridge dry-run establishing source→per-window IR→unit/clock/entity/mask/tensor-shape contracts and confirming the current50-step sampler is empty while separate Mac gates are resolved. It must not load a model, normalize, render or claim readiness from source proof alone.

**Future alternative requiring a separate scope decision:** define an evidence-backed continuous-HOLD segment spanning separately inspected bounded HOLD decisions while retaining all decision provenance and unchanged motor caps. This changes current one-original-decision grouping and needs explicit versioned evidence/eligibility rules before any new collection or adapter; do not merge/relabel existing windows now. Raising motor limits or shortening the model are **not currently recommended or authorized**; H8 counts above quantify only a possible separately named non-production diagnostic, not permission or a claimed compatible run.

Validation:13 pure count/AST/actual-source tests passed; combined with the preceding producer regression suite,110 passed/0 skipped. Reproducer reads JSON/AST/text and imports no Torch/LERobot/renderer/model; no weights, normalization, labels, padding, source settings, grades or masks changed.
