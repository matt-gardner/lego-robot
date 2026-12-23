# LEGO trajectory storage

Three kinds of data, one reader each. Everything else calls these readers.

| Data | Location under `data/` | Reader |
|---|---|---|
| Catalog parts | `catalog/rust-pile-catalogs/` | `so101.pile_catalog.part_reader` |
| Piles | `piles/pile_NNNN/pile.json` | `so101.pile_state.load_pile` |
| Trajectories | `trajectories/pile_NNNN/traj_<id>/` | `so101.trajectory_data.load_trajectory` |

`robot/robot-<sha256>.json` holds the robot model a recording names.
`sft/` holds the training view, which contains no recordings.

## Trajectory

`trajectory.json` records the pile and its hash, robot, command (phrase, target
body, destination), outcome, source ID and any reason SFT must not use the
recording. `motion.npz` holds compressed, non-pickled arrays. Part definitions
are not repeated: they come from the pile and catalog, and body order is the
pile's order.

| Channel | Rows |
|---|---|
| `time_s`, `phase`, `joint_positions_rad`, `arm_poses_xyz_wxyz`, `body_poses_xyz_wxyz` | observations |
| `requested_joint_targets_rad`, `tick_phase`, `applied_joint_targets_rad` (optional) | control ticks |
| `tick_joint_positions_rad`, `tick_joint_velocities_rad_s` (optional) | control ticks + 1 |
| `recorder_*` | recorder diagnostics, no fixed shape |

`control_dt_s` maps ticks to time; observations lie on ticks. Poses are XYZ in
metres then a WXYZ quaternion. The recorded starting state is row 0. `static_boxes`
are the walls in the recorded robot frame, which can be shifted or rotated from
the pile's own frame. Missing optional channels stay missing: never fill applied
controls from requested ones.

Use `save_trajectory` to write. It validates, reads back every array and refuses
to replace a different recording.

## SFT view

`sft/CURRENT.json` names a revision. `sft/revisions/<sha256>/collection.json`
lists observation ranges, eligible window starts, the held-out split and the
normalization. `so101.sft_view.SftView` turns a segment key into training rows
and checks their hash. The dataset, renderer workers, sampler and validation
panel all take rows and scenes from it.

Recordings enter the view with:

```bash
PYTHONPATH=src python scripts/publish_sft_view.py DATA [--watch]
```

It needs the Mac renderer and is the only publisher. It checks from the saved motion that
each new recording did what it was told, whatever its success flag says
(`so101/outcome_check.py`): a grasped or placed piece rose with the gripper, a placed or
pushed one ended at the goal, a viewed one was visible and centred. It then renders one
window of each as training would and publishes those that passed both. A recording
that fails is reported by name and reason, in `sft/render_failures.json` too, and is
tried again on the next run. `scripts/ingest_recordings.py DATA PACKET_DIR...`
only converts old recorder packets into `trajectories/`.

`scripts/correct_sft_view.py DATA --remove FILE` takes bad recordings out of the view
between runs; `--validation open` or `close` controls whether new recordings on reserved
piles may join the validation set. Continue a stopped run on the corrected view with
`scripts/stage_rolling_continuation.py PARENT DEST --store DATA/sft --new-evaluation`:
weights, optimizer and schedule carry on, sampling starts a new pass, and the validation
history starts afresh because scores on different sets do not compare.

The view's normalization stays fixed while recordings are added, because a run depends on it.
The publisher and the training log warn when the data has moved away from it. Between runs,
`scripts/renormalize_sft_view.py DATA` recomputes it from the training segments, with every command
counting equally.

`scripts/prepare_live_run.py DATA OUTPUT` writes a run's launch command and prints
how to start it, keep verified checkpoints and stop it; it starts nothing. A run ends
at its step count or when `OUTPUT/STOP` appears. A running trainer picks up the revision at
its next optimizer boundary. `training/best/` holds the weights with the lowest
validation error so far: how far sampled actions are from the recorded ones, in degrees, averaged over
the arm joints and then over the four commands. `scripts/score_actions.py` gives the same number for any
saved weights, also ones trained with other statistics; losses do not compare across statistics. Validation scores up to four
non-overlapping windows per held-out recording. `validation_history.json` has every score, also per
command and for the original 21 windows alone. `so101.train_entity_sim` starts a new run when the
training state does not exist yet. It saves the full state every
`--checkpoint-seconds` (300), when it stops and at the end; the sampler state is in
the same file. `windows.jsonl` lists the windows of every step. `scripts/check_sft_batch.py DATA REPORT.json`
renders one real batch through the worker pool without a model.
