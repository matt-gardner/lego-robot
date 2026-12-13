# Interactive catalog and curriculum dashboard

## Current bucket data

The bucket browser has one data source:
`<bucket-dashboard-root>/piles/`: `metadata.json` contains measurement protocols,
groups and bucket metadata; each canonical `pile_0001/` contains `pile.json`,
`tasks/task_001.json` records and the original `rendered.png` bytes.
The browser does not discover version
directories, choose snapshots, or overlay older image publications.

`BucketDashboard` reads these canonical directories only. Its background worker
caches a serialized pile/task summary every 20 seconds, not individual task
records or piece coordinates. Image requests verify the retained image's digest.
Read/cache failures are logged and surfaced, not returned as fresh success.
`/api/buckets?view=summary` supplies task counts and valid rollout counts for
charts. `/api/buckets/image?problem=<pile ID>&index=0` serves the current pile
image without a snapshot selector. Historical source hashes and measurement
series identities remain scientific provenance, not selectable storage versions.

Legacy SQLite writers call `so101.bucket_store.publish_current(root, manifest, asset_directory,
channel=...)`. They supply decoded current task records, original protocols and
groups, and root-contained hash-bound assets. One transaction replaces the
channel, preserves unrelated populations/measurements, stores any new pile
images, and removes unreferenced image bytes. Repeated updates do not accumulate
historical inventory files. The database uses full auto-vacuum so removed images
release pages rather than leaving an indefinitely growing file.

`so101.publish_photo_calibration` writes current measurement data directly into
the database. Independent measurement series keep their original protocols and
counts; mirrored compatibility groups are not counted twice. Measures remain
bound to exact task sources and pools. A result from a sampled subset is not
silently treated as a measured rate for an entire enumerated bucket.

`so101.native_pile_dashboard_images` uses a resumable `staging/native-piles`
working directory and writes the current population through the same writer.
Staging is renderer work, not a second browser data source. It must not be
removed while an owning renderer is using it. Source models, admissions,
integration states, task definitions, and physical parameters remain producer
inputs and are not dashboard cleanup targets.

### Initial summary and on-demand detail

The bucket page requests `?view=summary` before rendering. Task rows are grouped
by bucket, exact pile identity and task kind, with problem and measured-problem
counts and assistance measurements preserving chart denominators and mixed
group counts. Preview receipts stay in the initial response, while opening a
pile requests `/api/buckets/pile?pile=<pile ID>` for its complete piece coordinates.
Images remain separate, lazy, integrity-checked requests.

Only fields used by the overview, cards and status text enter the summary.
Pile tags/camera/coordinate provenance remain in pile detail. The manifest
retains displayed dataset labels/progress/protocols, and distance pilots supply
only a count. Opening the publication-provenance disclosure fetches
`/api/buckets/publication` for the complete original metadata and pilot records.

Search requests `?view=summary&search=<query>`, matching original task records
and pile records including provenance and coordinates before aggregation.
No task records are truncated or altered. Plain `/api/buckets` preserves the full
API contract for scripts/older consumers, spooled to a temporary disk file and
sent in 64 KiB chunks so it does not create a full-response memory allocation.
The summary and full inventory share the same publication fingerprint.

The payload regression uses 155 synthetic piles, 620 pile/task-kind rows and
32,240 tasks with repeated provenance, plus large pilot, dataset, camera and tag
receipts. It requires the summary to be under 384 KiB (over 2 KiB per pile)
and at least 50 times smaller than the full inventory. This is a regression
budget for that population, not a runtime cap or silent truncation rule.

## Pile and piece inspector

Task-specific dashboard photos are retired. Task records keep their source,
goal, feasibility and measurement data, but have no image assets. A pile has one
retained image and one card per physical piece, not four cards for its task roles.
Selecting a piece overlays its coordinates on the shared pile image.

Piece bounds must come from segmentation using the **same pile camera and
admitted initial state as that image**. Task-camera boxes must never be reused:
the cameras differ. Piece records retain identity, world position, visible pixel
count and exclusive pixel bounds. An occluded/offscreen piece has `not_visible`
and no invented box. Coordinate-generation provenance binds the scene files,
camera and retained image digest. These are TRAIN-start visualizations, not
policy observations, expert references, SFT qualification or proof of competence.

## Data review tab

`/review` shows small, precomputed samples for judging data quality; it has no
feedback widgets. `python -m so101.review_build --workspace <data workspace>`
(with `MUJOCO_GL=egl`, `--extra simulation`) writes `review/index.json` and media
under `<workspace>/review` (override with `--output`; the server reads
`--review-root`, default `<workspace>/review`). Sampling is deterministic for
`--seed`. The server never renders; it only serves contained `.mp4/.png/.jpg`
files from the review root.

- **Task trajectories** — recorded SFT traces admitted to training (rejected or
  failed traces are never saved, so they are counted, not shown), grouped by
  pile: the training path-traced wrist frame beside MuJoCo preview wrist and
  overview cameras replayed from the recorded `qpos`. Current data is a grasp
  approach/closure window only; the page says so.
- **Scripted vs LM teacher** — the newest `outputs/teacher_vs_scripted/<run>`;
  only grader-accepted runs keep media, with accepted/rejected counts per side.
- **Pile creation** — fresh piles generated by the current
  `pile_task_generator.py` with states captured during that run and rendered
  afterwards, so each video is the real process (`--new-piles`, piece counts
  capped by `--new-pile-max-pieces` for memory; finished piles are resumed).
  Re-running existing piles (`--sections piles`) diverges across platforms.

Every card shows a copyable review ID that resolves to files under the review
root (`R`) and data workspace:

| ID | Source |
| --- | --- |
| `traj:<8 hex>` | `R/index.json` trajectory whose `id` starts with it; `trace` (under `lego-canonical/piles`) and `R/trajectories/<id>.mp4` |
| `teacher:<run>/<pile>:<target>` | task `spec` in `outputs/teacher_vs_scripted/<run>/comparison.json` |
| `teacher:<run>/<pile>:<target>/<side>` | that task's `runs[<side>]`; its `directory` holds `episode.json` and `video.mp4` |
| `pile:<pile_id>` | `R/new_piles/<pile_id>{.mp4,.json,-scene_plan.json,-integration_state.json}` |
| `replay:<pile_id>` | `lego-canonical/piles/<pile_id>` and `R/piles/<pile_id>.mp4` |

Publish review files 0644 and directories 0755 (the builder does this).

## Migration and cleanup

`scripts/import_current_dashboard.py` imports a pinned complete live inventory
and checked per-scene piece-coordinate files into the database. It checks that
the coordinate population and pile-image digests match before committing.
Migration must preserve current task/measurement fields and exact original
pile-image bytes. Verify the served API and representative images after managed
activation before removing obsolete dashboard directories.

Old `snapshots`, `publications`, `initial-photo-external-v*`, task-image shards
and unused dashboard render assets are not runtime inputs after migration.
Cleanup must enumerate exact in-scope paths, preserve any shared/live aliases
and separately required evidence, and never touch producer datasets, negatives,
training/checkpoint files or another worker's active runtime.

## Training observatory

Training logs are independent of bucket publications. Nested `sft_training.json`
logs with kind `piece_recognition_sft` appear in Recognition, with training
minibatch measurements separate from held-out evaluations. A sibling
`test_results.json` supplies final held-out results; absent results stay missing.
Recognition loss is not combined with action SFT or RL.

Nested `grasp_evaluation.json` files with kind `grasp_assistance_evaluation`
appear in Policy evaluation, separate from RL/SFT/recognition. The mirror writes
the atomic adapter and checked process heartbeat after each successful refresh.
Curves use completed rollout denominators and saved-state assistance, not
optimizer steps. Recovery-heldout is not an original-SFT test split.

After a successful mirror and remote health check, call
`so101.publish_grasp_evaluation.publish_evaluation(results_path, published_output,
state="running")`; use `completed` after completion. Refresh every 20 seconds.
Raw results/provenance remain unchanged; model weights and sample tensors are
not dashboard publications.
