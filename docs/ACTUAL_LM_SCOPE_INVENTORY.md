# Actual-LM scope inventory v1 — explicit row roles, masks and boundaries

This standalone producing-layer inventory is **not** a RustStateCorpus adapter, converted v1 dataset, eligibility for whole positive episodes, renderer publication, admission or training-readiness claim. No consumer/performance code changed; no new collection, physics, optimizer or normalization fit. It implements the coordinator's narrow policy: actual004 corrected constant-HOLD TRAIN candidate only; **corrected-HOLD VAL0; readiness=false**. Historical003 remains defect-tagged numeric-retention evidence, never corrected-HOLD validation.

## Publication and reproduction

- Source module: `src/so101/teacher_scope_inventory.py` (stdlib only).
- Frozen originals: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/lm-camera-teacher-v1/`.
- New output: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-scope-inventory-v1/revision-001/inventory.json`.
- CLI: `PYTHONPATH=src .venv-legophys04/bin/python -m so101.teacher_scope_inventory --source-root SOURCE_ROOT --output FRESH_OUTPUT_DIRECTORY`.
- Revision publication refuses **any existing output directory**. It verifies all four original manifest SHAs and every directly hash-pinned original artifact. It references original files instead of changing filenames or manufacturing the legacy `episodes/<id>` layout. It never writes original data.

`SOURCE_ROOT` contains originals001,002,003-new-family and004-rectangular-train. Input manifests are explicitly pinned, not discovered by newest timestamp. Published inventory includes its producer-module SHA and hashes for all source manifests, actual-segment tapes, episodes, scene metadata, events, qualifications and initial snapshots; every decision window pins its intent/result and before/after snapshots plus portable state digests. Source XML hash, target cell count and rendering groups are recorded. Original source hashes are rechecked after building. A new inventory revision changes its own hash, not the originals.

## Exact schema (`actual-lm-teacher-scope-inventory-v1`)

The JSON object has these fields. `validate_inventory()` enforces the closed source population/roles, candidate/mask restrictions, frozen split, clock ordering, negative ancestry, temporal-group identity, role/mask counts and fail-closed readiness. It is an inventory validator, not a legacy consumer adapter.

|Field|Type / meaning|
|---|---|
|`schema`|Literal `actual-lm-teacher-scope-inventory-v1`|
|`source_root`, `producer_module_sha256`|Original-source root string and exact producer source hash|
|`benchmark_only`, `admitted`, `adapter_for_existing_consumer`|`true`, `false`, `false`|
|`sources`|Map keyed by the four original segment IDs; manifest reference, family/split, file references, start/end tick, transition count, actual native pin, original XML hash/geom groups/cell count, segment-initial-state digest, metadata scope and known defect flag|
|`original_grades`|Map of exact original qualification reference and unchanged parsed payload. No new predicate is inserted into or substituted for the original hold/lift/full-task grades|
|`windows`|65 entries keyed `segment:decision_id`; role, original skill/observed frame, original row range, original tick range, before/after snapshot references and state digests, independently computed numeric-retention predicate and rules, semantic-defect flag, corrected-HOLD predicate. Actual004:23 additionally contains the exact recorded native observer and hash reference to the original constancy proof|
|`rows`|445 entries in original segment/index order; fields listed below. No states/actions/RGB are recoded or copied as training labels|
|`frozen_family_split`|Original TRAIN family IDs87a853… andcae773…; original VALIDATION family2f9ddc…; no overlap|
|`continuous_lineage`|001→002, reset=false, shared tick21000, exact portable state and combined-tape physical/command evidence equality, failed-prefix105/recovery64/combined169 counts, combined-is-alias flag, rejected017 zero-motion artifact reference|
|`counts`|Exact source, role and scope mask counts below;445 rows/65 decisions/3 families/89000 native ticks/44.5s|
|`temporal_contract`|One original decision per group; complete eligible-row history/action span required; candidate original-index range `[143,155)`, terminal state tick31000 is not a target/action|
|`camera_contract`|Original640x480 software-EGL raster RGB/depth is review-only. Future320x240 per-state actual-wrist FK/material derivative and live-photoreal sensor proof required, including identity-visible source path. No wrist RGB published; resizing/retagging forbidden|
|`consumer_readiness`|`ready=false`; reasons: corrected-HOLD VAL0, inventory not consumer adapter, no actual-LM production-wrist derivative, identity-visible path/sensor preflight pending|
|`grade_semantics`|Originals unchanged; new predicates separate; numeric-retention does not fill corrected VAL; counterfactuals not teacher data; generic unsupported-force/fulltaskfalse; post-transport settlement unmeasured|
|`no_collection_no_normalization_no_optimizer`, `all_referenced_original_hashes_unchanged`|Both `true`|

Each reference inside the teacher source root is `{path: relative string, sha256: full string, bytes: integer}`; source XML has its original absolute path and SHA without relocating/mutating it.

Each `rows[]` object has:

- Source identity: `segment`, `source_index`, `source_local_index`, `combined_recovery_index` (001 uses0–104;002 uses105–168; others null), `decision_id`, `window_id`, `temporal_group`, `family_id`, `split`.
- Original interval: `start_tick`, `end_tick`, `start_time_s`, `end_time_s`, `dt_s`, `native_ticks`, `original_phase`, `source_evidence_sha256`. Tick interval is `(start_tick,end_tick]`; source index is zero-based. Evidence digest covers exact pre/post states, action, dt, phase and all diagnostics. Index/segment annotations alone are excluded for exact combined-tape alias comparison.
- Factual intent role: one of `prep`, `approach`, `closure`, `failed_probe`, `recovery`, `lift`, `numeric_retention_defective_hold`, `constant_hold`, `transport`. The explicit decision→role map is frozen in `role_for()`, not inferred from physical success or an arbitrary phase label. `recovery` includes reopening/contact/attitude corrections; subsequent test lifts remain `lift` and retain recovery lineage.
- Negative lineage: `negative_ancestry`, `within_failed_attempt`, `recovery_lineage`.004's corrected HOLD rows still reference failed004:17;002 retains failed001:15 and rejected001:17. Early001 rows remain part of a failed source even before its probe. No negative is erased by later numerical success.
- Conservative sequence boundaries: `boundary_before`, `boundary_after` at the first/last interval of each original decision. `temporal_group == window_id == segment:decision_id`; no cross-decision/segment/family joins.
- `scopes.corrected_constant_hold = {candidate: bool, loss_mask: bool, reason: string}`. Exactly the12 actual004:23 rows have both flags true; every other row false. This is a **candidate eligibility mask only**, not a training run/admission.
- `scopes.numeric_grip_retention = {candidate: false, loss_mask: false, predicate_passed: bool, reason: string}`. The boolean reports the containing decision-window predicate, **not an authorization to supervise that row**. Numeric-retention remains separate evidence-only; no numeric-retention loss eligibility was assigned.

## Newly computed predicates versus original grades

`numeric_grip_retention` recomputes all native tick samples in one decision window, including zeros/extrema. Every jaw-load estimate must exceed the original1e-5N threshold; finite relative-position/quaternion evidence required. Maximum relative speed includes translation plus target-radius×quaternion angular change per0.0005s, using the preceding actual tick; it must be≤0.03m/s. Position envelope from the first tick must be≤1mm. Radius/rules and reference convention are explicit in each window. These are native **solver-estimated** loads, not calibrated tactile/force/support evidence. The predicate is not the original continuous-HOLD grader: it has its own documented first-tick anchor and window population. Original grade payload/metrics are retained verbatim without claiming agreement to a fabricated legacy scope.

Numeric-retention predicates pass for002:9,003:16 and004:23 (2400/2400 bilateral-estimate ticks each).002/003 remain `numeric_retention_defective_hold`: their actual semantic HOLD commands ramped, so no corrected-HOLD candidate flag is granted. Offline constant-command counterfactuals are not read as teacher data.

`corrected_constant_hold` is permitted only for actual004:23. It requires exactly2400 complete ticks28601–31000; every recorded interval target AND every actual native command input must exactly equal the prior six commanded targets; the original recorded native observer must be complete, settled with path criterion/0.1mm budget, end at31000 and have finite path≤budget over at least2000 ticks; the new numeric-retention predicate must pass. Build also verifies the recorded observer equals the original constancy-proof observer and original HOLD qualification is true. Actual hold all-six-target equality and grip predicates pass. Native path27.159nm remains the actual pre-transport observation; it is **not** post-transport settlement.

No new predicate overrides original unsupported-lift/fulltaskfalse grades or independently certifies mixed-scene force semantics. Original003 final-motion failure and known command defect remain visible.

## Exact role and mask counts

|Role|001|002 recovery-only|003 VAL|004 TRAIN|Total|
|---|---:|---:|---:|---:|---:|
|prep|15|0|15|15|45|
|approach|36|0|30|48|114|
|closure|42|0|42|42|126|
|failed_probe|6|0|0|6|12|
|recovery|6|38|0|18|62|
|lift|0|14|14|14|42|
|numeric_retention_defective_hold|0|12|12|0|24|
|constant_hold|0|0|0|12|12|
|transport|0|0|0|8|8|
|**All retained rows**|**105**|**64**|**113**|**163**|**445**|
|**Corrected-HOLD candidate/loss-mask rows**|**0**|**0**|**0**|**12**|**12**|

Corrected-HOLD windows: TRAIN1 / VAL0. Candidate native ticks: TRAIN2400 / VAL0. Numeric-retention supervised candidates:0. Corrected HOLD source indices143–154 inclusive, start28600/end31000, duration1.2s. All prep, approach, closure, failed probe, recovery, lift, defective HOLD and transport rows are loss-ineligible in this inventory. The single rejected001 request remains zero-tick negative ancestry, never a transition/action sample.

The combined002 tape contains exactly the same169 physical/action/diagnostic rows as original001105 + recovery-only00264. It is a hash-pinned alias in the source graph, **not169 extra rows**.001 final post-state and002 first pre-state match exactly at21000; no reset. Unique totals445, not550 or614.

## Temporal/chunk safety

`chunk_allowed(inventory_rows, start, history, horizon, scope)` uses the **inventory-list position**, not an original source index. It returns true only for positive integer history/horizon, in-range spans, and every history/target row masked eligible in the same temporal group. It does not sample/render, grant permission to train, or implement consumer padding. A history length4 at the first HOLD interval fails: it cannot borrow lift022. A horizon13 at the first HOLD interval fails: it cannot include transport024. History4/horizon9 beginning at the fourth HOLD interval fits exactly. Terminal post-state31000 may eventually support an explicitly verified next-frame label, but is not another command target, and024 images cannot supply hold history.

This is intentionally conservative pending a separately assigned consumer bridge. No temporal boundary is silently relaxed to fill a model's existing history/action horizon.

## Validation

`LEGO_TEACHER_SCOPE_SOURCES=SOURCE_ROOT PYTHONPATH=src .venv-legophys04/bin/python -m pytest -q tests/test_teacher_scope_inventory.py`

26 scope tests pass with actual source fixture enabled (no skips): complete445-row graph/roles/masks, exact checkpoint/tape continuity, TRAIN12/VAL0, and valid/invalid chunk spans. Negative tests reject changed native-tick target despite unchanged interval target, missing tick/command evidence, false/wrong-clock/over-budget/nonfinite observer, missing grip, source hash/path escape, existing output revision, unreviewed decision, historical003/failed/transport promotion, numeric loss mask, readiness=true, missing/duplicate rows, split/role/temporal-group mutation, erased negative ancestry, unassigned scope and invalidated candidate predicate.

The wider scoped producer suite is also run before handoff; report its exact result separately. No native dynamics or renderer is called by this module or its inventory tests. No `RustStateCorpus` compatibility or consumer readiness is implied.
