# Actual-LM scope inventory revision002 — exact parent prefix + new actual005 VAL

Artifact: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-scope-inventory-v1/revision-002/inventory.json`

SHA256 **`bc4fb7f5fdb410299a756b60110eb3b4bc68d54d1983731d30a29c0ded2f7082`**.
New explicit schema: `actual-lm-teacher-scope-inventory-v2`. This is a standalone producing-layer inventory, **not** a legacy RustStateCorpus adapter, new wrist revision, dynamic-action/full-grasp corpus or training/admission/readiness claim.

## Exact preservation and prerequisites

Parent inventory001 remains byte-unchanged at SHA `41f660e62614f9824d860d58ce1c1b6bf70378c8cc30ca61c57c7e1c67b18c27`. All445 existing row objects, masks, scope annotations, roles, temporal groups, negative ancestry and source indices are retained exactly in order. All old `sources`, `windows`, `original_grades` entries and complete001→002 continuous failure/recovery alias graph are exact deep copies checked against the pinned parent. No source reinterpretation or old family re-formula.

The parent’s existing schema/row validator still validates inventory001, not inventory002; it is **not modified or bypassed** to admit new rows. New producer `src/so101/teacher_scope_inventory_v2.py` separately validates the extension and frozen actual005 source population.

Actual005 manifest pin `0f4d3d88f071bc06b0a62955bbdd6bd5f028429b4f4dd5fcf38ed9a8d026f20e`, original qualification5300a142… and prephysics freeze pin `804e77901df4cb9c752eeffe84fffae2ee3445fea4088f790f404fbe3d4d8b3f`. All232 original manifest artifacts are verified before extension. Independent parent validation prerequisite is separately pinned: `actual005-parent-validation/validation.json`, SHA `e4a6f363e89c6de4710999154de333503a26a2634f671bbf4893272caff0c089`.

Original wrist candidate002 manifest remains `bd187ce07d8beba4472215bb03c1b35427d9554cda2d18a20072a1644f3caa79`; candidate JSON remains `f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18`. Both are rehashed before/after building, referenced as preserved history, **not** recast as wrist labels for inventory002. No Mac dtype waiver, Metal proof or consumer authorization is inferred.

## Schema delta and source ancestry

The new object retains the parent’s explicit original-source/grade/predicate/camera separation. Additions/changes are:

- `schema` becomes `actual-lm-teacher-scope-inventory-v2`; `producer_module_sha256` pins the new producing module, while `parent_producer_module_sha256` preserves the old producer pin.
- `parent_inventory` pins exact inventory001; `parent_temporal_contract` preserves its original single-candidate declaration, avoiding a misleading overwrite of historical semantics.
- `independent_actual005_validation` pins the prior independent validation receipt. It is not a new physics grade.
- `sources.attempt-005-corrected-hold-validation` references original005 manifest, family freeze, scene, episode, grade, full tape, events, initial snapshot, terminal stop, preserved tick0 I/O failure and inspection audit. Native remains original04a841; no settings/force/runtime change. Existing four source entries remain exactly unchanged.
- `original_grades` adds the complete unchanged original005 qualification payload and hash reference. Numerical inventory predicates remain separately recomputed; original hold/lift/full-task grades are not replaced or broadened.
- `windows` adds19 original observed-decision windows, with exact original indices/ticks, before/after snapshot/state hashes, intent/result source references, explicit roles, separate numerical-retention and corrected-constant-HOLD predicates. Old65 windows remain unchanged.
- `rows` appends all131 actual005 rows in original order. Their source evidence digests cover exact pre/post states, targets, dt, phases and diagnostics. Added `nonmotor_io_ancestry` points to the preserved initial-side filename collision; `negative_ancestry=[]` is truthful because005 had no failed probe, motor refusal or regrasp. IO failure is not relabeled a motor rejection. Terminal/action-stop and complete original grade sources remain in the graph.
- `frozen_family_split` adds only existing frozen VAL family `69254ee3776b15ac0a6ac08f3d236c2a1b91f6378334700ed0ea24170098b021`, as recorded **before physics**. No rehash/relabel of003/004 historical formulas/families. TRAIN remains87a853… /cae773…; VAL now2f9ddc… /69254… .
- `temporal_contract.candidate_windows` explicitly contains both separate original corrected-HOLD windows. No joining across decisions, segments, failures or families.
- Counts are recomputed from unique original `(family,start_tick,end_tick)` identities, original row tick counts, scope masks and windows—not assigned from expected old+131 arithmetic. Duplicate alias rows reject.

Every old row’s corrected-HOLD mask is unchanged. For005, **only decision019/source119–130 inclusive** is candidate/loss-mask true. All its preparation, approach, closure and diagnostic/additional lift rows remain false. Numeric-retention remains separate evidence-only with zero supervised numeric-retention candidates, including defect-tagged historical003.

## Recomputed population and mask counts

|Population|Inventory001|Actual005 added|Inventory002|
|---|---:|---:|---:|
|Unique original rows|445|131|576|
|Executed observed decisions|65|19|84|
|Independent frozen families|3|1|4|
|Native ticks|89000|26200|115200|
|Native motor seconds|44.5|13.1|57.6|
|Corrected-HOLD TRAIN candidate rows|12|0|12|
|Corrected-HOLD VAL candidate rows|0|12|12|

|Role|Old|Added005|Total|
|---|---:|---:|---:|
|prep|45|15|60|
|approach|114|48|162|
|closure|126|42|168|
|failed_probe|12|0|12|
|recovery|62|0|62|
|lift|42|14|56|
|numeric_retention_defective_hold|24|0|24|
|constant_hold|12|12|24|
|transport|8|0|8|

Corrected-HOLD candidates: **TRAIN1window/12rows/2400ticks; VAL1window/12rows/2400ticks**. These are two constant absolute-target hold windows, not varied action-learning coverage. Full-force/fulltaskfalse, admitted=false and benchmark_only=true remain explicit.

## Candidate predicates and temporal boundaries

New005:19 candidate requires complete actual2400 native tick evidence, exact equality of all six previous commanded targets at every interval/native tick, the original complete settled native final observer at the correct window endpoint, and an independently recomputed numerical bilateral-load/low-relative-motion/position-envelope predicate. Every predicate is revalidated against original source evidence; changing a serialized pass flag/observer/numeric result rejects. Original grade payload must equal original source file exactly.

- Existing004:23 unchanged: source indices `[143,155)`, native window `(28600,31000]`.
- New005:19 only: source indices `[119,131)`, native window `(23800,26200]`.
- Endpoint post-state is not an extra command/action target.
- `chunk_allowed()` remains conservative: every history/target row must be masked eligible in the SAME original decision group. History4 at the first005 HOLD interval rejects because it would borrow018 lift history. Horizon13 at that first interval rejects because it reaches outside019. History4/horizon9 beginning at the fourth interval fits exactly. No borrowing an old-family row to pad a new family, and no loss-mask expansion to satisfy a production horizon.

## Fail-closed readiness and camera boundary

The previous missing-corrected-VAL-source reason is resolved **only at this inventory’s source/candidate level**. `consumer_readiness.ready` remains **false**, with explicit blockers:

1. Consumer bridge pending.
2. Mac live sensor/appearance proof pending; no waiver inferred from Linux empty-array metadata.
3. Wrist derivative covering inventory002 not published/assigned here.

Original640 review-only versus future320 per-state FK/live-photoreal contract remains separate. No wrist labels/RGB, bulk rendering, consumer/performance code, normalization fit, optimizer, native restore, physics, motor action or canonical admission/pointer change in this phase.

## Reproduction and tests

```
PYTHONPATH=src .venv-legophys04/bin/python -m so101.teacher_scope_inventory_v2 \
  --parent /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-scope-inventory-v1/revision-001/inventory.json \
  --output /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/actual-lm-scope-inventory-v1/FRESH_REVISION
```

Any existing output directory rejects; files0644/new directories0755. Output inventory does not include its output location, so independent regeneration is **byte-identical**, not merely semantically equivalent. Verified by separate CLI process into `scope-inventory002-validation/rebuild/inventory.json` and `cmp`: same SHA `bc4fb7f5…` as delivered002.

`tests/test_teacher_scope_inventory_v2.py`:28 passed with actual fixture enabled. Includes exact old prefix/group preservation, computed counts, masks, strict history/horizon spans, independent exact rebuild, immutable-output guard and25 mutations: old masks/grades/alias, new prep/numeric promotion, missing/duplicate rows, family/split/role/clock/evidence, group/boundary/IO ancestry, altered original005 grade, history-window expansion, observer/predicate/numeric result, lift-window promotion, counts/readiness/source-ref/force claims.

Combined new extension + actual005 + prior wrist/scope/record/HOLD suite: **77 passed,0 skipped**, all actual fixture flags enabled. No derivative expansion beyond this standalone scope inventory was performed. Parent audit is required before any next wrist revision or consumer bridge assignment.
