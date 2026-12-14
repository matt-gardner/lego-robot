# Bounded slope source cohort and immutable recovery

This is a **source/geometry coverage checkpoint**, not 26 new runtime passes.
The five physical bases (3040b, 3039, 3037, 3038, 3040a) and two individually
checked source-only prints are documented in `rust-catalog-slope.md`.

## Population and results

Exactly 107 catalog records declare a base relationship to the first three
bases: **85 source-only prints selected**, **22 actual-thickness stickers
excluded**. A base relationship selects a candidate only; it proves neither
geometry nor material nor runtime behavior.

Effective results across original and recovered receipts:

| Result | Distinct roots |
| --- | ---: |
| Complete exact source proof + independent closure/moments/probes + bounded exact three-axis sections | 26 |
| Unknown/changed unproved descendant, retained fail-closed | 42 |
| Unexplained source facet plane | 14 |
| Extra source material outside the defended boundary | 2 |
| Missing material boundary | 1 |
| **Selected total** | **85** |

The 26 proofs form two unrounded SI geometry families: **23 3039-shaped roots**
and **three 3037-shaped roots**. The cohort requests **zero native checks**.
Only **3039p04 and 3037ps4** have separate individual original-0.4 native
import/full-tensor/full-bounds/drop/preview receipts. No other member inherits
those results. Thus **24 of these new proof members remain runtime-untested**.

The independently recomputed union with the old immutable population is:
**1,491 + 26 = 1,517 source proof members**, **71 actually checked source-only
IDs / 77 individually attempted**, **1,446 proved but individually runtime-
untested**. The denominator remains 19,447 source-only / 24,985 total catalog.
The five actual base-body gains are canonical-XML entries, but their new
geometry path uses their own source, **not XML or borrowed base physics**.

## Why two producers, without rewriting failures

The first bounded cohort used the pre-optimization exact planar implementation
at source checkpoint `5be129e`. It was intentionally stopped after repeated
unchanged-budget timeouts rather than wasting more old-producer work:

* 54 completed receipts: nine source/geometry passes, 39 genuine source
  rejections, six 120-second budget failures.
* 31 roots lacked a completed receipt: 30 never started and one interrupted
  root, **3039pc8**, whose raw worker/request is retained and is not a pass.
* All existing receipts, requests and raw responses remain byte-for-byte intact.

The optimized implementation proves disjointness using exact rational 2-D
bounds before polygon clipping. It does **not** round, snap, weld, loosen
coverage/plane predicates, change material topology or increase budgets.
Subdecimal positive-overlap and real-gap controls remain exact. Earlier source,
CAD, full-tensor, material/air and mutation controls still pass.

The NEW recovery cohort contains exactly **37 roots = six budget failures + 31
without a completed receipt**. It does not rerun the original nine successes
or 39 genuine source rejections. Recovery produced **17 new source/geometry
proofs and 20 source rejections** in 100.25 s total. All six timed-out roots
passed the new producer. Every old file was hashed before recovery and verified
unchanged afterward. The original failures are evidence, not rewritten passes.

Budgets remain **120 s / 2,048 MiB per worker** and <=500 cells for previews.
There was no full-catalog structural scan or implicit native-0.5 adoption.

## Evidence and reproduction

All paths below are under
`/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/`:

* `slope-declared-cohort-001/`: original 85-root selection, 54 receipts and
  interrupted/raw worker evidence; deliberately never resumed or rewritten.
* `slope-declared-cohort-001-interruption.json`: explicit terminal interruption
  and population accounting; saved driver output is adjacent.
* `slope-declared-recovery-002/selection.json`: exact 37-root new population,
  selector hash and every prior file hash.
* `slope-declared-recovery-002/bounded-cohort.json`: effective 85-root results,
  each original/new receipt pin, exact family keys, reasons and proof members.
* `slope-source-native-union-002.json`: independently reads the original 19
  runtime cohorts and the five new runtime cohorts' **individual** receipts;
  binds every native result to its own manifest hash and original 0.4 binary;
  recomputes 71/77, 1,517 proofs and 1,446 untested members.
* `slope-old-evidence-retention-001.json`: 30,105 original source hashes, 2,636
  clean workers, 19 old cohorts / 262 artifacts, all old validators/grammar
  functions and archival zero-gain stud2a bundle retained unchanged.

To reproduce recovery from the preserved stopped cohort, choose a **new output**
and use the same isolated Python 3.12 scientific stack documented for slopes:

```bash
PYTHONPATH=src .venv/bin/python scripts/qualify_rust_slope_cohort.py \
  --catalog DATA/lego-canonical/pieces/catalog.json \
  --solid-root /mnt/dockyard/lego-robot/outputs/solid_catalog_sample_v5 \
  --output DATA/outputs/rust-catalog-v2/NEW-parent-slope-recovery \
  --recover-from DATA/outputs/rust-catalog-v2/slope-declared-cohort-001
```

Replace `DATA` literally with `/mnt/dockyard/lego-robot-data`. Recovery takes a
read-only nonblocking lock on the prior cohort, rejects an active writer, and
never writes into it. `audit_rust_slope_population.py` independently reconciles
the source cohort with explicit `--runtime-cohort` inputs; its tests reject a
borrowed manifest result or another native binary. Neither script executes
MuJoCo dynamics or changes canonical pointers/services/runtime defaults.

## Independent parent recovery and report-schema repair

The parent regenerated the exact37-root recovery in a NEW output under the same
120s/2048MiB limits:17geometry proofs/20source rejections in99.30s. All six earlier
timeout roots pass the optimized producer. Original9successes/39genuine source
rejections were not rerun; all73prior files, including interrupted3039pc8 raw
worker evidence, rehash unchanged. Effective85-ID outcomes, all26proof assets'
geometry/inertial/material/appearance fields and every rejection reason match
preserved helper evidence. Parent independently recomputed the unique-ID union:
1517proofs,71checked/77individuallyattempted,1446proved-but-runtime-untested.
The parent used its own previously fresh seven-root native cohort in that union;
no source proof becomes an inherited native pass.

A producing metadata bug was found: spreading `selection` after the completed
report's `schema` overwrote the cohort schema with the selection schema. The
parent fixed the spread order and added a regression, with72focused controls
passing without skips. The original incorrectly tagged report remains byte-
identical at its original path; only the NEW parent report has the correct
`rust-catalog-bounded-slope-cohort-v1` tag. No decoder-side forced pass or old
artifact rewrite masks the defect.

Parent evidence under `DATA/outputs/rust-catalog-v2/`:
`parent-validation-slope-recovery003/`,
`parent-validation-slope-recovery003-union.json`, and
`parent-validation-slope-recovery003-evidence/validation.json`.
Old64registry families and two new cohort unrounded-shape families are separate
conventions; this union does not assert an unverified global66-family total.

The 59 source rejections remain useful next-work boundaries. Their original
exact reasons are retained; they are not waivers or declarations that the parts
are impossible. Nominal ABS density/friction remain unmeasured, and upright
3-second tabletop checks imply no force, grasp, clutch or hardware admission.
