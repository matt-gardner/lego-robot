# Source-proved blind hollow top-stud2

This retains the blind-top-hollow milestone. For the later, separate protruding
underside-tube extension and current measured coverage, see
[rust-catalog-protruding-release.md](rust-catalog-protruding-release.md). Earlier
runtime/source failures remain immutable evidence.

The separate **`--top-hollow-stud-family`** opt-in requires
`--structural-family --hollow-shell-family`. Grooves, solid underside pins and
open-wall cut ceilings retain their separate flags. Defaults and prior geometry
keys remain unchanged. Actual runtime remains pinned to **legophys 0.4.0**;
there are no engine, canonical/source-asset, service, MuJoCo dynamics or hardware
changes. The earlier minimal checkpoint and geometry-only prototype are retained.

## Distinct source/material role

Recognize the actual positive, hash-pinned **`stud2.dat`**, not a description or
part family. Record **`role: top_hollow_stud`**, `attachment_surface: outer_roof`,
actual composed basis/origin and source-faceted outer/inner radii **6 / 4 LDU**,
local Y **[-4, 0]**. Its actual annular open-end ring lies at **Y=-4**; its
attachment at **Y=0** is open in source. The pinned cylinder and `4-4ring2.dat`
dependencies are required. No faceted polygon becomes an analytic circle.

This narrow contract accepts only a **blind top bore over a real solid roof**.
Existing exact plain/stepped shell face coverage must still prove the entire
source roof, including the bore floor and annular join background, with
unchanged **1e-16 m²** tolerance. A through-roof hole, missing floor or missing
roof rejects rather than borrowing fabricated material. Different roof/join
conventions require a separate future proof; they are not inferred here.

The closed material reference independently retains the shell and a closed
faceted annular positive component. Only its annular attachment is closed for
component bookkeeping; its bore above the roof remains void and its roof floor
is source-proved material. Candidate collision uses 16 separate convex annular
sectors, not a filled disc or whole-part hull. The actual source affine scale
and length are retained, including tested non-unit scales.

Top hollow studs are not underside tubes merely because their inner radius is
nonzero. They attach to the **outer roof**, extend **above** it, stay within its
footprint, and do **not** participate in inner cavity-ceiling cuts. Counts for
solid top studs, hollow top studs, hollow underside tubes and solid underside
pins remain separate. Existing axis/shear, attachment, positive-volume
disjointness and component/resource checks remain mandatory. New probes check
bore air, material floor, near-opening air, above-opening air and annular wall,
against source semantics, independent closed-reference winding and candidates.

The existing **110 µm** sampled material/void/topology check, 512-component /
20,000-residual-triangle budgets and bounded worker exit requirements are not
relaxed. Mass/COM/full tensor use exact disjoint-cell polyhedral integration;
uniform ABS **1050 kg/m³**, friction **0.5** and zero-thickness print remain
**unmeasured assumptions**. Source appearance/colours, authors/licenses, hashes,
graph, transforms and original origin/SI Z-up frame are retained. The separate
analytic-annular 0.5 runtime/qualification is not adopted.

## Full inventory, exact proofs and honest runtime coverage

Here `DATA=/mnt/dockyard/lego-robot-data`. Immutable source scan:
`DATA/outputs/rust-catalog-v2/top-hollow-scan-001/structural-scan.json`.

| Population / outcome | Count |
| --- | ---: |
| Catalog / source-only IDs | 24,985 / 19,447 |
| Actual dependency files hashed | 30,105 |
| Bounded grammar-candidate proof attempts | 2,636 |
| Proved entries / source-frame geometry families | **1,480 / 63** |
| Added exact proofs / families over cut-ceiling scan | **9 / 3** |
| Exact structural rejections | 1,156 |
| Outside grammar or appearance contracts | 16,809 |
| Missing-reference closures | 2 |
| Confirmed clean exits plus worker responses | **2,636 / 2,636** |

All **1,471** prior proofs and exact material keys are preserved. All **117**
previous exact source-face discrepancies remain rejected. The read-only
inventory found **1,426** stud2-occurrence closures and **163** coarse positive
one-box5/nonsticker/non-TEXMAP candidates: neither count is support. The exact
extension adds only **nine** proofs in **three** source-frame material families.
The scan itself claims **zero Rust imports or physics passes**.

| New material family | Newly proved IDs | Cells | Actual checked representative |
| --- | --- | ---: | --- |
| Plain jumper with one hollow top stud and one solid underside pin | `134`, `3794`, `379421`, `379424`, `4155708`, `4211119` | 22 | `134` |
| Grooved 2 x 2 jumper with one hollow top stud and one underside tube | `23893`, `87580p01` | 41 | `23893` |
| Rectangular hollow shell with two hollow top studs | `103c` | 37 | `103c` |

Each representative is converted from its **own actual source graph**. `134`
references `3794` then `3794a`; `23893` references `87580`, which references
`3068b` plus actual stud2; `103c` references `3751`. No canonical XML or family
member's physics receipt is borrowed.

After the checkpoint, bounded `top-hollow-release-001` attempted positives
`134` and `23893` plus negative controls `2431p00`, `3068bp01`, `10353`,
`19729p00`. Both positives passed, and all four controls retained their exact
prototype rejection strings. Only then was **one** full structural scan run.
It revealed the third new family, so separately authorized, one-entry
`top-hollow-release-002` checked **`103c` only**, without converter changes or
another full scan.

All three pass actual **Rust 0.4 / original native a841…**
`World.from_catalog_part` SI mass, COM and full tensor import; unchanged geometry
and material/bore/floor checks; CPU preview; and an upright **4 mm-gap, 3 s,
dt=0.002 s** tabletop drop. Nominal masses are **0.356487 g**, **0.613927 g** and
**0.527510 g** respectively. All are finite and settled at the existing rolling
last-second 0.1 mm path criterion. Terminal support error is approximately
**5 µm**; separately recorded transient peak penetration is approximately
**0.1202 mm**. These are **not** comprehensive physics, clutch, grasp, impact,
mixed-pile or hardware qualifications.

Recomputed fixed-cohort union: **68 checked / 75 attempted source-only IDs**,
**63/63** families with a checked representative, and **1,412/1,480 proved
entries still untested end-to-end**. No other print/alias inherits a pass.
Of all source-only entries, **19,379 remain unadmitted** and **19,372 remain
unattempted end-to-end**. Seven attempted IDs remain unadmitted: `10132`,
`10353`, `11203p01`, `19729p00`, `2431p00`, `3001d03`, `3068bp01`.

The earlier **67 checked / 74 attempted / 62-of-63 represented** milestone is
retained in `top-hollow-evidence-audit.json`. Final evidence after the independent
103c attempt is **`top-hollow-final-evidence-audit.json`**. The audit uses an
explicit fixed set of runtime cohort directories rather than discovering future
experiments. Geometry-only `top-hollow-prototype-001` is **never** counted as
runtime admission; its two geometry-only passes/four rejections and all prior
artifacts remain unchanged. Current source-only attempted IDs are reconciled
from actual receipts, not from canonical/scan-wide status summaries.

## Retained controls and limitations

Regression-only replay of all **1,471** prior proved entries with this mode
**off and on** preserves every prior key; this was not another full-catalog
scan. All **117** previous exact face rejections remain rejected with mode on.
In particular, `2431p00` retains its 3.19722008041676e-10 m² discrepancy above
the unchanged 1e-16 m² bound; no manufacturing defect is asserted. `3068bp01`
does not borrow a passing print's geometry. The actual protruding underside
tube in `19729p00` remains rejected and explicitly deferred, as do through-roof
stud bores, unsupported ribs/nonrectangular bodies, stickers/TEXMAP and missing
references. No threshold, default, budget, source material or runtime is changed.

Independent CAD tests enumerate a rectangular shell and 16 hollow top sectors,
verify material/air/floor semantics, closure, analytic polygonal mass and COM,
and reject missing/moved/filled/capped stud, missing floor and filled cavity.
Actual-source mutations cover missing roof/bore floor, filled opening, wrong
attachment/direction/footprint, shear/noncircularity, negative BFC, zero radial
size, duplicate overlap, changed primitive/ring hash and added rib. Mirrors,
translation, exact tensor transformation, colour/provenance and source-driven
non-unit dimensions are checked separately.

## Reproduction

Use the isolated environment and pinned 0.4 wheel documented in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md). Always choose a new output
for changed code/configuration hashes. Exact experiment converter/driver are
checkpoint commit **`03b77f8`**; final additions only extend tests/documentation.
All commands use these six explicit mode flags:

```sh
--structural-family --hollow-shell-family --stepped-shell-family \
--underside-pin-family --cut-ceiling-family --top-hollow-stud-family
```

Run `scripts/migrate_rust_catalog.py` with explicit `--catalog`, `--solid-root`
and new `--output`. The initial geometry-only prototype used the first six-entry
cohort without `--rust-check` or `--preview`; it remains non-admission evidence.
The first runtime cohort used those six repeated `--part` IDs,
`--rust-check --preview --limit 6`. After both positives passed, the full scan
used `--scan-structural-families --scan-workers 4`, no part/Rust/preview options.
Proof workers retain **2 GiB / 120 s**, at most four concurrent, with response
plus confirmed clean exit mandatory. The second runtime cohort used only
`--part 103c --rust-check --preview --limit 1`.

Hash-only scan resume (`--inventory-only`, otherwise identical config) rechecked
all 19,447 closures, 30,105 source hashes and 2,636 receipts without new proof
workers. Each runtime cohort's `--limit 0` resume rechecked staged asset,
physics and preview hashes with zero conversions. Both replays passed.

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_CUT_SCAN="$DATA/outputs/rust-catalog-v2/cut-ceiling-scan-001" \
RUST_CATALOG_TOP_HOLLOW_SCAN="$DATA/outputs/rust-catalog-v2/top-hollow-scan-001" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog_top_hollow.py tests/test_rust_catalog_worker.py
```

Verify each staged cohort separately with `RUST_CATALOG_STAGING=<cohort>` and
`tests/test_rust_catalog.py::test_actual_staged_part_receipts_if_requested`.
Independent final evidence reconciliation is reproduced with
`PYTHONPATH=src VENV/python DATA/outputs/rust-catalog-v2/audit-top-hollow.py`.
No canonical pointer switch, source asset replacement, main push or deployment
is performed by this helper; coordinator handles independent validation and
publication.
