# Stud-required structural-family pilot (retained evidence)

For the separately enabled optional-component hollow-shell extension and its
new source-only proofs/checks, see [rust-catalog-hollow.md](rust-catalog-hollow.md).
The stud-required pilot below is retained historical evidence; its immutable
configuration requires the matching converter commit.

## Result and honest coverage

The complete source-only closure inventory is
`DATA/outputs/rust-catalog-v2/structural-scan-001/structural-scan.json`, where
`DATA=/mnt/dockyard/lego-robot-data`:

| Population | Entries |
| --- | ---: |
| Full catalog | 24,985 |
| Source-only dependency closures examined | 19,447 |
| Successfully indexed source files, including dependencies | 30,105 |
| Proved restricted shell/stud/tube structure | **287** |
| Distinct proved source-frame material-geometry family keys | **33** |
| Failed exact structural proof | 658 |
| Outside the restricted grammar/appearance contracts | 18,500 |
| Closures with an actual missing dependency | 2 |

**287 structural proofs are not 287 geometry/Rust qualifications.** The scan
explicitly records zero Rust imports and zero physics checks. Family keys group
proved material geometry in the retained source frame, with coordinates rounded
to 1 pm **for grouping only**. They are not inferred LEGO design IDs, do not
prove arbitrary rotation/translation equivalence, and never merge source or
appearance identities. The scan lists every source-only entry, reason, closure
hash, proved family membership, source-file hash and structural receipt.

After the scan completed, six explicit representatives were converted, sampled
on three axes, probed for material/void, actually imported into Rust 0.4.0, and
dropped upright from 4 mm for 3 seconds. All six pass. New immutable
`DATA/outputs/rust-catalog-v2/release-005` also reruns the previous eight checked
parts, retaining the sticker rejection: **14 checked / 15 attempted source-only
IDs**, spanning **9** of the scan's **33** source-frame geometry families.
Nothing is inherited as a physical pass from a family member.

A second bounded cohort, immutable **`DATA/outputs/rust-catalog-v2/release-006`**,
checks six representatives from six **previously untested** family keys, all
passing. A third bounded cohort, immutable **`v2/release-007`** (not historical
`v1/release-007`), adds six larger, previously untested physical families. All
six pass, including the 853-cell 8 x 8 plate and 1,037-cell 10 x 20 brick.

A fourth bounded cohort, immutable **`v2/release-008`**, adds six more distinct
families: old Mursten bricks without underside tubes, 2 x 6 brick/plate sizes,
and a 907-cell partially studded 6 x 12 plate. All six pass.

A fifth bounded cohort, immutable **`v2/release-009`**, adds the last six
unrepresented source-frame geometry families, including a 1,231-cell partially
studded plate and distinct Braille stud positions. All six pass.

The measured union of **v2 releases 005–009** is now **38 distinct checked
source-only IDs**: every one of the **33 / 33** proved source-frame geometry
families has **at least one checked representative**. This is **not** whole-family
or whole-catalog qualification. There remain **249 / 287** structurally proved
entries without end-to-end checks. Of all 19,447 source-only entries, **19,409**
are not admitted by these releases (one retained sticker rejection and 19,408
not attempted end-to-end). Family membership does not turn any untested member
into a physics-qualified part.

| New representative | Actual source structure | Convex cells | Nominal mass |
| --- | --- | ---: | ---: |
| `3003p01` | 2 x 2 brick, four studs, one hollow tube | 25 | 1.43794 g |
| `3067ap08` | 1 x 6 brick, six studs, open cavity without tubes | 11 | 2.24214 g |
| `302226` | 2 x 2 plate, four studs, one hollow tube | 25 | 0.726454 g |
| `3005pt2` | 1 x 1 printed brick, includes raw non-manifold print edges | 6 | 0.481210 g |
| `u8002a` | Older 2 x 2 brick source, no underside tube | 9 | 1.32273 g |
| `6180p01` | Partially studded 4 x 6 plate, 12 studs and 15 hollow tubes | 257 | 3.69450 g |

Release 006 broadens dimensions and stud layouts instead of checking more
prints of already represented geometry:

| New representative | Actual source structure | Convex cells | Nominal mass |
| --- | --- | ---: | ---: |
| `3002p11` | 2 x 3 brick, six studs, two hollow tubes | 43 | 2.04248 g |
| `302101` | 2 x 3 plate, six studs, two hollow tubes | 43 | 1.06680 g |
| `3066p01` | 1 x 4 brick, four studs, no underside tubes | 9 | 1.53777 g |
| `772p01` | Tall 1 x 2 x 2 brick, two studs, no underside tubes | 7 | 1.50432 g |
| `60235p01` | Braille 2 x 4 brick, three sparse studs, three hollow tubes | 56 | 2.49890 g |
| `6179p01` | 4 x 4 plate, four studs on one edge, nine hollow tubes | 153 | 2.37306 g |

Release 007 checks larger dimensions and cell populations:

| New representative | Actual expanded source structure | Convex cells | Nominal mass |
| --- | --- | ---: | ---: |
| `303223` | 4 x 6 plate, 24 studs, 15 hollow tubes | 269 | 4.05001 g |
| `383201` | 2 x 10 plate, 20 studs, nine hollow tubes | 169 | 3.44919 g |
| `4243824` | 4 x 4 plate, 16 studs, nine hollow tubes | 165 | 2.72857 g |
| `42534` | Actual 41539 source: 8 x 8 plate, 64 studs, 49 hollow tubes | 853 | 10.5773 g |
| `700` | Actual 700b source: 10 x 20 brick, 200 studs, 52 hollow tubes | 1,037 | 39.7853 g |
| `92538` | 2 x 10 brick, 20 studs, nine hollow tubes | 169 | 6.27428 g |

`42534` is identified by its source as the transparent counterpart of `41539`.
Its original alias/source identity is retained, not merged into the opaque
part. The **nominal ABS** mass above is explicitly not calibrated transparent
plastic composition or measured mass. Likewise, old `700b` material is not
claimed to be measured ABS. Collision previews for `42534` and `700` are
explicitly skipped by the unchanged 500-cell CPU-preview budget; their actual
source/material/void checks and Rust imports/drops were performed. No missing
preview is presented as an inspected rendering.

Release 008 preserves old-source underside differences rather than inventing
modern tubes, and exercises a larger asymmetric stud layout:

| New representative | Actual expanded source structure | Convex cells | Nominal mass |
| --- | --- | ---: | ---: |
| `4181142` | 2 x 6 brick, 12 studs, five hollow tubes | 97 | 3.85611 g |
| `379501` | 2 x 6 plate, 12 studs, five hollow tubes | 97 | 2.08782 g |
| `u8001a` | Mursten 1 x 2 brick, two studs, no underside tubes | 7 | 0.833396 g |
| `u8003a` | Mursten 2 x 3 brick, six studs, no underside tubes | 11 | 1.81206 g |
| `u8004a` | Mursten 2 x 4 brick, eight studs, no underside tubes | 13 | 2.30139 g |
| `6178p01` | 6 x 12 plate, 22 studs on three edges, 55 hollow tubes | 907 | 10.4175 g |

Old Mursten plastic composition is not claimed to be measured ABS. `6178p01`
keeps its actual sparse stud positions and original printed appearance; its
collision preview is explicitly skipped above the unchanged 500-cell budget,
not its geometry/Rust validation.

Release 009 checks the final six unrepresented source-frame families:

| New representative | Actual expanded source structure | Convex cells | Nominal mass |
| --- | --- | ---: | ---: |
| `6205p01` | 6 x 16 plate, 26 studs on three edges, 75 hollow tubes | 1,231 | 13.7493 g |
| `88646p03` | 3 x 4 plate, four studs in centre, six hollow tubes | 105 | 1.83085 g |
| `60189p01` | Braille DOTS-1 brick, one stud, three hollow tubes | 54 | 2.43964 g |
| `60237p01` | Braille DOTS-34 brick, two studs, three hollow tubes | 55 | 2.46927 g |
| `65551p01` | Braille DOTS-3 brick, one stud, three hollow tubes | 54 | 2.43964 g |
| `65552p01` | Braille DOTS-2 brick, one stud, three hollow tubes | 54 | 2.43964 g |

The three single-stud Braille entries have equal cell counts and equal total
mass but **different stud positions and source-frame COMs**. A dedicated
regression requires three distinct geometry keys and COMs; shape counts are
not geometry identity. The 1,231-cell `6205p01` preview is explicitly skipped
by the same CPU-preview budget; its material/void and actual Rust checks ran.

Each settles with approximately 5 µm terminal tabletop overlap; the separately
recorded transient solver penetration is approximately 0.1202 mm. Their actual
Rust body names, masses, COMs, tensors and bounds are queried, not inferred from
successful JSON parsing. Identical default tabletop support tolerances are not
an assertion that their geometries or inertias are identical.

These are **sampled geometry plus one low-energy upright drop**, not full
physics, grasp, clutch, impact, mixed-pile or hardware qualification. Historical
v1 releases 004/005/007 and v2 releases 001–004 remain untouched, including the
old Rust 0.3 `3001` failure and the actual-thickness sticker rejection. No
canonical pointer, dashboard, engine, training or shared-checkout file changes.

## Restricted structural contract, not arbitrary CSG

The original `--source-primitive-material` pinned-pilot mode remains available.
The new **explicit `--structural-family` opt-in** removes the per-print/root-ID
whitelist, not the physical proof:

1. Read the actual root file and full dependency graph. Its root SHA-256 must
   match the source catalog. Preserve every reference occurrence and affine
   transform; do not infer geometry from `base_part_id`, decoration or alias ID.
2. Recognize only the known hash-pinned positive `stud.dat`/`stud4.dat` recipes
   and their faceted radial dependencies. Reject negative radial components,
   shears, noncircular scaling or changed known primitive identities. Never
   promote sixteen faceted sectors to a native analytic annulus.
3. Require exactly one actual inverted, pinned `box5.dat` cavity. This is a
   narrow primitive grammar, **not** treating all BFC inversion as subtraction.
   Expand all other source geometry, including all printed face patches.
4. Prove that the residual source surfaces cover precisely an axis-aligned
   rectangular shell minus its open underside cavity. Unexplained/nonplanar
   surfaces or symmetric difference above 1e-16 m² fail. Stud/tube footprints
   must lie inside their attachment faces; positive components must have
   disjoint volumes, and tubes must terminate at the open underside.
5. Close only these proved positive primitive attachments. Every resulting
   material-component edge must have two incident faces. Raw source soups are
   diagnosed separately and are never assumed to be closed material references.
6. Build independent shell slabs, positive polygonal stud prisms and explicit
   cavity-preserving tube sectors. Then separately apply the unchanged sampled
   geometry validator (110 µm boundary limit, material/void and hole topology),
   labelled probes, actual Rust mass/COM/tensor import and the bounded drop.

Nominal uniform ABS density **1050 kg/m³** and scalar friction **0.5** remain
explicit unmeasured assumptions. Disjoint convex-cell moments are integrated
analytically; there is no claim of measured plastic composition or mass,
including for older parts. Print/colour has zero thickness and mass. Original
appearance triangles, face colours, licenses, authors, full dependency hashes,
reference graph, and decoration/base metadata remain attached to each distinct
part manifest. Original origins and SI Z-up transforms are retained.

Sticker appearances require a separate physical-layer contract; they cannot
borrow the zero-thickness print rule. In particular, `3001d03` really extends
0.1 mm beyond the brick shell in its source. Its previous geometric rejection
is preserved, and structural-family mode explicitly excludes the sticker
contract. TEXMAP appearances remain unsupported until texture/UV identity can
be preserved; they are not silently reduced to untextured triangles.

## Why other closures were not admitted

The exact scan reason counts are retained in the JSON report:

| Reason | Entries |
| --- | ---: |
| No recognized positive standard stud | 11,789 |
| Sticker physical-layer contract not supported | 4,819 |
| Not exactly one inverted box5 cavity | 1,775 |
| Unexplained/nonplanar residual shell surfaces | 536 |
| TEXMAP appearance contract not supported | 95 |
| Cavity is not the supported open underside | 92 |
| Residual source faces do not cover the proposed shell | 28 |
| Above 20,000 residual-triangle budget | 19 |
| Above 512 radial-component budget | 3 |
| Sheared/noncircular radial primitive | 2 |
| Missing dependency closure | 2 |

The missing references are `6177973fc01.dat` for `93606dyf` and
`6177973hc01.dat` for `93606dyg`. "Unsupported" means outside this deliberately
restricted decoder, not a finding that a part is impossible to convert.

## Reproduction and bounded continuation

Use the isolated numerical environment and pinned Rust 0.4 wheel documented in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md). Always choose a **new
output directory** if converter/driver/dependency/configuration hashes change.

The full structural scan uses cached actual dependency closures, then at most
four independent CPU proof processes, each with a 120 s wall / 2 GiB virtual
address-space limit. It does not use cloud, hardware, another engine or agents:

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/structural-scan-001" \
  --structural-family --scan-structural-families --scan-workers 4
```

The scan checks **all** source-only closures, independent of the end-to-end
`--limit`. Per-candidate structural successes and failures are checkpointed and
hash-bound to the observed closure. The initial all-closure report and periodic
checkpoints never report unfinished proofs as successes. Rerun the same command
with `--inventory-only` to revalidate all source hashes and existing structural
receipts without making new structural attempts. All source hashes are checked
again before scan completion.

The combined bounded geometry/Rust cohort was generated with:

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/release-005" \
  --part 302021 --part 3024p01 --part 3005pt0 --part 3005pt1 \
  --part 3024p02 --part 3024p03 --part 3001p01 --part 3001p02 --part 3001d03 \
  --part 3003p01 --part 3067ap08 --part 302226 --part 3005pt2 \
  --part u8002a --part 6180p01 --limit 15 --structural-family --rust-check --preview
```

The six-part release 006 uses the same decoder/runtime configuration, a new
output, and explicit distinct-family IDs (no prior receipt was copied):

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/release-006" \
  --part 3002p11 --part 302101 --part 3066p01 --part 772p01 \
  --part 60235p01 --part 6179p01 --limit 6 --structural-family --rust-check --preview
```

The larger six-part cohort uses the same immutable decoder configuration:

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/release-007" \
  --part 42534 --part 700 --part 92538 --part 383201 --part 4243824 --part 303223 \
  --limit 6 --structural-family --rust-check --preview
```

Release 008 keeps the same configuration and selects six new family keys:

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/release-008" \
  --part 4181142 --part 379501 --part u8001a --part u8003a --part u8004a --part 6178p01 \
  --limit 6 --structural-family --rust-check --preview
```

The final six unrepresented family keys were checked in release 009:

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/release-009" \
  --part 6205p01 --part 88646p03 --part 60189p01 --part 60237p01 --part 65551p01 --part 65552p01 \
  --limit 6 --structural-family --rust-check --preview
```

`--limit 0` with the same conversion configuration revalidates staged hashes and
processes zero new parts. Source/appearance family membership is not permission
to copy another member's import/drop result. Prefer six explicitly selected
representatives per continuation, preserving unsupported receipts and geometry
failures rather than changing tolerances or simplifying away cavities.

Full scoped verification, including all indexed source hashes, scan receipts,
staged geometry/physics/preview hashes and real Rust 0.4 checks:

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_STRUCTURAL_SCAN="$DATA/outputs/rust-catalog-v2/structural-scan-001" \
RUST_CATALOG_STAGING="$DATA/outputs/rust-catalog-v2/release-009" \
RUST_CATALOG_V1_REFERENCE="$DATA/outputs/rust-catalog-v1/release-007" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog.py tests/test_rust_catalog_source.py \
  tests/test_compact_solid_collision.py tests/test_review_geometry.py
```

No service activation is required: the CLI-generated staged assets and verified
receipts are the intended runtime surface. Canonical publication is deliberately
not performed. The next physical-coverage step is a separately justified,
explicit opt-in hollow-shell grammar with optional stud/tube components:
the existing scan has 1,314 such additional grammar candidates, **not admitted
parts**. Exact shell coverage, source closure, material/void and unchanged
limits must reject nonrectangular, grooved, ribbed or ambiguous shapes. Checking
individual remaining cosmetic members is an alternative, not a basis for
inheriting physics passes. No blind root-ID or alias expansion.
