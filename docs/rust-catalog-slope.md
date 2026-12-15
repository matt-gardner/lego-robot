# Source-proved hollow slope prisms

## Scope and acceptance

The explicit `--hollow-prism-family` path proposes a **piecewise planar hollow
prism plus source-faceted supports clipped to its real ceiling**. The first
recipes are the 3040b 2 x 1 solid-support body (eight disjoint compact cells)
and the 3039 2 x 2 annular-support body (24 disjoint compact cells), with the
3037 2 x 4 repetition holdout (58 cells, three actual annular supports), followed
by 3038 2 x 3 (41 cells, two annular supports) and 3040a 2 x 1 (seven cells,
**actually no centre support**), not a generic slope/filename admission rule. The cavity and bore are not filled; supports
retain the original 16 facets and reach their actual open ends. The annular
support is intersected with both real ceiling planes, including the bore cap;
source chord/non-disc ceiling patches are covered, never replaced by a disc.
No material/density/friction identification is inferred from source geometry.
Existing nominal uniform ABS 1050 kg/m³ and scalar friction 0.5 remain explicitly
unmeasured assumptions. Flexible, rubber, metal, electrical, assembled and
actual-thickness sticker metadata are rejected, not silently mapped to ABS.

`rust_catalog_prism.py` supplies reusable exact convex extrusion, plane
clipping, convex difference, disjoint cavity/support partition, and planar
source coverage. Inputs must be original decimal strings, integers or
Fractions, never rationalized floats. A source affine chain is evaluated
exactly before one conversion to SI Z-up coordinates. Rational disjoint 2-D
bounds avoid needless polygon clipping; a bounded geometry-only cache never
rounds coordinates or changes coverage acceptance. Subdecimal positive overlap
and gap controls remain exact. The original 120 s / 2048 MiB budgets stay fixed;
first-producer print timeouts and their raw workers are retained, not rewritten.
Arbitrary BFC inversion is not a Boolean operator. Every descendant, including line-only children, is
pinned; unknown/shadowed descendants and unproved root line geometry fail closed.

Acceptance requires all of:

* Every raw source triangle explains material boundary or an explicitly named,
  actually cancelled material attachment interface. Every external boundary
  region is source-covered. **Plane and coverage predicates are exact, with no
  near-zero-area waiver.** Hash pins alone do not prove material geometry.
* An independent closed reference starts from the original source facets,
  removing only actual stud/support attachment footprints. Exact oriented edge
  incidence splits T-junctions without welding or rounding.
* Exact signed-boundary volume equals the disjoint-cell volume. Independent
  source COM/full tensor agrees with the candidate's hull integration.
* All three bounded section axes compare exact oriented material/void boundary
  identity; 43 samples maximum per axis, the existing interval selection and
  0.2 µm minimum reference interval. No axis or real decimal gap is ignored.
* Explicit CAD loft tests independently enumerate source facets and the real
  piecewise roof; independent material/air witnesses check cavities, walls,
  support extents, slope, stud and exterior air.

## Why a new section arithmetic path is necessary

The existing float section validator is **unchanged**. On the faithful 3040b
partition it produces phantom internal seams when GEOS unions separately
intersected inclined cells: microscopic area differences can become a large
boundary Hausdorff distance or a hole-count mismatch. Its failed diagnostic is
retained in each new manifest as `retained_legacy_float_union_diagnostic`.
It is not edited into a pass or used as an area-only exception.

The new rational validator fixes the producing arithmetic: oriented collinear
section-edge intervals are exactly cancelled **before any float union**.
Complete source and candidate boundary signatures must be identical; this is
stricter than the old 110 µm boundary threshold and retains topology. A real
decimal gap of 1e-40 LDU is rejected. Existing old modes/keys/quarantines and
historical source/native/producer hashes are not rewritten.

## Bounded staging

From an isolated checkout/environment with the original catalog native 0.4
binary (`a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`),
run the existing bounded subprocess driver, for example:

```bash
PYTHONPATH=src .venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog /mnt/dockyard/lego-robot-data/lego-canonical/pieces/catalog.json \
  --solid-root /mnt/dockyard/lego-robot/outputs/solid_catalog_sample_v5 \
  --output /mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/slope-source-core-001 \
  --hollow-prism-family --part 3040b --limit 1
```

A separate new output with `--rust-check --preview` performs the existing
bounded native import, full-bounds placement, mass/COM/full-tensor import and
upright tabletop drop, plus the <=500-cell preview. Never adopt native 0.5
implicitly. Source proof, sampled geometry, actual import/drop and other family
members' runtime certification remain distinct. A tabletop drop provides no
force, grasp, clutch, hardware or general admission claim.

A full catalog scan is deliberately not wired into this initial prism path.
Only after representative source and actual-body checks should a justified,
bounded source-closure cohort be expanded. The 3039 controls additionally test
filled/narrowed/enlarged bores, missing wall sectors and bore-ceiling material,
truncated ends, decimal attachment gaps, and all annular descendants' BFC/hash
contracts. 3037 is checked independently as the repetition holdout: all 792
source triangles, original full bounds, independent CAD/signed-source COM/full
tensor and material/air witnesses at all three supports. Removing one entire
support must fail even when the overall envelope remains unchanged. 3038
checks two separately source-proved annular supports and retains the subpart's
CC BY 2.0/4.0 credits. 3040a explicitly checks that a 3040b support cannot be
borrowed into its genuinely open cavity. Its directly drawn edge lines require
a fully pinned root, including root-hash mutation rejection. Aliases never
inherit runtime qualification. Hash-pinned descendant BFC inversion is respected as winding,
not as a general Boolean/material operation; unproved root inversion is rejected.

## Independent parent qualification

The parent qualified source checkpoint `072a912` in an independent checkout.
All 68 focused prism/slope/annular/repeated/extended/cohort/worker controls passed
without skips. Fresh bounded original-Rust-0.4 native checks passed for all seven
selected roots: 3040b, 3039, 3037, 3038, 3040a, 3037ps4 and 3039p04. Each received
its own import, mass/COM/full-tensor check, full-bounds placement, upright 4 mm /
3 s tabletop drop and preview. Fresh geometry, material, inertial and appearance
fields exactly match the corresponding helper checkpoints. No aliases inherit
these passes.

The five base bodies already have canonical XML; the source path does not use it.
They are actual body gains but do not increase the source-only count. Recomputing
individual historical receipts gives 69 checked / 75 attempted source-only IDs;
the two disjoint, individually checked prints raise that union to **71 / 77**.
The original structural registry remains 1491 proofs / 64 families, not a new
full scan or an implied admission of all slope prints.

The parent rehashed 30,105 source dependencies, checked 2,636 clean worker exits,
and retained 262 recorded runtime artifacts across 19 historical cohorts, plus
21 prior pinned files. All previous catalog functions except explicit opt-in
dispatch remain source-identical. An earlier parent run at first-source `0437d18`
had 340 passing tests and two failures caused by swapped completed/failed stepped
scan fixture paths. Both exact failed tests passed after correcting only parent
environment selection; the original failed run is retained. These distinct runs
are not described as one cumulative full-suite pass.

Evidence under `DATA/outputs/rust-catalog-v2/`:

- `parent-validation-slope005-runtime001/`: seven fresh runtime checks and previews.
- `parent-validation-slope005-retention001.json`: historical retention checks.
- `parent-validation-slope005-evidence001/validation.json`: independent checkpoint
  hash audit, mass/tensor comparison and recomputed per-ID coverage union.

The first-producer print cohort and its 120 s timeouts remain separate historical
evidence; optimization does not rewrite those failures. These qualifications do
not establish grasp, clutch, arbitrary-pile, force or hardware reliability.

No service activation is involved: these are versioned staged artifacts and
opt-in offline CLI source only. No canonical source, pointer, active engine,
renderer, training or material policy is changed.
