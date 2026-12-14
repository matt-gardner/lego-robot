# Protruding underside stud4: source-only checkpoint

This retains the **initial source-only checkpoint**. Counts and no-Rust
statements below refer to that checkpoint only. Subsequent independently run
actual Rust 0.4 cohort/full-scan evidence and current aggregate coverage are in
[rust-catalog-protruding-release.md](rust-catalog-protruding-release.md).

**Prototype only: no new actual Rust import, drop or full-catalog scan.**
The distinct **`--protruding-tube-family`** opt-in requires
`--structural-family --hollow-shell-family`. Other source modes retain their
separate flags. Defaults and existing endpoint guards remain unchanged.
The 11 previously isolated cuboid-head closures are **coarse candidates**, not
11 proved or admitted parts. The catalog-wide baseline remains the retained
1,480 proofs / 63 families and 68 explicitly Rust-checked / 75 attempted IDs.
Geometry-only evidence below does not add a checked ID or inherited pass.

## Actual source, full extent and material contract

`19729p00` references actual `s/19729s01.dat`. The latter has a shell spanning
source Y=0..30, an inverted box5 cavity spanning Y=4..30, and a positive,
hash-pinned **stud4** at Y=4 with axial scale **-7.25**. Its actual local
Y=-4 end therefore lies at **source Y=33**, **1.2 mm below the shell base**.
The pinned source contains a real 16-facet annular end, outer/inner radii
**8 / 6 LDU**, not a filled disc or ideal circle.

The new role **`protruding_underside_tube`** records its actual pose, full
length/end, cavity-ceiling attachment and below-shell extent. It retains the
same source-covered shell/roof, source identity/appearance/colours/licenses,
known primitive hashes, independent closed material reference and disjoint
convex annular sectors. Nothing is truncated or stretched to the shell base.
The bore remains open below the source roof, including in the protruding
region. Wrong attachment, direction, footprint, shear, overlap, modified
primitive/ring/end face and unsupported source geometry reject.

`outer_bounds_m` explicitly remains the **shell** extent; separate
`source_material_bounds_m` covers the **entire material**, including the tube.
Actual body bounds are `[-0.006,-0.006,-0.0132] .. [0.006,0.006,0]` m, not a
body ending at -0.012 m. Placement uses all actual collision vertices, not a
shell-base substitute. A fake-loader arithmetic-only test verifies the existing
4 mm-gap placement would use body Z=**0.0142 m** above a -0.003 m tabletop.
That test deliberately stops before any actual Rust import or dynamics.

All existing **1e-16 m²** exact source-face, **110 µm** sampled geometry,
closure, footprint/disjointness and worker/resource limits remain unchanged.
Nominal uniform ABS 1050 kg/m³, friction 0.5 and zero-thickness print remain
explicit **unmeasured assumptions**, not new material flags or calibration.
Runtime stays pinned to 0.4; no native annulus/0.5/MuJoCo dynamics fallback.

## Failed candidates, falsifier and narrow producer fix

The initial source-only 21-cell representation failed unchanged X/Y boundary
checks by **1.6 mm**, even though many material probes passed and section area
differences were near 1e-14 m². Two bounded exact axial subdivisions, 37 and 69
cells, also failed. They are retained, **not admitted** or overwritten:

* `DATA/outputs/rust-catalog-v2/protruding-tube-construction-diagnostics.json`
* `DATA/outputs/rust-catalog-v2/retained-protruding-failed-variants-001.json`

Here `DATA=/mnt/dockyard/lego-robot-data`. The latter includes complete failed
cells and source graph; its reproducer verifies each failed geometry/inertia
report exactly against the original JSON.

**Falsifier stated first:** true missing/extra material or wrong source extent
rules out a seam-only explanation. Near-zero area is not boundary equivalence.
The falsifier was hit: the original floating-point producer created an actual
finite-coordinate **1.0842021724855044e-18 m gap** between its cavity ceiling
`-0.001599999999999999` and tube attachment `-0.0016`. It was not waived as
harmless, repaired downstream, or hidden by a boundary threshold change.

Original decimal source arithmetic independently gives:

```text
-(30 - 26) * 0.0004 == -4 * 0.0004 == -1/625 metres
```

Only after detecting an actual new protruding-source path, the producer now
parses **original reference/face/profile decimal tokens** into exact rationals,
composes the affine/source-feature coordinates exactly, then converts each SI
coordinate to float **once**. It does not reconstruct rationals from rounded
floats, call `limit_denominator`, snap, round, jitter or change an epsilon.
Known primitive integer radii/end levels retain their hash-pinned source
meaning. Exact cavity-plane and feature-origin expressions must be equal
**before** float conversion: even a deliberately non-equivalent decimal offset
that would disappear in float, `4.000000000000000000001`, is rejected rather
than snapped onto Y=4.

The independent shell reference and radial surface tessellation are not copied
from collision cells. The source-covered shell and known positive component
remain separately defended; only their coordinate producer is made faithful
to the same exact raw-source expressions. Existing nonprotruding recipes stay
on their old float producer even with the new flag requested. No global
validator/section/tooling code changes were made.

With that producer fix, actual `19729p00` retains **21 cells**, exact shared
ceiling/attachment `-0.0016`, actual end `-0.0132`, and passes all unchanged
three-axis geometry and independent material/bore/end probes. Maximum sampled
boundary errors are approximately **4.83e-13 m** (X/Y) and **4.80e-13 m** (Z).
Nominal integrated mass is **0.975069 g**; independent CAD verifies mass, COM and
full tensor. This is source/geometry evidence only, not a runtime qualification.

## Independent controls and regression scope

An independent CAD fixture explicitly enumerates five shell slabs and 16 full
annular prisms plus its own closed tube surface. Its polygon uses the actual
source's enumerated 16 facets, not an ideal circle. Actual-source cells pass
against that CAD reference, and CAD cells pass against the source reference;
material/winding witnesses agree. Independent polygonal area/second moments
and signed outer-box minus cavity plus full tube integration verify nominal
mass, COM and full tensor.

Defect controls reject missing/shortened-to-shell/overlong/shifted tube,
filled/capped bore, whole filled hull, changed primitive/end-ring/ring identity,
wrong direction/attachment/shear/tilt/footprint, overlap, extra rib and a
non-equivalent tiny decimal offset. Mirror/translation preserve source origin,
appearance, mass/COM and full tensor transformation. Missing geometry is not
rescued by probes or an area-only check.

All **1,480** prior proved entries are regression-replayed with this mode off
and on: exact prior grouping keys are preserved and nonprotruding cells remain
numerically identical between modes. All **1,156** previous exact structural
rejection reasons remain unchanged with the new mode **off**. This only replays
prior controls, not a new full-catalog inventory/proof scan. Seven diverse
nonprotruding representatives additionally match the retained `f19af7b`
converter's collision cells and independent-reference triangles exactly.

Geometry-only bounded CLI output:
`DATA/outputs/rust-catalog-v2/protruding-tube-prototype-001`. It attempts actual
positive `19729p00` and negative controls `2431p00`, `3068bp01`, `10353`,
`11203p01`: **one geometry-only pass / four rejections**, five clean worker
exits. It uses no `--rust-check`, preview or full-scan option. Previous runtime
and failure artifacts remain unchanged.

## Reproduction and next gate

Use the isolated environment documented in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md), and a new output directory
for any changed converter/driver/configuration hash. Source-only checks:

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_TOP_HOLLOW_SCAN="$DATA/outputs/rust-catalog-v2/top-hollow-scan-001" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog_protruding.py tests/test_rust_catalog_worker.py
```

A future separately authorized bounded actual 0.4 import/drop would still need
to verify source identity, actual full bounds/placement, mass/COM/full tensor,
bore/end/support and existing 4 mm-gap/3 s/drop/preview budgets. **No such import
or full scan is authorized/performed by this checkpoint.** Coordinator reviews
this producer fix and source-only evidence first. Through-roof/rib and raw
convex/material scopes remain deferred; no canonical pointer, shared checkout,
engine, training, main push or service was changed.
