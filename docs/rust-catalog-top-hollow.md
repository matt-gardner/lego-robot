# Hollow top-stud2: bounded source-contract prototype

**Checkpoint only: no new full-catalog scan or actual Rust admission yet.**
The separate `--top-hollow-stud-family` opt-in requires
`--structural-family --hollow-shell-family`. Grooves, solid underside pins and
open-wall cut ceilings retain their separate flags. Defaults and prior geometry
keys remain unchanged. Runtime remains pinned to legophys 0.4.0; no engine,
canonical/source asset, service, MuJoCo dynamics or hardware changes.

## Distinct source/material role

Recognize the actual positive, hash-pinned **`stud2.dat`**, not a description or
part family. Record **`role: top_hollow_stud`**, `attachment_surface: outer_roof`,
actual composed basis/origin and source-faceted outer/inner radii **6 / 4 LDU**,
local Y **[-4, 0]**. Its actual annular open-end ring lies at **Y=-4**; its
attachment at **Y=0** is open in source. The pinned cylinder and `4-4ring2.dat`
dependencies are required. No faceted polygon becomes an analytic circle.

This first narrow contract accepts only a **blind top bore over a real solid
roof**. Existing exact plain/stepped shell face coverage must still prove the
entire source roof, including the bore floor and annular join background, with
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
uniform ABS 1050 kg/m³, friction 0.5 and zero-thickness print remain unmeasured
assumptions. Source appearance/colours, authors/licenses, hashes, graph,
transforms and original origin/SI Z-up frame are retained.

## Prototype evidence, not catalog-wide support

Read-only inventory found **1,426** source-only closures containing actual
stud2, of which **163** are coarse positive one-box5, nonsticker/non-TEXMAP
candidates. Neither number is support, exact proof or physics coverage.

Actual source controls:

| ID | Actual closure | Prototype result |
| --- | --- | --- |
| `134`, `3794` | Actual source aliases to `3794a` | Source, geometry and probes pass; 22 cells, one hollow top stud + one solid underside pin |
| `23893` | Actual alias to `87580`, which references `3068b` + stud2 | Source, geometry and probes pass; 41 cells, one hollow top stud + one underside tube with separate cut ceiling |
| `2431p00`, `3068bp01` | Unproved printed boundaries | Remain rejected; no print/family inheritance |
| `10353` | Nonrectangular horse source | Remains rejected |
| `19729p00` | Protruding underside tube | Remains rejected; that separate scope is explicitly deferred |

Geometry-only bounded CLI artifact:
`DATA/outputs/rust-catalog-v2/top-hollow-prototype-001`, where
`DATA=/mnt/dockyard/lego-robot-data`. Its six entries are `134`, `23893`,
`2431p00`, `3068bp01`, `10353`, `19729p00`: **two geometry-only passes / four
rejections**, six clean direct-exec worker exits. No `--rust-check` or
`--scan-structural-families` was used, and no new actual Rust pass is claimed.
The old runtime-cohort union remains a historical 65 checked / 71 attempted;
new geometry-only attempts must not be silently counted as checked parts.

Regression-only replay of **all 1,471 previous proved entries**, with this mode
**off and on**, preserves every prior exact material key. All **117** previous
exact face-coverage rejections remain rejected with the new mode on. This
replays prior controls, not a new full-catalog scan or new proof population.

Independent CAD tests enumerate a rectangular shell and 16 hollow top sectors,
verify material/air/floor semantics, closure, analytic polygonal mass and COM,
and reject missing/moved/filled/capped stud, missing floor and filled cavity.
Actual-source mutations cover missing roof/bore floor, filled opening, wrong
attachment/direction/footprint, shear/noncircularity, negative BFC, zero radial
size, duplicate overlap, changed primitive/ring hash and added rib. Mirrors,
translation, exact tensor transformation, colour/provenance and source-driven
non-unit dimensions are checked separately.

## Reproduction

Use the isolated environment documented in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md). Always choose a new output
for changed code/configuration hashes. Focused source/worker checks:

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_CUT_SCAN="$DATA/outputs/rust-catalog-v2/cut-ceiling-scan-001" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog_top_hollow.py tests/test_rust_catalog_worker.py
```

The optional prior-scan test only replays the old proved/rejected controls.
Do not start a new full-catalog scan until the coordinator reviews this
checkpoint. Proposed later bounded 0.4 cohort: positive `134` and `23893` (two
explicit source-frame material geometries), plus `2431p00`, `3068bp01`, `10353`,
`19729p00` negative controls. The latter is not permission to implement
protruding tubes. No other print/alias inherits a future representative pass.
