# Source-proved open-wall cavities with attachment-cut ceilings

This retains the cut-ceiling milestone. The subsequent distinct blind hollow
TOP-stud opt-in and latest measured aggregate coverage are documented in
[rust-catalog-top-hollow.md](rust-catalog-top-hollow.md). No prior rejection or
configuration is rewritten by that separate extension.

This distinct **`--cut-ceiling-family`** opt-in requires
`--structural-family --hollow-shell-family`. Grooves and solid underside pins
still require their own explicit flags. Defaults and earlier box5 proofs are
unchanged. This is not a box4-to-box5 relabel, arbitrary CSG, gap filling, or
analytic-annular promotion. All actual runtime checks remain pinned to **Rust
legophys 0.4.0**, with box/convex-hull source-facet collision geometry.

## Exact source and material contract

The actual `s/3068bs01.dat` closure has two positive `box4.dat` stepped outer
wall layers, one **inverted box4** open-ended inner wall, and a positive hollow
`stud4.dat` attached at source Y=4. Unlike box5, box4 contains **no ceiling face**.
The real ceiling consists of explicit large quads and radius-8 `4-4ndis`
background plus a radius-6 `4-4disc` over the hollow bore. The annulus between
radii 6 and 8 has no exterior ceiling face: tube material continues into roof
material at that interface.

The new branch separately records actual hash-pinned box4 identity, affine pose,
BFC inversion and observed open ends. It requires zero inverted box5 cavities,
exactly one axis-aligned positive-extent inverted box4 cavity, and at least one
known positive cavity-ceiling attachment. With a real box5, the old uncut
source-face contract remains in force even when the new flag is requested.
Unknown transforms, mixed/ambiguous cavities and unsupported attachments reject.

Two intentionally different boundaries are used:

* **SOURCE coverage:** cavity-ceiling rectangle minus the actual attachment's
  material footprint. A hollow tube subtracts the source-faceted **outer polygon
  minus inner polygon**, not a filled outer disc. A solid underside pin subtracts
  its solid footprint. Every remaining face, including the bore ceiling, must
  actually exist in source. No source ceiling is fabricated.
* **Closed MATERIAL reference:** the defended shell and closed positive known
  components still describe the material union for winding, distance, mass and
  independent collision validation. Their shared attachment interfaces are
  bookkeeping, not invented source exterior faces. Tube bores remain void below
  the explicit source ceiling; roof material above it remains solid.

The independently measured source cavity rectangle is 0.00016384 m²; the real
annular attachment is about 1.37156547584e-5 m². Comparing to an uncut rectangle
therefore fails. Comparing to the correctly cut source boundary has mismatch
about 1.3e-21 m², below the **unchanged 1e-16 m²** limit. Missing bore discs,
missing background, larger gaps and extra annular faces reject. Existing
attachment/footprint/disjoint-volume, closed-component edge incidence, **110 µm**
sampled material/void/topology and resource checks are not relaxed.

## Full inventory, bounded proof and actual runtime results

Here `DATA=/mnt/dockyard/lego-robot-data`. Immutable experiment directory:
`DATA/outputs/rust-catalog-v2/cut-ceiling-scan-001`.

| Population / outcome | Count |
| --- | ---: |
| Catalog / source-only IDs | 24,985 / 19,447 |
| Actual dependency files hashed | 30,105 |
| Bounded grammar-candidate proof attempts | 2,635 |
| Proved entries / source-frame geometry families | **1,471 / 60** |
| Added exact proofs / families over pin scan | **246 / 1** |
| Exact structural rejections | 1,164 |
| Outside grammar or appearance contracts | 16,810 |
| Missing-reference closures | 2 |
| Confirmed clean exits plus worker responses | **2,635 / 2,635** |

All **1,225** previous proofs and material-geometry keys are preserved. The
read-only coarse count of **626** open-wall candidate closures was not a support
claim: only 376 additional candidates entered exact proof and **246** passed.
All new proofs form **one**, not 246, distinct source-frame material family,
key `3e72012718bb25956ebc47f96e39c3697e359782cf696019ad7fbeca80bb7a2b`.
The scan itself claims **zero Rust imports or physics passes**.

After proof/grouping, bounded `cut-ceiling-release-001` attempts:

| ID | Result |
| --- | --- |
| `3068bp00` | **Pass**, 25 cells; geometry/probes, actual Rust 0.4 import and upright drop |
| `3068bp01` | Reject exact source-face coverage; no print/family inheritance |
| `2431p00` | Retained exact printed-source discrepancy |
| `10132`, `10353` | Reject unsupported nonrectangular body convention |
| `11203p01` | Reject unsupported inverted/stepped arrangement |

The positive's nominal mass is **0.597468 g**. Actual `World.from_catalog_part`
SI mass, COM and full inertia tensor agree with the manifest. The upright
**4 mm-gap, 3 s, dt=0.002 s** tabletop check is finite and settled; terminal
support error is about **5 µm**, while transient peak penetration is separately
recorded at **0.1202 mm**. The rolling last-second path criterion remains
0.1 mm. Its CPU preview passes the existing budget. This is not comprehensive
physics, grasp, clutch, impact, mixed-pile or hardware qualification.

Recomputed receipt union across retained v2 runtime cohorts: **65 checked /
71 attempted source-only IDs**, **60/60** families with a checked representative,
and **1,406/1,471 proved entries still untested end-to-end**. No other member
inherits a physics pass. Of all source-only entries, **19,382 remain unadmitted**
and **19,376 have not been attempted end-to-end**. Currently unadmitted attempted
IDs are `10132`, `10353`, `11203p01`, `2431p00`, `3001d03`, `3068bp01`.

The old `3068bp00` rejection remains unchanged in its old pin cohort; a separate
opt-in proof and new release now pass it. `2431p00` still has its measured
3.19722008041676e-10 m² discrepancy, above the same 1e-16 m² bound; it is not
asserted to be a manufacturing defect. Every prior failure and artifact remains
historical, including old 0.3 dynamics and worker-lifecycle experiments.

Source triangles/face colours, actual reference graphs and transforms,
authors/licenses/dependency hashes, decoration and original source origin in SI
Z-up are retained. Uniform nominal ABS **1050 kg/m³**, friction **0.5** and
zero-thickness print remain explicit **unmeasured assumptions**, not glass,
old-plastic or hardware calibration. Moments use exact disjoint-cell polyhedral
integration. The separate analytic-annular 0.5 qualification is not adopted.

## Reproduction and scoped checks

Use the isolated environment and pinned 0.4 wheel documented in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md). Always use a new output
folder after converter/driver/dependency/configuration changes.

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/cut-ceiling-scan-001" \
  --structural-family --hollow-shell-family --stepped-shell-family \
  --underside-pin-family --cut-ceiling-family \
  --scan-structural-families --scan-workers 4
```

Proof workers remain direct exec, maximum four concurrent, **2 GiB / 120 s**
each, response plus confirmed clean exit mandatory. Adding `--inventory-only`
with identical configuration revalidates every source hash, closure and receipt
without new proof workers. This replay passed.

For the six-entry runtime cohort, use the same five mode flags, output
`cut-ceiling-release-001`, `--rust-check --preview --limit 6` and repeat `--part`
for the six IDs above. Replay with `--limit 0` verified all staged asset,
physics and preview hashes with zero conversions.

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_CUT_SCAN="$DATA/outputs/rust-catalog-v2/cut-ceiling-scan-001" \
RUST_CATALOG_PIN_SCAN="$DATA/outputs/rust-catalog-v2/underside-pin-scan-001" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog_cut_ceiling.py tests/test_rust_catalog_worker.py
```

Controls include independent CAD boundaries, exact bore-ceiling requirements,
uncut/filled-disc mistakes, missing/filled/moved tube material, source defects,
wrong transforms/hash/BFC, mirror+translation/inertia and old box5 key stability.
Optional scan tests check all 2,635 worker receipts, all old keys and the exact
added-family population. Staged hashes are checked separately using
`RUST_CATALOG_STAGING=<cohort>` and
`tests/test_rust_catalog.py::test_actual_staged_part_receipts_if_requested`.

No engine/training/canonical/source-asset changes, canonical pointer switch,
hardware operation, service deployment or dashboard activation is performed.
Broader ribs, nonrectangular/inverted bodies, stickers/TEXMAP and unproved
source closures remain outside this contract.
