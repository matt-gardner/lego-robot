# Exact stepped-shell pilot (retained evidence)

For the separately source-proved positive underside-pin contract and its new
scan/runtime evidence, see [rust-catalog-pins.md](rust-catalog-pins.md).
The original stepped proof and every prior receipt remain unchanged.

Separate opt-in:
`--structural-family --hollow-shell-family --stepped-shell-family`.
The old stud-required and plain hollow-shell geometry contracts still reject
features they cannot represent. No tolerance, source origin, canonical pointer,
engine, training or shared-checkout file was changed to obtain these results.

## Measured structural and runtime coverage

Verified scan: `DATA/outputs/rust-catalog-v2/stepped-shell-scan-002/structural-scan.json`,
where `DATA=/mnt/dockyard/lego-robot-data`.

| Population / outcome | Count |
| --- | ---: |
| Full catalog IDs | 24,985 |
| Source-only closures examined | 19,447 |
| Actual successfully indexed dependency files | 30,105 |
| Bounded grammar-candidate proof attempts | 2,259 |
| Proved source-only entries / source-frame geometry families | **732 / 44** |
| Added proofs / families over plain hollow-shell scan | **438 / 7** |
| Exact structural rejections | 1,527 |
| Outside grammar or appearance contracts | 17,186 |
| Missing dependency closures | 2 |
| Confirmed clean worker exits with a response | **2,259 / 2,259** |
| Worker lifecycle/budget failures in verified scan 002 | **0** |

All **294** previous hollow-shell proofs and their material-geometry keys were
re-proved unchanged. The scan records **zero Rust imports and zero physics
passes**. Family keys describe material geometry in the retained source frame,
not manufacturer design IDs or arbitrary rigid-motion equivalence; 1 pm key
rounding is for grouping only and is not an admission tolerance.

After proof/grouping, two bounded cohorts were actually converted and checked:

| Source-only representative | Actual grooved source geometry | Cells | Nominal mass |
| --- | --- | ---: | ---: |
| `3070bp00` | 1 x 1, no radial components | 9 | 0.1712256 g |
| `3069bp01` | 1 x 2, no radial components | 9 | 0.3190656 g |
| `26603p01` | 2 x 3, two hollow tubes | 41 | 0.8758702 g |
| `87079p01` | 2 x 4, three hollow tubes | 57 | 1.1542725 g |
| `69729p00` | 2 x 6, five hollow tubes | 89 | 1.7110771 g |
| `10202p00` | 6 x 6, 25 hollow tubes | 409 | 4.9136831 g |
| `4974` | 8 x 16, 105 hollow tubes | 1,689 | 17.1327471 g |

All **seven** pass unchanged sampled three-axis material/void geometry, labelled
groove/shoulder/cavity/bore probes, actual Rust **0.4.0** SI mass/COM/full tensor
import and one upright **4 mm-gap, 3 s** tabletop drop. Terminal support error is
approximately **5 µm**; separately recorded transient solver penetration is
approximately **0.1202 mm**. The `4974` collision preview is explicitly skipped
by the unchanged 500-cell CPU-preview budget, **not** by geometry or physics.

The first cohort is `stepped-shell-release-001` (six positives). The second,
`stepped-shell-release-002`, adds the remaining 2 x 6 representative and retains
five actual source rejections: `2431p00`, `3068bp00`, `10132`, `10353`, and
`11203p01`. No Rust checks run after those geometry/contract rejections.

Measured union with retained v2 releases 005–009 and hollow-shell release 001:
**49 distinct checked source-only IDs / 55 end-to-end attempted IDs**. Each of
the **44 / 44** proved source-frame geometry families has at least one checked
representative. This is **not whole-family or whole-catalog qualification**:
**683 / 732** structurally proved entries remain untested end-to-end, and
**19,398 / 19,447** source-only entries remain unadmitted by these cohorts.
Untested print/alias members never inherit a physics pass from a representative.
The six currently unadmitted conversion rejections are `10132`, `10353`,
`11203p01`, `2431p00`, `3001d03`, and `3068bp00`.

`3070bp00`'s old plain-shell rejection remains unchanged in its old release.
The new pass uses an independently proved **different nine-cell stepped
representation**, not a wider tolerance or a rewritten old receipt.

## Defended geometric construction

1. Read the actual root/source closure with every affine occurrence. Match its
   catalog root hash and preserve all dependency hashes, reference transforms,
   face colours, authors, licenses, decoration and original source identity.
2. Try the old plain hollow-shell proof first. Already-supported material keeps
   its existing geometry key. Only the explicit new flag permits a stepped
   fallback; category names and alias/base IDs are never material permission.
3. Require exactly two actual **positive, hash-pinned `box4.dat` wall instances**
   whose composed geometry is axis-aligned and vertical. Their Z intervals must
   be adjacent without overlap/gap. Their XY centres must agree and the lower
   footprint must be strictly inset on **both** axes. Arbitrary fitted bounds,
   slopes, offset layers and extra levels remain outside this first contract.
4. Keep exactly one actual inverted, pinned `box5.dat` cavity. It must open at
   the same base, lie strictly inside the lower footprint, and close above the
   groove shoulder. BFC inversion is not universal CSG subtraction.
5. Independently construct the closed stepped-shell boundary: both layers'
   outer walls, inner cavity walls, base ring, **explicit underside shoulder
   ring**, roof and cavity ceiling. Every expanded residual source triangle
   must cover these faces with the unchanged **1e-16 m²** symmetric-difference
   bound. Unexplained faces are never called paint. Closed component edges
   must still have two incident faces.
6. Independently construct disjoint wall slabs per layer plus roof and only
   already-recognized positive faceted studs/tubes. Preserve existing source
   facet/profile hashes, axes, shear/circularity, contained footprints,
   disjoint-volume and tube-termination checks. No analytic/native annulus,
   whole-part hull, filled groove or filled bore is substituted.
7. Use layer-aware source-semantic membership and explicit labelled
   `groove_inset_air` **below** the shoulder and `shoulder_wall_material`
   **above** it. Apply the unchanged **110 µm** boundary threshold plus material,
   void and hole-topology checks, then actual Rust validation separately.

The real `3070bs01`/`3069bs01` sources step from source Y=0..7 to Y=7..8,
with a **1 LDU = 0.4 mm** inward step. The larger `10202p00` expands its actual
`6881s01` stepped shell plus a 5 x 5 tube array. None of these source dimensions
is guessed from the word "tile" or a display bounding box.

Controls include an independently enumerated nine-slab CAD fixture and analytic
volume/mass, filling just the groove, moving just the shoulder height, filling
one actual tube bore, layer gaps, shifted centres, missing insets, touching
cavity walls, source reflection/translation, shear, missing source patches,
added ribs, changed primitive identity and missing explicit flags. All proposed
simplifications or unsupported cases fail without changing tolerances.

### Retained limits

* Actual modern `3068bs01` uses **inverted box4 inner walls**, a cut disc/ndis
  ceiling and a tube attachment opening—not this pinned-box5 cavity convention.
  It is not silently relabelled box5 or filled across missing attachment faces.
* Actual `2431s01` has **stud3 underside pins**. They remain expanded, unrecognized
  nonplanar material, not erased to make the shell fit. A positive-pin contract
  needs its own source-material/attachment/void proof.
* Motor `10132`, horse `10353`, inverted tile `11203p01`, arbitrary ribs, stickers
  and TEXMAP appearances remain rejected/outside their respective contracts.
* Uniform nominal ABS **1050 kg/m³** and scalar friction **0.5** remain explicit,
  unmeasured assumptions. Polyhedral mass/COM/inertia are integrated over disjoint
  cells; print/colour has zero thickness/mass. Original source/material identity
  remains attached even where transparent/glass/old plastic is not calibrated.

These checks are not complete physical, grasp, clutch, impact, mixed-pile,
electrical, optical or hardware qualification. Geometry kinds remain box and
convex_hull in the existing SI part-v1 contract. Physics's separate 0.5 analytic
annular interface is not adopted; sixteen faceted source sectors stay sectors,
with no inferred analytic annulus or 0.5 snapshot/runtime upgrade.

## Worker-lifecycle correction and retained failure evidence

The first stepped scan (`stepped-shell-scan-001`) is retained, including all
three worker-budget failures and raw responses. One previously proved part,
`3005pwm`, had already written a complete successful six-cell proof response,
but its multiprocessing child did **not** complete the exit/join lifecycle
within 120 seconds. Direct read-only evaluation took approximately 0.0105 s;
this was not evidence that its geometry was intrinsically expensive. Two other
completed rejection responses also remained behind timeouts. The old hollow
scan's `87079pxe` response likewise contained a computed rejection before its
worker deadline. **None was promoted from response alone**, and no old receipt
or raw file was rewritten.

The precise internal CPython race/deadlock was not isolated. The observed
failure layer was post-response worker lifecycle under concurrent thread-driven
multiprocessing. The driver now uses independent **subprocess exec** and requires
both a response and a confirmed clean exit. Requests, responses and exit evidence
are retained for lifecycle/resource failures; stale files are archived rather
than destroyed. Mocked completed-response-plus-timeout/nonzero-exit tests require
failure, and a real 40-worker parallel-exec regression verifies clean exits and
checkpointed geometry rejections.

A **new immutable scan 002** re-executed every candidate under the same four-worker,
**2 GiB / 120 s per-worker** limits. All 2,259 workers exited cleanly and every
previous proof/key survived. This verifies the replacement transport on this
population, not a promise that future workers can never fail. No deadline or
memory limit was relaxed and no result file was treated as successful on its own.

## Reproduction

Use the isolated numerical environment and pinned Rust 0.4 wheel described in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md). Always choose a **new output
folder** for changed converter/driver/dependency/configuration hashes. Earlier
pilot commands require their matching converter commits, not rewritten configs.

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/stepped-shell-scan-002" \
  --structural-family --hollow-shell-family --stepped-shell-family \
  --scan-structural-families --scan-workers 4
```

Rerun the same scan with `--inventory-only` to revalidate every source closure,
source-file hash and stored receipt without new proof processes.

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/stepped-shell-release-001" \
  --part 3070bp00 --part 3069bp01 --part 26603p01 --part 87079p01 --part 10202p00 --part 4974 \
  --limit 6 --structural-family --hollow-shell-family --stepped-shell-family --rust-check --preview

PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/stepped-shell-release-002" \
  --part 69729p00 --part 2431p00 --part 3068bp00 --part 10132 --part 10353 --part 11203p01 \
  --limit 6 --structural-family --hollow-shell-family --stepped-shell-family --rust-check --preview
```

`--limit 0` with the same conversion configuration verifies all staged hashes
and processes zero new parts, retaining unsupported receipts.

Focused verification, including both successful and failed-scan provenance,
confirmed worker exits and all seven new real Rust 0.4 checks:

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_STRUCTURAL_SCAN="$DATA/outputs/rust-catalog-v2/structural-scan-001" \
RUST_CATALOG_HOLLOW_SCAN="$DATA/outputs/rust-catalog-v2/hollow-shell-scan-001" \
RUST_CATALOG_STEPPED_SCAN="$DATA/outputs/rust-catalog-v2/stepped-shell-scan-002" \
RUST_CATALOG_STEPPED_FAILED_SCAN="$DATA/outputs/rust-catalog-v2/stepped-shell-scan-001" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog_stepped.py tests/test_rust_catalog_worker.py tests/test_rust_catalog_hollow.py
```

Verify each staged cohort separately with `RUST_CATALOG_STAGING=<cohort>` and
`tests/test_rust_catalog.py::test_actual_staged_part_receipts_if_requested`.
No dashboard/server activation or canonical publication is performed: these
staged CLI outputs and hash-bound receipts are the intended runtime surface.
