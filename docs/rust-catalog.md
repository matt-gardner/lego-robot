# Rust catalog staging v1 (retained historical evidence)

For the current source-proved positive underside-pin contract and Rust 0.4
evidence, see [rust-catalog-pins.md](rust-catalog-pins.md). The retained exact
stepped-shell pilot is in [rust-catalog-stepped.md](rust-catalog-stepped.md). The retained plain
hollow-shell pilot is in [rust-catalog-hollow.md](rust-catalog-hollow.md). The retained stud-required
pilot and full original source-only closure inventory are in
[rust-catalog-structural.md](rust-catalog-structural.md).
The retained pinned pilot is documented in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md). V2 does not rewrite or
aggregate the immutable v1 releases or their failures. The v1 commands and
runtime below describe historical reproduction, not the current v2 runtime.

This is a **staged migration**, not a canonical catalog replacement. Rust is the
dynamics engine. MJCF is decoded as historical geometry/inertial data only; the
converter and its Rust checks never call `mj_step`.

## Focused source-reference correction (release 007)

**Current combined staged evidence: `DATA/outputs/rust-catalog-v1/release-007/`.**
Releases 004 and 005 remain immutable historical records. Release 007 repeats
exactly the existing 48-part cohort under a new pinned configuration; it is not
a new blind catalog expansion. No canonical asset or pointer was changed.

The new **opt-in** `--source-primitive-material` reference applies only to the
pinned source identities for **3001 and 3020**. All other parts retain the prior
raw-surface check and quarantine decisions. It does not relax the 110 um
boundary threshold, ignore tiny holes, use converted output as the reference,
or establish a general LDraw solid/annulus decoder.

### Root cause, independently measured

For **each** of the original 3001 and 3020 visual meshes:

* Exactly **224 unmatched source triangle edges** occur: **128** on the eight
  stud attachment loops and **96** on the three tubes' inner/outer attachment
  loops. The positive primitives are uncapped at their shell attachments while
  the shell planes are uncut. These are rendering surfaces, not a closed volume
  boundary suitable for arbitrary-direction winding sections.
* At a labelled tube-wall material point, raw source X/Z sections say material
  but Y says air. Independent solid-angle winding is noninteger: approximately
  **1.02517** for 3001 and **0.93118** for 3020, rather than one. The tube bore
  remains air in all three raw sections. Thus changing a tolerance cannot fix
  the reference ambiguity.
* A source-derived rectangular shell has **zero planar symmetric-difference
  error** against every residual source face. The reference closes eight
  positive stud primitives and three **annular**, not solid-cylinder, tube
  primitives at their proven planar attachments. It uses the actual hashed
  source 16-facet radial profile and composed affine transforms, not fitted
  circles and not the candidate collision cells.
* The resulting independent closed reference has **zero unmatched or
  nonmanifold edges**, exact 0/1 winding at all nine labelled material/air
  probes, and matching X/Y/Z material membership. All source root, relevant
  primitive, cap and 3001 subpart hashes are guarded. Changed/unknown source
  identities, shears, feature counts, attachments, or shell coverage fail.

The reference is a positive-component union with an explicit box-difference
shell; it preserves tube bores and the open underside. Added internal
attachment caps close the positive components for material classification;
they do not add solid disks across the bores. This narrow semantic contract
is not silently inferred for unrelated primitives or other catalog parts.

Evidence and the source-Y section diagram are under
`DATA/outputs/rust-catalog-v1/reference-diagnosis-v1/`, including
`boundary-incidence.json` and `source-y-sections.png`.

### Measured before/after, with physics kept separate

The **same 61 collision cells** per part pass the independent closed-reference
three-axis geometry comparison at about **5e-13 m** sampled boundary error;
there are no sampled hole/empty/material/reference failures. Both assets retain
`validation.raw_surface_comparison.status: "failed"`, while the explicit
`material_reference` and `material_probes` identify why the new source-semantic
reference is admissible. Coverage additionally names `material_reference` and
`raw_surface_comparison`; old rows/receipts are not rewritten.

* **3020:** geometry and imported mass/COM/inertia pass; the unchanged pinned
  Rust 0.3 engine's 3 s, 4 mm-gap upright drop settles, with roughly -5 um
  terminal tabletop gap. It is newly `staged_checked` for this scoped trial.
* **3001:** geometry and imported mass/COM/inertia pass, **but the Rust 0.3
  dynamics check fails badly**: approximately 0.223 m lateral displacement,
  0.075 m path motion in the last second, and -0.159 mm terminal support gap.
  The engine reports a peak solver-depth value around **0.569 m**; that proxy
  is not asserted to be actual geometric penetration. The failure reproducer
  was sent to the physics worker. It remains **`rust_check_failed`**, not a
  qualified part. Do not substitute the special native-3001 benchmark or
  silently upgrade the wheel to turn this into a pass.

Combined release-007 outcomes: **48 / 5,538** XML candidates attempted;
**15 staged checked, 27 geometry failures, 2 Rust drop failures, 4 ambiguous
source rejections**. The other **5,490 XML candidates remain pending**. The
full denominator remains **24,985**, including **19,447 source-only entries**
unsupported by this v1 XML path. No new direct-source-only migration is claimed.

Standalone regressions construct the shell/studs/annuli independently of
candidate cells, admit a sound independently assembled compound, reject a
filled central bore without changing external bounds, and reject a 1 mm
subpart translation. Actual-source regressions reproduce the raw disagreement
and corrected occupancy for both pinned parts. The comprehensive scoped run is:

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_STAGING="$DATA/outputs/rust-catalog-v1/release-007" \
  PYTHONPATH=src /workspace/lego-catalog-venv/bin/python -m pytest -q \
  tests/test_rust_catalog.py tests/test_compact_solid_collision.py tests/test_review_geometry.py
```

Forty tests pass with the real source, staged hashes and pinned Rust extension.
The two new actual-source regressions are explicitly skipped without
`RUST_CATALOG_SOURCE`; synthetic controls still run. Broader layered-regression
collection remains blocked by missing optional `cv2`, not reported as passing.

For this commit, resume **007** with the same configuration, including
`--source-primitive-material`; use `--limit 0` for verification only. Continuing
004/005 requires the baseline converter commit `4ed0c5c`, not this changed
configuration. Extending the semantic recipe to other parts requires new
source-specific evidence first, not a broader name-based exception.

## Measured population and release

Source: `DATA/lego-canonical/pieces/catalog.json`, SHA-256
`3f2afd68954a26c3871ec51617efb36f450a6a255d72dd589c8ccef4bf67ae6c`.
Here `DATA=/mnt/dockyard/lego-robot-data`. The memory's older
`DATA/data/lego_catalog` path is not the catalog mounted in this container.

| Population | Count / denominator | Meaning |
| --- | ---: | --- |
| Unique source catalog IDs | 24,985 / 24,985 | Duplicate IDs rejected |
| Historical `imported` | 19,443 / 24,985 | Source import, **not** converted Rust assets |
| Historical `verified` | 4,763 / 24,985 | Historical MuJoCo qualification, not Rust qualification |
| Historical `unavailable` | 779 / 24,985 | 775 have XML; four do not |
| Declared and present canonical XML | 5,538 / 24,985 | All historical `compound_triangle_prisms` |
| Source-only entries | 19,447 / 24,985 | No canonical XML declared; unsupported by this decoder |
| Existing usable decomposed-solid candidates | 6 / 24,985 | Available sample XML **and** successful historical receipt; not yet admitted |
| XML entries eligible for bounded reconstruction attempts | 5,538 / 24,985 | Eligibility is not geometric support or a successful rebuild |

Baseline staged output: **`DATA/outputs/rust-catalog-v1/release-004/`** (see
release 007 above for the focused source-reference update).
No canonical asset, manifest, label, or pointer was changed. `prototype/`,
`release-001/` and `release-002/`, and `release-003/` are retained experiments, not qualified replacements.

Release 004 attempted **24 / 5,538 XML candidates**, with:

* **13 / 24** passing sampled geometry, actual Rust mass/COM/inertia import,
  and the specified low-energy upright drop/settlement check.
* **8 / 24** failing material/void geometry checks, retained in quarantine.
* **1 / 24** importing correctly but not settling within three seconds (`2705`).
* **2 / 24** rejected during source section reconstruction (`3700`, `584`).
* **5,514 / 5,538** XML candidates still pending, not silently counted as success.
* **19,449 / 24,985** currently marked unsupported: 19,447 without a canonical
  XML plus the two explicit reconstruction rejections.

Each of the 24,985 coverage rows retains historical status, current
representation, candidate eligibility, migration status and reason. Source
reconstruction, geometry faithfulness, Rust import and physical check statuses
are separate fields. A staged check is **not** complete physical qualification.

### Representative checked assets

All paths below are relative to the release. Each part has `part.json`,
`rust-check.json` and a CPU collision-surface `preview.png` under `parts/<ID>/`.

| Part | Geometry | Explicit collision representation |
| --- | --- | --- |
| `18654` | Technic Beam 1, through bore | 48 convex cells, open bore; **not native annulus** |
| `3024` | Plate 1 x 1 | 1 exact box + 5 convex cells, hollow underside |
| `3044a` | Slope 45 2 x 1 double, hollow bottom | 2 exact boxes + 4 convex cells |
| `3062b` | Round brick 1 x 1 with hollow stud | 64 cavity-preserving convex cells |
| `3068b` | Tile 2 x 2 with groove | 1 exact box + 40 convex cells |
| `3069a`, `3069b`, `3070a`, `3070b` | Tiles, with/without groove | Exact boxes and explicit convex cells |
| `5091`, `5092` | Left/right 45-degree cut tiles | 284 / 270 convex cells, labelled section reconstruction |
| `6881a`, `6934` | Large tiles | Exact boxes and explicit convex cells |

The 13 checked parts contain **10 exact boxes + 751 convex cells = 761 shapes**.
The converter promotes only an eight-corner axis-aligned convex cell that is
actually a box, after removing redundant hull points. It does not fit a bounding
box to an arbitrary solid. Curved LDraw polygons remain polygons; no native
cylinder is inferred from open cylinder surfaces or faceted rings.

The through bore and hollow-stud samples have inspectable above/below views.
A whole-part convex hull replacing either would fail the material/void tests.

### Quarantine matters

The historical sample's `converted-exact`/`converted-approximate` labels are
preserved as historical evidence, **not** promoted to new validation results.

* `3020`: transverse Y sampled material/boundary disagreement, up to 1.6 mm,
  despite historical source-Z section success.
* `3039`: source-Z sampled boundary error about 110.72 micrometres, above the
  configured 110 micrometre threshold. Do not widen a threshold to hide this.
* `32523`: extra tiny holes at a sampled Z section; even near-zero area error
  does not make the topology mismatch disappear.
* `4070`: transverse cavity/material mismatch and boundary failures.
* `2412a`, `3048a`, `6541`, `u7019`: material/boundary and/or hole mismatches.
* `3700`, `584`: source sections have ambiguous open boundaries; reconstruction
  fails instead of guessing that a hole is material.
* `2705`: geometry and import succeed, finite terminal support exists, but the
  rolling motion criterion does not settle within the three-second trial.

These are disagreements against the recorded source-section reference, not a
claim that every discrepancy is a proven manufacturing error. Source winding,
internal surfaces and numerical section reconstruction still need investigation.
No interrupted CoACD trial is presented as completed; no new CoACD output is used.

## Per-part geometry and provenance contract

`schema: "rust-catalog-part-v1"`, `schema_version: 1`:

* Units are explicitly `{length: "m", mass: "kg", inertia: "kg*m^2"}`.
* Body frame is right-handed, Z-up. The original LDraw origin is retained, not
  re-centred. `metres_per_ldu = 0.0004`, with rotation
  `[[1,0,0],[0,0,1],[0,-1,0]]`; source +Y becomes body -Z.
* `inertial` stores `mass_kg`, `center_of_mass_m`,
  `principal_axes_wxyz`, `diagonal_kg_m2` and an explicit approximation model.
  The historical mass/COM/bounding-box inertia are retained. They are **not
  measured**, and are not recomputed from nominal density or cell overlaps.
* `material` stores nominal `density_kg_m3`, scalar `friction` and `measured:false`.
* Each shape has `pose:{xyz:[x,y,z],quat:[w,x,y,z]}` relative to the retained part
  frame. `convex_hull` uses local `vertices_m`; `box` uses local
  `half_extents_m`. Unknown geometric fields fail, so ignored bore metadata
  cannot silently turn a hollow shape into a solid.
* Physics's coordinated loader additionally supports cylinder geometry with
  `radius_m`, `half_length_m`, local +Z axis. This converter currently emits
  only defensible boxes and decomposed convex cells, not analytic cylinders.
* `annular_tube` is not emitted or mapped to a solid cylinder. The existing
  special native-3001 benchmark does **not** establish arbitrary tube support.

`provenance` preserves canonical XML hash, candidate XML/receipt hashes (when
reusing old solids), source dependency SHA-256 hashes, authors and license
comments, and the complete dependency **reference graph**. Each source reference
retains parent/child, source line, source colour, local LDU translation, affine
3x3 matrix (including mirrors/scales), and BFC `INVERTNEXT`. Shared dependencies
are hashed once, but every reference edge is retained; compose graph paths to
recover repeated instances. BFC inversion is not universally treated as CSG
subtraction. No source transform or license is inferred from a display mesh.

New section reconstructions record the source-module hash, slice/layer/solid
budgets and section receipt. Existing decomposed solids are separately labelled.
Every part has an explicit `validation.geometry`; `validation.rust_dynamics`
remains `not_run` in the immutable asset. Later actual physics evidence is
separately hash-bound in **`rust-check.json`** and the per-part receipt. This avoids
changing the geometry identity when adding an experiment.

## Validation and Rust integration

The independent validator samples all three body axes, intersects the original
canonical visual triangles using source winding, unions each convex cell's
cross-section, and compares material added/missing, boundaries, hole counts and
empty/material mismatches. Sampling uses only interior planes, never source
vertex levels. Reference intervals at or below 0.2 micrometres are explicitly
recorded as excluded because the reused source-section welder resolves 0.1
micrometres. Forty-three planes per axis are an upper bound, not a complete
3-D topology/Hausdorff proof. Geometry admission requires no sampled topology,
empty/material or ambiguous-reference failure and <=110 micrometre boundary
error. Tests deliberately fill an annular bore while retaining the external
bounds and verify rejection.

Rust uses **`World.from_catalog_part(json_text, xyz=..., wxyz=...)`**, not the old
`World(solids)` homogeneous benchmark. The check queries actual imported SI
mass/COM/full rotated inertia and compares them with the manifest, then drops
upright from a 4 mm lowest-point gap above the benchmark's -3 mm tabletop.
Placement uses actual lower bounds, never half-height. A 3 s run at 2 ms checks
finite poses, <=0.1 mm terminal support error, and a one-second rolling
cumulative motion budget of 0.1 mm (both path/envelope results are recorded).

Release 004 uses the physics peer's final generic-loader build:

* Wheel: `DATA/outputs/physics-catalog-loader-linux/final/legophys-0.3.0-cp312-cp312-manylinux_2_35_aarch64.whl`
* Wheel SHA-256: `51fff8827189cdcdd1c3a1d3853207e15a28769fc437a86ac2f8fbd389a864e3`
* Native module SHA-256: `19e861a543e9af1b54109202479cd46ca82668992bc9ef1090d5f5094d0ae833`
* Engine source: coordinated physics commit `338f17b90c1ae1fdf55cac2bc1e9438bbb0b6556`.

This wheel was installed only in the independent catalog venv, without editing
physics source or shared environments. Source/provenance manifests must remain
pinned by the consumer; Rust snapshots do not retain all source attribution.
The 13 successful checks have about 5 micrometres terminal tabletop overlap.
Transient peak solver penetration is recorded separately (roughly 0.1202 mm
for these 4 mm-gap drops), not reported as terminal penetration. No clutch,
high-energy impact, hardware-equivalence or robot-grasp qualification is claimed.

## Reproduction and bounded continuation

Use an independent checkout and venv, not the shared project environment:

```sh
uv venv /workspace/lego-catalog-venv --python python3
uv pip install --python /workspace/lego-catalog-venv/bin/python \
  numpy==2.2.6 scipy==1.18.1 shapely==2.2.0 mujoco==3.17.0 \
  pytest==9.2.0 matplotlib==3.11.2
# Install the pinned final physics wheel above; do not silently substitute 0.2.
uv pip install --python /workspace/lego-catalog-venv/bin/python --no-deps \
  "$DATA/outputs/physics-catalog-loader-linux/final/legophys-0.3.0-cp312-cp312-manylinux_2_35_aarch64.whl"
```

Run from the checkout with `PYTHONPATH=src`. The original release-004 invocation
used `--reconstruct --limit 24 --rust-check --preview` and 24 repeated `--part`
arguments: `18654 2412a 2705 3020 3024 3039 3044a 3048a 3062b 3068b 3069a
3069b 3070a 3070b 32523 3700 4070 5091 5092 584 6541 6881a 6934 u7019`.

Using the baseline `4ed0c5c` converter, a continuation would process at most six
**previously unattempted** XML candidates (the current reference-fix checkout
requires a new configuration/release as described above):

```sh
PYTHONPATH=src /workspace/lego-catalog-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v1/release-004" \
  --reconstruct --limit 6 --rust-check --preview
```

Prefer explicit `--part` IDs when choosing the next representative cohort;
without them, candidates are considered in canonical board order. The six old
successful sample candidates reuse their provenanced cells, others reconstruct
source sections. A non-XML source entry is explicitly unsupported by this v1
path, not silently excluded. `--inventory-only` or `--limit 0` performs no new
conversions; successful/failed receipts are resumed without rerunning physics.

Each conversion is a spawned, single-part child limited to **2 GiB virtual
address space, 120 s wall time, 10,000 cells and 1,000 layers** by default.
Numerical libraries use one thread in this command. Timeouts/crashes/errors
become explicit unsupported receipts. Each completed part is checkpointed;
a final full coverage manifest is rebuilt from the inventory and receipts.
An output-local nonblocking lock prevents duplicate drivers. Atomic JSON has
0644 permissions. Previews are skipped with a reason above 500 cells.

Configuration pins converter/driver/section-source hashes, scientific library
versions, catalog hashes and optional Rust binary hash. Changed configuration
requires a **new release directory**, never mutating a prior part's identity.
Resume verifies every referenced asset/physics/preview hash. Dependency versions
matter: numerical geometry differences were observed between exploratory NumPy
versions, so the prototype's results must not be mixed with pinned release 004.
The original catalog hash is rechecked after conversion; each source XML hash
is checked before/after conversion. The repository's `catalog_read_lock` is used
(it is a compatibility no-op at the baseline commit, so hashes remain essential).

Tests, including the actual installed Rust loader and staged receipt hashes:

```sh
RUST_CATALOG_STAGING="$DATA/outputs/rust-catalog-v1/release-004" \
  PYTHONPATH=src /workspace/lego-catalog-venv/bin/python \
  -m pytest -q tests/test_rust_catalog.py
```

Without the real staged-data environment variable, only the staged-data test is
skipped; without the coordinated Rust extension, its actual import/drop test is
also explicitly skipped, never presented as a physics pass.
