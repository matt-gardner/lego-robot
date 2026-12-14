# Source-proved positive underside pins

This is retained pin-milestone evidence. For the subsequent distinct open-box4
cut-ceiling opt-in and current aggregate counts, see
[rust-catalog-cut-ceiling.md](rust-catalog-cut-ceiling.md). Its new release does
not rewrite any pin-cohort rejection or imply support under the pin-only flags.

This is a separate **`--underside-pin-family`** opt-in, requiring
`--structural-family --hollow-shell-family`. Grooves additionally require their
separate `--stepped-shell-family` opt-in. Original defaults and all prior
geometry proofs remain unchanged. Current experiments use the pinned **Rust
0.4.0** environment, not the separately published analytic-annular 0.5 runtime.

## Measured closure and runtime coverage

Full scan: `DATA/outputs/rust-catalog-v2/underside-pin-scan-001/structural-scan.json`,
where `DATA=/mnt/dockyard/lego-robot-data`.

| Population / outcome | Count |
| --- | ---: |
| Full catalog IDs | 24,985 |
| Source-only closures examined | 19,447 |
| Actual successfully indexed dependency files | 30,105 |
| Bounded grammar-candidate proof attempts | 2,259 |
| Proved source-only entries / source-frame geometry families | **1,225 / 59** |
| Added exact proofs / families over stepped scan 002 | **493 / 15** |
| Exact structural rejections | 1,034 |
| Outside grammar or appearance contracts | 17,186 |
| Missing dependency closures | 2 |
| Confirmed clean worker exits with a response | **2,259 / 2,259** |

All **732** previous proofs and their material-geometry keys were re-proved
unchanged. The scan records **zero Rust imports and zero physics passes**.
The earlier read-only occurrence count—775 candidate closures containing
positive `stud3.dat`—was not a support claim. Category/description/base-part
names never authorize geometry. Family keys describe exact proved source-frame
material geometry with 1 pm rounding **for grouping only**, not a manufacturing
part ID or an admission tolerance.

After proof/grouping, three bounded actual-import cohorts were staged under
`underside-pin-release-001`, `002`, and `003`:

| Checked source-only representative | Physical source geometry | Cells | Pins | Nominal mass |
| --- | --- | ---: | ---: | ---: |
| `3004p01` | 1 x 2 brick | 8 | 1 | 0.899231 g |
| `3622p01` | 1 x 3 brick | 10 | 2 | 1.31725 g |
| `3010p02` | 1 x 4 brick | 12 | 3 | 1.73527 g |
| `3009p01` | 1 x 6 brick | 16 | 5 | 2.57131 g |
| `3008p01` | 1 x 8 brick | 20 | 7 | 3.40736 g |
| `3023bp00` | 1 x 2 plate | 8 | 1 | 0.399279 g |
| `101` | Actual source alias to 1 x 3 plate `3623` | 10 | 2 | 0.592600 g |
| `3710p01` | 1 x 4 plate | 12 | 3 | 0.785921 g |
| `3666py0` | 1 x 6 plate | 16 | 5 | 1.17256 g |
| `3460py0` | 1 x 8 plate | 20 | 7 | 1.55920 g |
| `92593py0` | Partially studded 1 x 4 plate | 10 | 3 | 0.726670 g |
| `63864p01` | Grooved 1 x 3 tile | 11 | 2 | 0.493240 g |
| `2431p02` | Grooved 1 x 4 tile | 12 | 3 | 0.654247 g |
| `6636p01` | Grooved 1 x 6 tile | 14 | 5 | 0.976261 g |
| `4162p01` | Grooved 1 x 8 tile | 16 | 7 | 1.29827 g |

All **15** pass unchanged sampled three-axis material/void geometry, independent
pin-core/wall and cavity-air probes, actual Rust 0.4 SI mass/COM/full tensor
import, and one upright **4 mm-gap, 3 s** tabletop drop. Terminal support error is
approximately **5 µm**; separately recorded transient solver penetration is
approximately **0.1202 mm**. All previews are within the existing CPU budget.
These are not full physics, grasp, clutch, impact, mixed-pile or hardware
qualifications.

Measured union with the retained v2 runtime cohorts: **64 distinct checked
source-only IDs / 70 end-to-end attempted IDs**. Each of the **59 / 59** proved
source-frame geometry families has a checked representative. **1,161 / 1,225**
structurally proved entries remain untested end-to-end. Of all 19,447 source-only
entries, **19,383 remain unadmitted** (six currently unadmitted conversion
rejections, 19,377 not attempted end-to-end). No untested print/alias member
inherits a physics pass from a representative.

## Defended source/material contract

* Recognize only the actual positive, hash-pinned **`stud3.dat`** source recipe
  and pinned cylinder/disc dependencies. It is a **solid 16-facet pin**, outer
  radius **4 LDU**, local Y bounds **[-4, 0]**, with an existing cap at Y=-4 and
  an open attachment at Y=0. Close only its defended attachment. Do not infer
  an annulus from the word "Tube Solid", or promote source facets to an analytic
  cylinder/annulus. Emitted geometry remains defended box/convex cells.
* Record explicit **`role: underside_pin`**, `attachment_surface: cavity_ceiling`
  and actual affine pose. `inner_radius_ldu=0` does **not** make an underside
  pin a top stud. Top-stud, hollow-tube and solid-pin counts remain separate.
* Prove the actual vertical/circular unsheared transform, positive downward
  extent from the real cavity ceiling, contained XY footprint and a closed pin
  end within the cavity. A genuinely shorter source pin is preserved rather
  than stretched to the base. Negative pins, wrong attachment, out-of-bounds
  footprint and upward/degenerate extent reject.
* Preserve the same mandatory inverted **box5** cavity, exact plain/stepped
  shell residual-face coverage (**1e-16 m²**), closed-component edge incidence,
  attachment/positive-volume disjointness and geometry budgets. Preserve the
  **110 µm** boundary threshold, material/void and hole-topology checks.
* A valid solid pin can occupy the cavity centre. Under the new pin recipe,
  select and record an interior air witness from **source-semantic membership
  plus independent closed-reference winding**, never from candidate cells.
  Keep the original centre for old recipes. Add solid pin-core and positive/
  negative wall witnesses; tube bore air remains a distinct requirement.
* Do not require body COM to lie in material. `3622p01` has a legitimate COM
  between its pins in empty cavity space and imports correctly. The existing
  compound-AABB guard remains; no false material-containment guard was added.

Independent controls include an explicitly enumerated CAD shell + full pin,
analytic polygonal volume/mass, missing/hollowed/shifted/shortened pins, filled
cavity/gaps, mirror/translation and inertia, changed source/primitive identity,
negative BFC pin, wrong attachment/sign/footprint, preserved shorter source pin,
mode-specific grammar cache and missing explicit flags. A solid pin is supposed
to be solid: "fill" negatives mean filling its surrounding cavity, while
hollowing the real solid core is independently rejected.

Source triangles/face colours, every actual reference occurrence and transform,
authors, licenses, dependency hashes, decoration and original source identity
are retained per part. `101` is converted from its own actual source closure;
it does not inherit canonical `3623` XML or physics evidence. Uniform nominal
ABS **1050 kg/m³** and scalar friction **0.5** remain explicit **unmeasured**
assumptions; polyhedral moments are integrated over disjoint cells. Printed
colour has zero thickness/mass. No glass/old plastic/material calibration is
implied, and no 0.5 synthetic-annular qualification is inherited.

## Retained unsupported cases

The third bounded cohort preserves three rejection receipts as well as three
passes. In particular:

* `2431p00` still fails exact source coverage. Its printed top has a measured
  **3.19722008041676e-10 m²** symmetric-difference discrepancy, above the
  unchanged **1e-16 m²** bound. This is not erased because another 1 x 4 print
  passes, and it is not asserted to be a manufacturing defect.
* Modern `3068bs01`/`3068bp00` still use a **different inverted-box4/cut-disc
  ceiling convention**. No box5 cavity or missing attachment material is
  fabricated. That convention requires a separate proof.
* Nonrectangular motor `10132`, horse `10353`, inverted `11203p01`, arbitrary
  ribs, stickers, TEXMAP and missing references remain outside their contracts.

The current unadmitted conversion rejections remain `10132`, `10353`,
`11203p01`, `2431p00`, `3001d03`, and `3068bp00`. Every older failed receipt,
including old 0.3 dynamics and retained worker-lifecycle experiments, remains
unchanged. No canonical pointer or source asset was switched or overwritten.

## Reproduction

Use the isolated numerical environment and pinned Rust 0.4 wheel documented in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md). Always choose a **new output
folder** for changed converter/driver/dependency/configuration hashes. Earlier
pilot commands require their matching converter commits, not rewritten configs.

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/underside-pin-scan-001" \
  --structural-family --hollow-shell-family --stepped-shell-family --underside-pin-family \
  --scan-structural-families --scan-workers 4
```

The scan uses at most four direct-exec proof workers, each with unchanged
**2 GiB / 120 s** limits, and requires a response plus confirmed clean exit.
All 2,259 workers exited cleanly. `--inventory-only` with the same scan config
verifies every source closure/hash and receipt without new proof processes.

Bounded representative cohorts (same four mode flags and `--rust-check --preview`):

| Output under `DATA/outputs/rust-catalog-v2` | Repeated `--part` IDs | `--limit` |
| --- | --- | ---: |
| `underside-pin-release-001` | `3004p01 3622p01 3008p01 101 2431p02 92593py0` | 6 |
| `underside-pin-release-002` | `3023bp00 3666py0 3460py0 3010p02 3009p01 4162p01` | 6 |
| `underside-pin-release-003` | `3710p01 6636p01 63864p01 2431p00 3068bp00 10132` | 6 |

`--limit 0` with the same conversion configuration verifies all staged
asset/physics/preview hashes and unsupported receipts without new conversions.

Focused checks for the new contract, source hashes and all 15 actual 0.4 cases:

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_STEPPED_SCAN="$DATA/outputs/rust-catalog-v2/stepped-shell-scan-002" \
RUST_CATALOG_PIN_SCAN="$DATA/outputs/rust-catalog-v2/underside-pin-scan-001" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog_pins.py tests/test_rust_catalog_worker.py
```

Verify each staged cohort separately with `RUST_CATALOG_STAGING=<cohort>` and
`tests/test_rust_catalog.py::test_actual_staged_part_receipts_if_requested`.
No dashboard/server activation or canonical publication is performed: staged
CLI artifacts and hash-bound receipts are the intended runtime surface.
