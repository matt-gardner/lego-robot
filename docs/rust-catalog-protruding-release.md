# Source-faithful protruding tubes: actual Rust 0.4 and full inventory

A subsequent [dependency identity hardening](rust-catalog-dependency-hardening.md)
adds strict guards without changing these geometries or coverage counts. The
receipts below retain their original pre-hardening producer fingerprints; they
are not retroactively relabeled as guarded.

This completes the bounded follow-up to the retained
[source-only checkpoint](rust-catalog-protruding.md). The separate
**`--protruding-tube-family`** opt-in requires
`--structural-family --hollow-shell-family`; other modes remain separate.
Defaults and nonprotruding geometry stay unchanged. No canonical pointer,
source asset, runtime, engine, service or hardware change is performed.

## Defended source and producer fix

Actual `19729p00` references `s/19729s01.dat`: shell source Y=0..30, inverted
box5 cavity Y=4..30, and positive hash-pinned stud4 at Y=4 with axial scale
-7.25. Its real local Y=-4 annular end lies at **source Y=33**, **1.2 mm below
the shell base**. Preserve its actual 16 facets, outer/inner radii **8 / 6 LDU**,
wall, bore, end, source origin and SI Z-up frame. Never truncate/stretch to the
base, fill/cap its bore, replace facets with circles or substitute a support
plane. Full bounds are **[-0.006,-0.006,-0.0132] .. [0.006,0.006,0] m**;
`outer_bounds_m` still means the shell and is not used as the body support bound.

The initial failed 21/37/69-cell variants remain unadmitted and preserved with
full cells, source graph and unchanged failure reports. A falsifier-first
investigation found a genuine **1.0842021724855044e-18 m producer gap**, not
something to waive as harmless sampler noise. Independently equivalent raw
expressions `-(30-26)*0.0004` and `-4*0.0004` both equal **-1/625** exactly.
Only the actual new protruding-source path now parses **original decimal
tokens** into exact rationals, composes source affine/feature coordinates, and
converts SI points to float once. It does not reconstruct rationals from
rounded floats, snap, jitter, change an epsilon or copy candidates into the
independent reference. Deliberately non-equivalent tiny decimal attachments
reject before float conversion. Existing nonprotruding recipes retain their
legacy producer even with the new flag requested.

Independent CAD explicitly enumerates shell slabs, 16 full annular prisms and
its own closed tube surface. Cross-checks in both directions, material/bore/end
witnesses and independent polygonal area/second moments verify nominal mass,
COM and full tensor. Global validation/section tooling and thresholds remain
unchanged: **1e-16 m²** exact source faces, **110 µm** sampled material/void
geometry, all three axes and the existing closure/disjointness/resource guards.

## Full source-only inventory and exact proofs

Here `DATA=/mnt/dockyard/lego-robot-data`. Immutable experiment directory:
`DATA/outputs/rust-catalog-v2/protruding-tube-scan-001`.

| Population / outcome | Count |
| --- | ---: |
| Catalog / source-only IDs | 24,985 / 19,447 |
| Actual dependency files hashed | 30,105 |
| Bounded grammar-candidate proof attempts | 2,636 |
| Proved entries / source-frame geometry families | **1,491 / 64** |
| Added exact proofs / families over top-hollow scan | **11 / 1** |
| Exact structural rejections | 1,145 |
| Outside grammar or appearance contracts | 16,809 |
| Missing-reference closures | 2 |
| Confirmed clean exits plus worker responses | **2,636 / 2,636** |

All **1,480** previous proofs and material keys remain unchanged. All **117**
quarantined source-face discrepancies retain their exact rejection reasons
with the new mode on. Regression replay additionally retains all **1,156** old
rejection reasons with the mode off, and exact nonprotruding cells between modes.
The scan itself claims **zero Rust imports or physics passes**.

The one new family has 21 cells, one protruding underside tube and key
`0c3dea63ac510144434d0a449256ccbd716975047edcfc1600b7077a254386fa`.
Its eleven newly proved IDs are **`19729p00` through `19729p09`, plus `25194`**.
The previous eleven-entry coarse inventory was only a candidate count; the full
scan now independently proves these exact source closures. They remain separate
source/appearance identities, not deduplicated physics passes.

## Actual runtime qualification, in the authorized order

After the source checkpoint, bounded `protruding-tube-release-001` attempted
**`19729p00`** plus `2431p00`, `3068bp01`, `10353`, `11203p01`. The positive
passed actual **legophys 0.4.0 / original native a841…** import; all four controls
retained their exact prototype rejection strings. Only after that gate passed
was **one** full structural scan run on the unchanged **`a8bec5a`** converter.
Final additions extend tests/documentation only.

The positive's asset is byte-identical to its geometry-only prototype asset.
Source dependency, asset, physics and preview hashes are verified. Actual
`World.from_catalog_part` SI mass, COM and full tensor agree with the manifest:
nominal mass **0.975069 g**, COM Z approximately **-0.0054141644 m**. The unchanged
geometry check has maximum boundary error about **4.83e-13 m**; independent
bore/wall/material/end/air probes pass, including the region below the shell.

Placement uses the **lowest real tube end**. Body start Z is exactly
**0.0142 m**, putting it 4 mm above the -0.003 m tabletop; using the shell base
would be 1.2 mm wrong. Actual native collision bounds retain the full tube, with
min Z **-0.013199999809265136 m** after the original engine's f32 delivery.
The upright **3 s, dt=0.002 s** drop is finite and settled at the existing rolling
last-second 0.1 mm path criterion. Terminal support error is approximately
**5 µm**; separately recorded transient peak penetration is approximately
**0.1202 mm**. The CPU preview passes its existing budget. These are **not**
comprehensive physics, grasp, clutch, impact, mixed-pile or hardware qualifications.

Recomputed fixed-cohort union: **69 checked / 75 attempted source-only IDs**,
**64/64** proved source-frame families with an explicitly checked representative,
and **1,422/1,491 proved entries remain untested end-to-end**. No family lacks a
representative, but the other **ten new members have no Rust pass**. `25194`
does not borrow the canonical `19729` XML or the `19729p00` physics receipt.

Of all source-only IDs, **19,378 remain unadmitted** and **19,372 remain
unattempted end-to-end**. Six attempted IDs remain unadmitted: `10132`, `10353`,
`11203p01`, `2431p00`, `3001d03`, `3068bp01`. The checked count increases by one,
not eleven; the attempted union stays at 75 because `19729p00` already had a
historical rejection. That rejection and all original failed geometry variants
remain unchanged. Geometry-only prototypes are never counted as admission.

## Retention and limits

`protruding-tube-final-evidence-audit.json` reconciles a fixed set of **19**
runtime cohort directories, all recorded asset/physics/preview hashes, every
source hash and all 2,636 worker receipts/closure fingerprints. It preserves
all old proof keys, exact quarantined-face reasons, pinned older evidence and
the source-only prototype/failure artifacts. Twelve validation/source/mass/
drop/shape/shell/helper functions remain byte-identical to the earlier converter,
and the entire shared `layered_collision.py` module is unchanged.

Source triangles/colours, actual reference graphs and transforms,
authors/licenses/dependency hashes, decoration and original origin are retained.
Uniform nominal ABS **1050 kg/m³**, friction **0.5** and zero-thickness print remain
**unmeasured assumptions**. No glass, rubber, steel or hardware calibration,
material flags or 0.5 analytic-annular runtime are adopted. Through-roof/rib and
raw-convex/material/rigidity/appearance scopes remain deferred. `2431p00` still
exceeds the same exact face bound; no manufacturing defect is asserted.

## Reproduction

Use the isolated environment and pinned 0.4 wheel documented in
[rust-catalog-source-v2.md](rust-catalog-source-v2.md). Always choose a new output
for changed code/configuration hashes. Use all seven explicit mode flags:

```sh
--structural-family --hollow-shell-family --stepped-shell-family \
--underside-pin-family --cut-ceiling-family --top-hollow-stud-family \
--protruding-tube-family
```

Run `scripts/migrate_rust_catalog.py` with explicit `--catalog`, `--solid-root`
and new `--output`. The five-entry runtime cohort uses its five repeated `--part`
IDs and `--rust-check --preview --limit 5`. After the positive/negative gate,
the scan uses `--scan-structural-families --scan-workers 4`, without part/Rust/
preview options. Workers retain **2 GiB / 120 s**, at most four concurrent, with
response plus confirmed clean exit required.

Hash-only scan resume (`--inventory-only`, otherwise identical config) rechecks
all 19,447 closures, 30,105 hashes and 2,636 receipts without new proof workers.
Cohort `--limit 0` rechecks staged asset/physics/preview hashes with zero
conversions. Both replays passed.

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_TOP_HOLLOW_SCAN="$DATA/outputs/rust-catalog-v2/top-hollow-scan-001" \
RUST_CATALOG_PROTRUDING_SCAN="$DATA/outputs/rust-catalog-v2/protruding-tube-scan-001" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog_protruding.py tests/test_rust_catalog_worker.py
```

Verify staged receipts separately with `RUST_CATALOG_STAGING=<cohort>` and
`tests/test_rust_catalog.py::test_actual_staged_part_receipts_if_requested`.
Independent final reconciliation is reproduced by
`PYTHONPATH=src VENV/python DATA/outputs/rust-catalog-v2/audit-protruding-final.py`.
No main push, canonical publication or deployment is performed by this helper;
coordinator handles independent validation and publication.
