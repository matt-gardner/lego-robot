# Rust catalog direct-source staging v2: retained pinned pilot

Latest bounded source extension and measured aggregate coverage:
[rust-catalog-protruding-release.md](rust-catalog-protruding-release.md). Earlier experiments
below remain immutable and require their matching converter/configuration.

For the scalable opt-in structural-family decoder, full closure inventory and
new representative Rust checks, see [rust-catalog-structural.md](rust-catalog-structural.md).
The pinned-pilot evidence and reproduction below remain historical, immutable
records; their configuration requires the matching pilot converter commit.

Retained pinned-pilot evidence: **`DATA/outputs/rust-catalog-v2/release-004`**, where
`DATA=/mnt/dockyard/lego-robot-data`. This release attempts only **9 / 19,447
source-only entries**, out of **24,985 total IDs**. **Eight** pass sampled
material/void geometry, actual Rust **0.4.0** mass/COM/tensor import, and one
upright 4 mm-gap, 3 s tabletop drop: `302021`, `3024p01`, `3005pt0`, `3005pt1`,
`3024p02`, `3024p03`, `3001p01`, `3001p02`. The ninth, sticker shortcut
`3001d03`, is explicitly rejected and retained: its actual 0.1 mm-thick sticker
cannot borrow a zero-thickness print rule. This is **not full physics, grasp,
clutch or hardware qualification**. The other **19,439** source-only entries
have not been admitted by this path (one rejected, 19,438 not attempted). No canonical pointer
was switched. The part schema remains fail-closed `rust-catalog-part-v1`.

This v2 release is an independent cohort, **not an aggregate replacing v1**.
The immutable v1 releases 004/005/007 and every failed receipt remain historical
evidence. In particular, release 007 is **15 checked / 48 attempts**, not 48
qualified parts. The old Rust 0.3 `3001` drop failure remains a failure in that
release; a separate Rust 0.4 recheck can succeed without rewriting it.
`v2/release-001` is retained preliminary evidence superseded by release 002:
its coverage row incorrectly inherited a raw-surface `passed_sampled` label
from the constructive comparison. Release 002 explicitly records
`raw_surface_comparison: not_used_nonclosed_source`; its material proof is the
separate source-primitive reference, not raw winding. Release 002 remains the
immutable first-three-part handoff; release 003 repeats those three under its
own configuration and adds the next three source identities. Release 004 repeats
the six and adds two printed larger bricks plus the rejected sticker shortcut.
No old asset was edited.

## What was actually proved

* Actual root and dependency files are expanded with every affine occurrence,
  including mirrored/scaled primitives, BFC reference inversion and colour.
  An alias/base-part ID or a `print` label never authorizes geometry reuse.
* `302021` expands its real red-colour reference to pinned `3020`. Both printed
  part families expand their real shared subparts plus all coloured front patches.
  The second cohort includes the 967-triangle Ferrari badge `3024p03`, whose
  nested logo transforms and six distinct face colours remain in appearance;
  all coloured patch vertices are independently checked on the source front plane.
  Larger `3001p01`/`3001p02` prints prove their own residual side-face coverage,
  eight studs and three hollow tubes; p02 preserves print on both long sides.
  `3001d03` instead has source faces at body X=16.1 mm, outside its 16 mm shell.
  It is rejected rather than deleting the sticker or widening a tolerance.
  Every residual triangle must exactly cover the planar faces of the proposed
  outer-box-minus-open-cavity shell (symmetric difference <=1e-16 m²).
  Missing, nonplanar or additional faces fail rather than filling a cavity.
* Pinned faceted studs and open tubes are recognized as positive components;
  only their proven shell-plane attachments are capped. Axes, contained
  footprints, non-overlapping volumes and underside tube termination are
  checked. These are closed polygonal components, **not analytic/native tubes**.
* Raw source edge incidence was measured, not assumed closed: `302021` has 224,
  `3024p01` 16, `3005pt0` 60, `3005pt1` 19, `3024p02` 16, and `3024p03` 31
  one-face edges after coordinate welding; `3001p01`/`3001p02` have 224/252.
  These
  can include T-junctions and uncut attachment faces; edge counts alone do not
  diagnose every opening. The constructive components have exactly two faces
  per edge. Three-axis material/void sections retain the existing 110 µm
  boundary threshold and topology checks; no tolerance was relaxed.
* Candidate collision cells are independently assembled shell slabs, stud
  prisms and faceted tube sectors. Whole-part hull, filled-bore and shifted-stud
  negative controls fail. Shell slab corners stay in the original frame;
  separate box re-centering was avoided because arithmetic cracks at joins
  can create spurious section boundaries.
* Original appearance triangles and LDraw face colours are retained separately
  from collision shapes, along with decoration/base relationship, authors,
  licenses, full dependency hashes and source-reference graph. Print/colour
  has no solid thickness or mass. No colour patch is silently dropped.
* Mass, COM and full inertia are integrated over disjoint convex cells using
  uniform **nominal ABS 1050 kg/m³**. This and scalar friction 0.5 are explicit,
  unmeasured assumptions, not legacy/observed mass. An offset-box analytic
  test independently verifies the polyhedral moment integration.

| Part | Collision cells | Nominal mass | Rust 0.4 terminal support error |
| --- | ---: | ---: | ---: |
| `302021` | 61 convex cells | 1.40714 g | approximately 5 µm |
| `3024p01` | 6 convex cells | 0.205959 g | approximately 5 µm |
| `3005pt0` | 6 convex cells | 0.481210 g | approximately 5 µm |
| `3005pt1` | 6 convex cells | 0.481210 g | approximately 5 µm |
| `3024p02` | 6 convex cells | 0.205959 g | approximately 5 µm |
| `3024p03` | 6 convex cells | 0.205959 g | approximately 5 µm |
| `3001p01` | 61 convex cells | 2.64703 g | approximately 5 µm |
| `3001p02` | 61 convex cells | 2.64703 g | approximately 5 µm |

Transient solver penetration is approximately **0.1202 mm**, not terminal
penetration. Nominal masses can differ from manufactured parts, especially
where source geometry omits moulding detail. Preview PNGs show collision
geometry; source-colour appearance is retained in `part.json`, not claimed to
be rendered by those collision previews.

## Reproduction in an isolated environment

Use an independent checkout and container-local environment. Never change the
shared checkout, canonical assets, old releases or host-mounted environments.

```sh
uv venv /workspace/lego-catalog-replacement-venv --python python3
uv pip install --python /workspace/lego-catalog-replacement-venv/bin/python \
  numpy==2.2.6 scipy==1.18.1 shapely==2.2.0 mujoco==3.17.0 \
  pytest==9.2.0 matplotlib==3.11.2
uv pip install --python /workspace/lego-catalog-replacement-venv/bin/python --no-deps \
  "$DATA/outputs/physics-static-source-04/legophys-0.4.0-cp312-cp312-manylinux_2_35_aarch64.whl"
```

Wheel SHA-256: `794964d62c7aa82e8476c96eaccdf8f3b08056068cae0aa5bded3062ff4bcd6c`;
native module: `a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`.
Run from an independent checkout; choose a fresh output for any changed config:

```sh
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python scripts/migrate_rust_catalog.py \
  --catalog "$DATA/lego-canonical/pieces/catalog.json" \
  --solid-root outputs/solid_catalog_sample_v5 \
  --output "$DATA/outputs/rust-catalog-v2/release-004" \
  --part 302021 --part 3024p01 --part 3005pt0 \
  --part 3005pt1 --part 3024p02 --part 3024p03 \
  --part 3001p01 --part 3001p02 --part 3001d03 --limit 9 \
  --source-primitive-material --rust-check --preview

RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_STAGING="$DATA/outputs/rust-catalog-v2/release-004" \
RUST_CATALOG_V1_REFERENCE="$DATA/outputs/rust-catalog-v1/release-007" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog.py tests/test_rust_catalog_source.py \
  tests/test_compact_solid_collision.py tests/test_review_geometry.py
```

`--limit 0` with the same configuration verifies all staged hashes and processes
zero new parts. No service/dashboard restart, engine modification or canonical
publication is needed: the staged assets are the intended activation surface.
The coverage manifest inventories every ID but does not incorporate prior v1
outcomes. Its broad `unsupported` count means unsupported by this invocation's
enabled recipes, not a finding that those parts can never be converted.

The next cohort requires explicit new source-structure proofs; broad conversion
of all decorated/colour variants is not implied by these eight successes.
