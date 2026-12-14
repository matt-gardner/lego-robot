# Positive-primitive descendant identity hardening

This is a **strict input-contract hardening**, not a geometry extension or new
admission. It follows the protruding-tube capability at `a8bec5a` → `369d8eb`.
It performs **no new full-catalog scan or native Rust import**. Existing geometry,
material flags, coordinate producers, tolerances, validators and budgets remain
unchanged. Historical coverage stays **1,491 proofs / 64 families**, **69 checked /
75 attempted source-only IDs**, with **1,422 proved entries untested**.

## Isolated finding, not current catalog extra material

A bounded QA audit found that `stud.dat`, `stud2.dat`, `stud3.dat` and `stud4.dat`
all referenced the same `4-4edge.dat` descendant. That descendant was not in the
positive recipe's identity allowlist. The **actual canonical file is unchanged
and contains only type-2 lines**, with SHA256:

```text
54a52196e421fd1717d291ff52ea57553b1fb238907c1678cc1f1a84c698b1da
```

In an isolated copied `19729p00` closure, adding a closed tetrahedron to that
file left the known parent bytes unchanged. The old producer recorded the new
dependency hash but still accepted its old collision recipe: appearance
triangles increased **156 → 172**, raw source max X became **0.0128 m** versus
collision max X **0.006 m**, while its closed-reference geometry/probe checks
passed. The same mutation in the already-pinned cylinder correctly rejected.
This was a **future/changed-library input gap**, not evidence of extra material
in any current canonical or admitted asset.

The original pre-hardening producer result, source copies and diagnostic remain
unchanged at `DATA/outputs/rust-catalog-v2/primitive-dependency-audit-001`, where
`DATA=/mnt/dockyard/lego-robot-data`. Its report explicitly marks isolated fixture
acceptance as **not admission**. Its original producer checksum belongs to
`369d8eb`, not this hardened converter. Reproduction of the old behavior must use
that retained producer, not retroactively label the old result as guarded.

## Narrow fail-closed change

* Add the exact canonical `4-4edge.dat` SHA to the existing constructive identity
  contract. A changed **line-only** identity rejects too; geometry-free today is
  not permission for an unguarded descendant to acquire faces tomorrow.
* Before short-circuiting any known positive stud/stud2/stud3/stud4 recipe,
  recursively require **every actual descendant** to have an explicit identity
  already checked against source bytes. Memoize only within that source proof.
* Unknown descendants reject rather than silently expanding them into the old
  recipe. There is **no generic line-primitive exemption**. Tests model a future
  reviewed parent-hash update accidentally omitting its new child: both an
  unknown face-bearing child and an unknown line-only child still reject.
  A shadow `parts/4-4edge.dat` also rejects without changing any parent bytes;
  the existing resolver's `parts/`-before-`p/` lookup cannot bypass the full-path
  descendant contract.
* No new source or shape type, parameter, fallback, material assumption, output
  grade, native import, full scan, canonical pointer or source asset is added.

The code change is confined to the identity table and source-contract guard.
The decoder's geometry, mass/COM/tensor, source surface, preview, dynamics and
validation functions are unchanged. Any future source-library identity update
requires an explicit reviewed contract update, not implicit trust based on a
filename or current absence of faces.

## Verification

`tests/test_rust_catalog_dependencies.py` checks complete matching dependency
coverage for all four canonical recipes; tetrahedron face injection and changed
line-only identity across solid-top, hollow-top, solid-pin and hollow/protruding
tube representatives; the existing pinned-cylinder negative; and unknown
transitive descendants even after a simulated explicit parent pin update.

A regression-only replay compares all **1,491 existing proved entries** against
the retained `369d8eb` producer, checking **exact collision cell values, exact
independent-reference triangle arrays, all source/provenance metadata and prior
physical geometry keys**. This does not inventory or prove new catalog IDs.
Every matching-pin positive is unchanged. Current source and prior staged
artifact hashes are revalidated separately, without native execution.

```sh
RUST_CATALOG_SOURCE="$DATA/lego-canonical/pieces" \
RUST_CATALOG_PROTRUDING_SCAN="$DATA/outputs/rust-catalog-v2/protruding-tube-scan-001" \
PYTHONPATH=src /workspace/lego-catalog-replacement-venv/bin/python -m pytest -q \
  tests/test_rust_catalog_dependencies.py
```

The optional exact prior-producer comparison requires the retained original
`369d8eb` object, available from `catalog-protruding-tube-cumulative.bundle`.
The separate incremental hardening bundle requires that exact commit; fetch the
capability bundle first when reconstructing the evidence checkout.

**Old source/proof/asset/physics/preview/grade receipts are not rewritten or
retroactively relabeled as produced with this guard.** Their original converter
fingerprints and observed canonical dependency hashes remain intact. The new QA
report records stricter rejection of isolated changed inputs and exact
unchanged geometry for the actual matching source. No additional print/alias or
native-runtime pass is inherited from this hardening.
