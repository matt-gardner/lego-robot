# Immutable actual-LM candidate002: strict Mac CPU gate BLOCKED

## Decision — no dependent Metal proof

The new read-only consumer-side audit verified the exact producer contracts but
**did not pass the original strict typed compiled-model identity gate**:
**586 of 587 fields are exact**, with one zero-element dtype mismatch:
`plugin_attr` is declared/observed as **uint8 on Linux**, **int8 on Mac**.
Both have shape [0], strides [0], itemsize1, size0, nbytes0 and identical empty
raw-byte SHA256. This is a typed-field difference, not a numeric/ULP difference.
No exemption, coercion, blanket empty-array skip, geometry/camera tolerance or
source hash waiver was applied. **Zero Metal renders, native steps, optimizers,
normalization fits or new collection.**

Parent subsequently authorized designing a NEW versioned absent-plugin portable
representation proof, but that is a separate follow-up. It must not turn this
original strict gate true or rewrite candidate002. No such proof or Metal
continuation is claimed by this checkpoint.

## Exact immutable inputs and new audit

Read trusted producer docs `ACTUAL_LM_SCOPE_INVENTORY.md` and
`ACTUAL_LM_WRIST_CANDIDATE.md` at published commit
`79a0efb8b68681dc889b7f097994c20721fca0b1` before implementation. Own branch was
not rebased or overwritten; producer/helper sources are read from that commit,
checked against their declared full hashes and copied byte-for-byte into the
output provenance directory. No old hidden-group3→2 rules, hardcoded pose74,
legacy-v1 schema facade or full-episode eligibility substitution.

- Manifest SHA `bd187ce07d8beba4472215bb03c1b35427d9554cda2d18a20072a1644f3caa79`.
- Candidate SHA `f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18`.
- Inventory SHA `41f660e62614f9824d860d58ce1c1b6bf70378c8cc30ca61c57c7e1c67b18c27`.
- Original/output XML SHA `ba990625c2c5149ed2d5b1442ba2fd3076af8f8854f6a487ff9608d96db6b964`.

`src/so101/actual_lm_appearance_audit.py` and
`scripts/audit_actual_lm_appearance.py` independently verify 783 unique pinned
references (original source graph/grades, candidate artifacts, assets and sensor
proofs), sizes where declared, and rehash them afterward. Original parsed grade
payloads match their unchanged referenced files. The exact pinned pure scope
validator checks all445 original row roles/masks/negative lineage. Candidate
transitions match only source004:23 indices143–154, including original scopes,
family, TRAIN split, negative ancestry and one temporal group; 13 endpoints,
**12 corrected-HOLD TRAIN / VAL0, readiness=false**. No022 history or024 target
is borrowed. Source Linux native snapshots are hashed only, never restored or
interpreted on Mac.

Original XML bytes are compiled via a VFS containing exact hash-verified asset
bytes; no XML path/group/color/geometry rewrite, material edits, body changes or
renderer-profile change. File-backed compiler dependencies must all be pinned.
Exact renderer/profile/helper sources are verified. No GL context is created.
The original producer's 640 review images and three existing software-EGL proofs
are verified as immutable artifacts, not relabeled as Metal evidence.

Compiled descriptor comparison independently enumerates all public ndarray,
scalar and name-buffer fields under the declared contract. The exact original
field set is retained. All 482 actual Mac arrays are saved in
`Mac_compiled_arrays.npz`; the field-wise report includes every one of 587 fields,
expected and actual descriptors, equality flag, and live Mac array metadata.
All geometry, inertia, group, material/color, camera, address/name and remaining
empty-array descriptors match exactly. Only `plugin_attr` differs.

## Live binding receipt and original expected provenance

`scripts/inspect_actual_lm_binding.py` recompiles the same unchanged XML/assets
on CPU and requires exact equality to the first Mac compiled descriptor map.
It records original LIVE array metadata, rather than inventing strides from a
new NumPy array or assuming an NPZ load preserves a source view's strides.

| Property | Original Linux live receipt | Mac live receipt |
|---|---|---|
| Python | 3.12.3, GCC13.3.0 | 3.12.16, Clang23.1.3 |
| Architecture | aarch64 Linux | arm64 macOS |
| NumPy | 2.2.6 | 2.2.6 |
| MuJoCo | 3.17.0 | 3.17.0 |
| plugin_attr dtype / str | uint8 / `|u1` | int8 / `|i1` |
| dtype char / kind | B / u | b / i |
| shape / strides | [0] / [0] | [0] / [0] |
| itemsize / elements / nbytes | 1 / 0 / 0 | 1 / 0 / 0 |
| C/F contiguous | both true | both true |
| nplugin / npluginattr | 0 / 0 | 0 / 0 |

Both raw-byte hashes are
`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
ULP is **not applicable** to zero integer elements. General differing floating
scalars would report ordered float64 ULP distances; array hashes alone never
justify inventing numeric ULP deltas.

The Linux receipt was supplied by the producer and independently hash-verified:
`outputs/rust-demonstrations-v1/plugin-attr-linux-receipt-v1/receipt.json`, SHA
`45590c191f58bb970ae989ad0e56cffd0818cc2cf24d5c9036c3e0a68497d199`.
Its actual uint8 agrees with the immutable serialized descriptor. The exact
producer source SHA `18e37fe2cd9011a97c6a6e2b4d19859ec3a38388aa753ed897ca7013488d3a7c`,
lines49–60, directly records `str(value.dtype)`, shape and raw bytes; no dtype
normalization or inferred semantic uint8 is inserted by that serializer.

Installed declarations match byte-for-byte across the two environments:

- `mjmodel.h:841`: `char* plugin_attr`, npluginattr×1; SHA
  `af8bbffd810da5af097c2da5d9baefdf79b75b24b10f6bf0ba147ef8331e3e4e`.
- `mjxmacro.h:776`: `X(char, plugin_attr, npluginattr, 1)`; SHA
  `f5bde770caf11a082b4d9fdb3aeb6bf230172daf96e73ae4a87fde0ceb2f8588`.
- `introspect/structs.py:4872–4877`: PointerType(ValueType(char)), npluginattr;
  SHA `d80d620feaf7cba053b33cbe0fe129fe8e6a736f8e554383758b9eef13406219`.

Binding binaries are separately pinned in each receipt (different OS binaries);
the property docstrings are empty, and binding C++ implementation source is not
installed. These receipts establish the observed representation difference and
its literal C-char declaration, **not** a precise compiler-flag root cause,
binding bug, ABI compatibility conclusion, or authorization to normalize fields.
Original expected strides were not serialized; the original Linux LIVE receipt
now measures them explicitly instead of backfilling the original candidate.

## Receipts and code

All paths below are under `DATA/outputs/`:

- `actual-lm-Mac-appearance-cpu-v1/audit.json` — strict gate, SHA
  `06d4e9a61651442f5c4e48651f5b3c18a2e1f79650d516e4b00753b27614870d`.
- Same directory: `Mac_compiled_arrays.npz`, pinned producer sources,
  `runtime_audit_source/`, report and checkpoint bundle.
- `actual-lm-Mac-binding-receipt-v1/binding_receipt.json`, SHA
  `dcf1b735fbad44f8ee9b77d69a8d770342f68261e4da8936f049e1e098388553`.
- `actual-lm-Mac-binding-receipt-v1/all_587_field_comparison.json`, SHA
  `1f85c18bc7806151f3a24b7fa447e1132b6ab406e4bc2d2a3b50e5e7e91d3dc1`.
- Same directory: `cross_platform_comparison.json`, exact original Linux receipt
  copy and installed Mac declaration sources (copies, not modifications).

Strict gate CLI exits **2** deliberately. The binding inspection exits0 while
retaining `blocked_no_waiver`; no Metal entry point is implemented in these
scripts. Five focused new negative/regression tests pass; **34** combined focused
CPU tests pass, including the earlier diagnostic regressions. Tests specifically
reject byte/size/path mutation, traversal/symlink escape, nonfinite JSON, one-ULP
compiled changes and this exact empty uint8/int8 difference despite equal bytes.

Reproduce the CPU gate only into a NEW own-checkout output directory with shared
Python and explicit own-src/native04 site-packages PYTHONPATH. Do not retry the
Metal proof or silently change old artifacts. Original candidate002 remains
unadmitted/non-ready with VAL0; parent review of a separately versioned portable
representation contract is the next dependency, not task-learning authorization.
