# NEW portable absent-plugin C-char identity proof v1 (CPU only)

## Result and limits

The new wrapper artifact passes **portable_representation_gate=true**, while
**strict_typed_gate=false remains preserved**. This is not a pass of the original
producer's typed identity and does not rewrite, relabel or reserialize its old
fingerprints, candidate002, manifest, inventory or receipts. It is also not a
Metal appearance/sensor proof, training consumer, normalization fit, admission,
readiness upgrade or permission to render.

Schema: **`actual-lm-absent-plugin-c-char-portable-identity-v1`**.
The contract is explicitly limited to this observed absent-plugin representation
mismatch; it is not a generic portability or empty-array exception mechanism.
No Metal, physics or optimizer was run for this follow-up. Parent independent
validation and explicit routing are still required before any continuation.

## Exact exception conditions — all required

`src/so101/actual_lm_portable_identity.py` accepts only:

1. The original expected 587-field map has canonical SHA
   `9b308f54284614600104e43800b12987fe65450e752107abea8d109289571443`.
   The candidate/manifest/inventory/XML/producer/scope/renderer/profile/dependency
   hashes are all exact fixed pins. A rewritten reference cannot bless changed
   geometry, materials or calibration.
2. Actual and expected field sets each contain exactly587 identical field names.
   **All586 fields except plugin_attr are recursively TYPE-exact**, including
   array dtype/shape/digest and scalar types. Missing/extra/same-count renamed
   fields, 0→0.0, any other empty-field dtype change and camera/geometry/material
   changes all reject. No tolerance is used on these fields.
3. The only differing field is `plugin_attr`. Both descriptors have exactly
   `{dtype,shape,sha256}`. Dtype must literally be `int8` or `uint8`; shape must
   be `[integer 0]`; raw SHA must be exact empty bytes
   `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
4. Both model maps AND independently pinned live receipts report **integer
   nplugin=0 and npluginattr=0**. A populated plugin, bool false or float0.0 is
   not accepted as integer0.
5. Both live representations are ndarray metadata with exact matching original
   descriptor dtype/shape/hash, consistent dtype strings/char/kind (`|i1,b,i`
   versus `|u1,B,u`), strides `[integer0]`, itemsize **integer1**, zero integer
   elements/nbytes and true C/F-contiguous flags. Shape/type/size/stride/hash
   changes reject. No ndarray is cast and no dtype value is normalized.
6. Both declaration/introspection provenance maps equal the three trusted hashes
   established in the strict audit: mjmodel.h `af8bbf…`, mjxmacro.h `f5bde7…`,
   introspect/structs.py `d80d62…` (full values in code/proof). Merely supplying
   matching but untrusted hashes on both sides rejects.
7. This v1 wrapper requires the preserved original strict dtype mismatch. A
   fully strict-equal cohort needs no absent-plugin mismatch wrapper and is not
   silently substituted for this proof.

The returned exception record names the one field, every condition, both original
representations and plugin populations, trusted declaration hashes and exact
other-field count. `dtype_coercion_performed=false`,
`blanket_empty_array_exemption=false`, `byte_values_changed=false`. These are
metadata comparisons only; no source buffer is converted or touched.

## Actual immutable input proof

CLI: `scripts/prove_actual_lm_portable_identity.py` has no runtime pin override.
It requires the exact original manifest002 SHA `bd187ce0…`, candidate `f6cbac3d…`,
inventory001 `41f660e6…`, original strict audit `06d4e9a6…`, Mac live receipt
`dcf1b735…`, and Linux live receipt `45590c19…` (full hashes in code/artifact).
Original producer/source eligibility remains **TRAIN12 / VAL0 / ready=false**;
newly collected sources are not auto-discovered or added to the old revision.

It reruns the original strict consumer audit into a NEW `strict_recheck/`
subdirectory, rehashing all783 pinned references and recompiling the exact XML
with exact verified asset bytes via VFS. The new strict result must be recursively
type-identical to the original blocked report. **It remains false**. All482
compiled ndarray descriptors and raw bytes are independently checked again.
The plugin-array representation matches the original live Mac receipt exactly.
The pinned current Mac declarations and binding binaries are also rehashed;
the Linux receipt source pins and literal descriptor are checked unchanged.

The new proof wrapper references the original immutable inputs and both strict
reports, records the new source hashes, and rechecks input hashes after completion.
The original candidate, manifest, producer fingerprint and first strict report
are not overwritten. New strict recheck/NPZ/provenance copies are separate audit
artifacts. Absolute Mac paths record where the wrapper was made; corresponding
fresh files are preserved under the same relative `strict_recheck/` paths in the
DATA artifact copy and remain verifiable by their recorded hashes.

Actual wrapper SHA256:
`3a89a944097ea25cd2170c84cd31471efa9fdbde75bce7c0fa070c3c06d0446d`.
It records the sole exception, exact586 other fields, 783 reverified references,
all482 arrays verified and zero Metal/native/optimizer counts.
`dependent_Metal_authorized=false`, `training_ready=false`, `admitted=false`
are intentional, not omitted evidence of readiness.

## Negative tests and reproducibility

**57 new portable-contract tests** plus five strict-gate tests pass; the combined
focused CPU suite is **91 passed, zero skipped**. Synthetic unit references have
587 fields and a test-only monkeypatch of the trusted expected-map digest; the
actual CLI has no such override and uses the immutable real candidate digest.

Negatives cover missing/extra/same-count swapped fields; altered reference,
geometry/camera/material/source/renderer/profile pins; matching but untrusted
provenance; other empty-array dtype changes; nonempty plugin shape; populated or
mistyped plugin counts; shape/hash/stride/itemsize/container/dtype-char changes;
boolean/float numeric lookalikes; additional descriptor/metadata fields; and live
receipt relabeling. Existing strict-gate regressions still reject the original
empty uint8/int8 mismatch. Positive tests prove inputs and original strict result
remain untouched, and outputs have no Metal authorization or training readiness.

Run only on the already-pinned Mac CPU cohort, into a NEW own outputs directory:

```
PYTHONPATH="$PWD/src:/tmp/lego-training-engine04-bounds/.venv/lib/python3.12/site-packages" \
 /Users/matt/lego-robot/.venv/bin/python scripts/prove_actual_lm_portable_identity.py \
 --manifest "$DATA/outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/revision-002/manifest.json" \
 --strict-audit "$DATA/outputs/actual-lm-Mac-appearance-cpu-v1/audit.json" \
 --mac-receipt "$DATA/outputs/actual-lm-Mac-binding-receipt-v1/binding_receipt.json" \
 --linux-receipt "$DATA/outputs/rust-demonstrations-v1/plugin-attr-linux-receipt-v1/receipt.json" \
 --data-root "$DATA" --output "$PWD/outputs/NEW-PORTABLE-PROOF"
```

Durable `DATA/outputs/actual-lm-portable-identity-v1/` contains the exact wrapper,
new strict recheck/NPZ/pinned producer copies, wrapper source archive, report,
test evidence and bundle. This is the handoff for independent parent validation,
not an automatic launch trigger. No consumer adapter, camera equivalence waiver,
normalization, new teacher collection or original artifact correction occurs.

## Independent CPU self-review: closed-JSON API guard

After the frozen proof was handed off, adversarial CPU review found that the
pure comparison API (not the hash-pinned JSON CLI) could accept tuple shapes or
integer/dict subclasses on BOTH expected and actual inputs: canonical JSON
hashing erases those host-language aliases. The real immutable JSON artifacts
cannot contain them, and the original CLI proof was unaffected. The API now
recursively requires exact built-in finite JSON types and rejects cycles BEFORE
canonical hashing or comparison. No accepted JSON values, exception policy,
model/render operator or artifact is changed.

Five additional regressions cover tuple shapes, integer/dict subclasses,
nonfinite values and cycles. All **67 portable+strict CPU checks** pass, and the
actual archived proof's core is independently recomputed TYPE-exact under the
new guard; its full original SHA3a89a944… remains unchanged. This additive guard
has a separate checkpoint; it does not rewrite the frozen proof/source archive
or authorize a render by itself.
