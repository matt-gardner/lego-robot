# Source-only cache-order audit — lookup/pruning-only for sub_detectors; continuation unqualified

**No new build, test, native call, World construction/deserialization/step,
solver/map/LU/interval candidate or snapshot rewrite.** Only pinned source,
existing compiled-feature receipts and captured JSON/diff paths were read.
Old77e4/f008fivepath remains RED,2cold+3BLOCKED; postcapture stream proof remains
explicitly postcapture. Source baseline: a700cef/4c5e20f. Full exact SHA256pins
and raw source-inspection receipts accompany this report in
`original52-prefix-identity-001/source-consumer-audit/`.

## 1. Complete sub_detectors use census

Actual Ograph workspace variants:448CompositeShapeCompositeShape and48
CompositeShapeShape (496workspaces;499totalmapnodes including outer maps).
No heightfield workspace occurs. Whole Parry0.17.6 `rg sub_detectors` has only
these FOUR private fields, FOUR `.entry` sites and FOUR `.retain` sites; their
derived serde uses are covered in §2. No explicit `.iter`/`.values`/`.drain`/key
iteration feeds a produced manifold vector in these modules. Implicit derived
Clone is separate (§4), not assumed allocation/iteration-layout preserving.

| Parry source (contact_manifolds_*.rs) | Private map | Keyed lookup / reuse→orderedappend | Iteration/pruning | Classification |
|---|---:|---|---|---|
| composite_shape_shape |30|90;oldvector[id]93,newindex94,push96/vacant117|155–156 timestamp-only retain|LOOKUP/PRUNING-ONLY PROVED |
| composite_shape_composite_shape |30|117;oldvector[id]120,newindex121,push123/vacant146|194–195 timestamp-only retain|LOOKUP/PRUNING-ONLY PROVED |
| heightfield_shape (not captured) |30|126;oldvector[id]129,push132/vacant142|185–186 timestamp-only retain|SOURCE-ONLY same pattern; no population claim |
| heightfield_composite_shape (not captured) |32|97;oldvector[id]100,push103/vacant124|171–172 timestamp-only retain|SOURCE-ONLY same pattern; no population claim |

Retain predicates compare detector.timestamp with new_timestamp and have no
external vector/force mutation; SubDetector contains onlymanifold_id/timestamp,
no customDrop. The occupied/vacant decisions are keyedlookup, not iteration.
In the captured composite functions, appendorder comes from QBVH visits
(composite_shape_shape152; composite_shape_composite_shape181/191), NOT map
bucket order. CONDITIONAL induction: if traversal/queryinputs, orderedoldvector,
keyed(manifold_id,timestamp) contents and validindices match, each visitedkey
chooses samebranch/index/append/timestamp; final retain removes samekeys. This
proves only the map-iteration dependency claim, NOT every condition/futurequery.
Both composite modules39–52 also replace missing/wrong-typed workspaces with a
new default workspace; that type/init branch MUST match, not be silently skipped.

## 2. Why raw serialization order can change; precise limits

Actual compiled Parry features include default/dim3/f32/serde/serde-serialize/
rustc-hash/std and NOT enhanced-determinism/parallel. Rapierdefault/dim3/f32/
serde-serialize. Existing fingerprint JSONs pin actual features, not a freshbuild.
Parry utils/hashmap.rs:53–58 aliases rustc_hash::FxHashMap when enhanced-
determinismOFF. rustc-hash2.1.4 lib.rs:42 uses stdHashMap<K,V,FxBuildHasher>;
323–328 returns FxHasher::default(),89–92 initializes hash0. **No random-seed
cause is established or required.** Enhanced-determinism would switch container
implementation; turning it on is NOT an identity repair and was not done.

serde_core1.0.230 ser/impls.rs:423–455 delegates HashMap to collect_map(self);
ser/mod.rs:1333–1342 serializes entries in actual iterator order. de/impls.rs:
1539–1546 reinserts next_entry pairs;1568–1570 constructs with cautious(sizehint)
capacity and S::default(). Oldcapacity/bucket/tombstone/insertionhistory are not
serialized. This supplies a concrete reconstruction/layout mechanism for order
change but does NOT reveal which capacity/collision/history caused each actual
map's reorder. Rawbyte noncanonicality is distinct from content/floatbit loss.
Existing captures observed28first-round/21second-round reordered subdetector
maps, no keyed changes; neither that observation nor the separate5stream proof
constitutes a continuation/opaque-state safety test.

## 3. Downstream contact-row/warm-cache order: MAY AFFECT PRODUCED ORDER

These orders MUST NOT be hidden/reordered in any identity predicate:
- ParryQBVH visitorder and orderedoldmanifoldvector; producedmanifolds are
  appended in visitation order, oldmanifold reused by storedid (§1).
- Legophys arm/coupled.rs:629–674 iterates link/body indices, obtains pair cache,
  dispatches/refreshes/refines, then674–678 enumerates manifold/point vectors.
  Row slot(i,b,mi,pi) and warm pt.data are retained at716–728. Original scalar
  sweeps iterate rows924ff; warmwriteback1129–1150 indexes cachedpoint byslot.
- pile.rs:853–866 retains/visits bodypair cache; Pair.update102–140 may select
  staticproducer or dispatch Parry. contactrows follow orderedmanifold/point
  vectors897–931; warmwriteback1039–1051 indexes key/mi/pi. These outer caches
  are BTreeMaps, NOT the opaque workspaceHashMaps.
- lib.rs:21–44 refresh_deep_pair can clear/requery complete manifolds/workspace
  when a pointdist<-0.03; tube refinement/geometry queries may also change rows.
  Source audit did NOT run these branches afterprefix or prove their future
  output bit-stable. At finite PGS ceilings roworder can matter physically.

**UNRESOLVED:** actual continuation through QBVH/query/refinement/rebuild paths,
private HashMap allocation/capacity/buckets and any uninspected process/shape
state. Hasher uncertainty is specifically narrowed here: selected FxBuildHasher
is a unit type with fixed hash0 default, not an evidenced per-map randomseed;
this does NOT establish the private bucket layout/Clone behavior. Specific narrowing: cold_static.rs254–286 GeometryCache is per-Part
OnceLock, pointer-sensitive viaArc::ptr_eq; pile.rs45–50 returns None when
parts.empty. Capturedpartslen0, so that skipped per-Part cache is ABSENT here,
not secretly certifiedequal. Do not generalize to catalogparts with that cache.

## 4. Design-only alternatives — NOT implemented, selected or executed

**A. Test-only in-memory exact fork.** Could specify deepclone of every mutable
World/Robot/Body/row/manifold/cache field, preserving orderedvectors and native
geometry references. Parry already provides ContactManifoldsWorkspace::clone
(workspace.rs90–93→clone_dyn→concrete deriveClone). But genericClone promises
key/value equivalence, NOT by itself serializedbucketorder or all-private-cache
identity. World/Robot/Body/Part do not currently offer a complete suitableClone;
manual copying risks omissions, SharedShapeArc sharing requires COW/interior-
mutation audit, and observeridentity/settlement evidence needs explicit policy.
A prospectively selected test must VERIFY original-vs-fork rawbytes/orderedbits,
no shared mutablephysicsstate, and relevant opaque conditions; do not assume it
works or introduce cached-force/state injection. No clone implementation added.

**B. Explicit new identity predicate.** Could prospectively specify equality of
all ordered physics vectors/scalars/floatbits/geometry/controller inputs, permit
ONLY the two proved workspace sub_detectors maporders to differ while requiring
identical typedkeyed contents, and separately account observationalidentity.
All non-whitelisted maporders remainstrict. This is NOT all-live-cache equality;
opaque assumptions would still need validation. Alternatively, require the
three independent firstclones to equal EACHOTHER rawbytes plus the strict keyed
original comparison, with a separately frozen OFFcontrol checking continuation
against original05evidence. Neither alternative is a selected protocol or old
bytegate waiver; no repeated cloning until convenient equality. Parent must
choose any next physical validation and preserve oldRED as historical fact.

**Reject as shortcuts:** clear/coldreset caches, normalize poses/normals, sort
manifold/point/row vectors, canonicalrewrite native snapshots, toggle dependency
features, change friction/forces/24+256ceilings, or roundtrip until idempotent.
No runtime adoption, force/spin/root certification or original52slip repair follows.
