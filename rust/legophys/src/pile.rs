use super::*;
use rapier3d::{
    na::{Isometry3, Quaternion, UnitQuaternion},
    parry::{
        bounding_volume::BoundingVolume,
        query::{
            ContactManifold, ContactManifoldsWorkspace, DefaultQueryDispatcher,
            PersistentQueryDispatcher,
        },
        shape::SharedShape,
    },
};
use serde_json::Value;
use std::{collections::BTreeMap, time::Instant};

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Part {
    pub(crate) shape: SharedShape,
    pub(crate) annuli: crate::collision::Annuli,
    center: rapier3d::na::Point3<f64>,
    inverse_inertia: M,
    friction: f64,
    /// Rolling-resistance length in scene mm (manifest metres x 1000).
    rolling_resistance: f64,
    #[cfg_attr(feature = "python", serde(skip))]
    narrow_geometry: crate::cold_static::GeometryCache,
}

pub(crate) struct Geometry<'a> {
    table: &'a SharedShape,
    shape: &'a SharedShape,
    annuli: &'a crate::collision::Annuli,
    center: rapier3d::na::Point3<f64>,
    inertia: M,
    parts: &'a [Part],
    /// Friction of static leaves appended to the table compound (leaf k+1).
    static_friction: &'a [f64],
    /// Per-leaf collision semantics of the table compound (static catalog
    /// parts' annular tubes / end clips). SOLID without static parts.
    table_annuli: &'a crate::collision::Annuli,
    /// Static catalog parts in the table compound (None without them).
    static_parts: Option<&'a StaticLeaves>,
}

/// The table compound's static catalog part leaves follow its plain-table +
/// static-box prefix. A pair whose body cannot reach a part leaf this step
/// collides with the prefix (the same shape and leaf ids as without parts,
/// so the static-face producer and its warm rows are unchanged); a pair
/// that can reach one collides with the whole compound through the general
/// producer (curved/hull/annular leaves are not static-face eligible).
pub(crate) struct StaticLeaves {
    pub(crate) prefix: SharedShape,
    /// World AABBs of the part leaves.
    pub(crate) bounds: Vec<rapier3d::parry::bounding_volume::Aabb>,
}
impl Geometry<'_> {
    /// Body-0 shape for the pair (0, b) given b's (loosened) world bounds.
    fn table_for(&self, b_bounds: &rapier3d::parry::bounding_volume::Aabb) -> &SharedShape {
        use rapier3d::parry::bounding_volume::BoundingVolume;
        match self.static_parts {
            Some(s) if !s.bounds.iter().any(|l| l.intersects(b_bounds)) => &s.prefix,
            _ => self.table,
        }
    }
}
impl Geometry<'_> {
    /// Pair friction for a manifold on body `a` (leaf `sub_a`) and `b`.
    fn pair_friction(&self, a: usize, sub_a: u32, b: usize) -> f64 {
        let fa = if a == 0 && sub_a >= 1 && (sub_a as usize) <= self.static_friction.len() {
            self.static_friction[sub_a as usize - 1]
        } else {
            self.friction(a)
        };
        fa.max(self.friction(b))
    }
    pub fn shape(&self, i: usize) -> &SharedShape {
        if i == 0 {
            self.table
        } else if self.parts.is_empty() {
            self.shape
        } else {
            &self.parts[i - 1].shape
        }
    }
    fn prepared(&self, i: usize) -> Option<&crate::cold_static::GeometryCache> {
        if i == 0 || self.parts.is_empty() {
            None
        } else {
            Some(&self.parts[i - 1].narrow_geometry)
        }
    }
    pub fn annuli(&self, i: usize) -> &crate::collision::Annuli {
        if i == 0 {
            self.table_annuli
        } else if self.parts.is_empty() {
            self.annuli
        } else {
            &self.parts[i - 1].annuli
        }
    }
    pub fn center(&self, i: usize) -> rapier3d::na::Point3<f64> {
        if self.parts.is_empty() {
            self.center
        } else if i == 0 {
            rapier3d::na::Point3::origin()
        } else {
            self.parts[i - 1].center
        }
    }
    fn inertia(&self, i: usize) -> M {
        if self.parts.is_empty() {
            self.inertia
        } else {
            self.parts[i - 1].inverse_inertia
        }
    }
    fn rolling_resistance(&self, i: usize) -> f64 {
        if i == 0 || self.parts.is_empty() {
            0.
        } else {
            self.parts[i - 1].rolling_resistance
        }
    }
    fn friction(&self, i: usize) -> f64 {
        if i == 0 {
            1.
        } else if self.parts.is_empty() {
            0.5
        } else {
            self.parts[i - 1].friction
        }
    }
}

#[derive(Default, Clone)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Pair {
    manifolds: Vec<ContactManifold<(), V>>,
    workspace: Option<ContactManifoldsWorkspace>,
    /// Whether cached witnesses came from the explicit static-face producer.
    static_face_rows: bool,
    /// Last tick's anchored curved-support rows (subshape1, subshape2,
    /// body-1 witness, solved impulse): their warm start (spin_predict::
    /// curved_anchor_enabled).
    /// Snapshot formats 6/7 predate this field (bincode is positional, so
    /// serde(default) cannot apply): under `legacy_snapshot::active()` it is
    /// neither read nor written and restores empty.
    #[cfg_attr(feature = "python", serde(serialize_with = "legacy_snapshot::ser_curved_warm", deserialize_with = "legacy_snapshot::de_curved_warm"))]
    curved_warm: Vec<(u32, u32, rapier3d::na::Point3<f32>, V)>,
    /// Leaf pairs regenerated by normal_stale last tick, and those shown to
    /// have a non-unique cold normal. They steer the next tick's regeneration,
    /// so they are part of the continuation state: serialised from snapshot
    /// format 10 (restore_continuation_identity, s1747); older formats restore
    /// them empty.
    #[cfg_attr(feature = "python", serde(serialize_with = "legacy_snapshot::ser_nstale", deserialize_with = "legacy_snapshot::de_nstale"))]
    nstale_last: Vec<(u32, u32)>,
    #[cfg_attr(feature = "python", serde(serialize_with = "legacy_snapshot::ser_nstale", deserialize_with = "legacy_snapshot::de_nstale"))]
    nstale_degenerate: Vec<(u32, u32)>,
}

/// Snapshot layout switch for older formats (thread-local, scoped).
/// Format 8 added `Pair::curved_warm`; format 9 `Annuli::stud_fillets`;
/// format 10 `Pair::nstale_last` / `Pair::nstale_degenerate`.
#[cfg(feature = "python")]
pub(crate) mod legacy_snapshot {
    use super::V;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::cell::Cell;
    use std::collections::BTreeMap;
    type Warm = Vec<(u32, u32, rapier3d::na::Point3<f32>, V)>;
    pub(crate) const CURRENT: u8 = 10;
    thread_local!(static VERSION: Cell<u8> = const { Cell::new(CURRENT) });
    fn version() -> u8 {
        VERSION.with(|l| l.get())
    }
    /// Pre-format-8 layout active (no `Pair::curved_warm`).
    pub(crate) fn active() -> bool {
        version() < 8
    }
    /// Run `f` with the layout of snapshot format `v`.
    pub(crate) fn with_version<R>(v: u8, f: impl FnOnce() -> R) -> R {
        struct Reset(u8);
        impl Drop for Reset {
            fn drop(&mut self) {
                VERSION.with(|l| l.set(self.0));
            }
        }
        let _reset = Reset(VERSION.with(|l| l.replace(v)));
        f()
    }
    /// Run `f` with the format-6/7 layout (no `Pair::curved_warm`).
    pub(crate) fn with<R>(f: impl FnOnce() -> R) -> R {
        with_version(7, f)
    }
    pub(crate) fn ser_curved_warm<S: Serializer>(w: &Warm, s: S) -> Result<S::Ok, S::Error> {
        if active() { s.serialize_unit() } else { w.serialize(s) }
    }
    pub(crate) fn de_curved_warm<'de, D: Deserializer<'de>>(d: D) -> Result<Warm, D::Error> {
        if active() { Ok(Warm::new()) } else { Warm::deserialize(d) }
    }
    pub(crate) fn ser_fillets<S: Serializer>(w: &BTreeMap<u32, f32>, s: S) -> Result<S::Ok, S::Error> {
        if version() < 9 { s.serialize_unit() } else { w.serialize(s) }
    }
    pub(crate) fn de_fillets<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<u32, f32>, D::Error> {
        if version() < 9 { Ok(BTreeMap::new()) } else { BTreeMap::deserialize(d) }
    }
    pub(crate) fn ser_nstale<S: Serializer>(w: &Vec<(u32, u32)>, s: S) -> Result<S::Ok, S::Error> {
        if version() < 10 { s.serialize_unit() } else { w.serialize(s) }
    }
    pub(crate) fn de_nstale<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(u32, u32)>, D::Error> {
        if version() < 10 { Ok(Vec::new()) } else { Vec::deserialize(d) }
    }
}
/// A cached manifold whose normal disagrees with the exact leaf-pair normal at
/// the current poses by more than parry's own 1 degree coherence angle (s1641:
/// a tile that slid flat onto a stud cap kept the 6.3 degree rim normal it was
/// created with; F1 judges witnesses against that same normal, so it never
/// noticed, and the tilted rows held the tile on a slope past its friction
/// angle). Only touching manifolds (deepest witness within the 5 um slop).
fn normal_stale(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    m: &ContactManifold<(), V>,
) -> bool {
    let Some(deep) = m.points.iter().map(|p| p.dist).min_by(f32::total_cmp) else { return false };
    if deep > 0.005 {
        return false;
    }
    let (Some(l1), Some(l2)) = (crate::collision::leaf(first, m.subshape1), crate::collision::leaf(second, m.subshape2)) else {
        return false;
    };
    let local = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
    // Compare with what a cold regeneration of this leaf pair would produce
    // (not the GJK/EPA normal: parry's manifold normal for curved leaves
    // legitimately differs from it, and regenerating toward it every tick
    // flickers). Stale = the cold manifold's normal disagrees.
    use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
    let mut fresh: Vec<ContactManifold<(), V>> = Vec::new();
    let _ = DefaultQueryDispatcher.contact_manifolds(&local, l1.as_ref(), l2.as_ref(), 0.005, &mut fresh, &mut None);
    let Some(f) = fresh.iter().filter(|f| !f.points.is_empty()).min_by(|a, b| {
        let da = a.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min);
        let db = b.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min);
        da.total_cmp(&db)
    }) else {
        return false;
    };
    let Some(cached) = m.local_n1.try_normalize(1e-6) else { return false };
    let Some(cold) = f.local_n1.try_normalize(1e-6) else { return false };
    // Both in the subshape-1 frame (leaf-pair query in that frame).
    cached.dot(&cold) < 1f32.to_radians().cos()
}

/// A cached manifold whose deepest witness is shallower than the exact
/// convex depth of its leaf pair by more than the 5 um contact slop: parry's coherence reuse missed a deeper
/// feature (s1133 baseplate corner, 1.64 mm).
fn depth_stale(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    m: &ContactManifold<(), V>,
) -> bool {
    let Some(deep) = m.points.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)) else { return false };
    let Some(l2) = crate::collision::leaf(second, m.subshape2) else { return false };
    // Curved leaves are F1's (and annular tubes tube::refine's) business.
    if rolls(l2) || crate::collision::leaf(first, m.subshape1).is_some_and(rolls) {
        return false;
    }
    let local = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
    let Some(l1) = crate::collision::leaf(first, m.subshape1) else { return false };
    // Exact convex depth of this leaf pair (GJK/EPA) vs the cached deepest
    // witness.
    let Ok(Some(c)) = rapier3d::parry::query::contact(&Isometry3::identity(), l1.as_ref(), &local, l2.as_ref(), 0.) else {
        return false;
    };
    let stale = c.dist < 0. && c.dist < deep.dist - 0.005;
    if stale && crate::env_flag!("LEGOPHYS_DIAG_DEPTH_STALE") {
        use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
        let mut fresh: Vec<ContactManifold<(), V>> = Vec::new();
        let _ = DefaultQueryDispatcher.contact_manifolds(&local, l1.as_ref(), l2.as_ref(), 0.02, &mut fresh, &mut None);
        let f = fresh.iter().flat_map(|m| m.points.iter()).map(|p| p.dist).fold(f32::INFINITY, f32::min);
        eprintln!("DSTALE sub ({},{}) cached_um {:.2} epa_um {:.2} fresh_um {:.2} kinds {:?}/{:?}", m.subshape1, m.subshape2,
            deep.dist * 1e3, c.dist * 1e3, f * 1e3, l1.shape_type(), l2.shape_type());
    }
    stale
}

/// Curved convex leaves whose support point moves continuously with rotation.
fn f1_stale(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    m: &ContactManifold<(), V>,
) -> bool {
    use rapier3d::parry::shape::SupportMap;
    // Drift of a curved leaf's cached witness `w` from its current support
    // point along `n` (leaf frame). Cylinders are measured exactly: a side
    // contact's support is a generator line (compare in the cross-section),
    // a flat cap contact has a disc support (never stale), a tilted cap
    // contact has a unique rim point. Other curved leaves: always stale.
    let lag = |leaf: Option<&SharedShape>, n: rapier3d::na::Vector3<f32>, w: rapier3d::na::Point3<f32>| -> Option<f32> {
        let l = leaf?;
        if !rolls(l) {
            return Some(0.);
        }
        let c = l.as_cylinder()?;
        let n = n.try_normalize(1e-6)?;
        let s = c.local_support_point(&n);
        if n.y.abs() > 0.5 {
            return Some(if n.y.abs() > 0.999 { 0. } else { (s - w).norm() });
        }
        Some(rapier3d::na::Vector2::new(s.x - w.x, s.z - w.z).norm())
    };
    let (l1, l2) = (crate::collision::leaf(first, m.subshape1), crate::collision::leaf(second, m.subshape2));
    if !(l1.is_some_and(rolls) || l2.is_some_and(rolls)) {
        return false;
    }
    if m.points.is_empty() {
        return true;
    }
    let local = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
    // The cached normal is fixed in the leaf that generated it, so it only
    // tracks the current geometry on a non-rolling (flat) leaf. When leaf 2
    // is flat and leaf 1 curved, derive both from local_n2; measuring a curved
    // leaf's support along its own cached normal always finds the cached
    // witness current (s1005: a 1x1 brick wall rocking on a stud rim kept a
    // rim witness whose recomputed gap reached -7.8 um, and the correction
    // pumped the rocking against rolling resistance for 10 s).
    let (n1, n2) = if !l2.is_some_and(rolls) && l1.is_some_and(rolls) && m.local_n2.norm_squared() > 0.5 {
        (local.transform_vector(&-m.local_n2), m.local_n2)
    } else {
        (m.local_n1, local.inverse_transform_vector(&-m.local_n1))
    };
    // A tilted cap contact has a unique support (rim) point, but parry
    // clips a multi-point patch on the cap; only the rim point can coincide
    // with the support, so a tilted-cap leaf is current when its nearest
    // witness is (min over points). Generator/other leaves: every point.
    let rim = |leaf: Option<&SharedShape>, n: rapier3d::na::Vector3<f32>| {
        leaf.and_then(|l| l.as_cylinder()).is_some() && n.try_normalize(1e-6).is_some_and(|n| n.y.abs() > 0.5 && n.y.abs() <= 0.999)
    };
    let side = |leaf: Option<&SharedShape>, n: rapier3d::na::Vector3<f32>, sel: fn(&rapier3d::parry::query::TrackedContact<V>) -> rapier3d::na::Point3<f32>| -> Option<f32> {
        let mut it = m.points.iter().map(|p| lag(leaf, n, sel(p)));
        if rim(leaf, n) {
            it.try_fold(f32::INFINITY, |a, l| l.map(|l| a.min(l)))
        } else {
            it.try_fold(0f32, |a, l| l.map(|l| a.max(l)))
        }
    };
    match (side(l1, n1, |p| p.local_p1), side(l2, n2, |p| p.local_p2)) {
        (Some(a), Some(b)) => a.max(b) > 0.005,
        _ => true,
    }
}

/// Pair manifolds recomputed cold after a caught parry panic (warm retry).
pub static WARM_RETRIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// parry 0.17's polyhedral manifold (pfm_pfm, 3D) appends GJK's closest point
/// with UNKNOWN feature ids after the clipped feature contacts and never checks
/// it against them; when that point IS a clipped vertex (vertex-face contact)
/// the manifold carries the same witness twice, a rank-deficient row pair.
/// Remove the UNKNOWN-feature point when a feature point has bit-identical
/// local points on both bodies (exact duplicate only; no distance threshold).
/// The kept witness keeps an exact copy of its own warm impulse once (summing
/// copies compounds per substep, see merge_coincident / s1716) and the sum of
/// distinct impulses, plus the deeper of the two (marginally different) gaps;
/// only the rank-deficient second row goes.
pub(crate) fn drop_gjk_duplicates(manifolds: &mut [rapier3d::parry::query::ContactManifold<(), V>]) {
    use rapier3d::parry::shape::PackedFeatureId;
    for m in manifolds.iter_mut() {
        let mut k = 0;
        while k < m.points.len() {
            let p = &m.points[k];
            let twin = (p.fid1 == PackedFeatureId::UNKNOWN && p.fid2 == PackedFeatureId::UNKNOWN)
                .then(|| m.points.iter().position(|q| q.fid1 != PackedFeatureId::UNKNOWN
                    && q.local_p1 == p.local_p1 && q.local_p2 == p.local_p2))
                .flatten();
            if let Some(j) = twin {
                let q = m.points.remove(k);
                let j = if j > k { j - 1 } else { j };
                // Same rule as merge_coincident (s1716): an exact copy of the
                // kept row's warm impulse is kept once, never summed; distinct
                // loads are summed (LEGOPHYS_MERGE_SUM_WARM=1: always sum).
                let (a_, b_) = (m.points[j].data, q.data);
                let copies = (a_ - b_).norm() <= 1e-6 * a_.norm().max(b_.norm());
                if crate::env_flag!("LEGOPHYS_MERGE_SUM_WARM") || !copies {
                    m.points[j].data += q.data;
                }
                m.points[j].dist = m.points[j].dist.min(q.dist);
            } else {
                k += 1;
            }
        }
    }
}

/// Merge witnesses closer than 10 um on both bodies (keep the deeper); see the
/// s419 note at the call site.
///
/// Warm start of the merged row: witnesses carrying the SAME warm impulse
/// (relative difference <= 1e-6) are copies of ONE previous solved row and
/// keep it once; witnesses carrying different impulses are distinct rows that
/// became coincident and keep their sum. Parry's manifold update can hand the
/// surviving merged row's impulse to every regenerated witness of the group,
/// and summing those copies doubled the row's warm start every substep (s1716
/// on 0.6.16: 92593 squeezed in 87079p01, a self-cancelling side load grown
/// x2 per substep / ~x1.7 per tick to 2.1 Ns, released as 16 mJ, 51739 at
/// 3.2 m/s). Keeping the max for distinct rows instead (first version of this
/// fix) under-warmed a rolling line contact: cylinder_rolls_down_10deg rolled
/// at 0.83 instead of 1.095 m/s^2 (23.8 % error).
/// LEGOPHYS_MERGE_SUM_WARM=1 restores the 0.6.16 sum.
pub(crate) fn merge_coincident(points: &mut Vec<rapier3d::parry::query::TrackedContact<V>>) {
    let sum = crate::env_flag!("LEGOPHYS_MERGE_SUM_WARM");
    let mut k = 0;
    while k < points.len() {
        let mut j = k + 1;
        while j < points.len() {
            let (pk, pj) = (&points[k], &points[j]);
            if (pj.local_p1 - pk.local_p1).norm_squared() < 1e-4 && (pj.local_p2 - pk.local_p2).norm_squared() < 1e-4 {
                let q = points.swap_remove(j);
                // Provenance (s1716): parry hands a previous row's warm impulse
                // to the new witnesses with the same feature pair, so two
                // witnesses with the same KNOWN (fid1, fid2) both inherited from
                // one previous row: keep it once (the larger, if one witness
                // got none). Without known feature ids, exact value copies are
                // treated as one row. Anything else is distinct rows that became
                // coincident (a rolling line contact): keep the sum, their
                // combined load (cylinder_rolls_down_10deg).
                use rapier3d::parry::shape::PackedFeatureId as Fid;
                let (a_, b_) = (points[k].data, q.data);
                let known = points[k].fid1 != Fid::UNKNOWN && points[k].fid2 != Fid::UNKNOWN;
                let same_row = points[k].fid1 == q.fid1 && points[k].fid2 == q.fid2;
                let copies = (a_ - b_).norm() <= 1e-6 * a_.norm().max(b_.norm());
                let one_row = if known { same_row } else { copies };
                if crate::env_flag!("LEGOPHYS_DIAG_MERGE_FIDS") && a_.norm() + b_.norm() > 0. {
                    eprintln!("MERGEFID known {known} same_row {same_row} copies {copies} |a| {:.3e} |b| {:.3e}", a_.norm(), b_.norm());
                }
                let data = if sum || !one_row { a_ + b_ } else if b_.norm() > a_.norm() { b_ } else { a_ };
                if q.dist < points[k].dist {
                    points[k] = q;
                }
                points[k].data = data;
            } else {
                j += 1;
            }
        }
        k += 1;
    }
}

/// Curved convex leaves whose support point moves continuously with rotation.
fn rolls(shape: &SharedShape) -> bool {
    use rapier3d::parry::shape::ShapeType::*;
    let curved = |s: &dyn rapier3d::parry::shape::Shape| {
        matches!(
            s.shape_type(),
            Cylinder | Cone | Capsule | RoundCylinder | RoundCone | RoundCuboid | RoundConvexPolyhedron
        )
    };
    match shape.as_compound() {
        Some(c) => c.shapes().iter().any(|(_, s)| curved(s.as_ref())),
        None => curved(shape.as_ref()),
    }
}

impl Pair {
    fn update(
        &mut self,
        first: &SharedShape,
        second: &SharedShape,
        relative: &Isometry3<f64>,
        legacy_relative: &Isometry3<f32>,
        static_face_eligible: bool,
        prepared: Option<&crate::cold_static::GeometryCache>,
    ) {
        self.update_with(first, second, relative, legacy_relative, static_face_eligible, prepared, 0.02, false, false)
    }
    /// F2: `prediction` exceeds 0.02 only when the pair can close by more
    /// than that in one step; the general narrow phase then reports
    /// not-yet-touching witnesses so they can act as speculative contacts.
    #[allow(clippy::too_many_arguments)]
    fn update_with(
        &mut self,
        first: &SharedShape,
        second: &SharedShape,
        relative: &Isometry3<f64>,
        legacy_relative: &Isometry3<f32>,
        static_face_eligible: bool,
        prepared: Option<&crate::cold_static::GeometryCache>,
        prediction: f32,
        catalog: bool,
        scoped_f1: bool,
    ) {
        if static_face_eligible {
            let old = if self.static_face_rows {
                self.manifolds.as_slice()
            } else {
                &[]
            };
            // T1: the static-face producer uses the same swept prediction as
            // every other pair. A fixed 0.02 mm band emitted no speculative
            // row for a fast body, which then skipped the table in one step
            // (or stopped inside it and exited through the bottom face).
            // prediction == 0.02 for every body slower than the band, so the
            // slow path is unchanged. Off: LEGOPHYS_TABLE_FIXED_PREDICTION=1.
            let band = if table_fixed_prediction() || prediction <= 0.02 { 0.02 } else { f64::from(prediction) };
            if let Some(rows) = crate::static_manifold::generate_cached(
                first, second, relative, band, old, prepared,
            ) {
                self.manifolds = rows;
                self.workspace = None;
                self.static_face_rows = true;
                return;
            }
        }
        if self.static_face_rows {
            // Producer switches cannot reinterpret another method's feature IDs,
            // witnesses, workspace or warm impulses.
            self.manifolds.clear();
            self.workspace = None;
            self.static_face_rows = false;
        }
        if catalog && (rolls(first) || rolls(second)) {
            // F1: parry reuses cached witnesses while the relative rotation is
            // under 1 degree. On a curved support the stale body-fixed witness
            // trails the true support point by up to r*1deg, so the normal load
            // applies a rolling torque that injects energy. Force regeneration
            // (failing parry's normal-coherence test) while keeping the old
            // points for its feature-id warm-start transfer.
            //
            // Scoped (all catalog scenes, robot included): F1 applies only to manifolds
            // whose own leaf is curved, and only when a curved leaf's cached
            // witness has drifted from that leaf's current support point by
            // more than the 5 um contact slop. Whole-compound per-tick
            // regeneration (every Lego part has stud cylinders) made parry
            // rebuild every leaf pair from scratch each tick; near touching
            // that output is unstable (cylinder cap = square along the noisy
            // GJK direction), giving one-tick load dropouts: s416 mid-settle
            // 90498pt0/6180p03 load 97 -> 14 at ticks 141/171, s401_mid_cut
            // free-fall ratchet 3.36 mm (Rapier 3.5e-11; scoped 4.8e-10).
            for m in &mut self.manifolds {
                if scoped_f1 && !f1_stale(first, second, legacy_relative, m) {
                    continue;
                }
                // A zero normal fails the coherence dot test for every
                // relative rotation (copying n1 does not when R*n1 = -n1).
                m.local_n2 = rapier3d::na::Vector3::zeros();
            }
        }
        if catalog && !crate::env_flag!("LEGOPHYS_NO_NORMAL_STALE") {
            // Normal-stale manifolds (s1641): see normal_stale. Regenerate
            // exactly as F1 / depth-stale do.
            let mut now = Vec::new();
            let present: Vec<(u32, u32)> = self.manifolds.iter().map(|m| (m.subshape1, m.subshape2)).collect();
            self.nstale_degenerate.retain(|k| present.contains(k));
            for m in &mut self.manifolds {
                if normal_stale(first, second, legacy_relative, m) {
                    let key = (m.subshape1, m.subshape2);
                    // Stale again right after its own regeneration: the leaf
                    // pair's cold normal is itself not unique (flat/edge
                    // contacts with several valid normals, picked by pose
                    // noise; s401_3846 regenerated 70% of ticks). Keep the
                    // manifold for as long as the leaf pair stays in contact.
                    if self.nstale_degenerate.contains(&key) {
                        continue;
                    }
                    if self.nstale_last.contains(&key) {
                        self.nstale_degenerate.push(key);
                        continue;
                    }
                    now.push(key);
                    if crate::env_flag!("LEGOPHYS_DIAG_NORMAL_STALE") {
                        eprintln!("NSTALE sub ({},{})", m.subshape1, m.subshape2);
                    }
                    m.local_n2 = rapier3d::na::Vector3::zeros();
                }
            }
            self.nstale_last = now;
        }
        if catalog && !crate::env_flag!("LEGOPHYS_NO_DEPTH_STALE") {
            // Depth-stale manifolds (s1133): parry keeps cached feature
            // witnesses while the relative rotation is under 1 degree. A
            // baseplate that landed with one corner 1.64 mm into the table
            // kept a two-point manifold at +2..+4 um and was then motionless
            // for 12 s: no row ever saw the corner, so neither the solve nor
            // F4 could depenetrate it (a cold rebuild does). If the leaf's
            // exact support along the manifold normal lies deeper than the
            // manifold's deepest witness by more than the 5 um contact slop,
            // the cached manifold is stale: force regeneration exactly as F1.
            for m in &mut self.manifolds {
                if depth_stale(first, second, legacy_relative, m) {
                    m.local_n2 = rapier3d::na::Vector3::zeros();
                }
            }
        }
        let _parry = crate::narrow_profile::Span::new(5);
        let face_clip = catalog && !crate::env_flag!("LEGOPHYS_DIAG_NO_FACE_CLIP");
        let old = if face_clip { self.manifolds.clone() } else { Vec::new() };
        // parry's EPA can panic (empty face heap) on a degenerate simplex,
        // e.g. exact touching seeded from a cached normal. Retry once cold
        // (no cached normals, points or workspace) instead of aborting.
        let warm = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            DefaultQueryDispatcher.contact_manifolds(
                legacy_relative,
                first.as_ref(),
                second.as_ref(),
                prediction,
                &mut self.manifolds,
                &mut self.workspace,
            )
        }));
        if !matches!(warm, Ok(Ok(()))) {
            WARM_RETRIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.manifolds.clear();
            self.workspace = None;
            DefaultQueryDispatcher
                .contact_manifolds(
                    legacy_relative,
                    first.as_ref(),
                    second.as_ref(),
                    prediction,
                    &mut self.manifolds,
                    &mut self.workspace,
                )
                .unwrap();
        }
        if catalog {
            // FN2: exact SAT face normal for shallow polyhedral face contacts
            // (parry's near-zero GJK normal is up to 9 deg off); points kept.
            crate::face_normal::correct_poly(first.as_ref(), second.as_ref(), legacy_relative, prediction, &mut self.manifolds);
        }
        if face_clip {
            // 0.6.10: parry truncates hull support faces to 4 vertices; rebuild
            // hull-face leaf manifolds from the full face (face_clip.rs).
            crate::face_clip::refine(first.as_ref(), second.as_ref(), legacy_relative, prediction, &mut self.manifolds, &old);
        }
        if catalog && !crate::env_flag!("LEGOPHYS_NO_PILE_SEAM_NORMAL") {
            // Single-point rows on an internal flush seam of a compound part take
            // the union's face normal (seam.rs). Off: LEGOPHYS_NO_PILE_SEAM_NORMAL=1.
            let n = crate::seam::fix(first.as_ref(), second.as_ref(), legacy_relative, &mut self.manifolds);
            if n > 0 && crate::env_flag!("LEGOPHYS_DIAG_SEAM") { eprintln!("SEAM fixed {n}"); }
        }
        if catalog && !crate::env_flag!("LEGOPHYS_NO_CURVED_DEPTH") {
            curved_depth_guard(first, second, legacy_relative, &mut self.manifolds);
        }
    }
}

/// s1647 (u8201 stud vs 3008 wall): parry regenerated a cylinder-box manifold
/// whose normal turned 17.7 degrees and whose deepest witness was +6.6 um,
/// while the exact convex contact at the same poses is 2.4 um deep (dense CAD
/// sampling agrees): the pair carried no row for two ticks and the brick
/// slipped 0.5 mm. depth_stale skips curved leaves (F1's business), and a
/// forced regeneration reproduces the same miss. For a curved leaf pair whose
/// deepest witness is shallower than the exact GJK/EPA contact by more than
/// the 5 um contact slop, replace the manifold's normal and witnesses with the
/// exact contact (one row; warm start of the deepest old witness kept).
/// Off: LEGOPHYS_NO_CURVED_DEPTH=1.
fn curved_depth_guard(first: &SharedShape, second: &SharedShape, relative: &Isometry3<f32>, manifolds: &mut [ContactManifold<(), V>]) {
    for m in manifolds.iter_mut() {
        let (Some(l1), Some(l2)) = (crate::collision::leaf(first, m.subshape1), crate::collision::leaf(second, m.subshape2)) else { continue };
        if !(rolls(l1) || rolls(l2)) {
            continue;
        }
        let deep = m.points.iter().map(|p| p.dist).fold(f32::INFINITY, f32::min);
        let local = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        if tube::apart(l1, l2, &local, 0.005) {
            continue;
        }
        let Ok(Some(c)) = rapier3d::parry::query::contact(&Isometry3::identity(), l1.as_ref(), &local, l2.as_ref(), 0.005) else { continue };
        if !(c.dist < deep - 0.005) {
            continue;
        }
        if crate::env_flag!("LEGOPHYS_DIAG_CURVED_DEPTH") {
            eprintln!("CDEPTH sub ({},{}) manifold_um {:.2} exact_um {:.2} pts {}", m.subshape1, m.subshape2, deep * 1e3, c.dist * 1e3, m.points.len());
        }
        let warm = m.points.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)).map(|p| p.data).unwrap_or_default();
        let mut p = rapier3d::parry::query::TrackedContact::new(
            c.point1,
            local.inverse() * c.point2,
            rapier3d::parry::shape::PackedFeatureId::UNKNOWN,
            rapier3d::parry::shape::PackedFeatureId::UNKNOWN,
            c.dist,
        );
        p.data = warm;
        m.local_n1 = *c.normal1;
        m.local_n2 = local.rotation.inverse() * *c.normal2;
        m.points.clear();
        m.points.push(p);
    }
}
pub(crate) mod near;
mod problem_dump;
pub(crate) mod rest;
mod still;
#[cfg(all(feature = "python", not(test)))]
mod python;
#[cfg(all(feature = "python", test))]
pub(crate) mod python;

#[cfg(test)]
mod reference_suite;
#[cfg(test)]
mod reference_dry_friction;

#[cfg(test)]
mod checks {
    use super::*;
    #[test]
    fn drop_gjk_duplicates_removes_parrys_repeated_vertex_witness() {
        // push_pile_v4_0001 jaw (link 4 ConvexPolyhedron leaf 6) vs 3010
        // Cuboid leaf 2 at t 11.2640, exactly as parry 0.17 pfm_pfm returned
        // it (LEGOPHYS_DIAG_ARM_STAGE, before any legophys stage): four
        // clipped feature witnesses plus GJK's closest point appended with
        // UNKNOWN features, bit-identical to the first. (A cold re-query of
        // the captured leaf pose does not reproduce the bit-exact repeat,
        // which needs parry's warm GJK seed and the full-precision pose, so
        // the manifold itself is the fixture.)
        use rapier3d::na::Point3;
        use rapier3d::parry::query::{ContactManifold, TrackedContact};
        use rapier3d::parry::shape::PackedFeatureId;
        let fid = |v: u32| PackedFeatureId(v);
        let mut m = ContactManifold::<(), V>::with_data(6, 2, ());
        let q2 = Point3::new(0.5f32, -0.8, 1.6);
        for (d, p, f1, f2, w) in [
            (-2.0851898e-4f32, [-3.7428546f32, 3.3331518, 37.99939], fid(2147484575), fid(2147483890), 1.0),
            (1.6291544e-3, [-3.7268014, 3.3994567, 38.002167], fid(2147484955), fid(2147483890), 0.5),
            (0.6092394, [-3.613675, 2.8552303, 39.443085], fid(2147484575), fid(2147483899), 0.0),
            (0.6175335, [-3.541206, 3.1545515, 39.455612], fid(2147484955), fid(2147483899), 0.0),
            (-2.0863028e-4, [-3.7428546, 3.3331518, 37.99939], PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, 2.0),
        ] {
            let mut t = TrackedContact::new(Point3::from(p), if f1 == PackedFeatureId::UNKNOWN || p[2] < 38.0 { q2 } else { Point3::new(p[0], p[1], 0.) }, f1, f2, d);
            t.data = V::new(0., 0., w);
            m.points.push(t);
        }
        let mut ms = vec![m];
        drop_gjk_duplicates(&mut ms);
        let pts = &ms[0].points;
        assert_eq!(pts.len(), 4, "exactly the GJK copy is removed");
        assert!(pts.iter().all(|p| p.fid1 != PackedFeatureId::UNKNOWN), "only feature witnesses remain");
        assert!((pts.iter().map(|p| p.data.z).sum::<f64>() - 3.5).abs() < 1e-12, "distinct warm loads conserved");
        let kept = pts.iter().find(|p| p.local_p1 == Point3::new(-3.7428546, 3.3331518, 37.99939)).unwrap();
        assert!((kept.dist - -2.0863028e-4).abs() < 1e-12, "deeper gap kept");
        // a lone UNKNOWN point (no feature twin) is kept
        let mut lone = ContactManifold::<(), V>::with_data(0, 0, ());
        lone.points.push(TrackedContact::new(Point3::origin(), Point3::origin(), PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, -1e-3));
        let mut ls = vec![lone];
        drop_gjk_duplicates(&mut ls);
        assert_eq!(ls[0].points.len(), 1);
    }
    #[test]
    fn merge_coincident_collapses_bit_identical_arm_witnesses() {
        // push_pile_v4_0001: the jaw (link 4) vs 3010 manifold carried two
        // bit-identical witnesses at -0.2085 um; the arm path now merges
        // them (arm/coupled.rs) as the pile path does. Keep the deeper one,
        // sum distinct warm starts (exact copies are kept once, s1716), leave distinct
        // witnesses alone.
        use rapier3d::na::Point3;
        use rapier3d::parry::{query::TrackedContact, shape::PackedFeatureId};
        let mk = |p: [f32; 3], q: [f32; 3], d: f32, w: f64| {
            let mut t = TrackedContact::new(Point3::from(p), Point3::from(q), PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, d);
            t.data = V::new(0., 0., w);
            t
        };
        let a = [-3.7428546f32, 3.3331518, 37.99939];
        let b = [-0.8, 0.8, 1.2f32];
        let mut pts = vec![
            mk(a, b, -2.0851898e-4, 1.0),
            mk([-3.7268014, 3.3994567, 38.002167], [-0.7, 0.9, 1.2], 1.6291544e-3, 0.5),
            mk([-3.613675, 2.8552303, 39.443085], [0.6, 0.1, 1.2], 0.6092394, 0.0),
            mk(a, b, -2.0863028e-4, 2.0),
        ];
        merge_coincident(&mut pts);
        assert_eq!(pts.len(), 3, "bit-identical pair must merge, distinct witnesses stay");
        let m = pts.iter().find(|p| (p.local_p1 - Point3::from(a)).norm() < 1e-6).unwrap();
        assert!((m.dist - -2.0863028e-4).abs() < 1e-12, "keeps the deeper witness");
        assert!((m.data.z - 3.0).abs() < 1e-12, "sums distinct warm starts");
    }
    #[test]
    fn cc1_missed_only_when_post_band_reaches_a_new_neighbour() {
        use rapier3d::parry::bounding_volume::Aabb;
        use rapier3d::na::Point3;
        let bx = |x: f32| Aabb::new(Point3::new(x, 0., 0.), Point3::new(x + 1., 1., 1.));
        // static floor far away, body 1 at x=0, neighbour 2 with a 1.0 mm gap.
        let aabbs = [Aabb::new(Point3::new(-50., -50., -60.), Point3::new(50., 50., -50.)), bx(0.), bx(2.)];
        // faster than predicted but still short of the neighbour: covered.
        assert!(!cc1_missed(&aabbs, &[0., 0.02, 0.02], &[0., 0.4, 0.02]));
        // post-solve sweep reaches a neighbour the rows never saw: miss.
        assert!(cc1_missed(&aabbs, &[0., 0.02, 0.02], &[0., 1.2, 0.02]));
        // neighbour already within the pre band: rows exist, no miss.
        assert!(!cc1_missed(&aabbs, &[0., 1.1, 0.02], &[0., 3.0, 0.02]));
        // slower than predicted never fires.
        assert!(!cc1_missed(&aabbs, &[0., 3.0, 0.02], &[0., 1.2, 0.02]));
        // per-body flags, exact distance veto: the box reaches the neighbour
        // but the shapes' true distance is beyond the post-solve bands.
        let pre = [0., 0.02, 0.02];
        let post = [0., 1.2, 0.02];
        assert_eq!(cc1_missed_bodies(&aabbs, &pre, &post, |_, _, _, _| true), vec![false, true, false]);
        assert_eq!(cc1_missed_bodies(&aabbs, &pre, &post, |_, _, _, _| false), vec![false, false, false]);
    }
    #[test]
    fn ring_and_seated_hold() {
        let shape = tube::brick();
        let mass = tube::mass(&shape);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        for seated in [false, true] {
            // Narrow support clears all shell walls. One centered stud per bore.
            let mut base = vec![(
                Isometry3::translation(0., 0., -1.),
                SharedShape::cuboid(12., 4., 1.),
            )];
            if seated {
                for x in [-8., 0., 8.] {
                    let mut pose = Isometry3::translation(x, 0., 0.8);
                    pose.rotation = UnitQuaternion::from_scaled_axis(
                        Vector3::x() * std::f32::consts::FRAC_PI_2,
                    );
                    base.push((pose, SharedShape::cylinder(0.8, 2.4)));
                }
            }
            let table = SharedShape::compound(base);
            let start = Isometry3::translation(0., 0., 9.6);
            let mut poses = [Isometry3::identity(), start];
            let mut bodies = [0., 1.].map(|inverse_mass| Body {
                velocity: V::zeros(),
                spin: V::zeros(),
                inverse_mass,
                inverse_inertia: M::zeros(),
            });
            let mut cache = BTreeMap::new();
            let mut drift = 0f64;
            let mut depth = 0f32;
            for _ in 0..5000 {
                depth = depth.max(advance(
                    &table,
                    &shape,
                    shape.annuli(),
                    &mut poses,
                    &mut bodies,
                    &mut cache,
                    mass.local_com.cast(),
                    inertia,
                    0.002,
                    -9810. * V::z(),
                    None,
                ));
                drift = drift.max(
                    (poses[1].translation.vector - start.translation.vector).norm()
                        + 20. * poses[1].rotation.angle(),
                );
            }
            println!("seated={seated} 10s motion bound {drift} mm depth {depth} mm");
            assert!(drift < 0.01 && depth < 0.01);
        }
    }
    #[test]
    fn rolling_cylinder_witness_stays_under_axis() {
        // F1: a lying cylinder (r 7.6 mm) rolled 0.5 deg about its axis must
        // keep its catalog witnesses below the axis, not at the stale
        // body-fixed point r*0.5deg (66 um) behind it.
        let table = SharedShape::cuboid(100., 100., 10.);
        let shape = SharedShape::cylinder(16.4, 7.6);
        // parry cylinders have their axis along y, which lies horizontal. The
        // half-turn about y maps the table normal z to -z (coherence trap).
        for lying in [UnitQuaternion::<f32>::identity(), UnitQuaternion::from_scaled_axis(Vector3::y() * std::f32::consts::PI)] {
        for (catalog, stale) in [(true, false), (false, true)] {
        for scoped in [false, true] {
            if scoped && !catalog {
                continue;
            }
            let mut pair = Pair::default();
            let mut pose = Isometry3::from_parts(rapier3d::na::Translation3::new(0., 0., 17.599), lying.cast());
            pair.update_with(&table, &shape, &pose, &pose.cast(), false, None, 0.02, catalog, scoped);
            let roll = UnitQuaternion::from_scaled_axis(Vector3::y() * 0.5f64.to_radians());
            pose.rotation = roll * pose.rotation;
            pose.translation.x += 7.6 * 0.5f64.to_radians();
            pair.update_with(&table, &shape, &pose, &pose.cast(), false, None, 0.02, catalog, scoped);
            let worst = pair
                .manifolds
                .iter()
                .flat_map(|m| m.points.iter().map(move |p| (m.subshape_pos1.unwrap_or_default() * p.local_p1).x))
                .map(|x| (f64::from(x) - pose.translation.x).abs())
                .fold(0., f64::max);
            assert_eq!(worst > 0.03, stale, "catalog={catalog} scoped={scoped} lag {worst} mm");
        }
        }
        }
    }

    #[test]
    fn t1_static_table_rows_use_swept_prediction() {
        // A brick 7 mm above the table moving 24 mm/step must get a speculative
        // table row (0.6.11 used a fixed 0.02 mm band and tunnelled).
        let table = SharedShape::cuboid(100., 100., 10.);
        let part = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cuboid(4., 4., 1.6))]);
        let pose = Isometry3::translation(0., 0., 10. + 1.6 + 7.);
        let mut fast = Pair::default();
        fast.update_with(&table, &part, &pose, &pose.cast(), true, None, 24., true, true);
        assert!(fast.static_face_rows);
        let gaps: Vec<f32> = fast.manifolds.iter().flat_map(|m| m.points.iter().map(|p| p.dist)).collect();
        assert!(!gaps.is_empty() && gaps.iter().all(|g| (g - 7.).abs() < 1e-4), "{gaps:?}");
        let mut slow = Pair::default();
        slow.update_with(&table, &part, &pose, &pose.cast(), true, None, 0.02, true, true);
        assert!(slow.manifolds.iter().all(|m| m.points.is_empty()));
    }

    #[test]
    fn depth_stale_regenerates_a_coherent_manifold_that_misses_a_deep_corner() {
        // s1133: a wide hull plate rests flat (cached two-face manifold),
        // then rotates 0.5 deg (under parry's 1 deg coherence reuse) so one
        // corner is ~0.7 mm into the table. The warm manifold must see it.
        let table = SharedShape::cuboid(200., 200., 10.);
        let h = 87.;
        let pts: Vec<_> = [(-h, -h), (h, -h), (h, h), (-h, h)].iter()
            .flat_map(|&(x, y)| [rapier3d::na::Point3::new(x, y, -1.6f32), rapier3d::na::Point3::new(x, y, 1.6)])
            .collect();
        let plate = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::convex_hull(&pts).unwrap())]);
        let tilt = rapier3d::na::UnitQuaternion::from_euler_angles(0., 0.5f64.to_radians(), 0.);
        let rest = Isometry3::from_parts(rapier3d::na::Translation3::new(0., 0., 10. + 1.6 + 87. * 0.5f64.to_radians().sin() + 0.3), tilt);
        let mut pair = Pair::default();
        pair.update_with(&table, &plate, &rest, &rest.cast(), false, None, 0.5, true, true);
        // the same orientation, landed: lowest corner 1 mm in
        let tilted = Isometry3::from_parts(rapier3d::na::Translation3::new(0., 0., rest.translation.z - 1.3), tilt);
        pair.update_with(&table, &plate, &tilted, &tilted.cast(), false, None, 0.5, true, true);
        let deepest = pair.manifolds.iter().flat_map(|m| m.points.iter()).map(|p| p.dist).fold(f32::INFINITY, f32::min);
        let exact = -1.0f32;
        assert!((deepest - exact).abs() < 0.01, "deepest {deepest} vs exact {exact}");
    }

    #[test]
    fn scoped_f1_keeps_cached_box_leaf_manifolds_and_refreshes_rolled_cylinders() {
        // Box leaves of a compound with a stud cylinder are never forced to
        // regenerate in scoped mode; a rolled lying cylinder is (lag 66 um).
        let table = SharedShape::cuboid(100., 100., 10.);
        let part = SharedShape::compound(vec![
            (Isometry3::identity(), SharedShape::cuboid(8., 8., 4.)),
            (Isometry3::translation(0., 0., 4.85), SharedShape::cylinder(0.85, 2.4)),
        ]);
        let pose = Isometry3::translation(0., 0., 13.999);
        let mut pair = Pair::default();
        pair.update_with(&table, &part, &pose, &pose.cast(), false, None, 0.02, true, true);
        assert!(!pair.manifolds.is_empty());
        for m in &pair.manifolds {
            assert!(!f1_stale(&table, &part, &pose.cast(), m), "box leaf manifold must not be forced stale");
        }
        let cyl = SharedShape::cylinder(16.4, 7.6);
        let mut pose = Isometry3::translation(0., 0., 17.599);
        let mut pair = Pair::default();
        pair.update_with(&table, &cyl, &pose, &pose.cast(), false, None, 0.02, true, true);
        assert!(pair.manifolds.iter().all(|m| !f1_stale(&table, &cyl, &pose.cast(), m)), "fresh witness is current");
        pose.rotation = UnitQuaternion::from_scaled_axis(Vector3::y() * 0.5f64.to_radians()) * pose.rotation;
        pose.translation.x += 7.6 * 0.5f64.to_radians();
        assert!(pair.manifolds.iter().any(|m| f1_stale(&table, &cyl, &pose.cast(), m)), "rolled witness is stale");
    }

    #[test]
    fn scoped_f1_tilted_cap_patch_is_current_when_rim_point_is() {
        // A tilted cap contact has one support (rim) point, but parry may
        // clip a multi-point cap patch; the non-rim patch points are not a
        // stale witness. Previously each such manifold regenerated every
        // tick (s208: 160 -> 49 forced regenerations in 3 ticks, creep
        // 0.48 -> 0.06 mm).
        let table = SharedShape::cuboid(100., 100., 10.);
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let tilt = UnitQuaternion::from_scaled_axis(Vector3::x() * (90f64 - 10.).to_radians());
        // Axis tilted 10 deg from the table normal; rim point at z = 10.
        let lowest = 0.85 * 10f64.to_radians().cos() + 2.4 * 10f64.to_radians().sin();
        let pose = Isometry3::from_parts(rapier3d::na::Translation3::new(0., 0., 10. + lowest - 0.001), tilt);
        let mut pair = Pair::default();
        pair.update_with(&table, &cyl, &pose, &pose.cast(), false, None, 0.02, true, true);
        assert!(!pair.manifolds.is_empty());
        assert!(pair.manifolds.iter().all(|m| !f1_stale(&table, &cyl, &pose.cast(), m)), "fresh rim witness is current");
        let m = &mut pair.manifolds[0];
        let mut extra = m.points[0];
        extra.local_p2 = rapier3d::na::Point3::new(0., extra.local_p2.y, 0.);
        m.points.push(extra);
        assert!(!f1_stale(&table, &cyl, &pose.cast(), &pair.manifolds[0]), "cap-patch point is not a stale rim witness");
    }

    #[test]
    fn scoped_f1_curved_leaf_lag_uses_the_flat_leaf_normal() {
        // Stud cylinder (leaf 1) tilted 15 deg under a flat plate (leaf 2)
        // touching it at the cap rim. Rocking the plate 3 deg moves the rim
        // support around the rim; measured along the cylinder's own cached
        // normal the old witness was always "current" (s1005 rocker).
        let cyl = SharedShape::cylinder(0.8, 2.4);
        let plate = SharedShape::cuboid(10., 10., 1.);
        let tilt = UnitQuaternion::from_scaled_axis(Vector3::x() * (90f64 - 15.).to_radians());
        let top = 0.8 * 15f64.to_radians().cos() + 2.4 * 15f64.to_radians().sin();
        // Plate pose relative to the cylinder (cylinder frame = first).
        let plate_world = Isometry3::translation(0., 0., top + 1. - 0.001);
        let cyl_world = Isometry3::from_parts(rapier3d::na::Translation3::identity(), tilt);
        let rel = cyl_world.inv_mul(&plate_world);
        let mut pair = Pair::default();
        pair.update_with(&cyl, &plate, &rel, &rel.cast(), false, None, 0.02, true, true);
        assert!(!pair.manifolds.is_empty());
        assert!(pair.manifolds.iter().all(|m| !f1_stale(&cyl, &plate, &rel.cast(), m)), "fresh rim witness is current");
        let rocked = Isometry3::from_parts(plate_world.translation, UnitQuaternion::from_scaled_axis(Vector3::y() * 3f64.to_radians()));
        let rel = cyl_world.inv_mul(&rocked);
        assert!(pair.manifolds.iter().any(|m| f1_stale(&cyl, &plate, &rel.cast(), m)), "rocked plate moves the rim support");
    }

    #[test]
    fn coincident_witnesses_merge_keeping_the_deeper_and_the_total_distinct_warm_start() {
        use rapier3d::parry::{query::TrackedContact, shape::PackedFeatureId};
        let p = |x: f32, dist: f32, load: f64| {
            let mut c = TrackedContact::new(
                rapier3d::na::Point3::new(x, 0., 0.), rapier3d::na::Point3::new(x, 0., 0.),
                PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, dist);
            c.data = V::new(0., 0., load);
            c
        };
        // s419 shape: rows 2 um apart, plus one 0.1 mm away (kept).
        let mut pts = vec![p(0., -0.005, 300.), p(0.002, -0.006, 20.), p(0.004, -0.004, 1.), p(0.1, -0.005, 7.)];
        merge_coincident(&mut pts);
        assert_eq!(pts.len(), 2);
        let merged = pts.iter().find(|c| c.local_p1.x < 0.05).unwrap();
        assert_eq!(merged.dist, -0.006);
        assert_eq!(merged.data.z, 321.);
    }

    #[test]
    fn duplicated_warm_copies_do_not_compound_across_substeps() {
        // s1716: each substep the coincident group is regenerated as two
        // witnesses that both inherit the merged row's warm impulse. The
        // merged warm start must stay that one row's impulse, not double.
        use rapier3d::parry::{query::TrackedContact, shape::PackedFeatureId};
        let copy = |x: f32, load: V| {
            let mut c = TrackedContact::new(
                rapier3d::na::Point3::new(x, 0., 0.), rapier3d::na::Point3::new(x, 0., 0.),
                PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, -0.007);
            c.data = load;
            c
        };
        let start = V::new(0.3, -0.9, 0.1);
        let mut warm = start;
        for _substep in 0..20 {
            let mut pts = vec![copy(0., warm), copy(0.003, warm)];
            merge_coincident(&mut pts);
            assert_eq!(pts.len(), 1);
            warm = pts[0].data;
        }
        assert_eq!(warm, start, "warm impulse compounded: {warm:?}");
        // drop_gjk_duplicates: a feature witness plus its bit-identical
        // UNKNOWN GJK twin, both inheriting the kept row's impulse each substep.
        use rapier3d::parry::query::ContactManifold;
        let mut warm = start;
        for _substep in 0..20 {
            let mut m = ContactManifold::<(), V>::with_data(0, 0, ());
            for f in [PackedFeatureId(2147484575), PackedFeatureId::UNKNOWN] {
                let mut t = TrackedContact::new(rapier3d::na::Point3::new(1., 2., 3.), rapier3d::na::Point3::new(0., 0., 0.), f, f, -0.007);
                t.data = warm;
                m.points.push(t);
            }
            let mut ms = vec![m];
            drop_gjk_duplicates(&mut ms);
            assert_eq!(ms[0].points.len(), 1);
            warm = ms[0].points[0].data;
        }
        assert_eq!(warm, start, "gjk twin warm impulse compounded: {warm:?}");
    }

    #[test]
    fn merge_provenance_symmetric_distinct_rows_sum_same_feature_rows_dedupe() {
        use rapier3d::parry::{query::TrackedContact, shape::PackedFeatureId};
        let mk = |x: f32, f1: u32, f2: u32, load: V| {
            let mut c = TrackedContact::new(rapier3d::na::Point3::new(x, 0., 0.), rapier3d::na::Point3::new(x, 0., 0.),
                PackedFeatureId(f1), PackedFeatureId(f2), -0.005);
            c.data = load;
            c
        };
        let load = V::new(0., 0., 7.25);
        // Symmetric line contact: two DISTINCT rows (different feature pairs)
        // with identical loads become coincident -> their sum is the load.
        let mut pts = vec![mk(0., 11, 21, load), mk(0.002, 12, 22, load)];
        merge_coincident(&mut pts);
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].data, load * 2., "equal-but-distinct rows must be summed");
        // Same known feature pair = both inherited from one previous row ->
        // kept once, compounding never starts (20 substeps).
        let mut warm = load;
        for _ in 0..20 {
            let mut pts = vec![mk(0., 11, 21, warm), mk(0.002, 11, 21, warm)];
            merge_coincident(&mut pts);
            warm = pts[0].data;
        }
        assert_eq!(warm, load, "same-row copies compounded: {warm:?}");
        // Same row where one witness inherited nothing: the inherited load.
        let mut pts = vec![mk(0., 11, 21, V::zeros()), mk(0.002, 11, 21, load)];
        merge_coincident(&mut pts);
        assert_eq!(pts[0].data, load);
    }

    #[test]
    fn unknown_feature_copies_within_one_f32_ulp_still_dedupe() {
        // B review: a copy that went through an f32 round-trip must still count
        // as a copy under the 1e-6 relative value rule (no feature provenance).
        use rapier3d::parry::{query::TrackedContact, shape::PackedFeatureId};
        let a = V::new(0.3170001, -0.9123457, 0.1042);
        let b = a.map(|x| f64::from(f32::from_bits((x as f32).to_bits() + 1)));
        assert!(a != b);
        let mut warm = a;
        for _ in 0..20 {
            let mk = |x: f32, d: V| {
                let mut c = TrackedContact::new(rapier3d::na::Point3::new(x, 0., 0.), rapier3d::na::Point3::new(x, 0., 0.),
                    PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, -0.005);
                c.data = d;
                c
            };
            let mut pts = vec![mk(0., warm), mk(0.002, warm + (b - a))];
            merge_coincident(&mut pts);
            warm = pts[0].data;
        }
        assert!(warm.norm() < a.norm() * 1.001, "ulp-different copies compounded: {warm:?}");
    }

    #[test]
    fn producer_switch_invalidates_foreign_warm_rows() {
        let table = SharedShape::cuboid(100., 100., 10.);
        let shape = SharedShape::cuboid(16., 8., 5.);
        let pose = Isometry3::translation(0., 0., 15.);
        let mut pair = Pair::default();
        pair.update(&table, &shape, &pose, &pose.cast(), true, None);
        assert!(pair.static_face_rows && !pair.manifolds.is_empty());
        for p in &mut pair.manifolds[0].points {
            p.data = V::repeat(123.);
        }
        pair.update(&table, &shape, &pose, &pose.cast(), false, None);
        assert!(!pair.static_face_rows);
        assert!(pair
            .manifolds
            .iter()
            .flat_map(|m| &m.points)
            .all(|p| p.data == V::zeros()));
        for m in &mut pair.manifolds {
            for p in &mut m.points {
                p.data = V::repeat(456.);
            }
        }
        pair.update(&table, &shape, &pose, &pose.cast(), true, None);
        assert!(pair.static_face_rows && pair.workspace.is_none());
        assert!(pair
            .manifolds
            .iter()
            .flat_map(|m| &m.points)
            .all(|p| p.data == V::zeros()));
    }

    #[test]
    fn typed_static_support_sticks_slides_and_releases_without_attachment() {
        let trial = |angle: f64, release: bool| {
            let table = SharedShape::cuboid(1000., 1000., 10.);
            let shape = SharedShape::cuboid(16., 8., 5.);
            let mass = shape.mass_properties(1.);
            let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
            let parts = vec![Part {
                shape: shape.clone(),
                annuli: crate::collision::Annuli::new(),
                center: mass.local_com.cast(),
                inverse_inertia: inertia,
                friction: 1.,
                rolling_resistance: 0.,
                narrow_geometry: Default::default(),
            }];
            let mut poses = vec![
                Isometry3::translation(0., 0., -10.),
                Isometry3::translation(0., 0., 5.),
            ];
            let mut bodies: Vec<_> = [0., 1.]
                .map(|inverse_mass| Body {
                    velocity: V::zeros(),
                    spin: V::zeros(),
                    inverse_mass,
                    inverse_inertia: M::zeros(),
                })
                .into();
            let mut cache = BTreeMap::new();
            let mut gravity = 9810. * V::new(angle.sin(), 0., -angle.cos());
            for tick in 0..200 {
                if release && tick == 100 {
                    // Release the prior static hold by exceeding its Coulomb
                    // load cone. Pair friction is max(table,body), so changing
                    // only body friction would not make this table frictionless.
                    let overload = 50f64.to_radians();
                    gravity = 9810. * V::new(overload.sin(), 0., -overload.cos());
                }
                let geometry = Geometry {
                    table: &table,
                    shape: &shape,
                    annuli: &crate::collision::SOLID,
                    center: mass.local_com.cast(),
                    inertia,
                    parts: &parts,
                    static_friction: &[],
                    table_annuli: &crate::collision::SOLID,
                    static_parts: None,
                };
                advance_scene(
                    &geometry,
                    &mut poses,
                    &mut bodies,
                    &mut cache,
                    0.002,
                    gravity,
                    None,
                );
                assert!(cache.get(&(0, 1)).is_some_and(|p| p.static_face_rows));
                if tick == 99 && release {
                    assert!(poses[1].translation.x.abs() < 0.01);
                }
            }
            poses[1].translation.x
        };
        let stuck = trial(40f64.to_radians(), false);
        let sliding = trial(50f64.to_radians(), false);
        let released = trial(40f64.to_radians(), true);
        println!("typed static face stuck/slide/release {stuck}/{sliding}/{released} mm");
        assert!(stuck.abs() < 0.01 && sliding > 10. && released > 10.);
    }

    /// World.add_static_box: a static wall is a further leaf of the table
    /// (body 0) compound. A box pushed against it by a 60 deg gravity tilt
    /// (tan 60 > mu = 1: it slides without the wall) must rest against the
    /// wall: no creep, no sinking into it.
    #[test]
    fn box_rests_against_static_wall() {
        let table_pose = Isometry3::translation(0., 0., -10.);
        let wall_world = Isometry3::translation(8. + 2. + 0.001, 0., 10.);
        let table = SharedShape::compound(vec![
            (Isometry3::identity(), SharedShape::cuboid(1000., 1000., 10.)),
            (table_pose.inv_mul(&wall_world).cast(), SharedShape::cuboid(2., 20., 10.)),
        ]);
        let shape = SharedShape::cuboid(8., 8., 5.);
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let parts = vec![Part {
            shape: shape.clone(),
            annuli: crate::collision::Annuli::new(),
            center: mass.local_com.cast(),
            inverse_inertia: inertia,
            friction: 1.,
            rolling_resistance: 0.,
            narrow_geometry: Default::default(),
        }];
        let run = |with_wall: bool| {
            let tbl = if with_wall { table.clone() } else { SharedShape::cuboid(1000., 1000., 10.) };
            let mut poses = vec![table_pose, Isometry3::translation(0., 0., 5.)];
            let mut bodies: Vec<_> = [0., 1.]
                .map(|inverse_mass| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() })
                .into();
            let mut cache = BTreeMap::new();
            let tilt = 60f64.to_radians();
            let gravity = 9810. * V::new(tilt.sin(), 0., -tilt.cos());
            let mut x = vec![];
            for _ in 0..1500 {
                let geometry = Geometry {
                    table: &tbl,
                    shape: &shape,
                    annuli: &crate::collision::SOLID,
                    center: mass.local_com.cast(),
                    inertia,
                    parts: &parts,
                    static_friction: &[1.],
                    table_annuli: &crate::collision::SOLID,
                    static_parts: None,
                };
                advance_scene(&geometry, &mut poses, &mut bodies, &mut cache, 0.002, gravity, None);
                x.push(poses[1].translation.x);
            }
            x
        };
        let free = run(false);
        assert!(free[1499] > 100., "without the wall it slides: {}", free[1499]);
        let x = run(true);
        let creep = (x[1499] - x[499]).abs();
        println!("box against static wall: x {:.5} mm, creep 1-3 s {:.2e} mm", x[1499], creep);
        // Wall face at x = 8.001; the box (half 8) starts 1 um from it at x = 0.
        assert!(x[1499] < 0.001 + 0.006 && x[1499] > -0.05, "x {}", x[1499]);
        assert!(creep < 1e-3, "creep {creep}");
    }

    /// 0.6.5 rolling resistance (ROLLING_RESISTANCE_PLAN.md, T1/T2).
    fn rolling_trial(shape: SharedShape, annuli: crate::collision::Annuli, z: f64, angle: f64, v0: f64, spin: f64, mu: f64, steps: usize) -> (f64, f64, f64) {
        let table = SharedShape::cuboid(2000., 2000., 10.);
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let parts = vec![Part {
            shape: shape.clone(),
            annuli: annuli.clone(),
            center: mass.local_com.cast(),
            inverse_inertia: inertia,
            friction: 1.,
            rolling_resistance: mu,
            narrow_geometry: Default::default(),
        }];
        let mut poses = vec![Isometry3::translation(0., 0., -10.), Isometry3::translation(0., 0., z)];
        let mut bodies: Vec<_> = [0., 1.]
            .map(|inverse_mass| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() })
            .into();
        bodies[1].velocity = V::x() * v0;
        bodies[1].spin = V::y() * spin;
        let mut cache = BTreeMap::new();
        let gravity = 9810. * V::new(angle.sin(), 0., -angle.cos());
        for _ in 0..steps {
            let geometry = Geometry { table: &table, shape: &shape, annuli: &annuli, center: mass.local_com.cast(), inertia, parts: &parts, static_friction: &[], table_annuli: &crate::collision::SOLID, static_parts: None };
            advance_scene(&geometry, &mut poses, &mut bodies, &mut cache, 0.002, gravity, None);
        }
        (poses[1].translation.x, bodies[1].velocity.norm(), bodies[1].spin.norm())
    }

    #[test]
    fn impulse_ledger_records_rolling_resistance_couples() {
        // s1334: rolling resistance changes spin inside the solve (rolling.rs
        // sweep_with) but had no ledger row, so a ledger that reported itself
        // complete missed -143 nJ of KE on a rocking 3024ptc1. With the
        // pile_rolling_resistance rows the recorded moments about the COM
        // reproduce the body's angular-impulse change exactly.
        let (r, h, mu) = (7.6f32, 16.4f32, 0.01);
        let shape = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cylinder(h, r))]);
        let annuli = crate::collision::Annuli::new();
        let table = SharedShape::cuboid(2000., 2000., 10.);
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let parts = vec![Part { shape: shape.clone(), annuli: annuli.clone(), center: mass.local_com.cast(),
            inverse_inertia: inertia, friction: 1., rolling_resistance: mu, narrow_geometry: Default::default() }];
        let mut poses = vec![Isometry3::translation(0., 0., -10.), Isometry3::translation(0., 0., r as f64 - 0.001)];
        let mut bodies: Vec<_> = [0., 1.]
            .map(|inverse_mass| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() })
            .into();
        bodies[1].velocity = V::x() * 66.5;
        bodies[1].spin = V::y() * (66.5 / r as f64);
        let mut cache = BTreeMap::new();
        let gravity = V::new(0., 0., -9810.);
        let geometry = Geometry { table: &table, shape: &shape, annuli: &annuli, center: mass.local_com.cast(), inertia,
            parts: &parts, static_friction: &[], table_annuli: &crate::collision::SOLID, static_parts: None };
        for _ in 0..50 {
            advance_scene(&geometry, &mut poses, &mut bodies, &mut cache, 0.002, gravity, None);
        }
        let mut observer = crate::impulse_ledger::Observer::default();
        observer.configure(true);
        let spin0 = bodies[1].spin;
        let capture = crate::impulse_ledger::Capture::begin(&observer, 50, 0.002, 1, false);
        advance_scene(&geometry, &mut poses, &mut bodies, &mut cache, 0.002, gravity, None);
        let ledger = capture.finish();
        let rolling: Vec<_> = ledger.pairs.iter().filter(|p| p.producer == "pile_rolling_resistance").collect();
        assert!(!rolling.is_empty(), "rolling resistance must be recorded");
        assert!(rolling.iter().all(|p| p.impulse_on_b_world_ns == [0.; 3]), "a pure couple carries no linear impulse");
        // Angular closure about the COM: dL = sum of recorded moments on body 1.
        let unit = crate::arm::coupled::BRICK_KG * 1e-6;
        let moments = |filter: &dyn Fn(&&crate::impulse_ledger::PairImpulse) -> bool| -> V {
            ledger.pairs.iter().filter(filter).map(|p| {
                if p.b.body_id == Some(1) { V::from(p.moment_on_b_about_reference_world_nms) }
                else { V::from(p.moment_on_a_about_reference_world_nms) }
            }).fold(V::zeros(), |a, m| a + m)
        };
        let all = moments(&|p| p.a.body_id == Some(1) || p.b.body_id == Some(1));
        let no_roll = moments(&|p| (p.a.body_id == Some(1) || p.b.body_id == Some(1)) && p.producer != "pile_rolling_resistance");
        let d_spin = bodies[1].spin - spin0;
        let predicted = bodies[1].inverse_inertia * (all / unit);
        let without = bodies[1].inverse_inertia * (no_roll / unit);
        println!("dspin {d_spin:?} recorded {predicted:?} without rolling rows {without:?}");
        assert!((predicted - d_spin).norm() <= 1e-9 * d_spin.norm().max(1e-12) + 1e-12, "recorded moments close dspin");
        assert!((without - d_spin).norm() > 1e3 * (predicted - d_spin).norm(), "the rolling rows are what closes it");
    }

    #[test]
    fn impulse_ledger_integration_steps_close_the_com_displacement() {
        // With substeps (catalog piles, no robot) the COM moves by the sum of the
        // substep velocities * h, not v_after * dt: the ledger's integration step plus
        // its pose corrections must reproduce the COM displacement exactly.
        let (r, h) = (7.6f32, 16.4f32);
        let shape = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cylinder(h, r))]);
        let annuli = crate::collision::Annuli::new();
        let table = SharedShape::cuboid(2000., 2000., 10.);
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let parts = vec![Part { shape: shape.clone(), annuli: annuli.clone(), center: mass.local_com.cast(),
            inverse_inertia: inertia, friction: 1., rolling_resistance: 0.01, narrow_geometry: Default::default() }];
        // Dropped from 1 mm so the tick contains the landing impulse.
        let mut poses = vec![Isometry3::translation(0., 0., -10.), Isometry3::translation(0., 0., r as f64 + 0.05)];
        let mut bodies: Vec<_> = [0., 1.]
            .map(|inverse_mass| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() })
            .into();
        bodies[1].velocity = V::new(30., 0., -100.);
        let mut cache = BTreeMap::new();
        let gravity = V::new(0., 0., -9810.);
        let geometry = Geometry { table: &table, shape: &shape, annuli: &annuli, center: mass.local_com.cast(), inertia,
            parts: &parts, static_friction: &[], table_annuli: &crate::collision::SOLID, static_parts: None };
        let mut observer = crate::impulse_ledger::Observer::default();
        observer.configure(true);
        let mut max_vafter_error: f64 = 0.;
        let mut substepped = false;
        for tick in 0..40u64 {
            let c0 = poses[1] * geometry.center(1);
            let capture = crate::impulse_ledger::Capture::begin(&observer, tick, 0.002, 1, false);
            advance_scene(&geometry, &mut poses, &mut bodies, &mut cache, 0.002, gravity, None);
            let ledger = capture.finish();
            let c1 = poses[1] * geometry.center(1);
            let step = ledger.integration_steps.iter().find(|s| s.body_id == 1).expect("integration step recorded");
            substepped |= step.substeps > 1;
            let corr: V = ledger.pose_corrections.iter().filter(|p| p.endpoint.body_id == Some(1))
                .map(|p| V::from(p.com_translation_world_m) * 1000.).fold(V::zeros(), |a, b| a + b);
            let recorded = V::from(step.com_displacement_world_m) * 1000. + corr;
            assert!((recorded - (c1 - c0)).norm() < 1e-9, "tick {tick}: recorded {recorded:?} vs moved {:?}", c1 - c0);
            max_vafter_error = max_vafter_error.max(((c1 - c0) - corr - bodies[1].velocity * 0.002).norm());
        }
        println!("substepped {substepped}; max |COM step - corrections - v_after dt| = {max_vafter_error:.3e} mm");
    }

    #[test]
    fn impulse_ledger_marks_speculative_pile_rows() {
        // A cylinder 0.15 mm above the table falling at 100 mm/s (0.2 mm per 2 ms tick) is stopped by
        // speculative rows (gap > 5 um slop) that carry load: the ledger must label them speculative,
        // and rows within the slop must stay non-speculative.
        let (r, h) = (7.6f32, 16.4f32);
        let shape = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cylinder(h, r))]);
        let annuli = crate::collision::Annuli::new();
        let table = SharedShape::cuboid(2000., 2000., 10.);
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let parts = vec![Part { shape: shape.clone(), annuli: annuli.clone(), center: mass.local_com.cast(),
            inverse_inertia: inertia, friction: 1., rolling_resistance: 0.01, narrow_geometry: Default::default() }];
        let mut poses = vec![Isometry3::translation(0., 0., -10.), Isometry3::translation(0., 0., r as f64 + 0.15)];
        let mut bodies: Vec<_> = [0., 1.]
            .map(|inverse_mass| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() })
            .into();
        bodies[1].velocity = V::new(0., 0., -100.);
        let mut cache = BTreeMap::new();
        let gravity = V::new(0., 0., -9810.);
        let geometry = Geometry { table: &table, shape: &shape, annuli: &annuli, center: mass.local_com.cast(), inertia,
            parts: &parts, static_friction: &[], table_annuli: &crate::collision::SOLID, static_parts: None };
        let mut observer = crate::impulse_ledger::Observer::default();
        observer.configure(true);
        let (mut loaded_speculative, mut touching) = (0, 0);
        for tick in 0..20u64 {
            let capture = crate::impulse_ledger::Capture::begin(&observer, tick, 0.002, 1, false);
            advance_scene(&geometry, &mut poses, &mut bodies, &mut cache, 0.002, gravity, None);
            let ledger = capture.finish();
            for p in ledger.pairs.iter().filter(|p| p.producer == "pile_native_solver") {
                let jn = V::from(p.normal_impulse_on_b_world_ns).norm();
                assert_eq!(p.speculative, p.signed_gap_m > 5e-6, "tick {tick}: gap {} m labelled speculative={}", p.signed_gap_m, p.speculative);
                if p.speculative && jn > 0. { loaded_speculative += 1; }
                if !p.speculative { touching += 1; }
            }
        }
        assert!(loaded_speculative > 0, "the landing tick must load a speculative row");
        assert!(touching > 0, "the resting cylinder must have touching rows");
    }

    #[test]
    fn impulse_ledger_resolves_substeps_exactly() {
        // A cylinder lying on its side, thrown sideways with spin onto the table (lands, slides, rolls).
        // With k substeps every pile row must be tagged with the substep whose solve applied it, and the
        // ledger's per-substep body velocities must bracket exactly those rows:
        //   m (v_post_solve - v_pre_solve) = sum of the substep's row impulses   (fp summation bound),
        //   v_pre_solve - v_pre_gravity = g h.
        // Exact per-row work then follows, and the table (static) never does positive work in a substep
        // (restitution 0). Per-tick attribution J_tick . v_avg_tick is not exact under substeps.
        let (r, h) = (7.6f32, 16.4f32);
        let shape = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cylinder(h, r))]);
        let annuli = crate::collision::Annuli::new();
        let table = SharedShape::cuboid(2000., 2000., 10.);
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let parts = vec![Part { shape: shape.clone(), annuli: annuli.clone(), center: mass.local_com.cast(),
            inverse_inertia: inertia, friction: 1., rolling_resistance: 0.01, narrow_geometry: Default::default() }];
        let mut poses = vec![Isometry3::translation(0., 0., -10.), Isometry3::translation(0., 0., r as f64 + 0.15)];
        let mut bodies: Vec<_> = [0., 1.]
            .map(|inverse_mass| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() })
            .into();
        bodies[1].velocity = V::new(80., 0., -100.);
        bodies[1].spin = V::new(0., 3., 0.);
        let mut cache = BTreeMap::new();
        let gravity = V::new(0., 0., -9810.);
        let geometry = Geometry { table: &table, shape: &shape, annuli: &annuli, center: mass.local_com.cast(), inertia,
            parts: &parts, static_friction: &[], table_annuli: &crate::collision::SOLID, static_parts: None };
        let mut observer = crate::impulse_ledger::Observer::default();
        observer.configure_substeps(true, true);
        let k = substep_count();
        assert!(k > 1, "test needs a substepped solve");
        let m_kg = crate::arm::coupled::BRICK_KG; // inverse_mass 1 = one reference mass (ledger impulse = j_ref * BRICK_KG * 1e-3)
        let eps = f64::EPSILON;
        let (mut loaded, mut static_rows) = (0usize, 0usize);
        for tick in 0..60u64 {
            let capture = crate::impulse_ledger::Capture::begin(&observer, tick, 0.002, 1, false);
            advance_scene(&geometry, &mut poses, &mut bodies, &mut cache, 0.002, gravity, None);
            let ledger = capture.finish();
            assert_eq!(ledger.substeps, k);
            let rows: Vec<_> = ledger.pairs.iter()
                .filter(|p| p.producer == "pile_native_solver" || p.producer == "pile_rolling_resistance").collect();
            for p in &rows {
                assert!(p.substep.is_some_and(|s| s < k), "tick {tick}: pile row without a substep tag: {:?}", p.substep);
            }
            let vel = |s: usize, stage: &str| ledger.body_velocities.iter()
                .find(|b| b.body_id == 1 && b.substep == Some(s) && b.stage == stage)
                .map(|b| (V::from(b.velocity_world_mps), V::from(b.spin_world_rad_s)))
                .unwrap_or_else(|| panic!("tick {tick}: no {stage} velocity for substep {s}"));
            let hh = 0.002 / k as f64;
            for s in 0..k {
                let (vg, _) = vel(s, "pre_gravity");
                let (v0, w0) = vel(s, "pre_solve");
                let (v1, w1) = vel(s, "post_solve");
                let dg = v0 - vg - gravity * 1e-3 * hh;
                assert!(dg.norm() <= 8. * eps * (v0.norm() + vg.norm() + 10.), "tick {tick} s {s}: gravity step {dg:?}");
                let mine: Vec<_> = rows.iter().filter(|p| p.substep == Some(s)).collect();
                let (mut j, mut scale) = (V::zeros(), 0f64);
                let (mut w_static, mut w_abs) = (0f64, 0f64);
                for p in &mine {
                    let on_b = p.b.body_id == Some(1);
                    let sign = if on_b { 1. } else { -1. };
                    let ji = V::from(p.impulse_on_b_world_ns) * sign;
                    let mi = V::from(if on_b { p.moment_on_b_about_reference_world_nms } else { p.moment_on_a_about_reference_world_nms });
                    j += ji;
                    scale += ji.norm();
                    let (va, wa) = ((v0 + v1) * 0.5, (w0 + w1) * 0.5);
                    if p.a.kind == "static" || p.b.kind == "static" {
                        w_static += ji.dot(&va) + mi.dot(&wa);
                        w_abs += ji.abs().dot(&va.abs()) + mi.abs().dot(&wa.abs());
                        static_rows += 1;
                        if V::from(p.normal_impulse_on_b_world_ns).norm() > 0. { loaded += 1; }
                    }
                }
                let resid = (v1 - v0) * m_kg - j;
                let bound = 4. * (mine.len() as f64 + 2.) * eps * (scale + m_kg * (v0.norm() + v1.norm()));
                assert!(resid.norm() <= bound, "tick {tick} s {s}: m dv - sum J = {resid:?} (bound {bound:.3e})");
                let tol = 7. * mine.len() as f64 * eps * w_abs;
                assert!(w_static <= tol, "tick {tick} s {s}: the table did positive work {w_static:.3e} J (tol {tol:.3e})");
            }
        }
        assert!(loaded > 0 && static_rows > 0, "the cylinder must load the table");
    }

    #[test]
    fn impulse_ledger_substep_detail_is_opt_in() {
        // Default recording (accept_068 F1 trace size): substepped solves write ONE tick-total row per contact /
        // rolling couple, untagged, and no body_velocities, exactly the pre-substep-resolution aggregate. Opt-in
        // detail (configure_substeps(.., true)) writes the per-substep rows, which sum to the same totals. Physics
        // is identical either way (observational only).
        let (r, h) = (7.6f32, 16.4f32);
        let shape = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cylinder(h, r))]);
        let annuli = crate::collision::Annuli::new();
        let table = SharedShape::cuboid(2000., 2000., 10.);
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let parts = vec![Part { shape: shape.clone(), annuli: annuli.clone(), center: mass.local_com.cast(),
            inverse_inertia: inertia, friction: 1., rolling_resistance: 0.01, narrow_geometry: Default::default() }];
        let geometry = Geometry { table: &table, shape: &shape, annuli: &annuli, center: mass.local_com.cast(), inertia,
            parts: &parts, static_friction: &[], table_annuli: &crate::collision::SOLID, static_parts: None };
        let gravity = V::new(0., 0., -9810.);
        let init = || {
            let poses = vec![Isometry3::translation(0., 0., -10.), Isometry3::translation(0., 0., r as f64 + 0.15)];
            let mut bodies: Vec<_> = [0., 1.]
                .map(|inverse_mass| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() })
                .into();
            bodies[1].velocity = V::new(80., 0., -100.);
            bodies[1].spin = V::new(0., 3., 0.);
            (poses, bodies, BTreeMap::new())
        };
        let (mut pa, mut ba, mut ca) = init();
        let (mut pb, mut bb, mut cb) = init();
        let (mut detail, mut plain) = (crate::impulse_ledger::Observer::default(), crate::impulse_ledger::Observer::default());
        detail.configure_substeps(true, true);
        plain.configure(true);
        let k = substep_count();
        assert!(k > 1, "test needs a substepped solve");
        let key = |p: &crate::impulse_ledger::PairImpulse| format!("{} {:?} {:?} {:?}", p.producer, p.a, p.b, p.application_point_world_m);
        let mut compared = 0usize;
        for tick in 0..60u64 {
            let cap = crate::impulse_ledger::Capture::begin(&detail, tick, 0.002, 1, false);
            advance_scene(&geometry, &mut pa, &mut ba, &mut ca, 0.002, gravity, None);
            let la = cap.finish();
            let cap = crate::impulse_ledger::Capture::begin(&plain, tick, 0.002, 1, false);
            advance_scene(&geometry, &mut pb, &mut bb, &mut cb, 0.002, gravity, None);
            let lb = cap.finish();
            assert_eq!(format!("{:?}{:?}{:?}", pa[1], ba[1].velocity, ba[1].spin), format!("{:?}{:?}{:?}", pb[1], bb[1].velocity, bb[1].spin), "tick {tick}: physics diverged");
            assert!(lb.body_velocities.is_empty() && lb.pairs.iter().all(|p| p.substep.is_none()), "tick {tick}: default carries substep detail");
            assert!(!la.body_velocities.is_empty(), "tick {tick}: detail missing body velocities");
            let mut sum: BTreeMap<String, (V, f64, usize)> = BTreeMap::new();
            for p in &la.pairs {
                let e = sum.entry(key(p)).or_insert((V::zeros(), 0., 0));
                let j = V::from(p.impulse_on_b_world_ns) + V::from(p.pure_couple_on_b_world_nms);
                e.0 += j; e.1 += j.norm(); e.2 += 1;
            }
            let mut seen = std::collections::BTreeSet::new();
            for p in &lb.pairs {
                let kk = key(p);
                assert!(seen.insert(kk.clone()), "tick {tick}: default has two rows for one contact: {kk}");
                let (s, scale, n) = sum.get(&kk).unwrap_or_else(|| panic!("tick {tick}: no detailed rows for {kk}"));
                assert!(*n == 1 || *n == k, "tick {tick}: {n} detailed rows for {kk}");
                let tot = V::from(p.impulse_on_b_world_ns) + V::from(p.pure_couple_on_b_world_nms);
                assert!((tot - s).norm() <= 4. * (k as f64) * f64::EPSILON * (scale + tot.norm()), "tick {tick}: {kk}: {tot:?} vs {s:?}");
                compared += (*n == k) as usize;
            }
            assert_eq!(seen.len(), sum.len(), "tick {tick}: row sets differ");
        }
        assert!(compared > 0, "test must compare substep-split rows");
    }

    #[test]
    fn rolling_resistance_stops_rolling_but_not_slopes() {
        let (r, h, mu) = (7.6, 16.4, 0.01);
        let cylinder = || SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cylinder(h, r))]);
        let solid = crate::collision::Annuli::new();
        // T1: solid cylinder (I = r^2/2 per unit mass) rolling at 66.5 mm/s.
        let v0 = 66.5;
        let predicted = 0.5 * 1.5 * v0 * v0 * r as f64 / (mu * 9810.);
        let (x, v, w) = rolling_trial(cylinder(), solid.clone(), r as f64 - 0.001, 0., v0, v0 / r as f64, mu, 6000);
        println!("T1 stop {x} mm (predicted {predicted}) v {v} w {w}");
        assert!(v < 0.1 && w < 3e-3 && x > 0.8 * predicted && x < 1.25 * predicted);
        // Without the law the same roll never stops (control).
        let (_, v_free, _) = rolling_trial(cylinder(), solid.clone(), r as f64 - 0.001, 0., v0, v0 / r as f64, 0., 1000);
        assert!(v_free > 0.5 * v0, "free roll {v_free}");
        // T2: 5 degree slope, cylinder and annular tube roll down; a box on a
        // slope beyond its 45 degree friction angle still slides.
        let slope = 5f64.to_radians();
        let (x, ..) = rolling_trial(cylinder(), solid.clone(), r as f64 - 0.001, slope, 0., 0., mu, 500);
        let tube = crate::collision::Annuli::from([(0, 6.8f32)]);
        let (xt, ..) = rolling_trial(cylinder(), tube, r as f64 - 0.001, slope, 0., 0., mu, 500);
        let boxed = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cuboid(16., 8., 5.))]);
        let (xb, ..) = rolling_trial(boxed.clone(), solid.clone(), 5., 50f64.to_radians(), 0., 0., mu, 500);
        let (xs, ..) = rolling_trial(boxed, solid, 5., 40f64.to_radians(), 0., 0., mu, 500);
        println!("T2 cylinder {x} tube {xt} box50 {xb} box40 {xs} mm");
        assert!(x > 20. && xt > 20. && xb > 20. && xs.abs() < 0.01);
    }

    fn trial(x: f64, z: f64, angle: f64, steps: usize) -> (Isometry3<f64>, f64) {
        let table = SharedShape::cuboid(100., 100., 10.);
        let shape = SharedShape::cuboid(16., 8., 5.);
        let mass = shape.mass_properties(1.);
        let inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let mut poses = [
            Isometry3::translation(0., 0., -10.),
            Isometry3::translation(x, 0., z),
        ];
        let mut bodies = [0., 1.].map(|inverse_mass| Body {
            velocity: V::zeros(),
            spin: V::zeros(),
            inverse_mass,
            inverse_inertia: M::zeros(),
        });
        let mut cache = BTreeMap::new();
        let gravity = 9810. * V::new(angle.sin(), 0., -angle.cos());
        let mut peak = 0f64;
        for _ in 0..steps {
            advance(
                &table,
                &shape,
                &crate::collision::SOLID,
                &mut poses,
                &mut bodies,
                &mut cache,
                mass.local_com.cast(),
                inertia,
                0.002,
                gravity,
                None,
            );
            let b = &bodies[1];
            let energy = 0.5
                * (b.velocity.norm_squared()
                    + b.spin
                        .dot(&(b.inverse_inertia.try_inverse().unwrap() * b.spin)))
                - gravity.dot(&poses[1].translation.vector);
            peak = peak.max(energy);
        }
        (poses[1], peak)
    }
    #[test]
    fn incline() {
        let below = trial(0., 5., 40f64.to_radians(), 100).0.translation.x;
        let above = trial(0., 5., 50f64.to_radians(), 100).0.translation.x;
        println!("40/50 deg displacements {below}/{above}");
        assert!(below.abs() < 0.01 && above > 10.);
    }
    #[test]
    fn tipping() {
        let inside = trial(96., 5., 0., 40).0.rotation.angle();
        let outside = trial(104., 5., 0., 40).0.rotation.angle();
        println!("inside/outside angles {inside}/{outside}");
        assert!(inside < 0.01 && outside > 0.5);
    }
    #[test]
    fn drop_energy() {
        let (pose, peak) = trial(0., 50., 0., 500);
        println!(
            "peak/initial {} final height {}",
            peak / (9810. * 50.),
            pose.translation.z
        );
        assert!(peak <= 9810. * 50. && (pose.translation.z - 5.).abs() < 0.01);
    }
}

pub fn replay(shape: impl Into<crate::collision::CollisionShape>, tape: Value) {
    let shape = shape.into();
    let verify = std::env::args().any(|v| v == "--verify");
    let first = run(&shape, &tape, verify);
    if verify {
        assert!(first == run(&shape, &tape, true));
        println!("identical per-step poses and velocities");
    }
}

fn run(shape: &crate::collision::CollisionShape, tape: &Value, push: bool) -> Vec<u64> {
    let mut trace = Vec::new();
    let audit = std::env::args().any(|s| s == "--audit");
    let probe = std::env::args().any(|s| s == "--hold-probe");
    let mut integrated = [V::zeros(); 101];
    let mut checkpoint = Vec::new();
    let mut target = 0;
    let mut direction = V::zeros();
    let mut tail = Vec::new();
    let mut robot = None;
    let model = std::env::args().skip_while(|s| s != "--pick").nth(1);
    let table = SharedShape::cuboid(400., 400., 10.);
    let mut shape = shape;
    let replacement = std::env::args().any(|s| s == "--swap").then(tube::brick);
    let mass = tube::mass(shape);
    let mut center = mass.local_com.cast::<f64>();
    let mut inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
    let mut poses = vec![Isometry3::<f64>::translation(0., 0., -13.)];
    let mut bodies = vec![Body {
        velocity: V::zeros(),
        spin: V::zeros(),
        inverse_mass: 0.,
        inverse_inertia: M::zeros(),
    }];
    let mut cache = BTreeMap::<(usize, usize), Pair>::new();
    let mut events = tape["events"].as_array().unwrap().iter().peekable();
    let mut initial = Vec::new();
    let mut drift = [0f64; 100];
    let mut depth = 0f32;
    let mut timer = Instant::now();
    let dt = 0.002;
    let hold = (tape["events"].as_array().unwrap().last().unwrap()["simulation_time_s"]
        .as_f64()
        .unwrap()
        / dt)
        .round() as usize
        + 1500;
    for step in 0..=hold + 5000 {
        while events
            .peek()
            .is_some_and(|e| e["simulation_time_s"].as_f64().unwrap() / dt <= step as f64 + 0.5)
        {
            for p in events.next().unwrap()["placements"].as_array().unwrap() {
                let v: [f64; 3] = serde_json::from_value(p["position_m"].clone()).unwrap();
                let [w, x, y, z]: [f64; 4] =
                    serde_json::from_value(p["quaternion"].clone()).unwrap();
                poses.push(Isometry3::from_parts(
                    (V::from(v) * 1000.).into(),
                    UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)),
                ));
                bodies.push(Body {
                    velocity: V::zeros(),
                    spin: V::zeros(),
                    inverse_mass: 1.,
                    inverse_inertia: inertia,
                });
            }
        }
        if step == hold {
            assert_eq!(poses.len(), 101);
            if let Some(next) = &replacement {
                assert_eq!(shape.as_compound().unwrap().shapes().len(), 61);
                shape = next;
                cache.clear();
                let mass = tube::mass(shape);
                let old = center;
                center = mass.local_com.cast();
                inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast();
                for (b, p) in bodies.iter_mut().zip(&poses).skip(1) {
                    b.velocity += b.spin.cross(&(p.rotation * (center - old)));
                }
                let before = poses.clone();
                let mut motion = [0f64; 101];
                let mut peak = 0f32;
                for _ in 0..500 {
                    peak = peak.max(advance(
                        &table,
                        shape,
                        shape.annuli(),
                        &mut poses,
                        &mut bodies,
                        &mut cache,
                        center,
                        inertia,
                        dt,
                        -9810. * V::z(),
                        None,
                    ));
                    for (i, p) in poses.iter().enumerate().skip(1) {
                        motion[i] = motion[i]
                            .max((p.translation.vector - before[i].translation.vector).norm());
                    }
                }
                println!(
                    "swap 1s peak {peak} mm max motion {} mm target85 {} mm count>0.1 {}",
                    motion.iter().copied().fold(0., f64::max),
                    motion[85],
                    motion.iter().filter(|&&x| x > 0.1).count()
                );
            }
            if let Some(path) = &model {
                robot = Some(arm::coupled::Robot::load(
                    std::path::Path::new(path),
                    &poses,
                    shape,
                    std::env::args().any(|v| v == "--original"),
                    std::env::args().any(|v| v == "--accessible"),
                    std::env::args().any(|v| v == "--paired"),
                ).unwrap_or_else(|e| panic!("{e}")));
            }
            if std::env::args().any(|v| v == "--targets") {
                for (i, p) in poses.iter().enumerate().skip(1) {
                    if (p.rotation * V::z()).z < 0.999 {
                        continue;
                    }
                    let distance = poses
                        .iter()
                        .skip(1)
                        .enumerate()
                        .filter(|(j, _)| j + 1 != i)
                        .map(|(_, other)| {
                            (other.translation.vector - p.translation.vector)
                                .xy()
                                .norm()
                        })
                        .fold(f64::INFINITY, f64::min);
                    println!(
                        "target {i} xyz {:?} yaw {} nearest {distance}",
                        p.translation.vector,
                        p.rotation.euler_angles().2
                    );
                }
                return trace;
            }
            println!("drop+settle {} s / {:?}", step as f64 * dt, timer.elapsed());
            initial = poses.clone();
            if push {
                target = (1..poses.len())
                    .max_by(|&a, &b| poses[a].translation.x.total_cmp(&poses[b].translation.x))
                    .unwrap();
                direction = -V::x();
                if std::env::args().any(|s| s == "--toward-neighbor") {
                    let nearest = poses
                        .iter()
                        .enumerate()
                        .skip(1)
                        .filter(|(i, _)| *i != target)
                        .map(|(_, p)| p.translation.vector - poses[target].translation.vector)
                        .min_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
                        .unwrap();
                    direction = V::new(nearest.x, nearest.y, 0.)
                        .try_normalize(1e-10)
                        .expect("neighbor directly above target");
                }
            }
            timer = Instant::now();
        }
        let sample = step >= hold && (step - hold) % 25 == 0;
        if push {
            if (hold..hold + 25).contains(&step) {
                bodies[target].velocity += direction * (20000. * dt);
            }
            if step == hold + 4500 {
                tail = poses.clone();
            }
            for (p, b) in poses.iter().zip(&bodies) {
                trace.extend(
                    p.translation
                        .vector
                        .iter()
                        .chain(p.rotation.coords.iter())
                        .chain(b.velocity.iter())
                        .chain(b.spin.iter())
                        .map(|x| x.to_bits()),
                );
            }
        }
        if sample {
            for b in 1..poses.len() {
                drift[b - 1] = drift[b - 1]
                    .max((poses[b].translation.vector - initial[b].translation.vector).norm());
            }
        }
        if let Some(r) = &robot {
            if (step - hold) % 250 == 0 {
                println!(
                    "t {} lift {} slip {} depth {} contacts {}",
                    (step - hold) as f64 * dt,
                    poses[r.target].translation.z - initial[r.target].translation.z,
                    r.slip,
                    r.depth,
                    r.contacts.len()
                );
            }
        }
        if step == hold + 5000 {
            if let Some(r) = &robot {
                println!(
                    "worst (link, body, subshape, time) {:?} wall {:?} pile {depth}",
                    r.worst,
                    timer.elapsed()
                );
                if !r.legacy {
                    assert!(
                        r.depth < 0.05 && depth < 0.05,
                        "arm {} pile {depth} mm",
                        r.depth
                    );
                }
                if r.original && !r.legacy {
                    assert!(
                        r.depth > 0.
                            && poses[r.target].translation.z - initial[r.target].translation.z < 1.,
                        "collision regression must block the original approach"
                    );
                } else {
                    assert!(
                        poses[r.target].translation.z - initial[r.target].translation.z >= 60.
                            && r.slip < 0.1
                    );
                }
            }
            break;
        }
        if audit && step >= hold {
            let tick = step - hold;
            AUDIT.with(|slot| {
                slot.set((robot.is_some() || tick < 100 || tick >= 4900).then_some(tick))
            });
        }
        if step == hold && robot.is_none() {
            checkpoint = poses.clone();
            HOLD_PROBE.with(|s| s.set(probe));
        }
        let peak = advance(
            &table,
            shape,
            shape.annuli(),
            &mut poses,
            &mut bodies,
            &mut cache,
            center,
            inertia,
            dt,
            -9810. * V::z(),
            robot.as_mut().map(|r| (r, (step - hold) as f64 * dt)),
        );
        if step >= hold && robot.is_none() {
            for i in 1..poses.len() {
                integrated[i] += bodies[i].velocity * dt;
            }
            if (step - hold + 1) % 500 == 0 {
                let (i, motion) = poses
                    .iter()
                    .enumerate()
                    .skip(1)
                    .map(|(i, p)| {
                        (
                            i,
                            (p.translation.vector - checkpoint[i].translation.vector).norm(),
                        )
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                let com = poses[i] * center - initial[i] * center;
                println!(
                    "hold second {} worst {i} segment {motion} net {} integrated {} correction {}",
                    (step - hold + 1) / 500,
                    com.norm(),
                    integrated[i].norm(),
                    (com - integrated[i]).norm()
                );
                checkpoint.clone_from(&poses);
            }
        }
        if audit && step >= hold {
            if let Some(r) = &robot {
                r.audit(step - hold, "row");
            } else if step - hold < 100 || step - hold >= 4900 {
                for (&(a, b), pair) in &cache {
                    audit_pair("row", step - hold, a, b, &pair.manifolds);
                }
            }
        }
        if sample || robot.is_some() {
            if robot.is_some() && peak > depth && peak > 0.04 {
                for (&pair, data) in &cache {
                    if data
                        .manifolds
                        .iter()
                        .flat_map(|m| m.points.iter())
                        .any(|p| p.dist == -peak)
                    {
                        eprintln!(
                            "pile {:.3}s {:?} {} mm",
                            (step - hold) as f64 * dt,
                            pair,
                            peak
                        );
                    }
                }
            }
            depth = depth.max(peak);
        }
    }
    HOLD_PROBE.with(|s| s.set(false));
    if push {
        let others = drift
            .iter()
            .enumerate()
            .filter(|(i, d)| *i + 1 != target && **d > 0.1)
            .count();
        let end = poses
            .iter()
            .zip(tail)
            .map(|(p, t)| (p.translation.vector - t.translation.vector).norm())
            .fold(0f64, f64::max);
        println!(
            "target {target} moved {} mm; {others} others; final second {end} mm",
            drift[target - 1]
        );
        assert!(drift[target - 1] > 1. && others > 0 && end < 0.1);
    }
    if audit {
        println!(
            "worst drift body {}",
            1 + drift
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        );
    }
    drift.sort_by(f64::total_cmp);
    println!(
        "awake hold {:?}; p50/90/95/max mm {:?}; >0.1 {}; depth mm {}",
        timer.elapsed(),
        [49, 89, 94, 99].map(|i| drift[i]),
        drift.iter().filter(|&&x| x > 0.1).count(),
        depth
    );
    trace
}

thread_local! { static AUDIT: std::cell::Cell<Option<usize>> = const {std::cell::Cell::new(None)}; }
thread_local! { static HOLD_PROBE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)}; }
pub(crate) fn audit_pair(
    stage: &str,
    step: usize,
    a: usize,
    b: usize,
    rows: &[ContactManifold<(), V>],
) {
    for m in rows {
        for p in &m.points {
            if p.dist > 0.005 {
                continue;
            }
            let q = m.subshape_pos2.unwrap_or_default() * p.local_p2;
            println!(
                "{stage} {step} {a} {b} {} {} {:?} {:?} {} {} {} {} {} {} {}",
                m.subshape1,
                m.subshape2,
                p.fid1,
                p.fid2,
                p.local_p1.x,
                p.local_p1.y,
                p.local_p1.z,
                q.x,
                q.y,
                q.z,
                p.data.norm()
            );
        }
    }
}

fn table_overlap(
    table: &SharedShape,
    shape: &SharedShape,
    relative: &Isometry3<f64>,
) -> Option<(f64, V, rapier3d::na::Point3<f64>)> {
    let slab = table.as_cuboid()?;
    let top = f64::from(slab.half_extents.z);
    let mut best = None;
    let mut z = top;
    for (local, part) in shape.as_compound()?.shapes() {
        let pose = relative * local.cast::<f64>();
        if part.as_convex_polyhedron().is_none() {
            let dir = pose.rotation.inverse() * (-V::z());
            let p = pose
                * part
                    .as_support_map()?
                    .local_support_point(&dir.cast())
                    .cast::<f64>();
            if p.z < z
                && p.x.abs() < slab.half_extents.x as f64
                && p.y.abs() < slab.half_extents.y as f64
            {
                z = p.z;
                best = Some((top - z, V::z(), p));
            }
            continue;
        }
        for vertex in part.as_convex_polyhedron()?.points() {
            let p = pose * vertex.cast::<f64>();
            if p.z < z
                && p.x.abs() < f64::from(slab.half_extents.x)
                && p.y.abs() < f64::from(slab.half_extents.y)
            {
                z = p.z;
                best = Some((top - z, V::z(), p));
            }
        }
    }
    best
}

fn advance(
    table: &SharedShape,
    shape: &SharedShape,
    annuli: &crate::collision::Annuli,
    poses: &mut [Isometry3<f64>],
    bodies: &mut [Body],
    cache: &mut BTreeMap<(usize, usize), Pair>,
    center: rapier3d::na::Point3<f64>,
    inertia: M,
    dt: f64,
    gravity: V,
    robot: Option<(&mut arm::coupled::Robot, f64)>,
) -> f32 {
    advance_scene(
        &Geometry {
            table,
            shape,
            annuli,
            center,
            inertia,
            parts: &[],
            static_friction: &[],
            table_annuli: &crate::collision::SOLID,
            static_parts: None,
        },
        poses,
        bodies,
        cache,
        dt,
        gravity,
        robot,
    )
}
/// Catalog piles: remove the undetermined squeeze from one body pair's warm
/// start. Rows of the same pair whose normals oppose each other (a thin wall
/// in a slot) can carry any equal and opposite normal load; the warm start
/// carried that null-space component forward unchecked and it random-walked
/// to ~1e6 x the physical load, until a row-set change released it on one side
/// (s110 3070bph1 in a 0904 slot: 757 m/s in one step). Only the net normal
/// impulse along the dominant axis is kept: the smaller opposing side is
/// subtracted from both, proportionally per row (friction scaled with it).
/// The contact law and the solve are unchanged; only the starting iterate.
/// Returns whether the pair is in squeeze: its opposing common-mode load of
/// the last solve exceeded the bound (soft rows this tick, see advance_scene).
fn squeeze_free_warm_start(rows: &mut [Contact], prev: &[V], a: &Body, b: &Body, weight_per_kg: f64, pair: (usize, usize)) -> bool {
    if rows.iter().zip(prev).any(|(c, p)| !(c.impulse.iter().all(|x| x.is_finite()) && p.iter().all(|x| x.is_finite()))) {
        // A non-finite warm start or last load (s65 on 0.6.7: inf - inf =
        // NaN poisoned the pose -> "lost brick") is dropped, never solved on.
        for c in rows.iter_mut() {
            c.impulse = V::zeros();
        }
        return false;
    }
    // Loads of the last solve, speculative rows included (their warm start
    // is zero, but they were the opposing side of the squeeze).
    let load_of = |i: usize| rows[i].normal.dot(&prev[i]);
    let Some(axis) = (0..rows.len())
        .max_by(|&x, &y| load_of(x).total_cmp(&load_of(y)))
        .filter(|&i| load_of(i) > 0.)
        .map(|i| rows[i].normal)
    else {
        return false;
    };
    if crate::env_flag!("LEGOPHYS_DIAG_SQUEEZE") {
        // Diagnostic only: >100x the lighter body's static weight per step.
        let light = a.inverse_mass.max(b.inverse_mass);
        if light > 0. {
            let limit = 100. * weight_per_kg / light;
            for i in 0..rows.len() {
                let load = load_of(i);
                if load > limit {
                    eprintln!("SQUEEZE pair {:?} last load {load:.3e} > 100x static {:.3e}", pair, limit / 100.);
                }
            }
        }
    }
    let (mut with, mut against) = (0f64, 0f64);
    for i in 0..rows.len() {
        let load = load_of(i).max(0.);
        let s = rows[i].normal.dot(&axis);
        if s > 0.5 {
            with += load * s;
        } else if s < -0.5 {
            against += load * -s;
        }
    }
    if !(with.is_finite() && against.is_finite()) {
        for c in rows.iter_mut() {
            c.impulse = V::zeros();
        }
        return false;
    }
    let mut common = with.min(against);
    let mut minnormed = false;
    // Compiled default since 0.6.15; off-switch LEGOPHYS_NO_SQUEEZE_MINNORM.
    if !crate::env_flag!("LEGOPHYS_NO_SQUEEZE_MINNORM") {
        // Trigger: only a pair with a last load > 100x the lighter body's static
        // weight per step is min-normed. This threshold separates a pathological
        // (self-cancelling, compounding) squeeze from ordinary statically
        // indeterminate support, whose normal-load split is not unique and is
        // carried by the warm start together with the friction it supports.
        // Evidence: applying min-norm to every warm start
        // (LEGOPHYS_SQUEEZE_MINNORM_ALWAYS=1) regressed 9 --slow scenes on the
        // 0.6.15 base (press_5N 0.004->0.103, s203_wedge 1e-10->4.16, s14_b20,
        // s430, s426, s401 kick ensemble, c80_s678, clip4_wall_cell, arm
        // identity): resting stacks creep when their support is redistributed.
        let light = a.inverse_mass.max(b.inverse_mass);
        let excessive = crate::env_flag!("LEGOPHYS_SQUEEZE_MINNORM_ALWAYS")
            || (light > 0. && (0..rows.len()).any(|i| load_of(i) > 100. * weight_per_kg / light));
        if excessive && squeeze_minnorm(rows) {
            // The min-norm sees only the rows' warm impulses (speculative rows
            // are 0), so the opposing side carried by speculative rows (s65
            // cavity guard, pair_prev loads) is still bounded below.
            // LEGOPHYS_SQUEEZE_MINNORM_EARLY_RETURN restores the skip.
            if crate::env_flag!("LEGOPHYS_SQUEEZE_MINNORM_EARLY_RETURN") {
                return true;
            }
            minnormed = true;
        }
    }
    // Keep a bounded squeeze: a press fit (stud between tube walls) holds by
    // friction from exactly this common mode, so only the excess over 100x
    // the lighter body's static weight per step is removed (the s110 squeeze
    // was ~1e6x). Same threshold as the diagnostic.
    let light = a.inverse_mass.max(b.inverse_mass);
    if light > 0. {
        common -= (100. * weight_per_kg / light).min(common);
    }
    if common <= 0. {
        return minnormed;
    }
    let (keep_with, keep_against) = ((with - common) / with, (against - common) / against);
    for c in rows.iter_mut() {
        let s = c.normal.dot(&axis);
        if s > 0.5 {
            c.impulse *= keep_with;
        } else if s < -0.5 {
            c.impulse *= keep_against;
        }
    }
    true
}

/// LEGOPHYS_SQUEEZE_MINNORM: replace the pair's warm normal loads lambda by the
/// minimum-norm non-negative loads lambda' with the same net wrench on body B
/// (G lambda' = G lambda, G columns = [n_i; r_i x n_i]): the self-cancelling
/// (internal) part is removed along every axis, the true support kept. Solved
/// in the 6-D dual: lambda' = max(0, G^T y), Newton on G max(0, G^T y) = w.
/// Each row's warm impulse (normal + tangential) is scaled by lambda'_i/lambda_i.
fn squeeze_minnorm(rows: &mut [Contact]) -> bool {
    use rapier3d::na::{DMatrix, DVector};
    let m = rows.len();
    // Wrench columns: force n, torque on B (r_b x n) and torque on A (r_a x n;
    // constant-zero rows are harmless for a static A).
    let dimw = 9;
    let col = |c: &Contact| {
        let (tb, ta) = (c.arms[1].cross(&c.normal), c.arms[0].cross(&c.normal));
        DVector::from_vec(vec![c.normal.x, c.normal.y, c.normal.z, tb.x, tb.y, tb.z, ta.x, ta.y, ta.z])
    };
    let lam: Vec<f64> = rows.iter().map(|c| c.normal.dot(&c.impulse).max(0.)).collect();
    let g: Vec<DVector<f64>> = rows.iter().map(col).collect();
    let mut w = DVector::zeros(dimw);
    for i in 0..m {
        w += &g[i] * lam[i];
    }
    if w.norm() == 0. {
        return false;
    }
    let scale = g.iter().map(|x| x.norm()).fold(0f64, f64::max).max(1e-300);
    let mut y = DVector::zeros(dimw);
    let mut ok = false;
    for _ in 0..60 {
        let mut f = -&w;
        let mut h = DMatrix::zeros(dimw, dimw);
        for i in 0..m {
            let s = g[i].dot(&y);
            if s > 0. {
                f += &g[i] * s;
                h += &g[i] * g[i].transpose();
            }
        }
        if f.norm() <= 1e-9 * w.norm() {
            ok = true;
            break;
        }
        let reg = 1e-12 * scale * scale + if h.norm() == 0. { 1. } else { 0. };
        let Some(dy) = (h + DMatrix::identity(dimw, dimw) * reg).lu().solve(&(-f)) else { break };
        y += dy;
    }
    if !ok || !y.iter().all(|x| x.is_finite()) {
        return false;
    }
    for i in 0..m {
        let new = g[i].dot(&y).max(0.);
        rows[i].impulse = if lam[i] > 0. { rows[i].impulse * (new / lam[i]).min(1.) } else { rows[i].impulse };
    }
    true
}

#[cfg(test)]
mod squeeze_tests {
    use super::*;
    fn row(normal: V, load: f64) -> Contact {
        Contact { pair: [0, 1], arms: [V::zeros(); 2], normal, friction: 0.5, impulse: normal * load, bias: 0., warm: None }
    }
    fn body(inverse_mass: f64) -> Body {
        Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia: M::zeros() }
    }
    #[test]
    fn squeeze_minnorm_removes_multiaxial_common_mode_keeps_net_wrench() {
        // s14_b27-style: a body squeezed along z (huge, balanced) and along x
        // (smaller, balanced) with a small net upward support. The single-axis
        // common-mode removal only treats the max-load axis; min-norm must
        // remove the balanced part on BOTH axes and keep the net force.
        let mut rows = vec![
            row(V::z(), 1e6 + 10.),
            row(-V::z(), 1e6),
            row(V::x(), 3e5),
            row(-V::x(), 3e5),
        ];
        let net0: V = rows.iter().map(|c| c.impulse).sum();
        assert!(squeeze_minnorm(&mut rows));
        let net1: V = rows.iter().map(|c| c.impulse).sum();
        let total: f64 = rows.iter().map(|c| c.normal.dot(&c.impulse)).sum();
        assert!((net1 - net0).norm() < 1e-6 * 1e6, "net changed {net0:?} -> {net1:?}");
        assert!(total < 20., "balanced loads not removed: total {total}");
    }
    #[test]
    fn rigid_warm_squeeze_releases_without_ejection_and_stays_bounded() {
        // Replaces the 0.6.8 soft-squeeze test (softening removed in 0.6.9):
        // a 0.1 g body wedged between two static walls carrying a huge warm
        // squeeze (s110-style). The rigid path must release it without an
        // ejection and keep the jam within the 100x static-weight bound.
        let dt = 0.002;
        let weight_per_kg = 9810. * dt;
        let fixed = || Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 0., inverse_inertia: M::zeros() };
        let light = Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass: 1e4, inverse_inertia: M::identity() * 1e4 };
        let mut b = [fixed(), fixed(), light];
        let wall = |pair: [usize; 2], normal: V, arm: V| Contact { pair, arms: [V::zeros(), arm], normal, friction: 0.5, impulse: normal * 1e3, bias: 0., warm: None };
        let mut c = vec![wall([0, 2], V::x(), V::new(-4., 1., 0.)), wall([1, 2], -V::x(), V::new(4., -3., 0.))];
        let bound = 100. * weight_per_kg / 1e4;
        let mut peaks = Vec::new();
        for tick in 0..200 {
            b[2].velocity += V::new(0., 0., -9810. * dt);
            let prev: Vec<V> = c.iter().map(|r| r.impulse).collect();
            squeeze_free_warm_start(&mut c, &prev, &b[0], &b[2], weight_per_kg, (0, 2));
            solve(&mut b, &mut c, 512, 1e-9);
            // No ejection: only gravity's free-fall speed is allowed; the
            // released squeeze adds no wall-normal speed or spin.
            let off_gravity = V::new(b[2].velocity.x, b[2].velocity.y, 0.).norm() + b[2].spin.norm();
            let v = b[2].velocity.norm();
            assert!(v.is_finite() && off_gravity < 1e-6 && v <= 9810. * dt * (tick + 1) as f64 + 1e-6, "ejected at tick {tick}: v {} w {} loads {:?}", b[2].velocity, b[2].spin, c.iter().map(|r| r.impulse).collect::<Vec<_>>());
            peaks.push(c.iter().map(|r| r.normal.dot(&r.impulse)).fold(0., f64::max));
        }
        let (early, late) = (peaks[..100].iter().cloned().fold(0., f64::max), peaks[100..].iter().cloned().fold(0., f64::max));
        assert!(late <= bound * (1. + 1e-9), "jam load {late} above bound {bound}");
        assert!(late <= early * 1.05 + 1e-12, "jam still growing: {early} -> {late}");
    }
    #[test]
    fn non_finite_squeeze_drops_warm_start_instead_of_nan() {
        // s65 (0.6.7): infinite opposing loads gave (inf - inf) / inf = NaN.
        let mut rows = vec![row(V::z(), f64::INFINITY), row(-V::z(), f64::INFINITY)];
        let prev: Vec<V> = rows.iter().map(|c| c.impulse).collect();
        squeeze_free_warm_start(&mut rows, &prev, &body(0.), &body(1e3), 19.62, (0, 1));
        assert!(rows.iter().all(|c| c.impulse == V::zeros()));
    }
    #[test]
    fn speculative_opposing_side_bounds_the_warm_squeeze() {
        // touching row warm 1e3 down, speculative row (warm 0, last load 1e3) up
        let mut rows = vec![row(-V::z(), 1e3), row(V::z(), 0.)];
        let prev = vec![-V::z() * 1e3, V::z() * 1e3];
        squeeze_free_warm_start(&mut rows, &prev, &body(0.), &body(1e3), 19.62, (0, 1));
        let keep = -V::z().dot(&rows[0].impulse);
        // 100 x static weight per step of the 1 g body is kept
        assert!(keep.is_finite() && (keep - 100. * 19.62 / 1e3).abs() < 1e-9, "{keep}");
    }
}

/// Solver substeps for catalog piles without a robot: default 4, Rapier 0.29's
/// default `num_solver_iterations` (substep count). LEGOPHYS_SUBSTEPS=k
/// overrides (1 = the 0.6.8 single-step path). Read once.
fn spec_arm_a() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // L1 is opt-in (LEGOPHYS_SPEC_ARM_B=1): B's own witness changed seated
    // stud/tube slides and a wedge (B's gates); L2 (robust kn) fixes t194.
    *F.get_or_init(|| std::env::var_os("LEGOPHYS_SPEC_ARM_B").is_none_or(|v| v == "0"))
}

fn table_fixed_prediction() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("LEGOPHYS_TABLE_FIXED_PREDICTION").is_some_and(|v| v != "0"))
}

fn substep_count() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("LEGOPHYS_SUBSTEPS").ok().and_then(|s| s.parse().ok()).filter(|&k| k >= 1).unwrap_or(4)
    })
}

/// LEGOPHYS_ARM_PILE_LEGACY=1: arm worlds keep the pre-unification robot pile path (one 24-sweep coupled solve +
/// 256-sweep local solve per tick, no substeps, no rolling rows, no CC1, robot-only pile-pile repair). A/B only.
fn arm_pile_legacy() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("LEGOPHYS_ARM_PILE_LEGACY").is_some_and(|v| v != "0"))
}

/// LEGOPHYS_GRIP_TOL=v: while the arm touches a piece, stop sweeping once a whole sweep changes no impulse by more than
/// v (in units of 2.67e-6 N s: 0.001 is a force of 5e-6 N over a 0.5 ms substep). Unset or 0: all sweeps are run.
fn grip_tolerance() -> f64 {
    static T: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("LEGOPHYS_GRIP_TOL").ok().and_then(|s| s.parse().ok()).unwrap_or(0.))
}

/// Inverse mass (bodies are measured in 2x4 bricks) of 1.5 g. A lighter piece that the arm pushes needs rounds around the
/// arm even if nothing presses back from the other side.
const LIGHT: f64 = arm::coupled::BRICK_KG / 1.5e-3;

/// LEGOPHYS_GRIP_WIDE=N: while the arm touches pieces but holds none, up to N sweeps per substep with momentum over its whole group.
fn grip_wide() -> Option<usize> {
    crate::env_flag_usize("LEGOPHYS_GRIP_WIDE").filter(|&n| n > 0)
}

/// Bodies that hang together, through contacts between moving bodies, with one that is marked.
fn connected(bodies: &[Body], contacts: &[Contact], marked: &[bool]) -> Vec<bool> {
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let moves = |i: usize| bodies[i].inverse_mass > 0.;
    let mut parent: Vec<usize> = (0..bodies.len()).collect();
    for c in contacts {
        let [a, b] = c.pair;
        if moves(a) && moves(b) {
            let (x, y) = (find(&mut parent, a), find(&mut parent, b));
            parent[x.max(y)] = x.min(y);
        }
    }
    let mut hit = vec![false; bodies.len()];
    for i in (0..bodies.len()).filter(|&i| marked[i] && moves(i)) {
        hit[find(&mut parent, i)] = true;
    }
    (0..bodies.len()).map(|i| moves(i) && hit[find(&mut parent, i)]).collect()
}

/// LEGOPHYS_GRIP_SETTLED=v: rounds around the arm (LEGOPHYS_GRIP_LOCAL) end once one changes no impulse by more than v.
fn grip_settled() -> f64 {
    static T: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("LEGOPHYS_GRIP_SETTLED").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-6))
}

/// Solver steps an arm world takes per tick: the arm's rows are solved once per substep when the pile physics is
/// unified with it, so a cached row impulse acts over dt / this.
#[cfg(feature = "python")]
pub(crate) fn arm_solver_steps(robot: &arm::coupled::Robot, catalog_parts: bool) -> usize {
    if catalog_parts && !robot.legacy && !arm_pile_legacy() { substep_count() } else { 1 }
}

thread_local! {
    /// Initial-state repair pass in progress (see `repair_initial_overlaps`).
    static INITIAL_REPAIR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Pairs repaired by the current pass: (a, b, depth mm before).
    static REPAIRED: std::cell::RefCell<Vec<(usize, usize, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Pairs selected for initial repair (deeper than the repair threshold at some pass); cleared per repair call.
    static REPAIR_LATCH: std::cell::RefCell<std::collections::HashSet<(usize, usize)>> = std::cell::RefCell::new(std::collections::HashSet::new());
}

/// Initial-repair selection threshold in mm (LEGOPHYS_INITIAL_REPAIR_MIN_UM, default 100 um = CLEAN_OVERLAP gate).
fn initial_repair_min_mm() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_INITIAL_REPAIR_MIN_UM").ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(100.) * 1e-3)
}

/// LEGOPHYS_INITIAL_REPAIR (set by LEGOPHYS_PROFILE=exact): before the first dynamics step of a world (fresh or
/// restored), every pair deeper than LEGOPHYS_INITIAL_REPAIR_MIN_UM (default 100 um, the CLEAN_OVERLAP gate) is
/// depenetrated to the 5 um contact skin by position-only projection
/// (no velocity change, no time advance, ledgered as setup). Coordinator: an interpenetrating initial state is invalid;
/// repairing it is state setup, not dynamics. Every repaired pair is reported (INITIAL_REPAIR lines), since a production
/// snapshot that needs repair is itself a generation defect.
pub(crate) fn initial_repair_on() -> bool {
    !crate::stock_override() && crate::env_on("LEGOPHYS_INITIAL_REPAIR")
}

/// Run up to `passes` position-only projection passes (full target, no velocity write-back, no time advance) until no
/// pair is deeper than the skin. Returns every (a, b, deepest mm) repaired, over all passes.
pub(crate) fn repair_initial_overlaps(
    geometry: &Geometry,
    poses: &mut [Isometry3<f64>],
    bodies: &mut [Body],
    cache: &mut BTreeMap<(usize, usize), Pair>,
    dt: f64,
    passes: usize,
) -> Vec<(usize, usize, f64)> {
    let saved: Vec<(V, V)> = bodies.iter().map(|b| (b.velocity, b.spin)).collect();
    let mut all: Vec<(usize, usize, f64)> = Vec::new();
    REPAIR_LATCH.with(|l| l.borrow_mut().clear());
    for _ in 0..passes {
        INITIAL_REPAIR.with(|r| r.set(true));
        REPAIRED.with(|r| r.borrow_mut().clear());
        advance_scene(geometry, poses, bodies, cache, dt, V::zeros(), None);
        INITIAL_REPAIR.with(|r| r.set(false));
        for (b, (v, w)) in bodies.iter_mut().zip(&saved) {
            b.velocity = *v;
            b.spin = *w;
        }
        let pass: Vec<(usize, usize, f64)> = REPAIRED.with(|r| std::mem::take(&mut *r.borrow_mut()));
        if pass.is_empty() {
            break;
        }
        for p in pass {
            match all.iter_mut().find(|x| x.0 == p.0 && x.1 == p.1) {
                Some(x) => x.2 = x.2.max(p.2),
                None => all.push(p),
            }
        }
    }
    all
}

/// Sweep cap per substep (LEGOPHYS_SUBSTEP_SWEEPS); None = ceil(limit / k).
fn substep_sweeps() -> Option<usize> {
    static S: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_SUBSTEP_SWEEPS").ok().and_then(|s| s.parse().ok()).filter(|&s| s >= 1))
}

thread_local! {
    /// CC1 second pass: per body (sweep floor mm, predicted spin) from the
    /// first pass's post-solve velocities.
    static CC1_HINT: std::cell::RefCell<Option<Vec<(f32, V)>>> = const { std::cell::RefCell::new(None) };
    /// Per-body band (mm) the last advance_scene built its rows with.
    static CC1_USED: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// CC1 miss test (PURE): does any body whose post-solve band exceeds the band
/// its rows were built with (`pre`) now reach, with its post-solve swept box,
/// a neighbour its pre-solve box did not reach? Index 0 is the static world.
pub(crate) fn cc1_missed(aabbs: &[rapier3d::parry::bounding_volume::Aabb], pre: &[f32], post: &[f32]) -> bool {
    cc1_missed_new(aabbs, pre, post, |_, _| false)
}

/// As `cc1_missed`, but a neighbour the body already has a pair (rows) with
/// (`known(i, j)`, i < j) is not a miss.
pub(crate) fn cc1_missed_new(
    aabbs: &[rapier3d::parry::bounding_volume::Aabb],
    pre: &[f32],
    post: &[f32],
    known: impl Fn(usize, usize) -> bool,
) -> bool {
    use rapier3d::parry::bounding_volume::BoundingVolume;
    let loose = |i: usize, s: f32| if s > 0.02 { aabbs[i].loosened(s) } else { aabbs[i].loosened(0.01) };
    (1..aabbs.len()).filter(|&i| post[i] > pre[i]).any(|i| {
        let a1 = loose(i, post[i]);
        let a0 = loose(i, pre[i]);
        (0..aabbs.len()).any(|j| {
            j != i && !known(i.min(j), i.max(j)) && {
                let (p, q) = if j == 0 { (0., 0.) } else { (pre[j], pre[j].max(post[j])) };
                a1.intersects(&loose(j, q)) && !a0.intersects(&loose(j, p))
            }
        })
    })
}

/// Bodies whose post-solve swept box reaches a neighbour the pre-solve box
/// did not (the movers of a CC1 miss; the static world is never flagged).
pub(crate) fn cc1_missed_bodies(
    aabbs: &[rapier3d::parry::bounding_volume::Aabb],
    pre: &[f32],
    post: &[f32],
    exact: impl Fn(usize, usize, f32, f32) -> bool,
) -> Vec<bool> {
    use rapier3d::parry::bounding_volume::BoundingVolume;
    let loose = |i: usize, s: f32| if s > 0.02 { aabbs[i].loosened(s) } else { aabbs[i].loosened(0.01) };
    (0..aabbs.len())
        .map(|i| {
            i > 0 && post[i] > pre[i] && {
                let a1 = loose(i, post[i]);
                let a0 = loose(i, pre[i]);
                (0..aabbs.len()).any(|j| {
                    j != i && {
                        let (p, q) = if j == 0 { (0., 0.) } else { (pre[j], pre[j].max(post[j])) };
                        a1.intersects(&loose(j, q)) && !a0.intersects(&loose(j, p))
                            && exact(i, j, pre[i].max(0.02) + p.max(0.02), post[i] + q)
                    }
                })
            }
        })
        .collect()
}

fn body_reach(geometry: &Geometry, pose: &Isometry3<f64>, i: usize) -> f64 {
    let aabb = geometry.shape(i).compute_aabb(&pose.cast::<f32>());
    let com = (pose * geometry.center(i)).cast::<f32>();
    f64::from(aabb.half_extents().norm() + (aabb.center() - com).norm())
}

/// CC1: in-tick spin re-collision. The rows of a tick are built with each
/// body's swept band from its START-of-tick velocity (F2 / S1 / T1v). An
/// impact inside the solve can give a light body far more motion than that
/// band covers (s1269: a 16.8 g plate lands off-centre on a 0.6 g tile, which
/// leaves the solve at 205 rad/s = 23 deg per tick and sweeps 2.0 mm into its
/// neighbour where no row existed). When a body's post-solve swept motion
/// exceeds the band its rows were built with, the tick is redone from its
/// start with bands and spin predictions taken from those post-solve
/// velocities (S1/T1v then cover the new motion). Never fires at rest:
/// post-solve motion there is at or below the pre-solve band.
/// Catalog piles without a robot. Off: LEGOPHYS_NO_CC1=1.
pub(crate) fn advance_scene_cc1(
    geometry: &Geometry,
    poses: &mut [Isometry3<f64>],
    bodies: &mut [Body],
    cache: &mut BTreeMap<(usize, usize), Pair>,
    dt: f64,
    gravity: V,
    robot: Option<(&mut arm::coupled::Robot, f64)>,
) -> f32 {
    let unified_arm = robot.as_ref().is_some_and(|(r, _)| !r.legacy) && !arm_pile_legacy();
    let on = (robot.is_none() || unified_arm) && !geometry.parts.is_empty() && !crate::env_flag!("LEGOPHYS_NO_CC1");
    if !on {
        return advance_scene(geometry, poses, bodies, cache, dt, gravity, robot);
    }
    // Arm worlds: the redo must also start from the arm's pre-step state (prepare/integrate mutate it).
    let mut robot = robot;
    let r0 = robot.as_ref().map(|(r, _)| (**r).clone());
    let p0 = poses.to_vec();
    // The redo must start from the same warm start: the first pass writes its
    // impulses back into the pair cache, and warm-starting the redo with them
    // would apply the impact a second time. Snapshot only the impulses
    // (the whole pair cache, parry workspaces included, is restored).
    // LEGOPHYS_CC1_KEEP_WARM=1: old behaviour (A/B).
    let c0 = (!crate::env_flag!("LEGOPHYS_CC1_KEEP_WARM")).then(|| cache.clone());
    let b0: Vec<(V, V)> = bodies.iter().map(|b| (b.velocity, b.spin)).collect();
    let band = |i: usize, v: &V, w: &V| ((v.norm() + w.norm() * body_reach(geometry, &p0[i], i)) * dt) as f32;
    let ledger_mark = crate::impulse_ledger::mark();
    let depth = advance_scene(geometry, poses, bodies, cache, dt, gravity, robot.as_mut().map(|(r, t)| (&mut **r, *t)));
    // The bands the first pass's rows were actually built with.
    let mut pre: Vec<f32> = CC1_USED.with(|u| std::mem::take(&mut *u.borrow_mut()));
    pre[0] = 0.;
    let post: Vec<f32> = (0..bodies.len()).map(|i| if i == 0 { 0. } else { band(i, &bodies[i].velocity, &bodies[i].spin) }).collect();
    if !(1..bodies.len()).any(|i| post[i] > pre[i]) {
        return depth;
    }
    // Only a miss matters: a body whose post-solve swept box reaches a
    // neighbour its pre-solve box (the one its rows were built from) did not.
    // Faster-than-predicted motion that stays among existing rows is covered.
    let aabbs: Vec<_> = (0..bodies.len()).map(|i| geometry.shape(i).compute_aabb(&p0[i].cast::<f32>())).collect();
    let exact_on = !crate::env_flag!("LEGOPHYS_CC1_AABB_ONLY");
    let exact = |i: usize, j: usize, pre_sum: f32, post_sum: f32| {
        !exact_on || {
            let (ti, tj) = (p0[i].cast::<f32>(), p0[j].cast::<f32>());
            rapier3d::parry::query::distance(&ti, geometry.shape(i).as_ref(), &tj, geometry.shape(j).as_ref())
                .map_or(true, |d| d <= post_sum && d > pre_sum)
        }
    };
    let flags = cc1_missed_bodies(&aabbs, &pre, &post, exact);
    if !flags.iter().any(|&f| f) {
        return depth;
    }
    if crate::env_flag_usize("LEGOPHYS_DIAG_CC1").is_some() {
        let worst = (1..bodies.len()).max_by(|&x, &y| (post[x] - pre[x]).total_cmp(&(post[y] - pre[y]))).unwrap();
        eprintln!("CC1 redo: body {worst} band {:.3} -> {:.3} mm v0 {:.1} w0 {:.1} v1 {:.1} w1 {:.1}", pre[worst], post[worst], b0[worst].0.norm(), b0[worst].1.norm(), bodies[worst].velocity.norm(), bodies[worst].spin.norm());
    }
    let null_hint = crate::env_flag!("LEGOPHYS_CC1_NULL_HINT");
    let band_only = crate::env_flag!("LEGOPHYS_CC1_BAND_ONLY");
    let spin_only = crate::env_flag!("LEGOPHYS_CC1_SPIN_ONLY");
    let flags = if crate::env_flag!("LEGOPHYS_CC1_ALL_BODIES") { vec![true; bodies.len()] } else { flags };
    let hint: Vec<(f32, V)> = (0..bodies.len())
        .map(|i| {
            if null_hint {
                (0., b0[i].1)
            } else {
                (if spin_only || !flags[i] { 0. } else { post[i].max(0.) }, if band_only { b0[i].1 } else { bodies[i].spin })
            }
        })
        .collect();
    poses.copy_from_slice(&p0);
    for (b, (v, w)) in bodies.iter_mut().zip(&b0) {
        b.velocity = *v;
        b.spin = *w;
    }
    if let Some(c0) = c0 {
        *cache = c0;
    }
    if let (Some((r, _)), Some(r0)) = (robot.as_mut(), r0) {
        **r = r0;
    }
    // The first attempt is discarded: its ledger records describe impulses that never acted.
    crate::impulse_ledger::rewind(&ledger_mark);
    CC1_HINT.with(|h| *h.borrow_mut() = Some(hint));
    let d2 = advance_scene(geometry, poses, bodies, cache, dt, gravity, robot.as_mut().map(|(r, t)| (&mut **r, *t)));
    CC1_HINT.with(|h| *h.borrow_mut() = None);
    d2
}

/// What contact detection reads: nothing of it changes while the pairs of a tick are looked at.
struct Look<'a> {
    geometry: &'a Geometry<'a>,
    poses: &'a [Isometry3<f64>],
    transforms: &'a [Isometry3<f32>],
    bounds: &'a [rapier3d::parry::bounding_volume::Aabb],
    bodies: &'a [Body],
    dt: f64,
    speculative: bool,
    /// The general narrow phase refreshes deep pairs of this kind of scene.
    refresh: bool,
    near_limit: Option<f64>,
}

/// A pair whose boxes meet, and how many of its manifolds are for this tick only once its contacts are known.
struct Met {
    pair: (usize, usize),
    prediction: f32,
    added: Option<usize>,
}

/// Whether this is a second pass over a tick, with the motion the first one ended with: then everything is looked at anew.
pub(crate) fn looking_ahead() -> bool {
    CC1_HINT.with(|h| h.borrow().is_some())
}

/// LEGOPHYS_PAIR_THREADS=N: so many threads look for contacts. The result is the same to the last bit.
fn pair_threads() -> usize {
    crate::env_flag_usize("LEGOPHYS_PAIR_THREADS").unwrap_or(1).max(1)
}

impl Look<'_> {
    /// The shape of a piece for its pair with `b`: of the table only the part that `b` can reach.
    fn shape(&self, i: usize, b: usize) -> &SharedShape {
        if i == 0 { self.geometry.table_for(&self.bounds[b]) } else { self.geometry.shape(i) }
    }

    /// Look at every pair without contacts yet; `found` is told of each.
    fn all(&self, met: &mut [Met], cache: &mut BTreeMap<(usize, usize), Pair>, mut found: impl FnMut(&Met, &Pair, usize)) {
        let open: Vec<&mut Met> = met.iter_mut().filter(|m| m.added.is_none()).collect();
        // Fewer are not worth starting threads for. A second pass with predicted motion keeps that motion per thread.
        let threads = pair_threads().min(open.len() / 8);
        if threads < 2 || CC1_HINT.with(|h| h.borrow().is_some()) {
            for m in open {
                let pair = cache.entry(m.pair).or_default();
                let added = self.at(m.pair.0, m.pair.1, pair, m.prediction);
                found(m, pair, added);
                m.added = Some(added);
            }
            return;
        }
        let mut wanted: std::collections::HashMap<(usize, usize), &mut Met> = open.into_iter().map(|m| (m.pair, m)).collect();
        let jobs: Vec<std::sync::Mutex<(&mut Met, &mut Pair)>> =
            cache.iter_mut().filter_map(|(key, pair)| wanted.remove(key).map(|m| std::sync::Mutex::new((m, pair)))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || {
            while let Some(job) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                let mut job = job.lock().unwrap();
                let (m, pair) = &mut *job;
                m.added = Some(self.at(m.pair.0, m.pair.1, pair, m.prediction));
            }
        };
        std::thread::scope(|s| {
            for _ in 1..threads {
                s.spawn(work);
            }
            work();
        });
        for job in jobs {
            let (m, pair) = job.into_inner().unwrap();
            found(m, pair, m.added.unwrap_or(0));
        }
    }

    /// Find the contacts of a pair anew. Returns how many of its last manifolds are for this tick only.
    fn at(&self, a: usize, b: usize, pair: &mut Pair, prediction: f32) -> usize {
        let &Look { geometry, poses, transforms, bodies, dt, speculative, near_limit, .. } = self;
        use crate::narrow_profile as np_;
        let shape_at = |i: usize| self.shape(i, b);
        let mut added = 0;
        let span = np_::Span::new(np_::UPDATE_WITH);
        let rim_prev = if speculative { crate::support_witness::snapshot(&pair.manifolds) } else { Vec::new() };
        let fn_old = if speculative && crate::face_normal::enabled() { pair.manifolds.clone() } else { Vec::new() };
        pair.update_with(
            shape_at(a),
            shape_at(b),
            &poses[a].inv_mul(&poses[b]),
            &transforms[a].inv_mul(&transforms[b]),
            a == 0 && !geometry.parts.is_empty(),
            geometry.prepared(b),
            prediction,
            speculative,
            speculative,
        );
        if speculative {
            // FN1: parry's near-zero-distance GJK normal for a lying
            // cylinder on a planar face is degenerate (rolling bar: 12-64
            // deg off); the face side has a closed form (face_normal.rs).
            // Annular leaves belong to tube::refine.
            let (na, nb) = (geometry.annuli(a), geometry.annuli(b));
            crate::face_normal::correct(
                shape_at(a).as_ref(),
                shape_at(b).as_ref(),
                &transforms[a].inv_mul(&transforms[b]),
                prediction,
                &mut pair.manifolds,
                &fn_old,
                |s1, s2| na.get(&s1).is_some() || nb.get(&s2).is_some()
                    || !na.end_clips(s1).is_empty() || !nb.end_clips(s2).is_empty(),
            );
        }
        drop(span);
        let span = np_::Span::new(np_::REFRESH_DEEP);
        if !pair.static_face_rows
            && (self.refresh
                || tube::invalid_axis(
                    shape_at(a),
                    shape_at(b),
                    &transforms[a].inv_mul(&transforms[b]),
                    &pair.manifolds,
                ))
        {
            refresh_deep_pair(
                shape_at(a),
                shape_at(b),
                &transforms[a].inv_mul(&transforms[b]),
                &mut pair.manifolds,
                &mut pair.workspace,
            );
            tube::repair_invalid(
                shape_at(a),
                shape_at(b),
                &transforms[a].inv_mul(&transforms[b]),
                &mut pair.manifolds,
            );
        }
        drop(span);
        let span = np_::Span::new(np_::TUBE_REFINE);
        if let Some(db) = crate::env_flag_usize("LEGOPHYS_DIAG_ROLL_BODY") {
            if a == db || b == db {
                let warm = rim_prev.iter().filter(|p| p.3.norm() > 0.).count();
                eprintln!("TUBEPREV ({a},{b}) prev {} warm {} cur {:?}", rim_prev.len(), warm,
                    pair.manifolds.iter().map(|m| (m.subshape1, m.subshape2, m.points.len(), m.points.iter().filter(|p| p.data.norm() > 0.).count())).collect::<Vec<_>>());
            }
        }
        tube::refine_warm(
            shape_at(a),
            shape_at(b),
            geometry.annuli(a),
            geometry.annuli(b),
            &transforms[a].inv_mul(&transforms[b]),
            prediction,
            &mut pair.manifolds,
            &rim_prev,
        );
        if let Some(db) = crate::env_flag_usize("LEGOPHYS_DIAG_ROLL_BODY") {
            if a == db || b == db {
                eprintln!("TUBEPOST ({a},{b}) {:?}", pair.manifolds.iter().filter(|m| !m.points.is_empty())
                    .map(|m| (m.subshape1, m.subshape2, m.points.iter().map(|p| (p.dist * 1e3, p.data.norm())).collect::<Vec<_>>())).collect::<Vec<_>>());
            }
        }
        drop(span);
        let span = np_::Span::new(np_::SUPPORT);
        if speculative {
            if let Some(db) = crate::env_flag_usize("LEGOPHYS_DIAG_PRED_BODY") {
                if a == db || b == db { eprintln!("RIMPAIR ({a},{b})"); }
            }
            let (na, nb) = (geometry.annuli(a), geometry.annuli(b));
            let annular = |s1: u32, s2: u32| na.get(&s1).is_some() || nb.get(&s2).is_some()
                || !na.end_clips(s1).is_empty() || !nb.end_clips(s2).is_empty();
            // The table's static-face producer keeps its manifolds;
            // analytic caps are for native pairs.
            let caps_analytic = !pair.static_face_rows;
            if caps_analytic {
                let next = |i: usize| if i == 0 { poses[i] } else { crate::spin_predict::predict(&poses[i], &geometry.center(i), &bodies[i], dt) };
                let next_rel = next(a).inv_mul(&next(b)).cast::<f32>();
                crate::cap_contact::apply(
                    shape_at(a),
                    shape_at(b),
                    &transforms[a].inv_mul(&transforms[b]),
                    prediction,
                    &mut pair.manifolds,
                    &rim_prev,
                    annular,
                    Some(next_rel),
                );
            }
            crate::support_witness::support_filtered(
                shape_at(a),
                shape_at(b),
                &transforms[a].inv_mul(&transforms[b]),
                prediction,
                &mut pair.manifolds,
                &rim_prev,
                annular,
                caps_analytic,
            );
        }
        drop(span);
        // S1: spin-predicted witness for fast-rotating curved leaves
        // (spin_predict.rs). Appended for this tick only; removed after
        // the impulse write-back so parry's workspace never sees it.
        if speculative && crate::spin_predict::enabled() {
            // CC1 second pass: predict with the first pass's post-solve spin.
            let pbody = |i: usize| Body {
                velocity: bodies[i].velocity,
                spin: CC1_HINT.with(|h| h.borrow().as_ref().map_or(bodies[i].spin, |hv| hv[i].1)),
                inverse_mass: bodies[i].inverse_mass,
                inverse_inertia: bodies[i].inverse_inertia,
            };
            let err = |i: usize| {
                if i == 0 {
                    return 0.;
                }
                let s = shape_at(i).compute_local_bounding_sphere();
                let reach = f64::from(s.radius) + (s.center.cast::<f64>() - geometry.center(i)).norm();
                crate::spin_predict::spin_error(&pbody(i), reach, dt)
            };
            if err(a).max(err(b)) > 0.02 {
                // Only a witness the current rows do not already carry:
                // the predicted overlap must exceed the pair's present
                // depth by the 0.02 mm prediction band (a rolling body
                // keeps its 5 um rest overlap: no extra row).
                let current = pair
                    .manifolds
                    .iter()
                    .flat_map(|m| m.points.iter())
                    .map(|p| -f64::from(p.dist))
                    .fold(0., f64::max);
                let next = |i: usize| crate::spin_predict::predict(&poses[i], &geometry.center(i), &pbody(i), dt);
                if let Some(m) = crate::spin_predict::witness(
                    shape_at(a), shape_at(b), geometry.annuli(a), geometry.annuli(b),
                    &poses[a], &poses[b], &next(a), &next(b), current + 0.02,
                ) {
                    pair.manifolds.push(m);
                    added += 1;
                }
            }
        }
        // Curved-support row (s974): a touching annular-tube contact on a
        // rotating body gets the deepest point at S1's rotation-predicted
        // pose as one bias-0 row (spin_predict::curved_support), unless
        // S1 already added its witness or an existing row is within
        // 10 um of it (merge_coincident's coincidence distance).
        if speculative && crate::spin_predict::curved_enabled() && added == 0 {
            let (na, nb) = (geometry.annuli(a), geometry.annuli(b));
            let curved = |s1: u32, s2: u32| na.get(&s1).is_some() || nb.get(&s2).is_some();
            let touching = pair.manifolds.iter().any(|m| curved(m.subshape1, m.subshape2) && m.points.iter().any(|p| p.dist <= 0.005));
            let w_rel = bodies[b].spin - if a == 0 { V::zeros() } else { bodies[a].spin };
            let turns = near_limit.is_none_or(|limit| near::turned(&w_rel, dt, 2. * near::region(&self.bounds[a], &self.bounds[b]).1) > limit);
            if touching && w_rel.norm() > 0. && turns {
                if crate::env_flag_usize("LEGOPHYS_DIAG_ROLL_BODY").is_some_and(|d| d == a || d == b) {
                    eprintln!("CURVEDTRY ({a},{b})");
                }
                let next = |i: usize| crate::spin_predict::predict(&poses[i], &geometry.center(i), &bodies[i], dt);
                let rows = if crate::spin_predict::curved_anchor_enabled() {
                    let leaves: Vec<(u32, u32)> = pair.manifolds.iter()
                        .filter(|m| curved(m.subshape1, m.subshape2) && m.points.iter().any(|p| p.dist <= 0.005))
                        .map(|m| (m.subshape1, m.subshape2)).collect();
                    let mut rows = crate::spin_predict::curved_support_leaves(
                        shape_at(a), shape_at(b), na, nb, &poses[a], &poses[b], &next(a), &next(b), f64::from(prediction), &leaves,
                    );
                    // Warm start from last tick's row on the same leaves
                    // within 0.1 mm (refine_warm's distance for id-less rows).
                    for m in rows.iter_mut() {
                        let p = m.points[0].local_p1;
                        if let Some(w) = pair.curved_warm.iter().find(|w| w.0 == m.subshape1 && w.1 == m.subshape2 && (w.2 - p).norm() < 0.1) {
                            m.points[0].data = w.3;
                        }
                    }
                    rows
                } else {
                    crate::spin_predict::curved_support(
                        shape_at(a), shape_at(b), na, nb, &poses[a], &poses[b], &next(a), &next(b), f64::from(prediction),
                    ).into_iter().collect()
                };
                for m in rows {
                    let q = poses[a] * m.points[0].local_p1.cast::<f64>();
                    let dup = pair.manifolds.iter().any(|e| e.points.iter().any(|p| {
                        let pw = poses[a] * (e.subshape_pos1.unwrap_or_default() * p.local_p1).cast::<f64>();
                        (pw - q).norm() < 0.01
                    }));
                    if !dup {
                        if crate::env_flag_usize("LEGOPHYS_DIAG_ROLL_BODY").is_some_and(|d| d == a || d == b) {
                            eprintln!("CURVED ({a},{b}) gap_um {:.3}", m.points[0].dist * 1e3);
                        }
                        pair.manifolds.push(m);
                        added += 1;
                    }
                }
            }
        }
        if speculative && prediction > 0.02 {
            // T1v: speculative rows at partner vertices within the swept
            // band that parry's feature-based manifold leaves out
            // (face_normal::speculative_vertices). This tick only.
            for m in crate::face_normal::speculative_vertices(
                shape_at(a).as_ref(),
                shape_at(b).as_ref(),
                &transforms[a].inv_mul(&transforms[b]),
                prediction,
                &pair.manifolds,
            ) {
                pair.manifolds.push(m);
                added += 1;
            }
        }
        added
    }
}

fn advance_scene(
    geometry: &Geometry,
    poses: &mut [Isometry3<f64>],
    bodies: &mut [Body],
    cache: &mut BTreeMap<(usize, usize), Pair>,
    dt: f64,
    gravity: V,
    robot: Option<(&mut arm::coupled::Robot, f64)>,
) -> f32 {
    let mut robot = robot;
    use crate::narrow_profile as np_;
    let _step_span = np_::Span::new(np_::STEP_TOTAL);
    let bounds_span = np_::Span::new(np_::BOUNDS);
    crate::impulse_ledger::gravity(bodies, gravity, dt);
    let timing = Instant::now();
    let mut times = [0.; 7];
    let mut depth = 0f32;
    let mut contacts = Vec::new();
    let mut slots = Vec::new();
    // Signed gap of each solver row at step start (substeps only).
    let mut gaps: Vec<f64> = Vec::new();
    // curved_support rows (CURVED_FID marker), aligned with `gaps`.
    let mut curved_rows: Vec<bool> = Vec::new();
    // Substep motion (displacement, rotation) replacing the final explicit
    // integration when LEGOPHYS_SUBSTEPS > 1 (catalog piles, no robot).
    let mut substep_motion: Option<(Vec<V>, Vec<UnitQuaternion<f64>>)> = None;
    // Impulse ledger: rolling-resistance angular impulses of this tick (summed
    // over substeps), recorded as pure couples at writeback.
    let mut rolling_ledger: Vec<([usize; 2], V, V)> = Vec::new();
    // Ledger only (empty unless a capture is active and the solve substeps): per-substep contact
    // impulses (index = contact row) and rolling couples, written back as substep-tagged rows.
    let mut sub_impulses: Vec<Vec<V>> = Vec::new();
    let mut sub_rolling: Vec<Vec<([usize; 2], V, V)>> = Vec::new();
    let mut corrections = vec![V::zeros(); poses.len()];
    let mut spin_witnesses: Vec<(usize, usize)> = Vec::new();
    let mut curved_next: std::collections::HashMap<(usize, usize), Vec<(u32, u32, rapier3d::na::Point3<f32>, V)>> = std::collections::HashMap::new();
    let mut d1_pairs: Vec<(usize, usize)> = Vec::new();
    let mut projections: Vec<(usize, usize, V, rapier3d::na::Point3<f64>, bool)> = Vec::new();
    let shape_at = |i| geometry.shape(i);
    let transforms: Vec<_> = poses.iter().map(|p| p.cast::<f32>()).collect();
    // F2: worst-case surface travel this step (mm), including this step's
    // gravity. Bodies slower than the fixed 0.02 mm prediction keep the
    // exact pre-F2 path, as do legacy (non-catalog) scenes.
    let speculative = !geometry.parts.is_empty();
    // Arm worlds with catalog parts simulate the pile with the production pile physics (substeps, residual-stopped
    // 512-sweep budget, rolling-resistance rows, CC1, no robot-only pile repair), with the arm's prepare / sweep /
    // integrate run inside every substep at h = dt/k. Off: LEGOPHYS_ARM_PILE_LEGACY=1 (the pre-0.6.15 robot path).
    let unified = speculative && robot.as_ref().is_some_and(|(r, _)| !r.legacy) && !arm_pile_legacy();
    let sweep: Vec<f32> = transforms
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if i == 0 || !speculative {
                return 0.;
            }
            let aabb = shape_at(i).compute_aabb(p);
            let com = (poses[i] * geometry.center(i)).cast::<f32>();
            let reach = aabb.half_extents().norm() + (aabb.center() - com).norm();
            let v = bodies[i].velocity + gravity * dt;
            let own = ((v.norm() + bodies[i].spin.norm() * reach as f64) * dt) as f32;
            // CC1 second pass: the band covers the first pass's post-solve motion.
            CC1_HINT.with(|h| h.borrow().as_ref().map_or(own, |hv| own.max(hv[i].0)))
        })
        .collect();
    // CC1 trigger compares post-solve motion with exactly these bands.
    CC1_USED.with(|u| *u.borrow_mut() = sweep.iter().map(|s| s.max(0.02)).collect());
    let bounds: Vec<_> = transforms
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let aabb = shape_at(i).compute_aabb(p);
            if sweep[i] > 0.02 { aabb.loosened(sweep[i]) } else { aabb.loosened(0.01) }
        })
        .collect();
    cache.retain(|&(a, b), _| bounds[a].intersects(&bounds[b]));
    times[0] = timing.elapsed().as_secs_f64();
    drop(bounds_span);
    let mut candidate_pairs = 0usize;
    // LEGOPHYS_STILL_PAIRS (still.rs); a second pass with predicted motion looks at every pair.
    let still_on = speculative && still::on();
    let mut still_pairs = if still_on { rest::take_pairs() } else { Default::default() };
    still_pairs.keep(cache);
    // LEGOPHYS_NEAR_PAIRS (near.rs) takes the place of still.rs where it is on.
    let near_limit = near::limit().filter(|_| speculative && robot.is_some());
    let mut near_pairs = if near_limit.is_some() { rest::take_near() } else { Default::default() };
    near_pairs.keep(cache);
    let refresh = !unified && robot.as_ref().is_some_and(|(r, _)| !r.legacy);
    let look_all = looking_ahead();
    let slow = if still_on && CC1_HINT.with(|h| h.borrow().is_none()) { still::slow(bodies) } else { vec![false; bodies.len()] };
    for b in 1..poses.len() {
        bodies[b].velocity += gravity * dt;
        let rot = poses[b].rotation.to_rotation_matrix();
        bodies[b].inverse_inertia = rot * geometry.inertia(b) * rot.inverse();
    }
    // Every pair whose boxes meet: its contacts are taken over from an earlier tick if that is allowed, else looked for.
    let look = Look { geometry, poses, transforms: &transforms, bounds: &bounds, bodies, dt, speculative, refresh, near_limit };
    let look_clock = Instant::now();
    let mut met: Vec<Met> = Vec::new();
    for b in 1..poses.len() {
        for a in 0..b {
            if !bounds[a].intersects(&bounds[b]) {
                continue;
            }
            let pair = cache.entry((a, b)).or_default();
            if a == 0 && geometry.static_parts.is_some() {
                // Rows from the whole compound cannot be reinterpreted by the
                // prefix (leaf ids past it do not exist there).
                let leaves = geometry.table_for(&bounds[b]).as_compound().map_or(1, |c| c.shapes().len());
                if pair.manifolds.iter().any(|m| m.subshape1 as usize >= leaves) {
                    pair.manifolds.clear();
                    pair.workspace = None;
                    pair.static_face_rows = false;
                }
            }
            let reach = sweep[a] + sweep[b];
            let prediction = if reach > 0.02 { reach } else { 0.02 };
            let added = match near_limit {
                Some(_) if look_all => None,
                Some(limit) => {
                    let (middle, radius) = near::region(&bounds[a], &bounds[b]);
                    let region = (poses[b].inverse_transform_point(&middle), radius);
                    let added = near_pairs.reuse((a, b), &mut pair.manifolds, &poses[a].inv_mul(&poses[b]), region, prediction, limit);
                    added.map(|added| {
                        for m in added {
                            let mut m = m.clone();
                            for p in &mut m.points {
                                p.data = pair.curved_warm.iter().find(|w| w.0 == m.subshape1 && w.1 == m.subshape2 && (w.2 - p.local_p1).norm() < 0.1).map_or(V::zeros(), |w| w.3);
                            }
                            pair.manifolds.push(m);
                        }
                        added.len()
                    })
                }
                None if slow[a] && slow[b] => still_pairs.reuse((a, b), pair, poses, prediction),
                None => None,
            };
            met.push(Met { pair: (a, b), prediction, added });
        }
    }
    look.all(&mut met, cache, |&Met { pair: (a, b), prediction, .. }, pair, added| {
        if near_limit.is_some() {
            let relative = poses[a].inv_mul(&poses[b]);
            near_pairs.found((a, b), &pair.manifolds, &relative, prediction, added, || near::distance(&relative, look.shape(a, b), geometry.shape(b)));
        } else if still_on {
            still_pairs.found((a, b), pair, poses, prediction, added);
        }
    });
    times[1] += look_clock.elapsed().as_secs_f64();
    {
        for Met { pair: (a, b), prediction, added } in met {
            let pair_clock = Instant::now();
            // Static catalog parts: body 0 is the plain table + box prefix
            // unless b can reach a part leaf (StaticLeaves).
            let shape_at = |i: usize| if i == 0 { geometry.table_for(&bounds[b]) } else { geometry.shape(i) };
            candidate_pairs += 1;
            let Some(pair) = cache.get_mut(&(a, b)) else { continue };
            spin_witnesses.extend(std::iter::repeat((a, b)).take(added.unwrap_or(0)));
            let _rows_span = np_::Span::new(np_::ROWS);
            let pair_first = contacts.len();
            let proj_first = projections.len();
            let mut pair_prev: Vec<V> = Vec::new();
            let mut deepest = 0.;
            let mut push = V::zeros();
            let mut witness = rapier3d::na::Point3::origin();
            for (mi, m) in pair.manifolds.iter_mut().enumerate() {
                let local = m.subshape_pos1.unwrap_or_default();
                let local2 = m.subshape_pos2.unwrap_or_default();
                let n =
                    (poses[a].rotation * (local.rotation * m.local_n1).cast::<f64>()).normalize();
                if !(n.iter().all(|v| v.is_finite()) && (n.norm() - 1.).abs() < 1e-6) {
                    // A degenerate producer row (e.g. parry GJK at exactly
                    // zero distance) can carry a zero normal; normalising it
                    // gives NaN, which poisons the solve ("lost brick").
                    // A row without a direction cannot constrain anything.
                    for p in m.points.iter_mut() {
                        p.data = V::zeros();
                    }
                    continue;
                }
                // Coincident witnesses make the rows rank deficient: PGS then
                // redistributes one load among them arbitrarily (s419: parry
                // clipped a tile skirt edge across the sub-0.3 mm fillet facets
                // of 6970's rounded hull corner, 6 rows within 2 um; one
                // redistribution dropped the pair's support 620 -> 250 in a
                // tick and the tile ratcheted). Merge witnesses closer than
                // 10 um on both bodies, keeping the deeper one and summing
                // the warm start.
                merge_coincident(&mut m.points);
                // Rounded stud tops (role "stud"): per-witness normal, gap and
                // cylinder-side witness from stud_fillet::round.
                let fillet = {
                    let la = crate::collision::leaf(shape_at(a), m.subshape1);
                    let lb = crate::collision::leaf(shape_at(b), m.subshape2);
                    let rel = local.inverse() * transforms[a].inv_mul(&transforms[b]) * local2;
                    match (geometry.annuli(a).stud_fillet(m.subshape1), geometry.annuli(b).stud_fillet(m.subshape2), la, lb) {
                        (Some(rf), _, Some(c), Some(o)) if c.as_cylinder().is_some() => Some((true, rf, c.clone(), o.clone(), rel)),
                        (_, Some(rf), Some(o), Some(c)) if c.as_cylinder().is_some() => Some((false, rf, c.clone(), o.clone(), rel.inverse())),
                        _ => None,
                    }
                };
                let n_manifold = n;
                for (pi, p) in m.points.iter_mut().enumerate() {
                    let (n, pdist, plocal1) = match &fillet {
                        Some((cyl_first, rf, c, o, to_cyl)) => {
                            let cyl = c.as_cylinder().unwrap();
                            // Cylinder-frame witnesses and outward cylinder normal.
                            let (pc, q, nc) = if *cyl_first {
                                (p.local_p1, to_cyl * p.local_p2, m.local_n1)
                            } else {
                                (p.local_p2, to_cyl * p.local_p1, m.local_n2)
                            };
                            match crate::stud_fillet::round(cyl, *rf, pc, q, nc, p.dist, o.as_ref(), to_cyl) {
                                Some(r) => {
                                    let (lc, cyl_body) = if *cyl_first { (local, a) } else { (local2, b) };
                                    let n_world = (poses[cyl_body].rotation * (lc.rotation * r.normal).cast::<f64>()).normalize();
                                    let n_a = if *cyl_first { n_world } else { -n_world };
                                    // Body-a witness: the cylinder point (a = cylinder) or
                                    // the other leaf's point (unchanged) otherwise.
                                    let w1 = if *cyl_first { r.witness } else { p.local_p1 };
                                    (n_a, r.gap, w1)
                                }
                                None => (n_manifold, p.dist, p.local_p1),
                            }
                        }
                        None => (n_manifold, p.dist, p.local_p1),
                    };
                    let ahead = pdist > 0.005;
                    if let Some(db) = crate::env_flag_usize("LEGOPHYS_DIAG_PRED_BODY") {
                        if a == db || b == db {
                            eprintln!("PRED pair ({a},{b}) sub ({},{}) pt {pi} dist_um {:.2} prediction_um {:.2} sweep_um ({:.2},{:.2}) eligible {}",
                                m.subshape1, m.subshape2, p.dist * 1e3, prediction * 1e3, sweep[a] * 1e3, sweep[b] * 1e3,
                                !(ahead && (!speculative || p.dist > prediction)));
                        }
                    }
                    // F1: every not-yet-touching witness inside the prediction
                    // band (static face rows included) is a speculative row, so
                    // a corner the solver would otherwise ignore for one step
                    // cannot free-fall through the surface and be pushed out.
                    if ahead && (!speculative || pdist > prediction) {
                        p.data = V::zeros();
                        continue;
                    }
                    if ahead {
                        // Speculative: no warm start; may close gap/dt this step.
                        // Its last load still counts as the opposing side of
                        // a squeeze (s65 cavity: warm top rows vs speculative
                        // bottom rows grew x1.3 per tick to an explosion).
                        pair_prev.push(p.data);
                        p.data = V::zeros();
                    } else {
                        pair_prev.push(p.data);
                    }
                    depth = depth.max(-pdist);
                    if -pdist > deepest {
                        deepest = -pdist;
                        push = n * ((deepest as f64 - 0.005).clamp(0., 0.5) * 0.3);
                        witness = poses[a] * (local * plocal1).cast::<f64>();
                    }
                    let point = poses[a] * (local * plocal1).cast::<f64>();
                    let curved_row = p.fid1 == rapier3d::parry::shape::PackedFeatureId::vertex(crate::spin_predict::CURVED_FID);
                    if speculative && -pdist > 0.005 && !(curved_row && crate::spin_predict::curved_spec_enabled()) {
                        // F4: one projection row per penetrating witness, same
                        // beta/slop/clamp, so face contacts project as a
                        // translation and only genuine tilts rotate.
                        projections.push((a, b, n * ((-pdist as f64 - 0.005).clamp(0., 0.5) * 0.3), point, false));
                    }
                    contacts.push(Contact {
                        pair: [a, b],
                        arms: [
                            point - poses[a] * geometry.center(a),
                            // L1: a speculative row's B arm runs to B's own
                            // witness. Using A's point put the arm `gap` away
                            // from B's surface; at extreme speed (s14 t566 at
                            // 1e8 m/s, gap 2.9e9 mm) the 1e9 mm arm made the
                            // effective mass n.K.n cancel to a negative value
                            // (m = -0.26), PGS diverged to 1e296 and the pose
                            // went NaN ("lost brick"). Touching rows (gap <=
                            // 5 um) are unchanged. Off: LEGOPHYS_SPEC_ARM_A=1.
                            if ahead && !spec_arm_a() {
                                poses[b] * (local2 * p.local_p2).cast::<f64>()
                                    - poses[b] * geometry.center(b)
                            } else {
                                point - poses[b] * geometry.center(b)
                            },
                        ],
                        normal: n,
                        friction: geometry.pair_friction(a, m.subshape1, b),
                        impulse: p.data,
                        bias: if ahead { f64::from(pdist) / dt } else { 0. },
                        warm: None,
                    });
                    slots.push(((a, b), mi, pi));
                    gaps.push(f64::from(pdist));
                    curved_rows.push(p.fid1 == rapier3d::parry::shape::PackedFeatureId::vertex(crate::spin_predict::CURVED_FID));
                }
            }
            if speculative {
                // F4: rows were recorded per witness above.
                let _ = witness;
                // D1: deep interlock -> one pair-level translation along the
                // compound pair's minimum exit direction (see depen.rs).
                // Body 0 joins only through static catalog parts (an
                // interlock with a fused static environment); the plain
                // table / box path is unchanged.
                if (a > 0 || geometry.static_parts.is_some()) && crate::depen::enabled() {
                    let deep: Vec<(V, f64)> = contacts[pair_first..]
                        .iter()
                        .zip(&gaps[pair_first..])
                        .filter(|(_, g)| **g < -0.005)
                        .map(|(c, g)| (c.normal, -g))
                        .collect();
                    // One-sided hook (s1269): a row deeper than the 0.5 mm clamp
                    // opposed by any penetrating row, where translating B by that
                    // row's depth along its own normal still leaves the pair
                    // penetrating (exact cold query): per-witness pushes cancel
                    // as in a two-sided interlock. Off: LEGOPHYS_D1_TWO_SIDED_ONLY=1.
                    let one_sided = !crate::depen::interlocked(&deep)
                        && !crate::env_flag!("LEGOPHYS_D1_TWO_SIDED_ONLY")
                        && crate::depen::one_sided_candidate(&deep).is_some_and(|(n, d)| {
                            let mut moved = poses[a].inv_mul(&poses[b]);
                            moved.translation.vector += poses[a].rotation.inverse() * n * (d + 0.05);
                            crate::cold_deeper_than(shape_at(a), shape_at(b), geometry.annuli(a), geometry.annuli(b), &moved, 0.005)
                        });
                    if crate::depen::interlocked(&deep) || one_sided {
                        d1_pairs.push((a, b));
                        let d1_clock = Instant::now();
                        let inv = poses[a].rotation.inverse();
                        let mut by_depth = deep.clone();
                        by_depth.sort_by(|x, y| y.1.total_cmp(&x.1));
                        let normals: Vec<_> = by_depth.iter().take(6).map(|(n, _)| (inv * n).cast::<f32>()).collect();
                        let rel = transforms[a].inv_mul(&transforms[b]);
                        let rel64 = poses[a].inv_mul(&poses[b]);
                        let probes = std::cell::Cell::new(0u32);
                        let depth = |t: f64, d: &rapier3d::na::Vector3<f32>| {
                            probes.set(probes.get() + 1);
                            let mut moved = rel64;
                            moved.translation.vector += d.cast::<f64>() * t;
                            // minimum_translation only tests depth <= 0.005: use the
                            // exact early-exit predicate (LEGOPHYS_D1_FULL_QUERY=1: old path;
                            // LEGOPHYS_D1_CHECK=1: run both and assert agreement).
                            if !crate::env_flag!("LEGOPHYS_D1_FULL_QUERY") {
                                let deep = crate::cold_deeper_than(shape_at(a), shape_at(b), geometry.annuli(a), geometry.annuli(b), &moved, 0.005);
                                if crate::env_flag!("LEGOPHYS_D1_CHECK") {
                                    let full = deepest_contact_with_annuli(shape_at(a), shape_at(b), geometry.annuli(a), geometry.annuli(b), &moved).map_or(0., |(o, _, _)| o);
                                    assert_eq!(deep, !(full <= 0.005), "D1 predicate mismatch t {t} full {full}");
                                }
                                return if deep { 1.0 } else { 0.0 };
                            }
                            let mut moved = rel64;
                            moved.translation.vector += d.cast::<f64>() * t;
                            deepest_contact_with_annuli(shape_at(a), shape_at(b), geometry.annuli(a), geometry.annuli(b), &moved)
                                .map_or(0., |(o, _, _)| o)
                        };
                        if let Some((exit, d)) = crate::depen::minimum_translation(shape_at(a).as_ref(), shape_at(b).as_ref(), &rel, &normals, depth) {
                            let target = (exit - 0.005).clamp(0., 0.5) * 0.3;
                            if crate::env_on("LEGOPHYS_DIAG_PROJ") {
                                eprintln!("D1 {a}/{b} rows {} probes {} exit {exit:.3} ms {:.2} d {:?} deep {:?} im {} {}", deep.len(), probes.get(), d1_clock.elapsed().as_secs_f64() * 1e3, (poses[a].rotation * d.cast::<f64>()).as_slice(), deep.iter().map(|(n, g)| (format!("{:.2?}", n.as_slice()), (g * 1e3).round() / 1e3)).collect::<Vec<_>>(), bodies[a].inverse_mass, bodies[b].inverse_mass);
                            }
                            projections.truncate(proj_first);
                            if target > 0. {
                                projections.push((a, b, (poses[a].rotation * d.cast::<f64>()) * target, witness, true));
                            }
                        }
                    }
                }
                squeeze_free_warm_start(&mut contacts[pair_first..], &pair_prev, &bodies[a], &bodies[b], gravity.norm() * dt, (a, b));
            } else {
                let shift = push / (bodies[b].inverse_mass + bodies[a].inverse_mass);
                corrections[b] += shift * bodies[b].inverse_mass;
                corrections[a] -= shift * bodies[a].inverse_mass;
            }
            times[1] += pair_clock.elapsed().as_secs_f64();
        }
    }
    // (0.6.8's squeeze softening is removed in 0.6.9: with Rapier-style
    // substeps and scoped F1 the s49/s65/s214 squeeze explosions no longer
    // form, and the soft rows let steady clamps creep: pile_s54 4.16 mm vs
    // 0.62 rigid.)
    // F4: pairwise position pushes applied simultaneously cancel across a
    // sandwiched light part (table below, heavy part above): the light part
    // is pushed both ways and the heavy part gets only m_l/(m_l+m_h) of its
    // share, so stacked load drives growing penetration. Project the same
    // per-pair targets sequentially, each pair seeing the corrections already
    // applied to its bodies (non-negative accumulated push per pair). An
    // isolated pair receives its former push target, now shared between
    // translation and rotation at the deepest witness (generalized mass), so
    // a tilt is corrected instead of re-penetrating at alternate corners.
    // F4 (b): order solver rows bottom-up along the load path (static table
    // rows first, then by contact height) so one Gauss-Seidel sweep carries
    // weight downward to the support. Catalog scenes only; rows themselves,
    // budgets and tolerances are unchanged.
    if speculative && contacts.len() > 1 {
        let _sort_span = np_::Span::new(np_::ROW_SORT);
        let mut order: Vec<usize> = (0..contacts.len()).collect();
        let centers: Vec<_> = (0..poses.len()).map(|i| poses[i] * geometry.center(i)).collect();
        let keys: Vec<(bool, f64)> = contacts.iter().map(|c| (c.pair[0] != 0, (centers[c.pair[0]] + c.arms[0]).z)).collect();
        order.sort_by(|&i, &j| keys[i].0.cmp(&keys[j].0).then(keys[i].1.total_cmp(&keys[j].1)));
        contacts = order.iter().map(|&i| contacts[i].clone()).collect();
        slots = order.iter().map(|&i| slots[i]).collect();
        gaps = order.iter().map(|&i| gaps[i]).collect();
        curved_rows = order.iter().map(|&i| curved_rows[i]).collect();
    }
    let mut turns = vec![V::zeros(); poses.len()];
    if still_on {
        rest::put_pairs(still_pairs);
    }
    if near_limit.is_some() {
        rest::put_near(near_pairs);
    }
    np_::counts(contacts.len(), candidate_pairs);
    let projection_span = np_::Span::new(np_::PROJECTION);
    let repairing = INITIAL_REPAIR.with(|r| r.get());
    if repairing {
        // Initial-state repair: every penetrating witness beyond the skin gets its full target (depth - skin; the
        // F4 rows carry 0.3 x that), the deepest per pair is recorded, and no other rule applies.
        // Coordinator: only states the engine can never produce are repaired. A pair is selected once any witness is
        // deeper than LEGOPHYS_INITIAL_REPAIR_MIN_UM (default 100 = the CLEAN_OVERLAP gate) and then latched (taken
        // to the skin over the remaining passes); shallower resting overlaps are left untouched.
        let min_depth = initial_repair_min_mm();
        REPAIR_LATCH.with(|l| {
            let mut l = l.borrow_mut();
            for p in projections.iter() {
                if p.2.norm() / 0.3 + 0.005 >= min_depth {
                    l.insert((p.0, p.1));
                }
            }
        });
        projections.retain_mut(|p| {
            let target = p.2.norm();
            if target == 0. || !REPAIR_LATCH.with(|l| l.borrow().contains(&(p.0, p.1))) {
                return false;
            }
            let depth = target / 0.3 + 0.005;
            REPAIRED.with(|r| {
                let mut r = r.borrow_mut();
                match r.iter_mut().find(|x| x.0 == p.0 && x.1 == p.1) {
                    Some(x) => x.2 = x.2.max(depth),
                    None => r.push((p.0, p.1, depth)),
                }
            });
            p.2 /= 0.3;
            true
        });
    } else if !crate::stock_override() && crate::env_on("LEGOPHYS_DIAG_NO_PROJ") {
        // Bounded safety (B, LEGOPHYS_PROJ_SAFETY_UM=s): keep only rows whose overlap is
        // deeper than s and correct just the excess beyond s (target 0.3*(depth - s)), so
        // no resting/recurring overlap below s is ever projected.
        let safety = std::env::var("LEGOPHYS_PROJ_SAFETY_UM").ok().and_then(|x| x.parse::<f64>().ok()).map(|um| um * 1e-3);
        match safety {
            Some(s) => {
                // Latch: a pair whose overlap exceeded s is a defect and is depenetrated fully
                // (normal F4 target, down to the skin) until it is back within the skin; pairs
                // that never exceed s are never projected.
                let full = std::env::var_os("LEGOPHYS_PROJ_SAFETY_NOLATCH").is_none();
                rest::with_deep(|l| {
                    let mut deep_now = std::collections::HashSet::new();
                    for p in projections.iter() {
                        let depth = p.2.norm() / 0.3 + 0.005;
                        if depth > s {
                            if !l.contains(&(p.0, p.1)) && !deep_now.contains(&(p.0, p.1)) && std::env::var_os("LEGOPHYS_DIAG_SAFETY").is_some() {
                                eprintln!("SAFETYLATCH pair ({}, {}) depth_um {:.1}", p.0, p.1, depth * 1e3);
                            }
                            deep_now.insert((p.0, p.1));
                        }
                    }
                    l.extend(deep_now);
                    let active: std::collections::HashSet<(usize, usize)> = projections.iter().map(|p| (p.0, p.1)).collect();
                    // a latched pair with no penetrating witness beyond the skin is released
                    l.retain(|k| active.contains(k));
                    projections.retain_mut(|p| {
                        let target = p.2.norm();
                        let depth = target / 0.3 + 0.005;
                        if target == 0. {
                            return false;
                        }
                        if full && l.contains(&(p.0, p.1)) {
                            return true;
                        }
                        if depth <= s {
                            return false;
                        }
                        p.2 *= ((depth - s) * 0.3).min(target) / target;
                        true
                    });
                });
            }
            None => projections.clear(),
        }
    }
    if !projections.is_empty() {
        let coms: Vec<_> = (0..poses.len()).map(|i| poses[i] * geometry.center(i)).collect();
        let rows: Vec<_> = projections
            .iter()
            .map(|&(a, b, push, point, translate)| {
                let target = push.norm();
                let n = push / target;
                let (ra, rb) = if translate { (V::zeros(), V::zeros()) } else { (point - coms[a], point - coms[b]) };
                let (ka, kb) = (ra.cross(&n), rb.cross(&n));
                let (ia, ib) = (bodies[a].inverse_inertia * ka, bodies[b].inverse_inertia * kb);
                let w = bodies[a].inverse_mass + bodies[b].inverse_mass + ka.dot(&ia) + kb.dot(&ib);
                (a, b, n, target, ra, rb, ia, ib, w)
            })
            .collect();
        let mut applied = vec![0f64; rows.len()];
        for _ in 0..64 {
            let mut change = 0f64;
            for (k, &(a, b, n, target, ra, rb, ia, ib, w)) in rows.iter().enumerate() {
                if w <= 0. {
                    continue;
                }
                let moved = (corrections[b] + turns[b].cross(&rb)) - (corrections[a] + turns[a].cross(&ra));
                let delta = (target - n.dot(&moved)).max(-applied[k]);
                if delta == 0. {
                    continue;
                }
                let l = delta / w;
                applied[k] += delta;
                corrections[b] += n * (l * bodies[b].inverse_mass);
                corrections[a] -= n * (l * bodies[a].inverse_mass);
                turns[b] += ib * l;
                turns[a] -= ia * l;
                change = change.max(delta.abs());
            }
            if change < 1e-7 {
                break;
            }
        }
        if crate::env_on("LEGOPHYS_DIAG_PROJ") {
            for (k, &(a, b, n, target, ra, rb, _, _, w)) in rows.iter().enumerate() {
                let moved = (corrections[b] + turns[b].cross(&rb)) - (corrections[a] + turns[a].cross(&ra));
                eprintln!("PROJ {a}/{b} n {:.3?} target {target:.4} applied {:.4} achieved {:.4} w {w:.3e}", n.as_slice(), applied[k], n.dot(&moved));
            }
            for i in 1..poses.len() {
                eprintln!("PROJC {i} corr {:.4?} turn {:.4?}", corrections[i].as_slice(), turns[i].as_slice());
            }
        }
        if let Some(body) = std::env::var("LEGOPHYS_DIAG_PROJ_BODY").ok().and_then(|s| s.parse::<usize>().ok()) {
            for (k, &(a, b, n, target, _, _, _, _, w)) in rows.iter().enumerate() {
                if a == body || b == body {
                    eprintln!("PROJ row pair ({a},{b}) n {:?} target_mm {:.6} applied_mm {:.6} w {:.3e}", n.as_slice(), target, applied[k], w);
                }
            }
            if body < corrections.len() {
                let up = corrections[body].z;
                eprintln!("PROJ body {body} dx_mm {:?} turn {:?} com_dz_mm {:.6}", corrections[body].as_slice(), turns[body].as_slice(), up);
            }
        }
    }
    drop(projection_span);
    if repairing {
        // Position-only: apply the projection, no solve, no integration, no velocity change (caller restores).
        for i in 1..poses.len() {
            if corrections[i] == V::zeros() && turns[i] == V::zeros() {
                continue;
            }
            if crate::impulse_ledger::active() {
                crate::impulse_ledger::pose("initial_state_repair", crate::impulse_ledger::Endpoint::body(i, None, false), corrections[i], V::zeros());
            }
            let center = geometry.center(i);
            let com = poses[i] * center + corrections[i];
            poses[i].rotation = UnitQuaternion::from_scaled_axis(turns[i]) * poses[i].rotation;
            poses[i].translation.vector = com.coords - poses[i].rotation * center.coords;
        }
        return depth;
    }
    if unified {
        let (r, t) = robot.as_mut().expect("unified implies a robot");
        let t0 = *t;
        let k = substep_count();
        let h = dt / k as f64;
        let limit = 512usize;
        let per = substep_sweeps().unwrap_or(limit.div_ceil(k));
        let n = poses.len();
        for b in 1..n {
            bodies[b].velocity -= gravity * (dt - h);
        }
        let mut disp = vec![V::zeros(); n];
        let mut rot = vec![UnitQuaternion::identity(); n];
        let mut total = vec![V::zeros(); contacts.len()];
        let mut arm_warm_total = vec![V::zeros(); contacts.len()];
        for c in contacts.iter_mut() {
            c.impulse /= k as f64;
        }
        let rolling_span = np_::Span::new(np_::ROLLING);
        crate::rolling::set_patches(slots.iter().map(|s| s.1 as u32));
        let rolling_base = crate::rolling::rows(&contacts, |a, b| {
            geometry.rolling_resistance(a).max(geometry.rolling_resistance(b))
        });
        drop(rolling_span);
        let no_correction = vec![V::zeros(); n];
        let led = crate::impulse_ledger::active();
        // LEGOPHYS_REST_REUSE (rest.rs): contacts as the tick began, and which of them the rolling rows stand for.
        let rest_on = rest::on();
        let tick_contacts = if rest_on { contacts.clone() } else { Vec::new() };
        let mut rolling_base = rolling_base;
        let mut rolling_for: Vec<usize> = if rest_on { (0..contacts.len()).collect() } else { Vec::new() };
        let (kept_rows, mut kept_for) = (std::cell::RefCell::new(crate::fast_rows::Kept::default()), Vec::new());
        for s in 0..k {
            if led {
                crate::impulse_ledger::substep_begin(Some(s), k);
                // s = 0: this substep's gravity h was already applied (the tick-start g dt minus g (dt-h)).
                crate::impulse_ledger::velocities("pre_gravity", bodies, if s == 0 { -gravity * h } else { V::zeros() });
            }
            if s > 0 {
                for b in 1..n {
                    bodies[b].velocity += gravity * h;
                }
            }
            if led {
                crate::impulse_ledger::velocities("pre_solve", bodies, V::zeros());
            }
            for (c, g0) in contacts.iter_mut().zip(&gaps) {
                let [a, b] = c.pair;
                let moved = (disp[b] + (rot[b] * c.arms[1] - c.arms[1])) - (disp[a] + (rot[a] * c.arms[0] - c.arms[0]));
                let gap = g0 + c.normal.dot(&moved);
                c.bias = if gap > 0.005 { gap / h } else { 0. };
            }
            // The arm's dynamics, actuation and contact rows at this substep's pile poses.
            let sub_poses: Vec<Isometry3<f64>> = (0..n)
                .map(|i| {
                    if i == 0 {
                        return poses[0];
                    }
                    let center = geometry.center(i);
                    let com = poses[i] * center + disp[i];
                    let rr = rot[i] * poses[i].rotation;
                    Isometry3::from_parts((com.coords - rr * center.coords).into(), rr)
                })
                .collect();
            let prep_span = np_::Span::new(np_::ARM_PREPARE);
            r.prepare(t0 + s as f64 * h, h, &sub_poses, bodies, geometry);
            drop(prep_span);
            // B (exact release): islands coupled to arm/jaw rows never take the stick/exact path (the arm's
            // rows are solved inside PGS's `extra` sweep, which the stick CCP cannot see); stick_first takes
            // the mask on its next call.
            if crate::stick_first_on() {
                let mut touched = vec![false; bodies.len()];
                r.mark_dynamic_contacts(&mut touched);
                crate::STICK_EXCLUDE.with(|e| *e.borrow_mut() = touched);
            }
            let global_span = np_::Span::new(np_::ARM_GLOBAL);
            let plan = rest_on.then(|| {
                let mut touched = vec![false; bodies.len()];
                r.mark_dynamic_contacts(&mut touched);
                rest::enter(bodies, &mut contacts, &touched)
            });
            let mut open: Vec<Contact> = Vec::new();
            if let Some(p) = &plan {
                open = p.open.iter().map(|&ci| contacts[ci].clone()).collect();
                if rolling_for != p.open {
                    crate::rolling::set_patches(p.open.iter().map(|&ci| slots[ci].1 as u32));
                    let begun: Vec<Contact> = p.open.iter().map(|&ci| tick_contacts[ci].clone()).collect();
                    rolling_base = crate::rolling::rows(&begun, |a, b| geometry.rolling_resistance(a).max(geometry.rolling_resistance(b)));
                    rolling_for.clone_from(&p.open);
                }
            }
            let solving = if plan.is_some() { &mut open } else { &mut contacts };
            let mut rolling = rolling_base.clone();
            if !rolling.is_empty() {
                crate::rolling::begin(solving, bodies);
            }
            // The pile at rest used to keep the solver sweeping to its limit; without it a gripped or pushed group would
            // stop at the tolerance, short of the accuracy it had. Such groups keep all their sweeps unless
            // LEGOPHYS_GRIP_TOL says when they are settled.
            let tolerance = if plan.as_ref().is_some_and(|p| p.arm) { grip_tolerance() } else { 1e-6 };
            // LEGOPHYS_GRIP_SWEEPS=N: the arm's own contacts are swept N times per sweep of the pile. A gram held
            // between heavy jaws converges slowly; stopped early, the grip force jumps from tick to tick and the
            // piece creeps out. Only these few rows need it.
            let grip_sweeps = crate::env_flag_usize("LEGOPHYS_GRIP_SWEEPS").unwrap_or(1).max(1);
            let ask = std::cell::Cell::new(crate::fast_rows::Ask::All);
            let arm_impulses = std::cell::RefCell::new(Vec::new());
            let rounds = crate::env_flag_usize("LEGOPHYS_GRIP_LOCAL").unwrap_or(1);
            let mut touched = Vec::new();
            // LEGOPHYS_GRIP_WIDE=N: instead of rounds around the arm, up to N sweeps with momentum over everything that hangs
            // together with a piece the arm touches (fast_rows.rs).
            let wide = grip_wide();
            if rounds > 1 || wide.is_some() {
                touched = vec![false; bodies.len()];
                r.mark_dynamic_contacts(&mut touched);
            }
            // A gripped piece needs its forces far better settled than momentum leaves them: held that way it now and then
            // lost touch with a jaw by a hair. Grips and pushed light pieces keep the 128 sweeps with rounds around the arm.
            let pinched = rounds > 1 && (r.pinches() || (1..bodies.len()).any(|i| touched[i] && bodies[i].inverse_mass > LIGHT));
            let (mut group, mut per) = (None, per);
            if let Some(limit) = wide.filter(|_| touched.contains(&true) && !pinched) {
                group = Some(connected(bodies, solving, &touched));
                per = limit;
                if let Some(p) = plan.as_ref().filter(|p| p.open != kept_for) {
                    kept_rows.borrow_mut().clear();
                    kept_for.clone_from(&p.open);
                }
            }
            let local = touched.contains(&true).then(|| crate::fast_rows::Local { touched: &touched, ask: &ask, arm: &arm_impulses, rounds, settled: grip_settled(), group: group.as_deref(), kept: &kept_rows });
            let problem = problem_dump::wanted(r, bodies.len())
                .map(|i| (i, problem_dump::state(bodies, solving, r, crate::rolling::listed(&rolling))));
            crate::solve_around(bodies, solving, per, tolerance, true, |b, c| {
                match ask.get() {
                    crate::fast_rows::Ask::All => {}
                    crate::fast_rows::Ask::Add => {
                        r.nudge(&arm_impulses.borrow(), b);
                        return 0.;
                    }
                    crate::fast_rows::Ask::State => {
                        let mut out = arm_impulses.borrow_mut();
                        r.impulses(&mut out);
                        crate::rolling::impulses(&rolling, group.as_deref().unwrap_or(&[]), &mut out);
                        out.extend(r.joint_speeds());
                        return 0.;
                    }
                    crate::fast_rows::Ask::Take => {
                        let state = arm_impulses.borrow();
                        let (impulses, speeds) = state.split_at(state.len() - 2);
                        r.take(impulses, speeds);
                        crate::rolling::take(&mut rolling, group.as_deref().unwrap_or(&[]), &impulses[2 * r.solver_row_count()..]);
                        return 0.;
                    }
                    what => {
                        let change = if what == crate::fast_rows::Ask::Arm { r.sweep(b) } else { 0. };
                        r.impulses(&mut arm_impulses.borrow_mut());
                        return change;
                    }
                }
                let mut largest = if rolling.is_empty() { 0. } else { crate::rolling::sweep(&mut rolling, b, c) };
                for _ in 0..grip_sweeps {
                    let change = r.sweep(b);
                    largest = largest.max(change);
                    if change <= 1e-12 {
                        break;
                    }
                }
                largest
            }, local);
            if let Some((i, before)) = problem {
                let solved: &[Contact] = if plan.is_some() { &open } else { &contacts };
                problem_dump::write(i, before, problem_dump::state(bodies, solved, r, crate::rolling::listed(&rolling)));
            }
            let mut couples = if rest_on || led { crate::rolling::ledger_couples(&rolling) } else { Vec::new() };
            if let Some(mut p) = plan {
                for (&ci, c) in p.open.iter().zip(open) {
                    contacts[ci] = c;
                }
                let reused = std::mem::take(&mut p.couples);
                rest::leave(p, bodies, &contacts, &couples);
                couples.extend(reused);
            }
            if !rolling.is_empty() {
                crate::rolling::end();
            }
            if led {
                crate::rolling::add_couples(&mut rolling_ledger, &couples);
                if crate::impulse_ledger::substep_detail() { sub_rolling.push(couples); }
            }
            drop(global_span);
            if led {
                crate::impulse_ledger::velocities("post_solve", bodies, V::zeros());
                if crate::impulse_ledger::substep_detail() { sub_impulses.push(contacts.iter().map(|c| c.impulse).collect()); }
            }
            for (tt, c) in total.iter_mut().zip(&contacts) {
                *tt += c.impulse;
            }
            for (wt, c) in arm_warm_total.iter_mut().zip(&contacts) {
                // PGS's own warm start (stick-accepted rows keep it in c.warm; see the pile path's warm_total)
                *wt += c.warm.unwrap_or(c.impulse);
            }
            // Arm integration for this substep: the pile's pre-integration corrections land with the last substep.
            let int_span = np_::Span::new(np_::ARM_INTEGRATE);
            if led {
                crate::impulse_ledger::velocities("pre_stabilize", bodies, V::zeros());
            }
            r.integrate(h, bodies, if s + 1 == k { &corrections } else { &no_correction }, true);
            if led {
                crate::impulse_ledger::velocities("post_stabilize", bodies, V::zeros());
            }
            drop(int_span);
            for b in 1..n {
                disp[b] += bodies[b].velocity * h;
                rot[b] = UnitQuaternion::from_scaled_axis(bodies[b].spin * h) * rot[b];
            }
        }
        if led {
            crate::impulse_ledger::substep_begin(None, k);
        }
        for ((c, tt), wt) in contacts.iter_mut().zip(total).zip(arm_warm_total) {
            c.impulse = tt;
            c.warm = if wt != tt { Some(wt) } else { None };
        }
        substep_motion = Some((disp, rot));
    } else if let Some((r, t)) = robot.as_mut() {
        times[0] = timing.elapsed().as_secs_f64() - times[1];
        let stage = Instant::now();
        let prep_span = np_::Span::new(np_::ARM_PREPARE);
        r.prepare(*t, dt, poses, bodies, geometry);
        drop(prep_span);
        #[cfg(all(test, feature = "python"))]
        r.reliability_dump("prepared",bodies,contacts.len(),None);
        if let Some(step) = AUDIT.with(|a| a.get()) {
            r.audit(step, "warm");
        }
        times[2] = stage.elapsed().as_secs_f64();
        let stage = Instant::now();
        let legacy = r.legacy;
        let mut touched = vec![false; bodies.len()];
        r.mark_dynamic_contacts(&mut touched);
        let coupled = contacts
            .iter()
            .any(|c| touched[c.pair[0]] || touched[c.pair[1]]);
        #[cfg(all(test, feature="python"))]
        r.passive_stage(stage::Event::GlobalBegin,Some(poses),bodies,&(coupled,legacy,stage::ContactView(&contacts)));
        let global_span = np_::Span::new(np_::ARM_GLOBAL);
        if coupled || legacy {
            solve_with(
                bodies,
                &mut contacts,
                if legacy && !r.contacts.is_empty() {
                    80
                } else {
                    24
                },
                1e-6,
                true,
                |b, _| r.sweep(b),
            );
        } else {
            // No dynamic body belongs to both constraint sets. Each can
            // terminate on its own residual without waking the other set.
            solve(bodies, &mut contacts, 24, 1e-6);
            solve_with(bodies, &mut [], 24, 1e-6, false, |b, _| r.sweep(b));
        }
        drop(global_span);
        #[cfg(all(test, feature="python"))]
        r.passive_stage(stage::Event::GlobalEnd,Some(poses),bodies,&stage::ContactView(&contacts));
        let _local_span = np_::Span::new(np_::ARM_LOCAL);
        if !legacy && !r.contacts.is_empty() {
            // Include the entire dynamic load path, never connecting islands
            // through the static tabletop.
            loop {
                let mut changed = false;
                for c in &contacts {
                    let [a, b] = c.pair;
                    if a != 0 && touched[a] != touched[b] {
                        touched[a] = true;
                        touched[b] = true;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            let indices: Vec<_> = contacts
                .iter()
                .enumerate()
                .filter_map(|(i, c)| (touched[c.pair[0]] || touched[c.pair[1]]).then_some(i))
                .collect();
            let mut local: Vec<_> = indices.iter().map(|&i| contacts[i].clone()).collect();
            let limit = if AUDIT.with(|a| a.get()).is_some()
                && std::env::args().any(|s| s == "--convergence-probe")
            {
                2048
            } else {
                std::env::var("LEGOPHYS_DIAG_ARM_LOCAL_SWEEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(256)
            };
            #[cfg(all(test, feature = "python"))]
            r.reliability_dump("pre_local",bodies,local.len(),None);
            #[cfg(all(test, feature="python"))]
            r.passive_stage(stage::Event::LocalBegin,Some(poses),bodies,&(limit,stage::ContactView(&local)));
            #[cfg(not(all(test, feature = "python")))]
            let residual = solve_with(bodies, &mut local, limit, 1e-6, false, |b, _| r.sweep(b));
            #[cfg(all(test, feature = "python"))]
            let residual = {
                if let Some((charged,accepted))=r.reliability_finite_step(bodies,local.is_empty(),limit){
                    assert!(charged<=limit);let mut sweeps=0;
                    let residual=accepted.unwrap_or_else(||solve_with(bodies,&mut local,limit-charged,1e-6,false,|b, _|{sweeps+=1;r.sweep(b)}));
                    arm::coupled::Robot::reliability_finite_finish(sweeps,residual);residual
                }else{
                    let (charged,accepted)=r.reliability_active_step(bodies,local.is_empty(),limit);
                    assert!(charged<=limit);
                    accepted.unwrap_or_else(||solve_with(bodies,&mut local,limit-charged,1e-6,false,|b, _|r.sweep(b)))
                }
            };
            #[cfg(all(test, feature = "python"))]
            r.reliability_dump("post_local",bodies,local.len(),Some(residual));
            #[cfg(all(test, feature="python"))]
            r.passive_stage(stage::Event::LocalEnd,Some(poses),bodies,&(residual,stage::ContactView(&local)));
            if let Some(step) = AUDIT.with(|a| a.get()) {
                r.audit_slip(step, bodies, residual);
            }
            for (i, c) in indices.into_iter().zip(local) {
                contacts[i].impulse = c.impulse;
            }
        }
        times[3] = stage.elapsed().as_secs_f64();
        drop(_local_span);
        let _int_span = np_::Span::new(np_::ARM_INTEGRATE);
        let stage = Instant::now();
        #[cfg(all(test, feature="python"))]
        r.passive_stage(stage::Event::ArmBegin,Some(poses),bodies,&(dt,&corrections,!legacy));
        r.integrate(dt, bodies, &corrections, !legacy);
        #[cfg(all(test, feature="python"))]
        r.passive_stage(stage::Event::ArmEnd,Some(poses),bodies,&(dt,&corrections,!legacy));
        times[4] = stage.elapsed().as_secs_f64();
        drop(_int_span);
    } else {
        if let Some(step) = AUDIT.with(|a| a.get()) {
            for (&(a, b), pair) in cache.iter() {
                audit_pair("warm", step, a, b, &pair.manifolds);
            }
        }
        let limit = if HOLD_PROBE.with(|s| s.get()) {
            96
        } else if speculative {
            // F4 (a), coordinator-approved: catalog piles keep the 1e-6
            // residual stop but may iterate past 24 when load paths have
            // not converged (never fewer than before). 512 is the smallest
            // tested cap keeping 1–3 plate stacks under 2–235x heavier
            // plates within 1 mm walk-out over 2 s (probe_f4_load*.py).
            512
        } else {
            24
        };
        let substeps = if speculative { substep_count() } else { 1 };
        if substeps > 1 {
            // Rapier-style substepping (num_solver_iterations = k): the
            // manifolds of this step are reused, each row's gap is advanced
            // linearly with the bodies' substep motion (as Rapier's solver
            // contacts do), gravity is applied per substep, and positions are
            // integrated after every substep. Sweep budget per substep:
            // LEGOPHYS_SUBSTEP_SWEEPS (default ceil(limit / k), so the total
            // cap is unchanged); same 1e-6 residual stop. Rows with gap
            // > 0.005 are speculative (bias gap/h, no friction) exactly as at
            // k = 1. Warm starts carry per-step totals and are split 1/k.
            let k = substeps;
            let h = dt / k as f64;
            let per = substep_sweeps().unwrap_or((limit as usize).div_ceil(k));
            let n = poses.len();
            for b in 1..n {
                bodies[b].velocity -= gravity * (dt - h);
            }
            let mut disp = vec![V::zeros(); n];
            let mut turn = vec![V::zeros(); n];
            let mut rot = vec![UnitQuaternion::identity(); n];
            let mut total = vec![V::zeros(); contacts.len()];
            let mut warm_total = vec![V::zeros(); contacts.len()];
            let n_orig = contacts.len();
            let gap_body = crate::env_flag_usize("LEGOPHYS_DIAG_GAP_BODY");
            let mut lin_gap = vec![0f64; contacts.len()];
            let led = crate::impulse_ledger::active();
            for c in contacts.iter_mut() {
                c.impulse /= k as f64;
            }
            // 0.6.5 rolling resistance, built ONCE per tick as at k = 1 (bound
            // from the step's warm loads, here already split 1/k) and restarted
            // every substep. Rebuilding per substep from substep warm loads
            // dropped the rows of fast-rolling contacts (generation_sample
            // s1005: bar 30374 rolled off the table at ~230 mm/s).
            let rolling_span = np_::Span::new(np_::ROLLING);
            if let Some(db) = crate::env_flag_usize("LEGOPHYS_DIAG_ROLL_BODY") {
                let loads: Vec<_> = contacts.iter().filter(|c| c.pair.contains(&db)).map(|c| (c.pair, c.normal.dot(&c.impulse))).collect();
                eprintln!("ROLLLOAD {loads:?}");
            }
            crate::rolling::set_patches(slots.iter().map(|s| s.1 as u32));
            let rolling_base = if geometry.parts.is_empty() {
                Vec::new()
            } else {
                crate::rolling::rows(&contacts, |a, b| {
                    geometry.rolling_resistance(a).max(geometry.rolling_resistance(b))
                })
            };
            drop(rolling_span);
            let _solve_span = np_::Span::new(np_::SOLVE);
            if np_::enabled() {
                let mut parent: Vec<usize> = (0..n).collect();
                fn find(p: &mut [usize], mut x: usize) -> usize {
                    while p[x] != x { p[x] = p[p[x]]; x = p[x]; }
                    x
                }
                for c in contacts.iter() {
                    let [a, b] = c.pair;
                    if a != 0 {
                        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                        parent[ra] = rb;
                    }
                }
                let mut rows = vec![0usize; n];
                for c in contacts.iter() {
                    let r = find(&mut parent, c.pair[1]);
                    rows[r] += 1;
                }
                np_::islands(rows.iter().filter(|&&r| r > 0).count(), rows.iter().copied().max().unwrap_or(0));
            }
            let mut coll: Vec<bool> = Vec::new();
            let mut coll_saved: Vec<(usize, V, V, f64, M)> = Vec::new();
            for s in 0..k {
                if led {
                    crate::impulse_ledger::substep_begin(Some(s), k);
                    crate::impulse_ledger::velocities("pre_gravity", bodies, if s == 0 { -gravity * h } else { V::zeros() });
                }
                crate::SUBSTEP.with(|x| x.set((s, k)));
                if s > 0 {
                    for b in 1..n {
                        if coll.get(b).copied().unwrap_or(false) {
                            continue;
                        }
                        bodies[b].velocity += gravity * h;
                    }
                }
                if led {
                    crate::impulse_ledger::velocities("pre_solve", bodies, V::zeros());
                }
                let curved_spec = crate::spin_predict::curved_spec_enabled();
                assert_eq!(curved_rows.len(), gaps.len(), "curved_rows out of sync with gaps");
                for ((c, g0), &cv) in contacts.iter_mut().zip(&gaps).zip(&curved_rows) {
                    let [a, b] = c.pair;
                    // Rapier update(): contact points move rigidly with their
                    // bodies (dist = info.dist + (p1 - p2).n at current poses).
                    let moved = (disp[b] + (rot[b] * c.arms[1] - c.arms[1])) - (disp[a] + (rot[a] * c.arms[0] - c.arms[0]));
                    let gap = g0 + c.normal.dot(&moved);
                    c.bias = if curved_spec && cv {
                        // curved_support row at the rolled-onto point: may
                        // close to the 5 um rest depth (speculative).
                        ((gap + 0.005) / h).max(0.)
                    } else if gap > 0.005 {
                        gap / h
                    } else {
                        0.
                    };
                }
                // S1 per substep (DIAG, opt-in LEGOPHYS_SPIN_PREDICT_SUBSTEP=1:
                // no gain on rim_corner_6141, breaks cylinder_rolls_down_10deg
                // whose slope is a dynamic env body): spin produced by this tick's earlier
                // substeps (an impact) turns a curved leaf through the rest
                // of the tick; add the predicted-deepest body point as one
                // more row (spin_predict.rs). Rows appended here carry no
                // warm start and are not written back.
                if s > 0 && crate::spin_predict::enabled() && crate::env_on("LEGOPHYS_SPIN_PREDICT_SUBSTEP") {
                    let rest = (k - s) as f64 * h;
                    let reach = |i: usize| {
                        let sph = geometry.shape(i).compute_local_bounding_sphere();
                        f64::from(sph.radius) + (sph.center.cast::<f64>() - geometry.center(i)).norm()
                    };
                    let mut pairs: Vec<[usize; 2]> = contacts[..n_orig].iter().map(|c| c.pair).collect();
                    pairs.sort_unstable();
                    pairs.dedup();
                    for [a, b] in pairs {
                        let err = |i: usize| if i == 0 { 0. } else { crate::spin_predict::spin_error(&bodies[i], reach(i), rest) };
                        if err(a).max(err(b)) <= 0.02 {
                            continue;
                        }
                        let now = |i: usize| {
                            if i == 0 {
                                return poses[0];
                            }
                            let com = poses[i] * geometry.center(i) + disp[i];
                            let r = rot[i] * poses[i].rotation;
                            Isometry3::from_parts((com.coords - r * geometry.center(i).coords).into(), r)
                        };
                        let (pa, pb) = (now(a), now(b));
                        let next = |i: usize, p: &Isometry3<f64>| if i == 0 { *p } else { crate::spin_predict::predict(p, &geometry.center(i), &bodies[i], rest) };
                        let current = contacts
                            .iter()
                            .zip(&gaps)
                            .filter(|(c, _)| c.pair == [a, b])
                            .map(|(c, g0)| {
                                let moved = (disp[b] + (rot[b] * c.arms[1] - c.arms[1])) - (disp[a] + (rot[a] * c.arms[0] - c.arms[0]));
                                -(g0 + c.normal.dot(&moved))
                            })
                            .fold(0., f64::max);
                        let Some(m) = crate::spin_predict::witness(
                            geometry.shape(a), geometry.shape(b), geometry.annuli(a), geometry.annuli(b),
                            &pa, &pb, &next(a, &pa), &next(b, &pb), current + 0.02,
                        ) else {
                            continue;
                        };
                        // Re-express the witness at the tick-start poses: the
                        // substep machinery advances every row from there.
                        let q_b = m.points[0].local_p2.cast::<f64>();
                        let p1_a = m.points[0].local_p1.cast::<f64>();
                        let n = poses[a].rotation * m.local_n1.cast::<f64>();
                        let pb_start = poses[b] * q_b;
                        let g0 = n.dot(&(pb_start - poses[a] * p1_a));
                        let point = pb_start - n * g0;
                        let arms = [point - poses[a] * geometry.center(a), point - poses[b] * geometry.center(b)];
                        let moved = (disp[b] + (rot[b] * arms[1] - arms[1])) - (disp[a] + (rot[a] * arms[0] - arms[0]));
                        let gap = g0 + n.dot(&moved);
                        gaps.push(g0);
                        curved_rows.push(false);
                        contacts.push(Contact {
                            pair: [a, b],
                            arms,
                            normal: n,
                            friction: geometry.friction(a).max(geometry.friction(b)),
                            impulse: V::zeros(),
                            bias: if gap > 0.005 { gap / h } else { 0. },
                            warm: None,
                        });
                    }
                }
                let mut rolling = rolling_base.clone();
                // perf LEGOPHYS_STICK_COLLAPSE: islands certified stick by the exact path on the previous tick with an
                // unchanged row set advance once per tick: full-tick gravity and full-tick warm impulse now, one solve
                // at s = 0, integrated over dt, then frozen (fixed, zero velocity) for s > 0 and restored after.
                // Undo-and-resubstep (default; LEGOPHYS_STICK_COLLAPSE_KEEP_REJECTED=1 keeps the full-tick PGS result):
                // if stick_first rejects a collapsed island at s = 0, the whole s = 0 solve is restored from a snapshot
                // and redone with that island back on substeps (rare; costs one extra s = 0 solve).
                let collapse_now = s == 0 && crate::collapse_on();
                let snap: Option<(Vec<(V, V)>, Vec<(V, f64, Option<V>)>)> = collapse_now.then(|| {
                    (bodies.iter().map(|x| (x.velocity, x.spin)).collect(), contacts.iter().map(|c| (c.impulse, c.bias, c.warm)).collect())
                });
                let mut dropped = vec![false; n];
                let mut attempts = 0;
                loop {
                    attempts += 1;
                    if collapse_now {
                        coll = crate::collapse_bodies(bodies, &contacts, k);
                        for b in 0..n {
                            if dropped[b] {
                                coll[b] = false;
                            }
                        }
                        if coll.iter().any(|x| *x) {
                            for b in 1..n {
                                if coll[b] {
                                    bodies[b].velocity += gravity * (dt - h);
                                }
                            }
                            for c in contacts.iter_mut() {
                                if coll[c.pair[0]] || coll[c.pair[1]] {
                                    c.impulse *= k as f64;
                                    // speculative allowance: per-substep gap/h by default (B: an island must not
                                    // approach faster than the substepped path allows); LEGOPHYS_STICK_COLLAPSE_SPEC_DT=1
                                    // uses the full-tick gap/dt.
                                    if crate::env_on("LEGOPHYS_STICK_COLLAPSE_SPEC_DT") {
                                        c.bias *= h / dt;
                                    }
                                }
                            }
                            if std::env::var_os("LEGOPHYS_DIAG_STICK_FIRST").is_some() {
                                eprintln!("STICKCOLLAPSE bodies {} attempt {attempts}", coll.iter().filter(|x| **x).count());
                            }
                        } else {
                            coll.clear();
                        }
                    }
                    crate::STICK_REJECTED.with(|r| r.borrow_mut().clear());
                    crate::COLLAPSED_NOW.with(|r| *r.borrow_mut() = if collapse_now { coll.clone() } else { Vec::new() });
                    rolling = rolling_base.clone();
                    if rolling.is_empty() {
                        solve(bodies, &mut contacts, per, 1e-6);
                    } else {
                        crate::rolling::begin(&contacts, bodies);
                        solve_with(bodies, &mut contacts, per, 1e-6, true, |b, c| crate::rolling::sweep(&mut rolling, b, c));
                        crate::rolling::end();
                    }
                    crate::COLLAPSED_NOW.with(|r| r.borrow_mut().clear());
                    if collapse_now && !coll.is_empty() && std::env::var_os("LEGOPHYS_STICK_COLLAPSE_KEEP_REJECTED").is_none() && attempts < 4 {
                        let rej = crate::STICK_REJECTED.with(|r| r.borrow().clone());
                        let hit: Vec<usize> = (1..n).filter(|&b| coll[b] && rej.get(b).copied().unwrap_or(false)).collect();
                        if !hit.is_empty() {
                            // drop every collapsed body of the rejected islands (an island = connected collapsed bodies)
                            let (root, _) = crate::island_keys(bodies, &contacts);
                            let roots: Vec<usize> = hit.iter().map(|&b| root[b]).collect();
                            for b in 1..n {
                                if coll[b] && roots.contains(&root[b]) {
                                    dropped[b] = true;
                                }
                            }
                            let (bv, cs) = snap.as_ref().unwrap();
                            for (x, (v, w)) in bodies.iter_mut().zip(bv) {
                                x.velocity = *v;
                                x.spin = *w;
                            }
                            for (c, (i, bias, warm)) in contacts.iter_mut().zip(cs) {
                                c.impulse = *i;
                                c.bias = *bias;
                                c.warm = *warm;
                            }
                            if std::env::var_os("LEGOPHYS_DIAG_STICK_FIRST").is_some() {
                                eprintln!("STICKCOLLAPSE_UNDO bodies {}", dropped.iter().filter(|x| **x).count());
                            }
                            continue;
                        }
                    }
                    break;
                }
                let coll_row = |c: &Contact| -> bool { !coll.is_empty() && (coll[c.pair[0]] || coll[c.pair[1]]) };
                if !rolling.is_empty() {
                    if let Some(db) = crate::env_flag_usize("LEGOPHYS_DIAG_ROLL_BODY") {
                        crate::rolling::debug_rows(&rolling, db);
                    }
                    if crate::impulse_ledger::active() {
                        // Every substep solves a clone of rolling_base: same rows, same order.
                        let couples = crate::rolling::ledger_couples(&rolling);
                        if crate::impulse_ledger::substep_detail() { sub_rolling.push(couples.clone()); }
                        if rolling_ledger.is_empty() {
                            rolling_ledger = couples;
                        } else {
                            for (acc, c) in rolling_ledger.iter_mut().zip(couples) {
                                acc.2 += c.2;
                            }
                        }
                    }
                }
                if led {
                    crate::impulse_ledger::velocities("post_solve", bodies, V::zeros());
                    if crate::impulse_ledger::substep_detail() { sub_impulses.push(contacts.iter().map(|c| c.impulse).collect()); }
                }
                for ((t, wt), c) in total.iter_mut().zip(warm_total.iter_mut()).zip(&contacts) {
                    if s > 0 && coll_row(c) {
                        continue;
                    }
                    *t += c.impulse;
                    *wt += c.warm.unwrap_or(c.impulse);
                }
                if let Some(db) = gap_body {
                    // First-order (Jacobian) gap change this substep at the
                    // row's current arms, from post-solve velocities.
                    for (ci, c) in contacts.iter().enumerate() {
                        let [a, b] = c.pair;
                        if a != db && b != db { continue; }
                        let (ra, rb) = (rot[a] * c.arms[0], rot[b] * c.arms[1]);
                        let va = if a == 0 { V::zeros() } else { bodies[a].velocity + bodies[a].spin.cross(&ra) };
                        let vb = bodies[b].velocity + bodies[b].spin.cross(&rb);
                        if let Some(l) = lin_gap.get_mut(ci) { *l += c.normal.dot(&(vb - va)) * h; }
                    }
                }
                for b in 1..n {
                    let hb = if s == 0 && coll.get(b).copied().unwrap_or(false) { dt } else { h };
                    disp[b] += bodies[b].velocity * hb;
                    turn[b] += bodies[b].spin * hb;
                    rot[b] = UnitQuaternion::from_scaled_axis(bodies[b].spin * hb) * rot[b];
                }
                if s == 0 && !coll.is_empty() {
                    for b in 1..n {
                        if coll[b] {
                            let x = &mut bodies[b];
                            coll_saved.push((b, x.velocity, x.spin, x.inverse_mass, x.inverse_inertia));
                            x.velocity = V::zeros();
                            x.spin = V::zeros();
                            x.inverse_mass = 0.;
                            x.inverse_inertia = M::zeros();
                        }
                    }
                }
            }
            for (b, v, w, im, ii) in coll_saved.drain(..) {
                let x = &mut bodies[b];
                x.velocity = v;
                x.spin = w;
                x.inverse_mass = im;
                x.inverse_inertia = ii;
            }
            if led {
                crate::impulse_ledger::substep_begin(None, k);
            }
            if let Some(db) = gap_body {
                for (ci, (c, g0)) in contacts.iter().zip(&gaps).enumerate() {
                    let [a, b] = c.pair;
                    if a != db && b != db { continue; }
                    let moved = (disp[b] + (rot[b] * c.arms[1] - c.arms[1])) - (disp[a] + (rot[a] * c.arms[0] - c.arms[0]));
                    let rigid = c.normal.dot(&moved);
                    let pmoved = (corrections[b] + turns[b].cross(&c.arms[1])) - (corrections[a] + turns[a].cross(&c.arms[0]));
                    let p = poses[c.pair[0]] * geometry.center(c.pair[0]) + c.arms[0];
                    eprintln!("GAP row ({a},{b}) p {:.3} {:.3} {:.3} g0_um {:.3} lin_um {:.3} rigid_um {:.3} second_um {:.3} proj_um {:.3} end_um {:.3} jn {:.4e}",
                        p.x, p.y, p.z, g0 * 1e3, lin_gap[ci] * 1e3, rigid * 1e3, (rigid - lin_gap[ci]) * 1e3,
                        c.normal.dot(&pmoved) * 1e3, (g0 + rigid + c.normal.dot(&pmoved)) * 1e3, c.impulse);
                }
                if db < n {
                    let m = 1. / bodies[db].inverse_mass;
                    eprintln!("GAPBODY {db} vel_dz_um {:.3} proj_dz_um {:.3} dPE_vel {:.4e} dPE_proj {:.4e}",
                        disp[db].z * 1e3, corrections[db].z * 1e3, m * gravity.norm() * disp[db].z, m * gravity.norm() * corrections[db].z);
                }
            }
            for ((c, t), wt) in contacts.iter_mut().zip(total).zip(warm_total) {
                c.impulse = t;
                c.warm = if wt != t { Some(wt) } else { None };
            }
            substep_motion = Some((disp, rot));
            crate::SUBSTEP.with(|x| x.set((0, 1)));
        } else {
        // 0.6.5 rolling resistance: catalog piles only, one hook. Scenes
        // without catalog parts or loaded rows keep the exact prior call.
        crate::rolling::set_patches(slots.iter().map(|s| s.1 as u32));
        let mut rolling = if geometry.parts.is_empty() {
            Vec::new()
        } else {
            crate::rolling::rows(&contacts, |a, b| {
                geometry.rolling_resistance(a).max(geometry.rolling_resistance(b))
            })
        };
        if rolling.is_empty() {
            solve(bodies, &mut contacts, limit, 1e-6);
        } else {
            crate::rolling::begin(&contacts, bodies);
            crate::SUBSTEP.with(|x| x.set((0, 1)));
            solve_with(bodies, &mut contacts, limit, 1e-6, true, |b, c| crate::rolling::sweep(&mut rolling, b, c));
            crate::rolling::end();
            if crate::impulse_ledger::active() {
                rolling_ledger = crate::rolling::ledger_couples(&rolling);
            }
        }
        }
    }
    let _writeback_span = np_::Span::new(np_::WRITEBACK);
    if crate::impulse_ledger::active() {
        // Rolling resistance acts on spin only (rolling.rs sweep_with): a pure couple,
        // +impulse on pair[1], -impulse on pair[0]. Without these rows the ledger
        // missed a dissipative angular impulse (s1334 3024ptc1: -143 nJ of KE).
        // Substepped solves write one row per substep (tagged), else the tick total.
        let per: Vec<(Option<usize>, &[([usize; 2], V, V)])> = if sub_rolling.is_empty() {
            vec![(None, &rolling_ledger[..])]
        } else {
            sub_rolling.iter().enumerate().map(|(s, r)| (Some(s), &r[..])).collect()
        };
        for (s, couples) in per {
            crate::impulse_ledger::row_substep(s);
            for &([a, b], normal, couple) in couples.iter().filter(|r| r.2 != V::zeros()) {
                let point = poses[b] * geometry.center(b);
                let arms = [point - poses[a] * geometry.center(a), V::zeros()];
                crate::impulse_ledger::pair("pile_rolling_resistance", "solver_final",
                    crate::impulse_ledger::Endpoint::body(a, None, shape_at(a).as_compound().is_some()),
                    crate::impulse_ledger::Endpoint::body(b, None, shape_at(b).as_compound().is_some()),
                    point.coords, arms, normal, 0., false, V::zeros(), couple);
            }
        }
        crate::impulse_ledger::row_substep(None);
    }
    for (ci, (c, (key, mi, pi))) in contacts.iter().zip(slots).enumerate() {
        if crate::impulse_ledger::active() {
            let pair = &cache[&key];
            let manifold = &pair.manifolds[mi];
            let local = manifold.subshape_pos1.unwrap_or_default();
            let point = poses[c.pair[0]] * (local*manifold.points[pi].local_p1).cast::<f64>();
            // Speculative exactly as the solver classified the row (`ahead`: step-start gap > the 5 um
            // contact slop -> bias gap/h, no warm start). Hard-coded false made every loaded speculative
            // row read as a touching row carrying load at a 45-207 um gap (push_pile ramp t23099-23136).
            let dist = f64::from(manifold.points[pi].dist);
            // Substepped: one row per substep with that substep's impulse (sums to c.impulse).
            let parts: Vec<(Option<usize>, V)> = if sub_impulses.is_empty() {
                vec![(None, c.impulse)]
            } else {
                sub_impulses.iter().enumerate().filter_map(|(s, imp)| imp.get(ci).map(|j| (Some(s), *j))).collect()
            };
            for (s, j) in parts {
                crate::impulse_ledger::row_substep(s);
                crate::impulse_ledger::pair(
                    if pair.static_face_rows { "pile_f64_static_face_solver" } else { "pile_native_solver" },
                    "solver_final", crate::impulse_ledger::Endpoint::body(c.pair[0], Some(manifold.subshape1), shape_at(c.pair[0]).as_compound().is_some()),
                    crate::impulse_ledger::Endpoint::body(c.pair[1], Some(manifold.subshape2), shape_at(c.pair[1]).as_compound().is_some()),
                    point.coords, c.arms, c.normal, dist, dist > 0.005, j, V::zeros());
            }
            crate::impulse_ledger::row_substep(None);
        }
        cache.get_mut(&key).unwrap().manifolds[mi].points[pi].data = c.warm.unwrap_or(c.impulse);
    }
    for key in spin_witnesses.drain(..) {
        if let Some(pair) = cache.get_mut(&key) {
            if let Some(m) = pair.manifolds.pop() {
                if m.points.len() == 1 && m.points[0].fid1 == rapier3d::parry::shape::PackedFeatureId::vertex(crate::spin_predict::CURVED_FID) {
                    curved_next.entry(key).or_default().push((m.subshape1, m.subshape2, m.points[0].local_p1, m.points[0].data));
                }
            }
        }
    }
    // Anchored curved rows: next tick's warm starts (pairs without one this
    // tick forget theirs).
    for (key, pair) in cache.iter_mut() {
        pair.curved_warm = curved_next.remove(key).unwrap_or_default();
    }
    #[cfg(all(test, feature="python"))]
    if let Some((r,_))=robot.as_ref(){r.passive_stage(stage::Event::DriftBegin,Some(poses),bodies,&(dt,&corrections));}
    for i in 1..poses.len() {
        let center = geometry.center(i);
        if crate::impulse_ledger::active() && corrections[i] != V::zeros() {
            crate::impulse_ledger::pose("pile_preintegration_position_correction",
                crate::impulse_ledger::Endpoint::body(i, None, false), corrections[i], V::zeros());
        }
        let (step, spin) = match &substep_motion {
            Some((disp, rot)) => (disp[i], rot[i]),
            None => (bodies[i].velocity * dt, UnitQuaternion::from_scaled_axis(bodies[i].spin * dt)),
        };
        if crate::impulse_ledger::active() {
            crate::impulse_ledger::integration(i, if substep_motion.is_some() { substep_count() } else { 1 }, step, spin.scaled_axis());
        }
        let com = poses[i] * center + step + corrections[i];
        poses[i].rotation = spin * poses[i].rotation;
        if turns[i] != V::zeros() {
            poses[i].rotation = UnitQuaternion::from_scaled_axis(turns[i]) * poses[i].rotation;
        }
        poses[i].translation.vector = com.coords - poses[i].rotation * center.coords;
        assert!(
            com.z.is_finite() && (com.z > -20. || !geometry.parts.is_empty()),
            "lost brick {i}"
        );
    }
    #[cfg(all(test, feature="python"))]
    if let Some((r,_))=robot.as_ref(){r.passive_stage(stage::Event::DriftEnd,Some(poses),bodies,&dt);}
    if let Some((r, _)) = robot {
        #[cfg(all(test, feature="python"))]
        r.passive_stage(stage::Event::RepairBegin,Some(poses),bodies,&());
        if unified {
            // Pile-pile overlap is the pile pipeline's job (pre-integration projections, D1, CC1) exactly as in catalog
            // worlds; only the arm's own geometric stabilisation against the new pile poses remains.
            let stage = Instant::now();
            let mut changed = vec![false; poses.len()];
            r.project_updated_geometry(poses, bodies, &mut changed, geometry);
            times[5] += stage.elapsed().as_secs_f64();
        } else if !r.legacy {
            // Refresh constraints after integration. Each correction can
            // close a different gap, including gaps to bricks not previously
            // in the loaded island. Iterate until the contact graph settles.
            let mut dirty: Vec<_> = poses
                .iter()
                .zip(&transforms)
                .enumerate()
                .map(|(i, (p, old))| {
                    let delta = old.inv_mul(&p.cast());
                    delta.translation.vector.norm()
                        + delta.rotation.angle() * shape_at(i).compute_local_aabb().extents().norm()
                        > 0.01
                })
                .collect();
            for pass in 0..48 {
                let mut changed = vec![false; poses.len()];
                let mut bounds: Vec<_> = poses
                    .iter()
                    .enumerate()
                    .map(|(i, p)| shape_at(i).compute_aabb(&p.cast()))
                    .collect();
                for b in 1..poses.len() {
                    for a in 0..b {
                        if !(dirty[a] || dirty[b]) || !bounds[a].intersects(&bounds[b]) {
                            continue;
                        }
                        let relative = poses[a].inv_mul(&poses[b]);
                        let Some((overlap, axis, position)) =
                            (if a == 0 && geometry.parts.is_empty() {
                                table_overlap(shape_at(0), shape_at(b), &relative)
                            } else if a == 0 {
                                crate::static_manifold::deepest(shape_at(a), shape_at(b), &relative)
                                    .unwrap_or_else(|| {
                                        deepest_contact_with_annuli(
                                            shape_at(a),
                                            shape_at(b),
                                            geometry.annuli(a),
                                            geometry.annuli(b),
                                            &relative,
                                        )
                                    })
                            } else {
                                deepest_contact_with_annuli(
                                    shape_at(a),
                                    shape_at(b),
                                    geometry.annuli(a),
                                    geometry.annuli(b),
                                    &relative,
                                )
                            })
                        else {
                            continue;
                        };
                        if overlap <= 0.025 {
                            continue;
                        }
                        // D1 owns the depenetration of an interlocked pair
                        // (one pair-level translation per tick). This
                        // loop's single deepest-normal push fights it: a
                        // part interlocked in a 3003's cavity (pile_pick
                        // bodies 1/6, 5.6 mm at spawn) was pushed back along
                        // a different face normal every pass, so the
                        // overlap never fell below 1.4 mm and every tick
                        // ran all 48 passes. Off: LEGOPHYS_D1_REPAIR_SHARED=1.
                        if crate::depen::repair_defers(&d1_pairs, a, b, crate::env_on("LEGOPHYS_D1_REPAIR_SHARED")) {
                            continue;
                        }
                        if pass == 47 {
                            eprintln!("position residual {a}/{b}: {overlap}");
                        }
                        let n = poses[a].rotation * axis;
                        let point = poses[a] * position;
                        let ra = point - poses[a] * geometry.center(a);
                        let rb = point - poses[b] * geometry.center(b);
                        let k = bodies[a].response(ra) + bodies[b].response(rb);
                        let inverse = 1. / n.dot(&(k * n));
                        let closing = n.dot(&(bodies[a].speed(ra) - bodies[b].speed(rb))).max(0.);
                        let impulse = n * (closing * inverse);
                        #[cfg(all(test, feature="python"))]
                        if stage::enabled()&&(a==52||b==52){r.passive_stage(stage::Event::PileRepairBegin,Some(poses),bodies,&(pass,a,b,&ra,&rb,&n,overlap,inverse,closing,&impulse));}
                        bodies[a].apply(ra, -impulse);
                        bodies[b].apply(rb, impulse);
                        if crate::impulse_ledger::active() {
                            crate::impulse_ledger::pair("pile_postintegration_velocity_repair", "velocity_repair",
                                crate::impulse_ledger::Endpoint::body(a, None, shape_at(a).as_compound().is_some()),
                                crate::impulse_ledger::Endpoint::body(b, None, shape_at(b).as_compound().is_some()),
                                point.coords, [ra, rb], n, -overlap, false, impulse, V::zeros());
                        }
                        let correction = n * ((overlap - 0.005) * inverse);
                        for (id, arm, shift) in [(a, ra, -correction), (b, rb, correction)] {
                            if id == 0 {
                                continue;
                            }
                            let center = geometry.center(id);
                            let com = poses[id] * center + shift * bodies[id].inverse_mass;
                            let rotation = bodies[id].inverse_inertia * arm.cross(&shift);
                            if crate::impulse_ledger::active() {
                                crate::impulse_ledger::pose("pile_postintegration_position_correction",
                                    crate::impulse_ledger::Endpoint::body(id, None, false),
                                    shift*bodies[id].inverse_mass, rotation);
                            }
                            poses[id].rotation =
                                UnitQuaternion::from_scaled_axis(rotation) * poses[id].rotation;
                            poses[id].translation.vector =
                                com.coords - poses[id].rotation * center.coords;
                            bounds[id] = shape_at(id).compute_aabb(&poses[id].cast());
                            changed[id] = true;
                        }
                        #[cfg(all(test, feature="python"))]
                        if stage::enabled()&&(a==52||b==52){r.passive_stage(stage::Event::PileRepairEnd,Some(poses),bodies,&(pass,a,b,&correction));}
                    }
                }
                let stage = Instant::now();
                r.project_updated_geometry(poses, bodies, &mut changed, geometry);
                times[5] += stage.elapsed().as_secs_f64();
                if !changed.iter().any(|&v| v) {
                    break;
                }
                dirty = changed;
            }
        }
        #[cfg(all(test, feature="python"))]
        r.passive_stage(stage::Event::RepairEnd,Some(poses),bodies,&());
        if let Some(driver) = &mut r.external {
            times[6] = timing.elapsed().as_secs_f64() - times[..6].iter().sum::<f64>();
            for (total, value) in driver.profile.iter_mut().zip(times) {
                *total += value;
            }
        }
    }
    depth
}
