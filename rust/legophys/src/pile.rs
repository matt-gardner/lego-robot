use super::*;
use rapier3d::{
    na::{Isometry3, Quaternion, UnitQuaternion},
    parry::{
        query::{ContactManifold, ContactManifoldsWorkspace},
        shape::SharedShape,
    },
};
use std::collections::BTreeMap;

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Part {
    pub(crate) shape: SharedShape,
    pub(crate) annuli: crate::collision::Annuli,
    center: rapier3d::na::Point3<f64>,
    inverse_inertia: M,
    friction: f64,
    /// Rolling-resistance length in scene mm (manifest metres x 1000).
    rolling_resistance: f64,
}

/// Nominal rolling-resistance length, in metres: 10 um. UNMEASURED.
/// c_rr ~0.001-0.003 for hard polymer on a hard surface, times a 4-8 mm radius.
#[cfg(feature = "python")]
const NOMINAL_ROLLING_M: f64 = 1.0e-5;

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

/// Contacts that the solver of versions 0.6 remembered. Its worlds carry them in the middle of the rest, so they are read
/// past; what is written says that there are none.
#[cfg(feature = "python")]
#[derive(Default)]
pub(crate) struct OldContacts;
#[cfg(feature = "python")]
impl serde::Serialize for OldContacts {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        BTreeMap::<(usize, usize), OldPair>::new().serialize(s)
    }
}
#[cfg(feature = "python")]
impl<'de> serde::Deserialize<'de> for OldContacts {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        BTreeMap::<(usize, usize), OldPair>::deserialize(d).map(|_| OldContacts)
    }
}

/// How versions 0.6 wrote what they remembered of one pair of bodies; fields that came later depend on the format.
#[cfg(feature = "python")]
#[derive(Default, Clone, serde::Serialize, serde::Deserialize)]
struct OldPair {
    manifolds: Vec<ContactManifold<(), V>>,
    workspace: Option<ContactManifoldsWorkspace>,
    static_face_rows: bool,
    #[serde(serialize_with = "legacy_snapshot::ser_curved_warm", deserialize_with = "legacy_snapshot::de_curved_warm")]
    curved_warm: Vec<(u32, u32, rapier3d::na::Point3<f32>, V)>,
    #[serde(serialize_with = "legacy_snapshot::ser_nstale", deserialize_with = "legacy_snapshot::de_nstale")]
    nstale_last: Vec<(u32, u32)>,
    #[serde(serialize_with = "legacy_snapshot::ser_nstale", deserialize_with = "legacy_snapshot::de_nstale")]
    nstale_degenerate: Vec<(u32, u32)>,
}

/// Snapshot layout switch for older formats (thread-local, scoped).
/// Format 8 added `OldPair::curved_warm`; format 9 `Annuli::stud_fillets`;
/// format 10 `OldPair::nstale_last` / `OldPair::nstale_degenerate`.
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
    pub(crate) fn ser_curved_warm<S: Serializer>(w: &Warm, s: S) -> Result<S::Ok, S::Error> {
        if version() < 8 { s.serialize_unit() } else { w.serialize(s) }
    }
    pub(crate) fn de_curved_warm<'de, D: Deserializer<'de>>(d: D) -> Result<Warm, D::Error> {
        if version() < 8 { Ok(Warm::new()) } else { Warm::deserialize(d) }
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

/// parry 0.17's polyhedral manifold (pfm_pfm, 3D) appends GJK's closest point
/// with UNKNOWN feature ids after the clipped feature contacts and never checks
/// it against them; when that point IS a clipped vertex (vertex-face contact)
/// the manifold carries the same point twice. Remove the UNKNOWN-feature point
/// when a feature point has bit-identical local points on both bodies (exact
/// duplicate only; no distance threshold) and keep the deeper of the two
/// (marginally different) gaps.
pub(crate) fn drop_gjk_duplicates(manifolds: &mut [ContactManifold<(), V>]) {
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
                m.points[j].dist = m.points[j].dist.min(q.dist);
            } else {
                k += 1;
            }
        }
    }
}

/// LEGOPHYS_INITIAL_REPAIR (set by LEGOPHYS_PROFILE=exact): before a new world's first step, bodies that start out inside
/// each other by more than LEGOPHYS_INITIAL_REPAIR_MIN_UM (default 100 um) are taken apart
/// (`realtime::part_overlaps`). Such a start is invalid; putting it right is setup, not motion. Every pair is reported.
#[cfg(feature = "python")]
fn initial_repair_on() -> bool {
    crate::env_on("LEGOPHYS_INITIAL_REPAIR")
}
#[cfg(feature = "python")]
fn initial_repair_min_mm() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_INITIAL_REPAIR_MIN_UM").ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(100.) * 1e-3)
}

mod fast_contacts;
mod realtime;
#[cfg(feature = "python")]
mod python;
#[cfg(test)]
mod scenes;

#[cfg(test)]
mod checks {
    use super::*;

    #[test]
    fn drop_gjk_duplicates_removes_parrys_repeated_vertex_witness() {
        // push_pile_v4_0001 jaw (link 4 ConvexPolyhedron leaf 6) vs 3010
        // Cuboid leaf 2 at t 11.2640, exactly as parry 0.17 pfm_pfm returned
        // it: four clipped feature witnesses plus GJK's closest point appended
        // with UNKNOWN features, bit-identical to the first. (A cold re-query
        // of the captured leaf pose does not reproduce the bit-exact repeat,
        // which needs parry's warm GJK seed and the full-precision pose, so
        // the manifold itself is the fixture.)
        use rapier3d::na::Point3;
        use rapier3d::parry::query::TrackedContact;
        use rapier3d::parry::shape::PackedFeatureId;
        let fid = |v: u32| PackedFeatureId(v);
        let mut m = ContactManifold::<(), V>::with_data(6, 2, ());
        let q2 = Point3::new(0.5f32, -0.8, 1.6);
        for (d, p, f1, f2) in [
            (-2.0851898e-4f32, [-3.7428546f32, 3.3331518, 37.99939], fid(2147484575), fid(2147483890)),
            (1.6291544e-3, [-3.7268014, 3.3994567, 38.002167], fid(2147484955), fid(2147483890)),
            (0.6092394, [-3.613675, 2.8552303, 39.443085], fid(2147484575), fid(2147483899)),
            (0.6175335, [-3.541206, 3.1545515, 39.455612], fid(2147484955), fid(2147483899)),
            (-2.0863028e-4, [-3.7428546, 3.3331518, 37.99939], PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN),
        ] {
            m.points.push(TrackedContact::new(Point3::from(p), if f1 == PackedFeatureId::UNKNOWN || p[2] < 38.0 { q2 } else { Point3::new(p[0], p[1], 0.) }, f1, f2, d));
        }
        let mut ms = vec![m];
        drop_gjk_duplicates(&mut ms);
        let pts = &ms[0].points;
        assert_eq!(pts.len(), 4, "exactly the GJK copy is removed");
        assert!(pts.iter().all(|p| p.fid1 != PackedFeatureId::UNKNOWN), "only feature witnesses remain");
        let kept = pts.iter().find(|p| p.local_p1 == Point3::new(-3.7428546, 3.3331518, 37.99939)).unwrap();
        assert!((kept.dist - -2.0863028e-4).abs() < 1e-12, "deeper gap kept");
        // a lone UNKNOWN point (no feature twin) is kept
        let mut lone = ContactManifold::<(), V>::with_data(0, 0, ());
        lone.points.push(TrackedContact::new(Point3::origin(), Point3::origin(), PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, -1e-3));
        let mut ls = vec![lone];
        drop_gjk_duplicates(&mut ls);
        assert_eq!(ls[0].points.len(), 1);
    }
}
