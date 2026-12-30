//! Contacts of pairs that have hardly moved against each other (opt-in, LEGOPHYS_NEAR_PAIRS=v in mm, arm worlds).
//!
//! While a hand presses on a pile everything in it creeps, so no pair counts as unmoved (still.rs), and finding all
//! contacts anew is a large part of the cost of a tick. Most pairs shift against each other by far less than detection
//! can tell. As long as no point of the region where two pieces meet has moved by more than v relative to the other
//! piece since their contacts were found, the contacts are kept and only their gaps are carried along: each by how far
//! its two witness points have moved apart along its normal. Motion is measured from where the contacts were found, so it
//! cannot add up unseen. A pair without contacts is left alone until it could have closed its known distance.
use super::*;
use rapier3d::parry::bounding_volume::Aabb;
use rapier3d::parry::query::TrackedContact;
use std::collections::HashMap;

/// Links of the arm are numbered from here where a pair names its first body.
pub(crate) const LINK: usize = 1 << 20;
/// A pair whose contacts would have to reach further than they were looked for is looked at again.
const FURTHER: f32 = 1.1;
/// What is left of a distance (mm) counts as closed: rounding of the single-precision query.
const SPARE: f64 = 2e-3;

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Found {
    /// The second piece as seen from the first: when the contacts were found, and when their gaps were last brought up
    /// to date.
    found: Isometry3<f64>,
    last: Isometry3<f64>,
    prediction: f32,
    own: usize,
    /// Manifolds for one tick only, as in still.rs.
    added: Vec<ContactManifold<(), V>>,
    /// No contact was found.
    empty: bool,
    /// How far apart the pieces are then; 0 if not known.
    distance: f64,
}

/// By body pair; belongs to the world (rest.rs).
#[derive(Default)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Pairs(HashMap<(usize, usize), Found, std::hash::BuildHasherDefault<Mixed>>);

/// Two body numbers need no protection against chosen keys, and every pair is looked up every tick.
#[derive(Default)]
pub(crate) struct Mixed(u64);

impl std::hash::Hasher for Mixed {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|b| self.write_usize(*b as usize));
    }
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

/// The largest motion allowed, if this is on.
pub(crate) fn limit() -> Option<f64> {
    static V: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LEGOPHYS_NEAR_PAIRS").ok().and_then(|s| s.parse().ok()).filter(|v| *v > 0.))
}

/// An overlap (mm) of the arm and a piece beyond this is looked at once more from nothing.
pub(crate) const DOUBTED: f32 = -0.1;

/// The smallest gap of all contacts; infinite without any.
pub(crate) fn deepest(manifolds: &[ContactManifold<(), V>]) -> f32 {
    manifolds.iter().flat_map(|m| &m.points).map(|p| p.dist).fold(f32::INFINITY, f32::min)
}

/// Start contacts with the loads of the nearest old ones of the same parts, within 0.1 mm.
pub(crate) fn take_loads(manifolds: &mut [ContactManifold<(), V>], old: &[ContactManifold<(), V>]) {
    for m in manifolds {
        for o in old.iter().filter(|o| (o.subshape1, o.subshape2) == (m.subshape1, m.subshape2)) {
            let mut free: Vec<_> = o.points.iter().collect();
            for p in &mut m.points {
                // Each load is handed on once, so that the sum stays the same.
                let far = |q: &TrackedContact<V>| (q.local_p1 - p.local_p1).norm();
                if let Some(k) = (0..free.len()).min_by(|&i, &j| far(free[i]).total_cmp(&far(free[j]))).filter(|&k| far(free[k]) < 0.1) {
                    p.data = free.swap_remove(k).data;
                }
            }
        }
    }
}

/// Largest distance that a point of the second piece inside the region has moved, seen from the first piece. `middle` is
/// the region's middle in the second piece's own frame.
fn moved(from: &Isometry3<f64>, to: &Isometry3<f64>, middle: &rapier3d::na::Point3<f64>, radius: f64) -> f64 {
    let turn = 2. * (from.rotation.inverse() * to.rotation).imag().norm();
    (to * middle - from * middle).norm() + turn * radius
}

/// Move the gaps of a manifold along with its witness points.
fn carry(m: &mut ContactManifold<(), V>, from: &Isometry3<f64>, to: &Isometry3<f64>) {
    let normal = m.subshape_pos1.map_or(m.local_n1, |p| p.rotation * m.local_n1).cast::<f64>();
    for p in &mut m.points {
        let second = m.subshape_pos2.map_or(p.local_p2, |s| s * p.local_p2).cast::<f64>();
        p.dist += normal.dot(&(to * second - from * second)) as f32;
    }
}

/// How far the turning of one tick moves any point of the region of one piece against the other: below the limit the
/// turned pose has the same contacts as this one.
pub(crate) fn turned(spin: &V, dt: f64, radius: f64) -> f64 {
    spin.norm() * dt * radius
}

/// How far apart two pieces are at least; 0 if they are not, or the query fails.
pub(crate) fn distance(second_in_first: &Isometry3<f64>, first: &SharedShape, second: &SharedShape) -> f64 {
    rapier3d::parry::query::QueryDispatcher::distance(&DefaultQueryDispatcher, &second_in_first.cast(), first.as_ref(), second.as_ref()).map_or(0., f64::from)
}

/// The region where two pieces can touch: its middle and the largest distance from there.
pub(crate) fn region(a: &Aabb, b: &Aabb) -> (rapier3d::na::Point3<f64>, f64) {
    let (low, high) = (a.mins.coords.sup(&b.mins.coords).cast::<f64>(), a.maxs.coords.inf(&b.maxs.coords).cast::<f64>());
    (((low + high) * 0.5).into(), 0.5 * (high - low).norm())
}

impl Pairs {
    #[cfg(feature = "python")]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn keep(&mut self, cache: &BTreeMap<(usize, usize), Pair>) {
        self.0.retain(|key, _| key.0 >= LINK || cache.contains_key(key));
    }

    /// Bring a hardly moved pair up to date: the manifolds for this tick only, or None to look again. `now` is the second
    /// piece as seen from the first, `region` where they can touch, in the second piece's own frame.
    pub fn reuse(
        &mut self,
        key: (usize, usize),
        manifolds: &mut [ContactManifold<(), V>],
        now: &Isometry3<f64>,
        region: (rapier3d::na::Point3<f64>, f64),
        prediction: f32,
        limit: f64,
    ) -> Option<&[ContactManifold<(), V>]> {
        let found = self.0.get_mut(&key)?;
        if manifolds.len() != found.own {
            return None;
        }
        let motion = moved(&found.found, now, &region.0, region.1);
        if found.empty && motion + f64::from(prediction) + SPARE <= found.distance {
            return Some(&[]);
        }
        // A NaN is looked at again.
        if !(motion <= limit) || prediction > FURTHER * found.prediction {
            return None;
        }
        let last = std::mem::replace(&mut found.last, *now);
        for m in manifolds.iter_mut().chain(&mut found.added) {
            carry(m, &last, now);
        }
        Some(&found.added)
    }

    /// Remember what detection found; the last `added` manifolds are for this tick only. `distance` is asked for a pair
    /// that comes out without contacts a second time.
    pub fn found(&mut self, key: (usize, usize), manifolds: &[ContactManifold<(), V>], now: &Isometry3<f64>, prediction: f32, added: usize, distance: impl FnOnce() -> f64) {
        let own = manifolds.len() - added;
        let empty = manifolds.iter().all(|m| m.points.is_empty());
        let again = empty && self.0.get(&key).is_some_and(|f| f.empty);
        let distance = if again { distance() } else { 0. };
        self.0.insert(key, Found { found: *now, last: *now, prediction, own, added: manifolds[own..].to_vec(), empty, distance });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::{Point3, Vector3};

    #[test]
    fn motion_bounds_every_point_of_the_region() {
        let from = Isometry3::new(Vector3::new(3., -2., 8.), Vector3::new(0.3, 0.1, -0.7));
        let to = Isometry3::new(Vector3::new(3.0004, -2.0001, 8.0002), Vector3::new(0.3001, 0.1, -0.69995));
        let (middle, radius) = (Point3::new(1., 4., -2.), 3.);
        let bound = moved(&from, &to, &middle, radius);
        for i in 0..200 {
            let way = Vector3::new((i as f64).sin(), (1.7 * i as f64).cos(), (0.3 * i as f64).sin()).normalize() * radius;
            let point = middle + way;
            assert!((to * point - from * point).norm() <= bound * (1. + 1e-9) + 1e-12);
        }
    }

    #[test]
    fn gaps_follow_the_witness_points() {
        let pose = |z: f64, turn: f64| Isometry3::new(Vector3::new(0., 0., z), Vector3::new(0., turn, 0.));
        let shapes = [SharedShape::cuboid(10., 10., 1.), SharedShape::cuboid(4., 4., 1.)];
        let (from, to) = (pose(2.002, 0.), pose(2.0015, 1e-4));
        let find = |rel: &Isometry3<f64>| {
            let mut out: Vec<ContactManifold<(), V>> = Vec::new();
            DefaultQueryDispatcher.contact_manifolds(&rel.cast(), shapes[0].as_ref(), shapes[1].as_ref(), 0.02, &mut out, &mut None).unwrap();
            out
        };
        let mut kept = find(&from);
        assert!(kept[0].points.len() >= 4);
        carry(&mut kept[0], &from, &to);
        for p in &kept[0].points {
            let low = to * p.local_p2.cast::<f64>();
            assert!((f64::from(p.dist) - (low.z - 1.)).abs() < 2e-6, "{} {}", p.dist, low.z - 1.);
        }
    }
}
