//! D1: pair-level minimum-translation depenetration for deep interlock.
//!
//! The pile projects each penetrating witness along its own manifold normal.
//! When two compound parts interpenetrate deeper than one projection clamp
//! (0.5 mm) their convex sub-pairs disagree on the separating direction: a
//! sub-shape that has passed through a plate is pushed up by one sub-pair and
//! down by the next. The opposing rows' targets cancel (60235p01 in 3456: rows
//! along -z and +z, accumulated push 20 mm, achieved 0, overlap held 8 mm for
//! 400 ticks). A pair has one rigid relative translation, so it has one
//! separating direction: the one with the smallest exit distance of the whole
//! compound pair, measured exactly by casting B back toward A from outside
//! along that direction.
use rapier3d::parry::query::{self, ShapeCastOptions};
use rapier3d::parry::shape::Shape;
use rapier3d::na::{Isometry3, Vector3};

/// Off: `LEGOPHYS_NO_DEEP_DEPEN=1`.
pub fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGOPHYS_NO_DEEP_DEPEN").is_none())
}

/// Translation of B along `d` (unit, in A's frame) that leaves the pair
/// touching, or None when it cannot be measured.
pub fn exit_distance(a: &dyn Shape, b: &dyn Shape, rel: &Isometry3<f32>, d: &Vector3<f32>) -> Option<f64> {
    let ra = a.compute_local_bounding_sphere();
    let rb = b.compute_bounding_sphere(rel);
    let far = (ra.center.coords - rb.center.coords).norm() + ra.radius + rb.radius + 1.;
    let start = Isometry3::from_parts((rel.translation.vector + d * far).into(), rel.rotation);
    let hit = query::cast_shapes(
        &Isometry3::identity(),
        &Vector3::zeros(),
        a,
        &start,
        &-d,
        b,
        ShapeCastOptions { max_time_of_impact: far, target_distance: 0., stop_at_penetration: true, compute_impact_geometry_on_penetration: false },
    )
    .ok()?;
    match hit {
        // Started outside, so contact comes later than 0.
        Some(h) if h.time_of_impact > 0. => Some(f64::from(far - h.time_of_impact)),
        Some(_) => None,
        None => Some(0.),
    }
}

/// Smallest exit over the candidate directions (A frame): (distance, dir).
/// `depth(t, d)` is the pair's true (annulus-aware) deepest overlap after
/// translating B by t along d; the convex-hull cast only bounds the search,
/// because a tube's bore is empty but its parry cylinder is solid.
pub fn minimum_translation(
    a: &dyn Shape,
    b: &dyn Shape,
    rel: &Isometry3<f32>,
    normals: &[Vector3<f32>],
    depth: impl Fn(f64, &Vector3<f32>) -> f64,
) -> Option<(f64, Vector3<f32>)> {
    let mut candidates: Vec<Vector3<f32>> = Vec::new();
    // Row normals, plus the 26 lattice directions so a short sideways exit
    // the rows do not name is still found (s54: rows +-z, exit 0.04 mm in xy).
    let mut lattice = Vec::new();
    for i in -1i32..=1 {
        for j in -1i32..=1 {
            for k in -1i32..=1 {
                if (i, j, k) != (0, 0, 0) {
                    lattice.push(Vector3::new(i as f32, j as f32, k as f32).normalize());
                }
            }
        }
    }
    for n in normals.iter().copied().chain(lattice) {
        for d in [n, -n] {
            if d.iter().all(|v| v.is_finite()) && candidates.iter().all(|c| c.dot(&d) < 0.995) {
                candidates.push(d);
            }
        }
    }
    let mut best: Option<(f64, Vector3<f32>)> = None;
    for d in candidates {
        let Some(bound) = exit_distance(a, b, rel, &d) else { continue };
        let limit = best.map_or(bound, |(bt, _)| bound.min(bt));
        // March to the first clear translation, then bisect it.
        let step = 0.25;
        let mut lo = 0.;
        let mut hi = None;
        let mut t = step;
        while t < limit + step {
            let s = t.min(bound);
            if depth(s, &d) <= 0.005 {
                hi = Some(s);
                break;
            }
            lo = s;
            t += step;
        }
        let Some(mut hi) = hi else { continue };
        for _ in 0..8 {
            let mid = 0.5 * (lo + hi);
            if depth(mid, &d) <= 0.005 { hi = mid } else { lo = mid }
        }
        if best.map_or(true, |(bt, _)| hi < bt) {
            best = Some((hi, d));
        }
    }
    best
}

/// True when the pair's penetrating witness normals oppose each other and
/// at least one is deeper than a single projection can remove.
pub fn interlocked(rows: &[(Vector3<f64>, f64)]) -> bool {
    rows.iter().any(|&(_, depth)| depth > 0.5)
        && rows.iter().enumerate().any(|(i, (n, _))| rows[i + 1..].iter().any(|(m, _)| n.dot(m) < 0.))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::parry::shape::{Compound, Cuboid, SharedShape};

    #[test]
    fn d1_interlocked_compounds_separate_along_one_direction() {
        // A: plate 20x20x2 at z=0. B: a bar (two stacked boxes) that has
        // passed through the plate: its sub-pairs give opposing normals
        // (+z for the upper box, -z for the lower), as in 60235p01/3456.
        let plate = SharedShape::cuboid(10., 10., 1.);
        let bar = SharedShape::new(Compound::new(vec![
            (Isometry3::translation(0., 0., 0.6), SharedShape::new(Cuboid::new(Vector3::new(2., 2., 0.5)))),
            (Isometry3::translation(0., 0., -0.6), SharedShape::new(Cuboid::new(Vector3::new(2., 2., 0.5)))),
        ]));
        let none = crate::collision::Annuli::new();
        let rel = Isometry3::identity();
        // The engine's cold (annulus-aware) query, as the pile uses it.
        let depth = |t: f64, d: &Vector3<f32>| {
            let moved = Isometry3::<f64>::translation(f64::from(d.x) * t, f64::from(d.y) * t, f64::from(d.z) * t);
            crate::deepest_contact_with_annuli(&plate, &bar, &none, &none, &moved).map_or(0., |(o, _, _)| o)
        };
        let (t, d) = minimum_translation(plate.as_ref(), bar.as_ref(), &rel, &[Vector3::z(), -Vector3::z()], depth).unwrap();
        // Bar spans z in [-1.1, 1.1]; leaving the plate (|z|<=1) needs 2.1
        // along z, but sideways the bar leaves after 10 + 2 = 12.
        assert!((t - 2.1).abs() < 0.01, "{t} {d:?}");
        assert!(d.x.abs() < 1e-6 && d.y.abs() < 1e-6);
        let at = |s: f32| Isometry3::translation(d.x * s, d.y * s, d.z * s);
        let hit = |s: f32| query::intersection_test(&Isometry3::identity(), plate.as_ref(), &at(s), bar.as_ref()).unwrap();
        assert!(hit(t as f32 - 0.01) && !hit(t as f32 + 0.01));
        assert!(interlocked(&[(Vector3::z(), 1.6), (-Vector3::z(), 0.4)]));
        // Press-fit squeeze: opposing but shallow rows stay per-witness.
        assert!(!interlocked(&[(Vector3::x(), 0.05), (-Vector3::x(), 0.05)]));
        assert!(!interlocked(&[(Vector3::z(), 2.), (Vector3::z(), 1.)]));
    }
}
