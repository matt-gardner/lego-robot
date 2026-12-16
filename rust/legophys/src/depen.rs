//! D1: pair-level minimum-translation depenetration for deep interlock.
//!
//! The pile projects each penetrating witness along its own manifold normal.
//! When two compound parts interpenetrate deeper than one projection clamp
//! (0.5 mm) their convex sub-pairs disagree on the separating direction: a
//! sub-shape that has passed through a plate is pushed up by one sub-pair and
//! down by the next. The opposing rows' targets cancel (60235p01 in 3456: rows
//! along -z and +z, accumulated push 20 mm, achieved 0, overlap held 8 mm for
//! 400 ticks). A pair has one rigid relative translation, so it has one
//! separating direction: the candidate (row normals + 26 lattice directions)
//! with the smallest translation after which the annulus-aware cold query
//! reports no overlap (bracketed by a box-slab bound, then bisected).
use rapier3d::parry::shape::Shape;
use rapier3d::na::{Isometry3, Vector3};

/// Off: `LEGOPHYS_NO_DEEP_DEPEN=1`.
pub fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGOPHYS_NO_DEEP_DEPEN").is_none())
}

/// Translation of B along `d` (unit, in A's frame) after which the two
/// bounding boxes are separated by a plane normal to d: a guaranteed-clear
/// upper bound on the exit distance (a compound-compound shape cast costs
/// ~10 ms on a fused environment; this is O(1)).
pub fn exit_distance(a: &dyn Shape, b: &dyn Shape, rel: &Isometry3<f32>, d: &Vector3<f32>) -> Option<f64> {
    let ba = a.compute_local_aabb();
    let bb = b.compute_aabb(rel);
    let support = |lo: &Vector3<f32>, hi: &Vector3<f32>, d: &Vector3<f32>| -> f32 {
        (0..3).map(|k| if d[k] >= 0. { hi[k] * d[k] } else { lo[k] * d[k] }).sum()
    };
    let top_a = support(&ba.mins.coords, &ba.maxs.coords, d);
    let bottom_b = -support(&bb.mins.coords, &bb.maxs.coords, &-d);
    let t = f64::from(top_a - bottom_b);
    t.is_finite().then_some(t.max(0.))
}

#[allow(dead_code)]
fn _removed() {}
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
    // Phase 1: per direction, coarse march (<= 5 cold probes) to bracket the
    // first clear translation. The hull cast's exit is clear without a probe
    // (annulus-aware overlap never exceeds the solid-hull one).
    let mut brackets: Vec<(f64, f64, Vector3<f32>)> = Vec::new();
    let mut best_hi = f64::INFINITY;
    for d in candidates {
        let Some(bound) = exit_distance(a, b, rel, &d) else { continue };
        let limit = bound.min(best_hi);
        let step = (limit / 5.).max(0.25);
        let mut lo = 0.;
        let mut hi = None;
        let mut t = step;
        while t < limit + step {
            if t >= bound {
                hi = Some(bound);
                break;
            }
            if depth(t, &d) <= 0.005 {
                hi = Some(t);
                break;
            }
            lo = t;
            t += step;
        }
        let Some(hi) = hi else { continue };
        best_hi = best_hi.min(hi);
        brackets.push((lo, hi, d));
    }
    // Phase 2: bisect only brackets that can still beat the best.
    brackets.sort_by(|x, y| x.1.total_cmp(&y.1));
    let mut best: Option<(f64, Vector3<f32>)> = None;
    for (mut lo, mut hi, d) in brackets {
        if best.is_some_and(|(bt, _)| lo >= bt) {
            continue;
        }
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if depth(mid, &d) <= 0.005 { hi = mid } else { lo = mid }
        }
        if best.map_or(true, |(bt, _)| hi < bt) {
            best = Some((hi, d));
        }
    }
    best
}

/// True when two penetrating witnesses of the pair oppose each other and
/// both are deeper than a single projection can remove (0.5 mm clamp): the
/// per-witness pushes then cancel. One deep row against shallow opposing
/// rows (a part pressed into one wall of a slot, s14) is left per-witness:
/// the shallow side still lets the deep side's push act.
pub fn interlocked(rows: &[(Vector3<f64>, f64)]) -> bool {
    let deep: Vec<_> = rows.iter().filter(|r| r.1 > 0.5).collect();
    deep.iter().enumerate().any(|(i, (n, _))| deep[i + 1..].iter().any(|(m, _)| n.dot(m) < 0.))
}

/// One-sided hook candidate: the deepest row (> 0.5 mm) when some other
/// penetrating row opposes it; the caller then checks with an exact query
/// whether a translation by that depth along its normal exits.
pub fn one_sided_candidate(rows: &[(Vector3<f64>, f64)]) -> Option<(Vector3<f64>, f64)> {
    let (n, d) = *rows.iter().filter(|r| r.1 > 0.5).max_by(|x, y| x.1.total_cmp(&y.1))?;
    rows.iter().any(|(m, _)| n.dot(m) < 0.).then_some((n, d))
}

/// Robot repair loop ownership: a pair D1 depenetrated this tick is left to
/// D1 (its single deepest-normal push would fight D1's pair-level exit).
/// `shared` = LEGOPHYS_D1_REPAIR_SHARED (old behaviour). Order-insensitive.
pub fn repair_defers(d1_pairs: &[(usize, usize)], a: usize, b: usize, shared: bool) -> bool {
    !shared && d1_pairs.iter().any(|&(x, y)| (x, y) == (a, b) || (y, x) == (a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::parry::query;
    use rapier3d::parry::shape::{Compound, Cuboid, SharedShape};

    #[test]
    fn d1_repair_defers_only_interlocked_pairs() {
        let pairs = [(1, 6), (3, 9)];
        assert!(repair_defers(&pairs, 1, 6, false));
        assert!(repair_defers(&pairs, 6, 1, false));
        assert!(repair_defers(&pairs, 9, 3, false));
        assert!(!repair_defers(&pairs, 1, 11, false));
        assert!(!repair_defers(&[], 1, 6, false));
        assert!(!repair_defers(&pairs, 1, 6, true));
    }

    #[test]
    fn d1_one_sided_candidate_needs_a_deep_row_and_an_opposing_row() {
        let z = Vector3::z();
        assert_eq!(one_sided_candidate(&[(z, 2.5), (-z, 0.02)]).map(|c| c.1), Some(2.5));
        assert!(one_sided_candidate(&[(z, 2.5), (z, 1.0)]).is_none());
        assert!(one_sided_candidate(&[(z, 0.4), (-z, 0.02)]).is_none());
        assert!(one_sided_candidate(&[]).is_none());
    }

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
        assert!(interlocked(&[(Vector3::z(), 1.6), (-Vector3::z(), 0.9)]));
        // A slot: one deep wall row against shallow opposing rows stays per-witness.
        assert!(!interlocked(&[(Vector3::z(), 1.6), (-Vector3::z(), 0.4)]));
        // Press-fit squeeze: opposing but shallow rows stay per-witness.
        assert!(!interlocked(&[(Vector3::x(), 0.05), (-Vector3::x(), 0.05)]));
        assert!(!interlocked(&[(Vector3::z(), 2.), (Vector3::z(), 1.)]));
    }
}
