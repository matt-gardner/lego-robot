//! Analytic cylinder-cap vs planar-face contact (catalog piles).
//!
//! parry builds cap contacts from a polygonal cylinder feature. Against a
//! face that gives a normal up to 2.3 deg off the face (17.5 deg cap, tilt
//! azimuth 36 deg: depth -3.6 um vs the true -10 um) and, at tilt azimuths
//! 135/315 deg, no cap manifold at all (only a zero-distance side-normal
//! manifold). A circle against a plane has a closed form: the deepest rim
//! point is c + R u, u the unit cap-plane direction most opposed to the face
//! normal n, depth n.p - d. When the partner feature is a single face (the
//! SAT face of a cuboid/convex hull whose interior holds the foot), the
//! manifold is replaced by the exact support and its two 15 deg rim
//! neighbours; edges, vertices, flat caps (no unique deepest point) and
//! side contacts keep parry's manifold. Off: LEGOPHYS_CAP_CONTACT_OFF.
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::query::{ContactManifold, TrackedContact};
use rapier3d::parry::shape::{PackedFeatureId, SharedShape};

/// A cap is flat on the face when 1 - |cos(tilt)| is below this (~0.26 deg).
pub(crate) const FLAT_CAP: f32 = 1e-5;

/// The pile's prediction floor for a body slower than the band (pile.rs:
/// `prediction = max(reach, 0.02)`), in mm.
const RESTING_BAND: f32 = 0.02;

// Face enumeration / interior test: the one shared helper (face_normal.rs).
fn faces(shape: &SharedShape) -> Option<Vec<(Vector3<f32>, f32, usize)>> {
    crate::face_normal::faces(shape.as_ref())
}

fn in_face(shape: &SharedShape, k: usize, q: &Point3<f32>) -> bool {
    crate::face_normal::in_face(shape.as_ref(), k, q)
}

pub(crate) struct CapHit {
    pub n: Vector3<f32>,
    pub d: f32,
    pub k: usize,
    pub points: Vec<(f32, Point3<f32>, Point3<f32>)>, // (depth, on face, on cylinder [cylinder frame])
}

/// Exact cap-vs-face contact in the face leaf's frame. `cyl_pose` maps the
/// cylinder leaf frame into the face leaf frame. None -> keep parry.
pub(crate) fn cap_face(face: &SharedShape, cyl: &SharedShape, cyl_pose: &Isometry3<f32>, band: f32) -> Option<CapHit> {
    let c = cyl.as_cylinder()?;
    let fs = faces(face)?;
    // SAT over the partner's faces: the cap's deepest rim point against each
    // face plane; the contact face is the one of least penetration.
    let mut best: Option<(f32, usize, f32)> = None; // (depth, face index in fs, cap sign)
    for (i, (n, d, _)) in fs.iter().enumerate() {
        let mut worst = f32::NEG_INFINITY;
        let mut sign = 0f32;
        for s in [-1f32, 1.] {
            let a = cyl_pose.rotation * Vector3::new(0., s, 0.);
            let ctr = cyl_pose * Point3::new(0., s * c.half_height, 0.);
            let t = n - a * n.dot(&a);
            let u = if t.norm() > 1e-9 { -t.normalize() } else { Vector3::zeros() };
            let p = ctr + u * c.radius;
            let depth = n.dot(&p.coords) - d;
            // the support of the whole cylinder against this plane is on
            // the cap facing it
            if a.dot(n) < 0. {
                worst = depth;
                sign = s;
            }
        }
        if sign == 0. {
            continue;
        }
        if best.map_or(true, |b| worst > b.0) {
            best = Some((worst, i, sign));
        }
    }
    let (_, i, s) = best?;
    let (n, d, k) = fs[i];
    let a = cyl_pose.rotation * Vector3::new(0., s, 0.);
    let cos = -a.dot(&n);
    if cos < std::f32::consts::FRAC_1_SQRT_2 || 1. - cos < FLAT_CAP {
        return None; // side contact or flat cap: parry
    }
    let ctr = cyl_pose * Point3::new(0., s * c.half_height, 0.);
    let u0 = -(n - a * n.dot(&a)).normalize();
    let w0 = a.cross(&u0);
    let mut pts = Vec::new();
    // Support plus the facing rim every 15 deg inside the swept prediction
    // band: at rest (band 20 um) that is the support and its 15 deg
    // neighbours only; a fast-rolling cap (s1003: support migrating >15
    // deg per tick) gets the rim it can reach this step.
    let mut angs = vec![0f32];
    for k in 1..12 {
        let a = k as f32 * 15f32.to_radians();
        angs.push(a);
        angs.push(-a);
    }
    angs.push(std::f32::consts::PI);
    for (j, ang) in angs.into_iter().enumerate() {
        let u = u0 * ang.cos() + w0 * ang.sin();
        let p = ctr + u * c.radius;
        let depth = n.dot(&p.coords) - d;
        if j > 0 && depth > band {
            continue;
        }
        let foot = p - n * depth;
        if !in_face(face, k, &foot) {
            if j == 0 {
                return None; // deepest point over an edge/vertex: parry
            }
            continue;
        }
        pts.push((depth, foot, cyl_pose.inverse_transform_point(&p)));
    }
    Some(CapHit { n, d, k, points: pts })
}

/// (ii') Predicted-support witness (extends S1's end-of-step rotation
/// prediction, spin_predict::predict, to slow rotation on a curved rim):
/// the rim point that is deepest at the rotation-predicted end-of-step pose,
/// as an ordinary bias-0 row at its CURRENT gap. On a tilted cap whose tilt
/// azimuth turns, the current support's material row cannot stop the new
/// support sinking by R sin a (1 - cos dphi); a row at the new support's
/// material point does, without demanding any separation (non-working).
/// None when the predicted support is the current one (no rotation) or the
/// predicted contact is not a cap-on-face-interior case.
pub(crate) fn predicted_support(
    face: &SharedShape,
    cyl: &SharedShape,
    cyl_pose: &Isometry3<f32>,
    cyl_next: &Isometry3<f32>,
    band: f32,
) -> Option<(f32, Point3<f32>, Point3<f32>)> {
    let next = cap_face(face, cyl, cyl_next, band)?;
    let &(_, _, q) = next.points.first()?; // support at the predicted pose (cylinder frame)
    let now = cap_face(face, cyl, cyl_pose, band)?;
    if (now.n - next.n).norm() > 1e-6 {
        return None; // contact face changes: S1 / parry territory
    }
    if now.points.first().is_some_and(|p| (p.2 - q).norm_squared() < 1e-10) {
        return None;
    }
    let n = now.n;
    let fs = faces(face)?;
    let (_, d, _) = *fs.iter().find(|f| (f.0 - n).norm() < 1e-6)?;
    let p = cyl_pose * q;
    let gap = n.dot(&p.coords) - d;
    if gap > band {
        return None;
    }
    Some((gap, p - n * gap, q))
}

/// Flat cap on a cuboid / hull (s1280: 3009pt5 stud cap flat on a hull face). `cap_face`
/// leaves a flat cap (1 - cos < FLAT_CAP) to parry, whose cylinder-vs-polytope manifold is
/// ONE witness that jumped across the rim each tick. When the manifold normal is that flat
/// (the same FLAT_CAP), rebuild it from the exact flat patch (flat_patch.rs) of the cap disc
/// if that gives more support. Off: LEGOPHYS_NO_FLAT_CAP_PATCH.
fn flat_cap_patch<D: Copy + Default>(
    l1: &SharedShape,
    l2: &SharedShape,
    c2: bool,
    pos12: &Isometry3<f32>,
    band: f32,
    m: &mut ContactManifold<(), D>,
    prev: &[(u32, u32, Point3<f32>, D)],
) -> bool {
    let (cyl, other) = if c2 { (l2, l1) } else { (l1, l2) };
    let Some(c) = cyl.as_cylinder() else { return false };
    if other.as_cuboid().is_none() && other.as_convex_polyhedron().is_none() {
        return false;
    }
    // Outward normal of the cylinder toward the partner, cylinder frame.
    let nc = if c2 { m.local_n2 } else { m.local_n1 };
    if !(nc.iter().all(|x| x.is_finite()) && 1. - nc.y.abs() < FLAT_CAP) {
        return false;
    }
    let s = nc.y.signum() as f64;
    let (r, h) = (c.radius as f64, c.half_height as f64);
    let tol = 1e-7 * (1. + r);
    let inside = |p: &crate::flat_patch::D| p.x * p.x + p.z * p.z <= (r + tol) * (r + tol);
    let crossings = |p0: &crate::flat_patch::D, dp: &crate::flat_patch::D| {
        let (aa, bb, cc) = (dp.x * dp.x + dp.z * dp.z, 2. * (p0.x * dp.x + p0.z * dp.z), p0.x * p0.x + p0.z * p0.z - r * r);
        let disc = bb * bb - 4. * aa * cc;
        if aa > 0. && disc >= 0. { vec![(-bb - disc.sqrt()) / (2. * aa), (-bb + disc.sqrt()) / (2. * aa)] } else { Vec::new() }
    };
    let points = (0..64)
        .map(|k| {
            let th = k as f64 * std::f64::consts::TAU / 64.;
            crate::flat_patch::D::new(r * th.cos(), s * h, r * th.sin())
        })
        .collect();
    let region = crate::flat_patch::Region { f: crate::flat_patch::D::new(0., s, 0.), off: h, points, inside: &inside, crossings: &crossings };
    // pose: partner frame -> cylinder frame
    let pose = if c2 { pos12.inverse() } else { *pos12 };
    let Some(pts) = crate::flat_patch::patch(&region, other.as_ref(), &pose, band) else { return false };
    // parry's cap feature is an inscribed SQUARE of the rim (face_clip.rs), so its clipped manifold is not the
    // cap's contact: where a partner edge crosses the cap (s1536: 3008p06 stud cap overhanging a 3009 wall edge,
    // tilt 0.94 deg) the square truncated the 2.63 mm edge-on-cap segment to 0.97 mm and the part had no moment
    // arm along it (LP infeasible, 0.061 rad rotation). The exact patch replaces it whenever it exists. The old
    // rule kept parry's manifold when it had as many points: LEGOPHYS_FLAT_CAP_PATCH_COUNT_GATE=1.
    if crate::env_on("LEGOPHYS_FLAT_CAP_PATCH_COUNT_GATE") && pts.len() <= m.points.len() {
        return false;
    }
    let f = Vector3::new(0., s as f32, 0.);
    let mut out = Vec::with_capacity(pts.len());
    for (gap, p, x) in pts {
        let (pc, xc) = (Point3::from(p.cast::<f32>()), Point3::from(x.cast::<f32>()));
        // leaf frames: cylinder points as is; partner points back to the partner frame
        let (p1, p2) = if c2 { (pos12 * xc, pc) } else { (pc, pos12.inverse_transform_point(&xc)) };
        let mut t = TrackedContact::new(p1, p2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, gap as f32);
        t.data = prev.iter().filter(|q| q.0 == m.subshape1 && q.1 == m.subshape2)
            .map(|q| ((q.2 - p1).norm_squared(), q.3)).filter(|q| q.0 < 0.09)
            .min_by(|a, b| a.0.total_cmp(&b.0)).map(|q| q.1).unwrap_or_default();
        out.push(t);
    }
    if c2 {
        m.local_n2 = f;
        m.local_n1 = pos12 * -f;
    } else {
        m.local_n1 = f;
        m.local_n2 = pos12.inverse_transform_vector(&-f);
    }
    m.points = out;
    true
}

/// Replace cap-on-face manifolds by the analytic contact. Returns true when
/// any manifold was replaced.
pub(crate) fn apply<D: Copy + Default>(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    band: f32,
    manifolds: &mut Vec<ContactManifold<(), D>>,
    prev: &[(u32, u32, Point3<f32>, D)],
    annular: impl Fn(u32, u32) -> bool,
    next_relative: Option<Isometry3<f32>>,
) {
    if crate::env_on("LEGOPHYS_CAP_CONTACT_OFF") {
        return;
    }
    let mut extra = Vec::new();
    for m in manifolds.iter_mut() {
        let Some(l1) = crate::collision::leaf(first, m.subshape1) else { continue };
        let Some(l2) = crate::collision::leaf(second, m.subshape2) else { continue };
        let (c1, c2) = (l1.as_cylinder().is_some(), l2.as_cylinder().is_some());
        if c1 == c2 || annular(m.subshape1, m.subshape2) {
            continue;
        }
        let pos12 = m.subshape_pos1.unwrap_or_default().inverse() * relative * m.subshape_pos2.unwrap_or_default();
        let hit = if c2 { cap_face(l1, l2, &pos12, band) } else { cap_face(l2, l1, &pos12.inverse(), band) };
        let Some(mut hit) = hit else {
            if !crate::env_on("LEGOPHYS_NO_FLAT_CAP_PATCH") {
                flat_cap_patch(l1, l2, c2, &pos12, band, m, prev);
            }
            continue;
        };
        // Per-point reach: a rim sample beyond the support is a speculative
        // row only if ITS gap can close this step. The pair band is the
        // whole-body sweep (40-400 um in a settling pile), which put the whole
        // rim of a near-flat resting cap in band (24 rows; gen30 +48% row
        // updates). Reach of a sample = its gap now minus its gap at the
        // predicted end-of-step pose, floored at the pile's resting band.
        // Off: LEGOPHYS_CAP_BAND_SWEEP.
        if let Some(next_rel) = next_relative.filter(|_| !crate::env_on("LEGOPHYS_CAP_BAND_SWEEP")) {
            let next12 = m.subshape_pos1.unwrap_or_default().inverse() * next_rel * m.subshape_pos2.unwrap_or_default();
            let cyl_next = if c2 { next12 } else { next12.inverse() };
            let (n, d) = (hit.n, hit.d);
            let mut first = true;
            hit.points.retain(|&(depth, _, q)| {
                if std::mem::take(&mut first) {
                    return true; // the support
                }
                let closing = depth - (n.dot(&(cyl_next * q).coords) - d);
                depth <= closing.max(RESTING_BAND)
            });
        }
        // parry witnesses that are not on this face's interior (an edge the
        // cap also rests across, the cap's other features) are kept in
        // their own manifold with parry's closest-feature normal.
        if !crate::env_on("LEGOPHYS_DIAG_CAP_REPLACE_ALL") {
            let mut keep = m.clone();
            let partner = if c2 { l1 } else { l2 };
            keep.points.retain(|p| {
                let on_face = if c2 { p.local_p1 } else { p.local_p2 };
                !((hit.n.dot(&on_face.coords) - hit.d).abs() < 1e-3 && in_face(partner, hit.k, &on_face))
            });
            if !keep.points.is_empty() {
                extra.push(keep);
            }
        }
        let mut pts = Vec::new();
        for (depth, foot, on_cyl) in hit.points {
            let (p1, p2) = if c2 { (foot, on_cyl) } else { (on_cyl, foot) };
            let mut t = TrackedContact::new(p1, p2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, depth);
            t.data = prev.iter().filter(|p| p.0 == m.subshape1 && p.1 == m.subshape2)
                .map(|p| ((p.2 - p1).norm_squared(), p.3)).filter(|p| p.0 < 0.09)
                .min_by(|a, b| a.0.total_cmp(&b.0)).map(|p| p.1).unwrap_or_default();
            pts.push(t);
        }
        if c2 {
            m.local_n1 = hit.n;
            m.local_n2 = pos12.inverse_transform_vector(&-hit.n);
        } else {
            m.local_n2 = hit.n;
            m.local_n1 = pos12 * -hit.n;
        }
        if let Some(next_rel) = next_relative.filter(|_| !crate::env_on("LEGOPHYS_NO_PREDICTED_SUPPORT")) {
            let next12 = m.subshape_pos1.unwrap_or_default().inverse() * next_rel * m.subshape_pos2.unwrap_or_default();
            let ps = if c2 { predicted_support(l1, l2, &pos12, &next12, band) } else { predicted_support(l2, l1, &pos12.inverse(), &next12.inverse(), band) };
            if let Some((depth, foot, on_cyl)) = ps {
                let (p1, p2) = if c2 { (foot, on_cyl) } else { (on_cyl, foot) };
                if !pts.iter().any(|t| (t.local_p1 - p1).norm_squared() < 1e-4) {
                    let mut t = TrackedContact::new(p1, p2, PackedFeatureId::UNKNOWN, PackedFeatureId::UNKNOWN, depth);
                    t.data = prev.iter().filter(|p| p.0 == m.subshape1 && p.1 == m.subshape2)
                        .map(|p| ((p.2 - p1).norm_squared(), p.3)).filter(|p| p.0 < 0.09)
                        .min_by(|a, b| a.0.total_cmp(&b.0)).map(|p| p.1).unwrap_or_default();
                    pts.push(t);
                }
            }
        }
        m.points = pts;
    }
    manifolds.extend(extra);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};

    fn run(slab: &SharedShape, rel: &Isometry3<f32>) -> Vec<ContactManifold<(), ()>> {
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
        DefaultQueryDispatcher.contact_manifolds(rel, &**slab, &*cyl, 0.05, &mut ms, &mut None).unwrap();
        apply(slab, &cyl, rel, 0.05, &mut ms, &[], |_, _| false, None);
        ms
    }

    /// s1536: a stud cap overhanging a wall's top edge, tilted 0.94 deg so the overhang side is low (plus
    /// 0.08 deg along the edge): the contact is the edge segment under the cap (a 2.6 mm chord, gap 0-4 um
    /// along it). parry's inscribed-square cap truncated it to 0.97 mm (a 0-area, short lever); the touching
    /// rows must span >= 90% of the exact touching chord.
    #[test]
    fn edge_under_a_tilted_cap_keeps_the_whole_touching_segment() {
        let slab = SharedShape::cuboid(24., 0.8, 4.8);
        let r = 2.4f32;
        let (cx, cz) = (-17.1f32, 4.8 - 2.006);
        // tip the +z side down (rotation about x by -0.94 deg) and the -x side down by 0.08 deg
        let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::x_axis(), (0.94f32).to_radians())
            * rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::z_axis(), (-0.08f32).to_radians());
        let place = |y: f32| Isometry3::from_parts(Vector3::new(cx, y, cz).into(), rot);
        // exact edge-under-cap geometry: points (x, 0.8, 4.8) inside the cap disc; gap along the cap normal
        let chord = |iso: &Isometry3<f32>| -> Vec<(f32, f32)> {
            (0..=4000).filter_map(|k| {
                let x = cx - 3. + 6. * k as f32 / 4000.;
                let q = iso.inverse_transform_point(&Point3::new(x, 0.8, 4.8));
                ((q.x * q.x + q.z * q.z).sqrt() <= r).then(|| (x, -(q.y + 0.85)))
            }).collect()
        };
        // lower the cap until its deepest edge point is 1.4 um above the face edge
        let y0 = 0.8 + 0.85;
        let probe = chord(&place(y0));
        let lowest = probe.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
        let rel = place(y0 - lowest + 0.0014);
        let exact = chord(&rel);
        let gmin = exact.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
        let touching: Vec<f32> = exact.iter().filter(|p| p.1 <= gmin + 0.005).map(|p| p.0).collect();
        let true_span = touching.iter().cloned().fold(f32::MIN, f32::max) - touching.iter().cloned().fold(f32::MAX, f32::min);
        assert!(true_span > 2.0, "fixture: touching chord {true_span} mm");
        // pair bands: a near-rest pair (0.05 mm) and a settling pile's whole-body sweep (0.3 mm), which admits
        // the cap rim tens of um away (s1536: the spread-only reduction kept those instead of the segment end)
        for band in [0.05f32, 0.3] {
            let cyl = SharedShape::cylinder(0.85, 2.4);
            let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
            DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cyl, band, &mut ms, &mut None).unwrap();
            apply(&slab, &cyl, &rel, band, &mut ms, &[], |_, _| false, None);
            let rows: Vec<_> = ms.iter().flat_map(|m| m.points.iter()).filter(|p| p.dist <= gmin + 0.005 + 1e-4).collect();
            let xs: Vec<f32> = rows.iter().map(|p| p.local_p1.x).collect();
            let span = xs.iter().cloned().fold(f32::MIN, f32::max) - xs.iter().cloned().fold(f32::MAX, f32::min);
            assert!(span >= 0.9 * true_span,
                "band {band}: touching rows span {span} mm of the exact {true_span} mm segment ({} rows)", rows.len());
        }
    }

    #[test]
    fn flat_cap_on_a_hull_face_gets_a_patch() {
        // s1280: a stud cap flat on a hull face; parry gives one rim witness that jumps each tick.
        let mut v = Vec::new();
        for y in [-5f32, 5.] { for i in 0..12 { let a = i as f32 / 12. * std::f32::consts::TAU; v.push(Point3::new(30. * a.cos(), y, 30. * a.sin())); } }
        let slab = SharedShape::convex_hull(&v).unwrap();
        for tilt in [0f32, 1e-4, -1e-4] {
            let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::x_axis(), tilt);
            let rel = Isometry3::from_parts(Vector3::new(1.3, 5. + 0.85 - 0.01, -2.).into(), rot);
            let ms = run(&slab, &rel);
            let p: Vec<_> = ms.iter().flat_map(|m| m.points.iter()).filter(|p| p.dist < 0.).collect();
            assert!(p.len() >= 3, "tilt {tilt}: rows {}", p.len());
            for c in &p { assert!((c.dist + 0.01).abs() < 1e-3, "tilt {tilt}: depth {}", c.dist); }
            let xs: Vec<f32> = p.iter().map(|c| c.local_p2.x).collect();
            let span = xs.iter().cloned().fold(f32::MIN, f32::max) - xs.iter().cloned().fold(f32::MAX, f32::min);
            assert!(span > 4.0, "tilt {tilt}: span {span} (cap diameter 4.8)");
        }
    }

    #[test]
    fn tilted_cap_on_face_is_exact_at_every_azimuth() {
        let slab = SharedShape::cuboid(50., 5., 50.);
        let tilt = 17.5f32.to_radians();
        let low = 0.85 * tilt.cos() + 2.4 * tilt.sin();
        for deg in (0..360).step_by(3) {
            let az = (deg as f32).to_radians();
            let rot = rapier3d::na::UnitQuaternion::from_axis_angle(
                &rapier3d::na::Unit::new_normalize(Vector3::new(az.cos(), 0., az.sin())), tilt);
            let rel = Isometry3::from_parts(Vector3::new(0., 5. + low - 0.010, 0.).into(), rot);
            let ms = run(&slab, &rel);
            let caps: Vec<_> = ms.iter().filter(|m| m.points.iter().any(|p| p.dist < -0.001)).collect();
            assert!(!caps.is_empty(), "az {deg}: no cap manifold");
            for m in &caps {
                let ang = m.local_n1.normalize().dot(&Vector3::y()).clamp(-1., 1.).acos().to_degrees();
                assert!(ang < 0.01, "az {deg}: normal {ang} deg off");
            }
            let deepest = ms.iter().flat_map(|m| m.points.iter()).map(|p| p.dist).fold(f32::INFINITY, f32::min);
            assert!((deepest + 0.010).abs() < 2e-4, "az {deg}: deepest {deepest}");
            for m in &caps {
                for p in &m.points {
                    let q = rel * p.local_p2;
                    assert!((q.y - 5. - p.dist).abs() < 2e-4, "az {deg}: witness {} vs {}", q.y - 5., p.dist);
                }
            }
        }
    }

    /// gen30 row multiplication: a near-flat resting cap in a wide pair band
    /// (whole-body sweep 0.3 mm) must not emit its whole rim; a rim sample is
    /// kept only if its own gap can close this step. A cap whose predicted
    /// pose sinks the far rim still gets it.
    #[test]
    fn resting_near_flat_cap_keeps_only_reachable_rim() {
        let slab = SharedShape::cuboid(50., 5., 50.);
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let tilt = 0.5f32.to_radians();
        let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::x_axis(), tilt);
        let low = 0.85 * tilt.cos() + 2.4 * tilt.sin();
        let rel = Isometry3::from_parts(Vector3::new(0., 5. + low - 0.005, 0.).into(), rot);
        let count = |next: Option<Isometry3<f32>>| {
            let mut ms: Vec<ContactManifold<(), ()>> = Vec::new();
            DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cyl, 0.3, &mut ms, &mut None).unwrap();
            apply(&slab, &cyl, &rel, 0.3, &mut ms, &[], |_, _| false, next);
            (ms.iter().map(|m| m.points.len()).sum::<usize>(), ms.iter().flat_map(|m| m.points.iter()).map(|p| p.dist).fold(f32::MIN, f32::max))
        };
        let (sweep, _) = count(None); // no prediction: band-only behaviour
        let (rest, worst) = count(Some(rel));
        assert!(sweep >= 20, "fixture: whole rim in a 0.3 mm band, got {sweep}");
        assert!(rest < sweep && worst <= RESTING_BAND + 1e-6, "resting cap: rows only within the resting band, got {rest} rows, worst gap {worst}");
        // Levelling toward flat this step: the far rim can close, keep it.
        let level = Isometry3::from_parts(Vector3::new(0., 5. + 0.85 - 0.005, 0.).into(), Default::default());
        assert!(count(Some(level)).0 > rest, "a levelling cap keeps the rim it reaches");
    }

    #[test]
    fn cap_over_box_edge_keeps_parry_normal_and_exact_segment() {
        let slab = SharedShape::cuboid(2., 5., 50.);
        let tilt = 17.5f32.to_radians();
        let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -tilt);
        let rel = Isometry3::from_parts(Vector3::new(2.6, 5. - 0.01 - 0.6 * tilt.sin() + 0.85 * tilt.cos(), 0.).into(), rot);
        let cyl = SharedShape::cylinder(0.85, 2.4);
        let mut before: Vec<ContactManifold<(), ()>> = Vec::new();
        DefaultQueryDispatcher.contact_manifolds(&rel, &*slab, &*cyl, 0.05, &mut before, &mut None).unwrap();
        let after = run(&slab, &rel);
        assert_eq!(before.len(), after.len());
        assert!(before.iter().any(|m| m.points.iter().any(|p| p.dist < 0.)), "fixture must touch");
        // The box edge across a tilted cap: parry's (edge) normal is kept. Its points came from the cap's
        // inscribed square, truncating the edge-under-cap chord (z +-2.014 of the exact +-2.369); the exact
        // patch (flat_patch, along the same normal) keeps the whole chord.
        let span = |ms: &[ContactManifold<(), ()>]| {
            let deep = ms.iter().flat_map(|m| m.points.iter()).map(|p| p.dist).fold(f32::INFINITY, f32::min);
            let zs: Vec<f32> = ms.iter().flat_map(|m| m.points.iter()).filter(|p| p.dist <= deep + 0.005).map(|p| p.local_p1.z).collect();
            zs.iter().cloned().fold(f32::MIN, f32::max) - zs.iter().cloned().fold(f32::MAX, f32::min)
        };
        for (b, a) in before.iter().zip(&after) {
            assert!((b.local_n1 - a.local_n1).norm() < 1e-6, "normal changed");
        }
        // exact chord of the edge x = 2 under the tilted cap disc (radius 2.4)
        let q = rel.inverse_transform_point(&Point3::new(2., 5., 0.));
        let chord = 2. * (2.4f32 * 2.4 - q.x * q.x).sqrt();
        assert!(span(&after) >= 0.99 * chord && span(&after) >= span(&before),
            "edge segment {} mm vs exact chord {chord} mm (parry {})", span(&after), span(&before));
    }
}
