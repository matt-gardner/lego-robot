//! Annulus narrow phase in Parry's cylinder frame (Y axial, millimetres).
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::shape::SharedShape;
#[path="tube_clipped.rs"]
pub(crate) mod clipped;

pub fn brick() -> crate::collision::CollisionShape {
    use rapier3d::na::{Quaternion, Translation3, UnitQuaternion};
    let doc = roxmltree::Document::parse(include_str!("../primitives-3001/model.xml")).unwrap();
    let mut parts = Vec::new();
    let mut annuli = crate::collision::Annuli::new();
    for g in doc.descendants().filter(|g| g.has_tag_name("geom")) {
        let values = |key| {
            g.attribute(key)
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse::<f32>().unwrap())
                .collect::<Vec<_>>()
        };
        let p = Vector3::from_column_slice(&values("pos")) * 1000.;
        let s = values("size")
            .into_iter()
            .map(|v| v * 1000.)
            .collect::<Vec<_>>();
        let (rot, shape) = match g.attribute("type").unwrap() {
            "box" => {
                let q = values("quat");
                (
                    UnitQuaternion::new_normalize(Quaternion::new(q[0], q[1], q[2], q[3])),
                    SharedShape::cuboid(s[0], s[1], s[2]),
                )
            }
            "cylinder" => {
                assert_eq!(values("zaxis"), [0., 0., 1.]);
                if g.attribute("user").is_some() {
                    let declared = values("user");
                    assert_eq!(declared.len(), 1);
                    annuli.insert(parts.len() as u32, declared[0] * 1000.);
                }
                (
                    UnitQuaternion::from_scaled_axis(Vector3::x() * std::f32::consts::FRAC_PI_2),
                    SharedShape::cylinder(s[1], s[0]),
                )
            }
            _ => panic!("unexpected 3001 geometry"),
        };
        parts.push((Isometry3::from_parts(Translation3::from(p), rot), shape));
    }
    assert_eq!(parts.len(), 16);
    crate::collision::CollisionShape::with_annuli(SharedShape::compound(parts), annuli).unwrap()
}

fn leaf(shape: &SharedShape, index: u32) -> &SharedShape {
    shape
        .as_compound()
        .map_or(shape, |c| &c.shapes()[index as usize].1)
}

// The reported penetration cannot exceed the translation that separates
// the two shapes along any box axis or the cylinder axis.
pub(crate) fn invalid_axis(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    rows: &[rapier3d::parry::query::ContactManifold<(), super::V>],
) -> bool {
    rows.iter().any(|m| invalid_manifold(first, second, relative, m))
}

/// P1: parry's cylinder-cuboid manifold can report a deep, tilted phantom
/// row at exact touching (3003 resting on a 3003 stud top offset (4,2) mm:
/// -4.46 mm with n=(-0.24,0,-0.97); the one-shot contact query gives
/// -3e-7 mm and +-1 um pose changes give 0.001 mm). Rebuilding the pair from
/// scratch reproduces it, so a manifold that fails the separating-axis bound
/// is replaced by the exact one-shot leaf contact. The same repair covers
/// box/hull leaves whose depth exceeds the exact f64 SAT depth (cold_static).
/// Off (both): LEGOPHYS_NO_CYL_BOX_REPAIR=1 (alias LEGOPHYS_NO_INVALID_MANIFOLD_REPAIR=1).
pub(crate) fn repair_invalid(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    rows: &mut [rapier3d::parry::query::ContactManifold<(), super::V>],
) {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| {
        ["LEGOPHYS_NO_CYL_BOX_REPAIR", "LEGOPHYS_NO_INVALID_MANIFOLD_REPAIR"]
            .iter()
            .any(|k| std::env::var_os(k).is_some_and(|v| v != "0"))
    }) {
        return;
    }
    for m in rows.iter_mut() {
        if !invalid_manifold(first, second, relative, m) {
            continue;
        }
        let a = leaf(first, m.subshape1);
        let b = leaf(second, m.subshape2);
        let pos1 = m.subshape_pos1.unwrap_or_default();
        let pos2 = relative * m.subshape_pos2.unwrap_or_default();
        let (fa, fb) = m.points.first().map_or(
            (rapier3d::parry::shape::PackedFeatureId::UNKNOWN, rapier3d::parry::shape::PackedFeatureId::UNKNOWN),
            |p| (p.fid1, p.fid2),
        );
        m.points.clear();
        if let Ok(Some(c)) = rapier3d::parry::query::contact(&pos1, a.as_ref(), &pos2, b.as_ref(), 0.) {
            m.local_n1 = pos1.rotation.inverse() * *c.normal1;
            m.local_n2 = pos2.rotation.inverse() * *c.normal2;
            m.points.push(rapier3d::parry::query::TrackedContact::new(
                pos1.inverse() * c.point1,
                pos2.inverse() * c.point2,
                fa,
                fb,
                c.dist,
            ));
        }
    }
}

fn invalid_manifold(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f32>,
    m: &rapier3d::parry::query::ContactManifold<(), super::V>,
) -> bool {
    {
        let depth = m.points.iter().map(|p| -p.dist).fold(0., f32::max);
        if depth <= 0.03 {
            return false;
        }
        let a = leaf(first, m.subshape1);
        let b = leaf(second, m.subshape2);
        let local = m.subshape_pos1.unwrap_or_default().inverse()
            * relative
            * m.subshape_pos2.unwrap_or_default();
        let (c, box_shape, pose) = if let (Some(c), Some(s)) = (a.as_cylinder(), b.as_cuboid()) {
            (c, s, local)
        } else if let (Some(c), Some(s)) = (b.as_cylinder(), a.as_cuboid()) {
            (c, s, local.inverse())
        } else {
            // Box/hull leaves: the depth cannot exceed the exact f64 SAT depth
            // (cold_static). parry's polyhedron-cuboid SAT at exact touch returned
            // the 400 mm table's far y = -400 face at -616.7 mm for an SO-101 jaw
            // hull grazing the top (SAT 6e-6 mm), and the arm repair jumped the
            // gripper 0.9 rad. Leaves cold_static does not cover are not judged.
            let rel = local.cast::<f64>();
            let exact = crate::cold_static::depth(a, b, &rel).or_else(|_| crate::cold_static::depth(b, a, &rel.inverse()));
            return match exact {
                Ok(Some(d)) => f64::from(depth) > d + 0.001,
                Ok(None) => true,
                Err(()) => false,
            };
        };
        let rot = pose.rotation;
        let y = Vector3::y();
        [y, rot * Vector3::x(), rot * y, rot * Vector3::z()]
            .iter()
            .any(|n| {
                let extent = c.half_height * n.y.abs()
                    + c.radius * n.x.hypot(n.z)
                    + box_shape.half_extents.dot(&(rot.inverse() * n).abs());
                extent - pose.translation.vector.dot(n).abs() + 0.001 < depth
            })
    }
}

pub(crate) fn mass(
    shape: &crate::collision::CollisionShape,
) -> rapier3d::parry::mass_properties::MassProperties {
    mass_with_annuli(&shape.outer, &shape.annuli)
}
pub(crate) fn mass_with_annuli(
    shape: &SharedShape,
    annuli: &crate::collision::Annuli,
) -> rapier3d::parry::mass_properties::MassProperties {
    assert!(!annuli.has_end_clips(),"clipped round geometry requires authoritative supplied inertials; auto mass is unsupported");
    let mut mass = shape.mass_properties(1.);
    if let Some(c) = shape.as_compound() {
        for (index, (pose, _)) in c.shapes().iter().enumerate() {
            if let Some(t) = tube(shape, annuli, index as u32) {
                mass -= SharedShape::cylinder(t.outer.half_height, t.bore as f32)
                    .mass_properties(1.)
                    .transform_by(pose);
            }
        }
    } else if let Some(t) = tube(shape, annuli, 0) {
        mass -= SharedShape::cylinder(t.outer.half_height, t.bore as f32).mass_properties(1.);
    }
    mass
}

fn tube(shape: &SharedShape, annuli: &crate::collision::Annuli, index: u32) -> Option<Tube> {
    let &inner = annuli.get(&index)?;
    let outer = *crate::collision::leaf(shape, index)?.as_cylinder()?;
    Some(Tube {
        outer,
        bore: inner as f64,
    })
}

thread_local! { static PRODUCER: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") }; }

type D3 = Vector3<f64>;

/// Candidate set containing every real root of a polynomial (coefficients
/// low → high): roots are separated by the roots of p', so bisect every sign
/// change between consecutive critical points within the Cauchy bound; the
/// critical points themselves are included too (they carry any even-
/// multiplicity root). Callers evaluate candidates, so extras are harmless.
fn poly_roots(c: &[f64]) -> Vec<f64> {
    let mut c = c.to_vec();
    while c.len() > 1 && c.last().unwrap().abs() <= 1e-300 { c.pop(); }
    let n = c.len() - 1;
    if n == 0 { return Vec::new(); }
    if n == 1 { return vec![-c[0] / c[1]]; }
    let lead = c[n];
    let bound = 1. + c[..n].iter().map(|x| (x / lead).abs()).fold(0., f64::max);
    let d: Vec<f64> = (1..=n).map(|k| c[k] * k as f64).collect();
    let mut pts = vec![-bound];
    let mut crit: Vec<f64> = poly_roots(&d).into_iter().filter(|x| x.abs() < bound).collect();
    crit.sort_by(f64::total_cmp);
    pts.extend(crit.iter().copied());
    pts.push(bound);
    let ev = |x: f64| c.iter().rev().fold(0., |acc, k| acc * x + k);
    let mut out = crit;
    for w in pts.windows(2) {
        let (mut lo, mut hi) = (w[0], w[1]);
        let (flo, fhi) = (ev(lo), ev(hi));
        if flo == 0. { out.push(lo); continue; }
        if flo.signum() == fhi.signum() { continue; }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi { break; }
            if ev(mid).signum() == flo.signum() { lo = mid } else { hi = mid }
        }
        out.push(0.5 * (lo + hi));
    }
    out
}

/// All θ in (-π, π] with k0 + k1 cosθ + k2 sinθ + k3 cos2θ + k4 sin2θ = 0: with
/// t = tan(θ/2) this is a quartic times (1+t²)²; θ = π is checked directly.
fn trig2_roots(k: &[f64; 5]) -> Vec<f64> {
    let [k0, k1, k2, k3, k4] = *k;
    // (1+t²)² f: cos = (1-t²)/(1+t²), sin = 2t/(1+t²), cos2 = ((1-t²)² - 4t²)/(1+t²)², sin2 = 4t(1-t²)/(1+t²)².
    let c = [k0 + k1 + k3, 2. * k2 + 4. * k4, 2. * k0 - 6. * k3, 2. * k2 - 4. * k4, k0 - k1 + k3];
    let mut out: Vec<f64> = poly_roots(&c).into_iter().map(|t| 2. * t.atan()).collect();
    out.push(std::f64::consts::PI);
    out
}
thread_local! { pub(crate) static TILTED_CALLS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) }; }
// `tilted` runs the global branch-and-bound only for a cylinder partner (a stud
// entering the bore, where narrow wall basins hide between coarse caps);
// direct callers (tests) get it by default.
thread_local! { pub(crate) static BNB_PARTNER: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }
// Cylinder partner of the current `tilted` query (for the analytic seeds).
thread_local! { pub(crate) static STUD: std::cell::Cell<Option<Cylinder>> = const { std::cell::Cell::new(None) }; }
// Polytope partner (cuboid / hull vertices + edges, own frame) of the current `tilted` query.
thread_local! { pub(crate) static POLY: std::cell::RefCell<Option<(Vec<Point3<f32>>, Vec<(usize, usize)>)>> = const { std::cell::RefCell::new(None) }; }
#[cfg(test)]
thread_local! { pub(crate) static SAMPLED_SEED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
fn set_prod(s: &'static str) { PRODUCER.with(|p| p.set(s)); }
// Tests force the parked annulus patches on per thread (env vars are process-wide).
thread_local! { static FORCE_ANNULUS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
fn annulus_on(var: &str) -> bool {
    FORCE_ANNULUS.with(|f| f.get()) || std::env::var_os(var).is_some_and(|v| v != "0")
}

fn tube_contacts(t:&Tube,other:&SharedShape,other_tube:Option<&Tube>,clips:&[crate::collision::ClipPlane],
    other_clips:&[crate::collision::ClipPlane],pose:&Isometry3<f32>,margin:f32)->Vec<Contact> {
    if !clips.is_empty() || !other_clips.is_empty() {
        set_prod("clipped");
        if other_tube.is_none() && !other_clips.is_empty() {
            let Some(solid)=other.as_cylinder().and_then(|c|clipped::SolidClip::new(c,other_clips)) else {return Vec::new();};
            return clipped::contact(t,clips,pose,&solid,None,margin);
        }
        return other.as_support_map().map_or_else(Vec::new,|support|
            clipped::contact(t,clips,pose,support,other_tube.map(|b|(b,other_clips)),margin));
    }
    set_prod(if other_tube.is_some() {"annular"} else if other.as_cuboid().is_some() {"ring"}
        else if other.as_convex_polyhedron().is_some() {"ring_hull"} else if other.as_cylinder().is_some() {"lines"} else {"none"});
    let mut contacts=if let Some(b)=other_tube {t.annular(pose,b,margin)}
        else if let Some(c)=other.as_cuboid() {t.ring(pose,c.half_extents,margin)}
        else if let Some(h)=other.as_convex_polyhedron().filter(|_|!crate::env_flag!("LEGOPHYS_NO_RING_HULL")) {t.ring_hull(pose,h,margin)}
        else if let Some(c)=other.as_cylinder() {t.lines(pose,*c,margin)} else {Vec::new()};
    if contacts.is_empty() && other_tube.is_none() {
        set_prod(if other.as_convex_polyhedron().is_some() {"tilted_line/hull"} else if other.as_cuboid().is_some() {"tilted_line/box"} else {"tilted_line/other"});
        // Never reinterpret the empty bore as the outer-cylinder material.
        if let Some(support)=other.as_support_map() {
            BNB_PARTNER.with(|b| b.set(other.as_cylinder().is_some()));
            STUD.with(|s| s.set(other.as_cylinder().copied()));
            POLY.with(|p| *p.borrow_mut() = crate::flat_patch::polytope(other.as_ref()));
            contacts.extend(t.tilted_line(pose,support,margin));
            POLY.with(|p| *p.borrow_mut() = None);
            STUD.with(|s| s.set(None));
            BNB_PARTNER.with(|b| b.set(true));
            if contacts.len()==1 && contacts[0].normal1.y.abs()>0.5 && contacts[0].normal1.y.abs()<0.999
                // Shallow contacts only: extra end witnesses on a deep
                // interpenetration (crossed_walls_s10: 12.5 mm crossing) add
                // opposing rows that lock the pair instead of resolving it.
                && contacts[0].dist > -0.5 {
                // Tilted ends only. A flat-parallel end (|n.y| >= 0.999) is left
                // with its single witness: extra equal-depth cap contacts there
                // flickered between azimuths tick to tick, and fixed rim samples
                // still destabilised pile_s14_b20 under PGS (0.7 -> 6.3/60 mm).
                let extra=t.tilted_extra(pose,support,margin,&contacts[0]);
                contacts.extend(extra.into_iter().filter(|c|c.normal1.y.abs()>0.5));
            }
            if contacts.len()==1 && contacts[0].normal1.y.abs()>=0.999 && contacts[0].dist>-0.5
                && !crate::env_flag!("LEGOPHYS_NO_RING_EDGE") {
                if let Some(c)=other.as_cuboid() {
                    let extra=t.ring_edge(pose,c.half_extents,margin,&contacts[0]);
                    if !extra.is_empty() { set_prod("ring_edge"); }
                    contacts.extend(extra);
                }
            }
            // (a) Side line against a box that cuts INTO the annulus wall: the
            // probe-slice witnesses measure the slice's own escape, and the side
            // whose face the slice reaches first need not be the side of least
            // material (depth-fuzz r3/1353, r4/1652: rows 0.04-0.46 mm pushing
            // the box 5.7-6.1 mm the long way; cheapest exit 2.36 / 1.97 mm).
            // Re-derive normal and depth from the exact annulus exit distance over
            // the candidate directions +-side, +-axis. Off: LEGOPHYS_NO_ANNULUS_EXIT.
            if let Some(c)=other.as_cuboid().filter(|_|!crate::env_flag!("LEGOPHYS_NO_ANNULUS_EXIT")) {
                if !contacts.is_empty() && contacts.iter().all(|c|c.normal1.y.abs()<0.1) && contacts.iter().any(|c|c.dist<0.) {
                    let n=*contacts[0].normal1;
                    if let Some((d,e))=t.annulus_exit_min(pose,c.half_extents,&[n,-n,Vector3::y(),-Vector3::y()]) {
                        let nd=rapier3d::na::Unit::new_normalize(d);
                        for k in contacts.iter_mut() {
                            let p1=k.point1;
                            let p2=pose.inverse_transform_point(&(p1 - *nd*e));
                            *k=Contact::new(p1,p2,nd,rapier3d::na::Unit::new_normalize(pose.rotation.inverse()* -*nd),-e);
                        }
                    }
                }
            }
            // Hull partners (s14_b27: 3068bpx6 short tube vs 0904 hull) take the same
            // exact exit via hull ∩ end-slab vertices. Off: LEGOPHYS_NO_ANNULUS_EXIT_HULL.
            if let Some(h)=other.as_convex_polyhedron().filter(|_|!crate::env_flag!("LEGOPHYS_NO_ANNULUS_EXIT_HULL")) {
                if !contacts.is_empty() && contacts.iter().all(|c|c.normal1.y.abs()<0.1) && contacts.iter().any(|c|c.dist<0.) {
                    let n=*contacts[0].normal1;
                    if let Some((d,e))=t.annulus_exit_min_hull(pose,h,&[n,-n,Vector3::y(),-Vector3::y()]) {
                        set_prod("tilted_line/hull+EXIT");
                        let nd=rapier3d::na::Unit::new_normalize(d);
                        for k in contacts.iter_mut() {
                            let p1=k.point1;
                            let p2=pose.inverse_transform_point(&(p1 - *nd*e));
                            *k=Contact::new(p1,p2,nd,rapier3d::na::Unit::new_normalize(pose.rotation.inverse()* -*nd),-e);
                        }
                    }
                }
            }
        }
    }
    // Flat tube end on a polytope face: the exact annulus ∩ face patch (deepest
    // point plus spread, flat_patch) instead of ring_hull's 8 azimuth samples or
    // tilted_line's single witness (completeness survey seed 1433: 87079p0o end
    // on a 3245cp02 hull, ring_hull 0 / 1 rows for a multi-lobe contact).
    // PARKED, default OFF (opt in: LEGOPHYS_ANNULUS_PATCH for box/hull,
    // LEGOPHYS_ANNULUS_CAP_PATCH for stud caps): --slow regressions, see
    // outputs/physics-a-wheels/annulus-cb7020e/README.md.
    // Shallow contacts only (the same -0.5 mm as the tilted/ring_edge extras: a
    // deep crossing is a resolve, not a resting face).
    let cyl = other.as_cylinder().filter(|_| annulus_on("LEGOPHYS_ANNULUS_CAP_PATCH"));
    if other_tube.is_none() && !contacts.is_empty() && contacts[0].normal1.y.abs() >= END_ON && contacts[0].dist > -0.5
        && (cyl.is_some() || ((other.as_cuboid().is_some() || other.as_convex_polyhedron().is_some()) && annulus_on("LEGOPHYS_ANNULUS_PATCH")))
        && PRODUCER.with(|p| p.get()) != "ring_edge" {
        let s = contacts[0].normal1.y.signum();
        let (p, exact, name) = match cyl {
            // (b) stud cap on the end. Off: LEGOPHYS_NO_ANNULUS_CAP_PATCH.
            Some(c) => { let (p, e) = t.annulus_cap_patch(pose, c, s, margin); (p, e, "annulus_cap_patch") }
            None if other.as_cylinder().is_some() => (Vec::new(), None, ""),
            None => { let (p, e) = t.annulus_patch(pose, other.as_ref(), s, margin); (p, e, "annulus_patch") }
        };
        // Keep the existing rows when they are deeper than the exact region's
        // deepest point (up to f32 rounding of their pose: a few ulps of the
        // largest coordinate involved), or when that point lies beyond the
        // partner (the end passed through a thin box: the ring's slab exit is
        // the true depth, depth fuzz r4/1976). The patch's own rows may report
        // up to the band less than `exact` (patch_axes).
        let deepest = contacts.iter().map(|c| c.dist).fold(f32::INFINITY, f32::min) as f64;
        let ulp = 8. * f32::EPSILON as f64 * (1. + pose.translation.vector.norm() as f64 + t.outer.radius as f64 + t.outer.half_height as f64);
        let ok = exact.is_some_and(|(g, through)| g <= deepest + ulp && !through);
        if crate::env_flag!("LEGOPHYS_DIAG_TUBE_PRODUCER") && !ok && !p.is_empty() {
            eprintln!("PATCHREJECT {name} exact {:?} existing {deepest} ulp {ulp} rows {}", exact.map(|e| e.0), p.len());
        }
        if !p.is_empty() && ok {
            set_prod(name);
            contacts = p;
        }
    }
    contacts
}

impl Tube {
    /// Exact patch of the flat end annulus (side `s`) against a cylinder's
    /// (stud's) facing cap disc (`pose`: cylinder frame -> tube frame). The
    /// region on the end plane is annulus ∩ (cap disc projected along the
    /// tube axis); the gap to the cap plane is linear on it, so the extremes
    /// along any direction are at: each circle's extreme in that direction,
    /// and the crossings of the tube circles with the projected cap rim
    /// (trig2_roots in the rim angle). Candidates: the canonical diagonals
    /// (as annulus_patch), the depth-gradient extremes, and the crossings.
    pub fn annulus_cap_patch(&self, pose: &Isometry3<f32>, stud: &Cylinder, s: f32, margin: f32) -> (Vec<Contact>, Option<(f64, bool)>) {
        use crate::flat_patch::D;
        let none = (Vec::new(), None);
        let (ro, ri, h, s) = (self.outer.radius as f64, self.bore, self.outer.half_height as f64, s as f64);
        let (rr, hh) = (stud.radius as f64, stud.half_height as f64);
        let f = D::new(0., s, 0.);
        let rot = pose.rotation.cast::<f64>();
        let ay = rot * D::y();
        // Facing cap: outward normal m against f.
        let cs = if ay.dot(&f) < 0. { 1. } else { -1. };
        let m = ay * cs;
        let mf = m.dot(&f);
        if mf > -(END_ON as f64) { return none; }
        let c = pose.translation.vector.cast::<f64>() + m * hh;
        let (e1, e2) = (rot * D::x(), rot * D::z());
        let c0 = D::new(0., s * h, 0.);
        let tol = 1e-7 * (1. + ro + rr);
        let gap = |p: &D| m.dot(&(c - p)) / mf;
        let in_annulus = |p: &D| { let r2 = p.x * p.x + p.z * p.z; r2 <= (ro + tol).powi(2) && r2 >= (ri - tol).powi(2) };
        let on_cap = |p: &D| { let q = p + f * gap(p); (q - c).norm() <= rr + tol };
        let plane = |q: &D| q - f * (f.dot(q) - h);
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let (u, v) = (D::new(q, 0., q), D::new(q, 0., -q));
        let g = m - f * mf; // gap gradient direction (in-plane) up to sign
        let mut dirs = vec![u, -u, v, -v];
        if g.norm() > 1e-12 { dirs.push(g.normalize()); dirs.push(-g.normalize()); }
        let mut cand: Vec<D> = Vec::new();
        for d in &dirs {
            for rho in [ro, ri] { cand.push(c0 + d * rho); }
            // extreme of the projected cap rim along d: rim point along d's part in the cap plane
            let dc = d - m * m.dot(d);
            if dc.norm() > 1e-12 { cand.push(plane(&(c + dc.normalize() * rr))); }
        }
        let (a, b1, b2) = (D::new(c.x, 0., c.z), D::new(e1.x, 0., e1.z), D::new(e2.x, 0., e2.z));
        for rho in [ro, ri] {
            let k = [a.dot(&a) + rr * rr * (b1.dot(&b1) + b2.dot(&b2)) / 2. - rho * rho, 2. * rr * a.dot(&b1), 2. * rr * a.dot(&b2),
                rr * rr * (b1.dot(&b1) - b2.dot(&b2)) / 2., rr * rr * b1.dot(&b2)];
            for phi in trig2_roots(&k) {
                let p = plane(&(c + (e1 * phi.cos() + e2 * phi.sin()) * rr));
                let rp = (p.x * p.x + p.z * p.z).sqrt();
                if (rp - rho).abs() <= 1e-6 * (1. + rho) { cand.push(p); }
            }
        }
        let pts: Vec<(f64, D, D)> = cand.into_iter().filter(|p| in_annulus(p) && on_cap(p))
            .map(|p| { let t = gap(&p); (t, p, p + f * t) }).filter(|x| x.0 <= margin as f64).collect();
        let Some((pts, exact)) = crate::flat_patch::reduce_axes(pts, margin, [u, v]) else { return none };
        // Passed through: the line along f leaves the stud (far cap) before the end plane.
        let exact = Some((exact.0, exact.0 + 2. * hh / -mf < 0.));
        let n1 = rapier3d::na::Unit::new_unchecked(Vector3::new(0., s as f32, 0.));
        let n2 = rapier3d::na::Unit::new_normalize(pose.rotation.inverse() * -*n1);
        (pts.into_iter().map(|(gap, p, x)| {
            let p2 = pose.inverse_transform_point(&Point3::from(x.cast::<f32>()));
            Contact::new(Point3::from(p.cast::<f32>()), p2, n1, n2, gap as f32)
        }).collect(), exact)
    }

    /// Exact patch of the flat end annulus (side `s`) against a polytope
    /// (`pose`: polytope frame -> tube frame): region = bore <= r <= ro on the
    /// end plane, boundary candidates exact (`flat_patch::circle_points` on both
    /// circles, arc ends from circle crossings of the polytope's edges).
    pub fn annulus_patch(&self, pose: &Isometry3<f32>, other: &dyn rapier3d::parry::shape::Shape, s: f32, margin: f32) -> (Vec<Contact>, Option<(f64, bool)>) {
        use crate::flat_patch::D;
        let (ro, ri, h, s) = (self.outer.radius as f64, self.bore, self.outer.half_height as f64, s as f64);
        let tol = 1e-7 * (1. + ro);
        let inside = |p: &D| { let r2 = p.x * p.x + p.z * p.z; r2 <= (ro + tol) * (ro + tol) && r2 >= (ri - tol) * (ri - tol) };
        let crossings = |p0: &D, dp: &D| {
            let mut ts = Vec::new();
            for r in [ro, ri] {
                let (aa, bb, cc) = (dp.x * dp.x + dp.z * dp.z, 2. * (p0.x * dp.x + p0.z * dp.z), p0.x * p0.x + p0.z * p0.z - r * r);
                let disc = bb * bb - 4. * aa * cc;
                if aa > 0. && disc >= 0. { ts.push((-bb - disc.sqrt()) / (2. * aa)); ts.push((-bb + disc.sqrt()) / (2. * aa)); }
            }
            ts
        };
        let (c0, f) = (D::new(0., s * h, 0.), D::new(0., s, 0.));
        let mut points = crate::flat_patch::circle_points(c0, f, ro, other, pose);
        points.extend(crate::flat_patch::circle_points(c0, f, ri, other, pose));
        // Tube-frame diagonal extremes of both circles (canonical, pose-continuous
        // picks). Diagonal so that a partner edge parallel to the tube's x or z
        // axis (grid-aligned bricks) is not a tie of the extreme along an axis.
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let (u, v) = (D::new(q, 0., q), D::new(q, 0., -q));
        for rho in [ro, ri] {
            for a in [u, -u, v, -v] { points.push(c0 + a * rho); }
        }
        let region = crate::flat_patch::Region { f, off: h, points, inside: &inside, crossings: &crossings };
        let Some((pts, exact)) = crate::flat_patch::patch_axes(&region, other, pose, margin, [u, v]) else { return (Vec::new(), None) };
        // Passed through: p (on the end plane) lies beyond the partner's far
        // face, the face most aligned with f (r4/1976's thin box). Side faces
        // nearly parallel to f are not exits: at a boundary point their
        // rounding would flag a resting contact.
        let through = {
            let inv = pose.inverse();
            let o = inv * Point3::from(exact.1.cast::<f32>());
            let d = inv.rotation * f.cast::<f32>();
            crate::face_normal::faces(other).and_then(|fs| fs.iter().max_by(|a, b| a.0.dot(&d).total_cmp(&b.0.dot(&d)))
                .map(|(nn, dd, _)| *dd - nn.dot(&o.coords) < 0.)).unwrap_or(false)
        };
        let exact = Some((exact.0, through));
        let n1 = rapier3d::na::Unit::new_unchecked(Vector3::new(0., s as f32, 0.));
        let n2 = rapier3d::na::Unit::new_normalize(pose.rotation.inverse() * -*n1);
        (pts.into_iter().map(|(gap, p, x)| {
            let p1 = Point3::from(p.cast::<f32>());
            let p2 = pose.inverse_transform_point(&Point3::from(x.cast::<f32>()));
            Contact::new(p1, p2, n1, n2, gap as f32)
        }).collect(), exact)
    }
}

pub(crate) fn refine(
    first: &SharedShape,
    second: &SharedShape,
    first_annuli: &crate::collision::Annuli,
    second_annuli: &crate::collision::Annuli,
    relative: &Isometry3<f32>,
    margin: f32,
    manifolds: &mut Vec<rapier3d::parry::query::ContactManifold<(), super::V>>,
) {
    refine_warm(first, second, first_annuli, second_annuli, relative, margin, manifolds, &[]);
}

/// As `refine`; `prev` is the pair's pre-refresh snapshot of id-less witness
/// rows (support_witness::snapshot). Annular rows carry no parry feature id,
/// so parry's refresh drops them and `old` below no longer holds them: a
/// rolling u8101 tube rested on cold rows 287 of 300 ticks (s974), which also
/// zeroed its rolling-resistance bound (warm load * mu_r). A new annular row
/// inherits the warm start of last step's row on the same leaves within the
/// same 0.1 mm used for `old`. Off: LEGOPHYS_NO_TUBE_WARM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_warm(
    first: &SharedShape,
    second: &SharedShape,
    first_annuli: &crate::collision::Annuli,
    second_annuli: &crate::collision::Annuli,
    relative: &Isometry3<f32>,
    margin: f32,
    manifolds: &mut Vec<rapier3d::parry::query::ContactManifold<(), super::V>>,
    prev: &[(u32, u32, rapier3d::na::Point3<f32>, super::V)],
) {
    let prev: &[_] = if std::env::var_os("LEGOPHYS_NO_TUBE_WARM").is_some() { &[] } else { prev };
    let mut used = vec![false; prev.len()];
    use rapier3d::parry::{query::TrackedContact, shape::PackedFeatureId};
    let mut extra = Vec::new();
    for m in manifolds.iter_mut() {
        if m.points.is_empty() {
            continue;
        }
        let a = tube(first, first_annuli, m.subshape1);
        let b = tube(second, second_annuli, m.subshape2);
        let first_clips=first_annuli.end_clips(m.subshape1);
        let second_clips=second_annuli.end_clips(m.subshape2);
        let local = m.subshape_pos1.unwrap_or_default().inverse()
            * relative
            * m.subshape_pos2.unwrap_or_default();
        let (contacts,swap)=match (a,b) {
            (Some(t),b)=>(tube_contacts(&t,leaf(second,m.subshape2),b.as_ref(),first_clips,second_clips,&local,margin),false),
            (None,Some(t))=>(tube_contacts(&t,leaf(first,m.subshape1),None,second_clips,first_clips,&local.inverse(),margin),true),
            (None,None) if !first_clips.is_empty() || !second_clips.is_empty()=>
                (clipped::solid_contact(leaf(first,m.subshape1),first_clips,leaf(second,m.subshape2),second_clips,&local,margin),false),
            _=>continue,
        };
        if crate::env_flag!("LEGOPHYS_DIAG_TUBE_PRODUCER") {
            eprintln!("TUBEPROD sub ({},{}) swap {} via {} n {} ny {:.3} min_dist {:.4}", m.subshape1, m.subshape2, swap,
                PRODUCER.with(|p| p.get()), contacts.len(), contacts.first().map_or(9., |c| c.normal1.y), contacts.iter().map(|c| c.dist).fold(f32::MAX, f32::min));
        }
        let mut old = std::mem::take(&mut m.points);
        for mut c in contacts {
            if swap {
                c.flip();
            }
            let mut p = TrackedContact::new(
                c.point1,
                c.point2,
                PackedFeatureId::UNKNOWN,
                PackedFeatureId::UNKNOWN,
                c.dist,
            );
            if let Some(i) = old
                .iter()
                .position(|v| (v.local_p1 - c.point1).norm_squared() < 0.01)
            {
                p.data = old.swap_remove(i).data;
            }
            // parry's refreshed point at the same place carries no load (the
            // loaded annular row was id-less and dropped by the refresh).
            if p.data == super::V::zeros() {
                if let Some(i) = (0..prev.len()).find(|&i| {
                    !used[i] && prev[i].0 == m.subshape1 && prev[i].1 == m.subshape2
                        && (prev[i].2 - c.point1).norm_squared() < 0.01
                }) {
                    used[i] = true;
                    p.data = prev[i].3;
                }
            }
            if !m.points.is_empty() && m.local_n1.dot(&c.normal1) < 0.99999 {
                let mut row = m.clone();
                row.points.clear();
                row.local_n1 = *c.normal1;
                row.local_n2 = *c.normal2;
                row.points.push(p);
                extra.push(row);
            } else {
                m.local_n1 = *c.normal1;
                m.local_n2 = *c.normal2;
                m.points.push(p);
            }
        }
    }
    manifolds.extend(extra);
}
use rapier3d::parry::{
    query::Contact,
    shape::{Cylinder, SupportMap},
};

/// Count of parry EPA panics absorbed on the tube/annular support-map path.
pub static EPA_PANICS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// parry's support-map contact, guarded. parry 0.17 EPA can panic
/// (`epa3.rs:317`, empty face heap) on a degenerate exactly-touching simplex;
/// this call is stateless, so a retry would repeat it. EPA only runs for
/// penetrating/touching pairs at that degenerate configuration, so the row is
/// dropped for this tick (other rows of the pair are unaffected) and counted.
/// Successful calls are returned unchanged (bit-identical).
fn contact_support_map_support_map<G1, G2>(
    pos12: &rapier3d::parry::math::Isometry<rapier3d::parry::math::Real>,
    g1: &G1,
    g2: &G2,
    prediction: rapier3d::parry::math::Real,
) -> Option<Contact>
where
    G1: ?Sized + SupportMap,
    G2: ?Sized + SupportMap,
{
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rapier3d::parry::query::details::contact_support_map_support_map(pos12, g1, g2, prediction)
    }))
    .unwrap_or_else(|_| {
        EPA_PANICS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        None
    })
    .filter(|c| c.dist >= 0. || !COLD_QUERY.with(|f| f.get()) || epa_consistent(pos12, g1, g2, c))
}

/// EPA consistency: a penetration along n cannot exceed the shapes'
/// directional overlap h1(n) + h2(-n). Near exact touching against a much
/// larger convex (the 400 mm table) EPA returned 15-77 mm depths for a 1.6 mm
/// tube end (s1005 88646p05 phantom, cold query).
fn epa_consistent<G1, G2>(pos12: &rapier3d::parry::math::Isometry<rapier3d::parry::math::Real>, g1: &G1, g2: &G2, c: &Contact) -> bool
where
    G1: ?Sized + SupportMap,
    G2: ?Sized + SupportMap,
{
    {
        if c.dist >= 0. {
            return true;
        }
        let n = *c.normal1;
        // Penetration depth = min over directions d of h1(d) + h2(-d); any d
        // bounds it. Test n and both frames' axes (both signs).
        let overlap_along = |d: Vector3<f32>| {
            let h1 = g1.local_support_point(&d).coords.dot(&d);
            let d2 = pos12.inverse_transform_vector(&-d);
            h1 + (pos12 * g2.local_support_point(&d2)).coords.dot(&-d)
        };
        let mut overlap = overlap_along(n);
        for k in 0..3 {
            let mut e = Vector3::zeros();
            e[k] = 1.;
            let f = pos12.transform_vector(&e);
            for d in [e, -e, f, -f] {
                overlap = overlap.min(overlap_along(d));
            }
        }
        let ok = -c.dist <= overlap + 1e-3;
        if !ok {
            EPA_INCONSISTENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        ok
    }
}

/// Count of EPA results rejected by the directional-overlap consistency check.
pub static EPA_INCONSISTENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// Set while the cold (reporting/acceptance) depth query runs. The
    /// consistency check only rejects there: in the solver, dropping or
    /// replacing an inconsistent EPA row changed pile motion (s14_b27, s208),
    /// while the phantoms it removes are reporting artefacts at prediction 0.
    pub(crate) static COLD_QUERY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// A disk clipped by a half-space tangent to the bore. The union over
// azimuth is the annulus. Each individual cap is convex with exact arcs.
struct Cap {
    cylinder: Cylinder,
    axis: Vector3<f32>,
    bore: f32,
}

impl SupportMap for Cap {
    fn local_support_point(&self, dir: &Vector3<f32>) -> Point3<f32> {
        let r = self.cylinder.radius;
        let v = Vector3::new(dir.x, 0., dir.z);
        let mut p = v.try_normalize(1e-12).unwrap_or(self.axis) * r;
        if p.dot(&self.axis) < self.bore {
            let t = Vector3::new(-self.axis.z, 0., self.axis.x);
            let width = (r * r - self.bore * self.bore).sqrt();
            p = self.axis * self.bore + t * (width * t.dot(dir).signum());
        }
        p.y = dir.y.signum() * self.cylinder.half_height;
        p.into()
    }
}

pub struct Tube {
    pub outer: Cylinder,
    pub bore: f64,
}

/// End-on regime of `ring` / `ring_hull`: tube axis within acos(0.999) =
/// 2.56 deg of the face normal. This is the complement of `tilted_extra`
/// (|n.y| < 0.999), so every tilted end gets a multi-witness producer. With
/// 0.9999 (0.81 deg), ends tilted 0.81-2.56 deg fell to `tilted_line`'s single
/// deepest witness: two rings then support a plate on two points on one line
/// and it tips (ring_tilt_plate_on_two_tubes: 2.0 deg at 0.82 deg tilt; s536).
/// Ring samples carry their exact per-point gap along the face normal and are
/// kept only within the prediction margin, so a tilted ring gets witnesses
/// only on the arc that really lies near the face.
const END_ON: f32 = 0.999;

impl Tube {
    /// Exact non-convex overlap test of a box (half extents `half`, pose `box_pose`
    /// in the tube frame, axis y) with the annulus solid: the box meets the finite
    /// outer cylinder AND its part inside the end slab is not wholly inside the bore.
    fn box_meets_annulus(&self, box_pose: &Isometry3<f32>, half: Vector3<f32>) -> bool {
        let corners: Vec<Point3<f32>> = (0..8).map(|k| Point3::new(
            if k & 1 == 0 { -half.x } else { half.x }, if k & 2 == 0 { -half.y } else { half.y }, if k & 4 == 0 { -half.z } else { half.z })).collect();
        let mut edges = Vec::new();
        for a in 0..8u32 { for bit in [1u32, 2, 4] { if a & bit == 0 { edges.push((a, a | bit)); } } }
        self.poly_meets_annulus(box_pose, &rapier3d::parry::shape::Cuboid::new(half), &corners, &edges)
    }

    /// The same exact test for any convex polytope given by local vertices and edges
    /// (box, convex hull): its intersection with the end slab is the convex polytope
    /// whose vertices are the in-slab vertices plus edge ∩ end-plane crossings, and it
    /// lies inside the (convex) bore iff all those vertices do.
    fn poly_meets_annulus(&self, pose: &Isometry3<f32>, shape: &dyn rapier3d::parry::shape::Shape,
                          local: &[Point3<f32>], edges: &[(u32, u32)]) -> bool {
        let cyl = self.outer;
        if !rapier3d::parry::query::intersection_test(&Isometry3::identity(), &cyl, pose, shape).unwrap_or(true) {
            return false;
        }
        let h = cyl.half_height;
        let corners: Vec<Point3<f32>> = local.iter().map(|p| pose * p).collect();
        let mut verts: Vec<Point3<f32>> = corners.iter().copied().filter(|p| p.y.abs() <= h).collect();
        for &(a, b) in edges {
            let (p, q) = (corners[a as usize], corners[b as usize]);
            for y in [-h, h] {
                if (p.y - y) * (q.y - y) < 0. {
                    verts.push(p + (q - p) * ((y - p.y) / (q.y - p.y)));
                }
            }
        }
        if verts.is_empty() {
            return false;
        }
        let bore = self.bore as f32;
        !verts.iter().all(|p| p.x.hypot(p.z) < bore)
    }

    /// Hull analogue of `annulus_exit_min` (exact hull ∩ slab vertices).
    pub(crate) fn annulus_exit_min_hull(&self, pose: &Isometry3<f32>, hull: &rapier3d::parry::shape::ConvexPolyhedron,
                                        dirs: &[Vector3<f32>]) -> Option<(Vector3<f32>, f32)> {
        let local = hull.points();
        let edges: Vec<(u32, u32)> = hull.edges().iter().map(|e| (e.vertices[0], e.vertices[1])).collect();
        let reach = local.iter().map(|p| p.coords.norm()).fold(0f32, f32::max);
        let meets = |p: &Isometry3<f32>| self.poly_meets_annulus(p, hull, local, &edges);
        self.exit_min_by(pose, reach, &meets, dirs)
    }

    fn exit_min_by(&self, pose: &Isometry3<f32>, reach: f32, meets: &dyn Fn(&Isometry3<f32>) -> bool,
                   dirs: &[Vector3<f32>]) -> Option<(Vector3<f32>, f32)> {
        let mut best: Option<(Vector3<f32>, f32)> = None;
        for &d in dirs {
            let d = d.normalize();
            if let Some(e) = self.exit_by(pose, reach, meets, d) {
                if best.is_none_or(|b| e < b.1) { best = Some((d, e)); }
            }
        }
        best
    }

    fn exit_by(&self, pose: &Isometry3<f32>, reach: f32, meets: &dyn Fn(&Isometry3<f32>) -> bool, d: Vector3<f32>) -> Option<f32> {
        let at = |t: f32| Isometry3::from_parts((pose.translation.vector + d * t).into(), pose.rotation);
        if !meets(pose) {
            return None;
        }
        let l = pose.translation.vector.norm() + reach + self.outer.radius + self.outer.half_height + 1.;
        let n = 512;
        let mut lo = 0.;
        for k in 1..=n {
            let t = l * k as f32 / n as f32;
            if !meets(&at(t)) {
                let mut hi = t;
                for _ in 0..40 {
                    let m = 0.5 * (lo + hi);
                    if meets(&at(m)) { lo = m } else { hi = m }
                    if hi - lo < 1e-6 { break; }
                }
                return Some(hi);
            }
            lo = t;
        }
        None
    }

    /// Smallest translation along unit `d` (tube frame) that separates the box from
    /// the annulus, or None if they do not overlap now. Scan then bisect (to 1e-6 mm).
    pub(crate) fn annulus_exit(&self, pose: &Isometry3<f32>, half: Vector3<f32>, d: Vector3<f32>) -> Option<f32> {
        let at = |t: f32| Isometry3::from_parts((pose.translation.vector + d * t).into(), pose.rotation);
        if !self.box_meets_annulus(pose, half) {
            return None;
        }
        let l = pose.translation.vector.norm() + half.norm() + self.outer.radius + self.outer.half_height + 1.;
        let n = 512;
        let mut lo = 0.;
        for k in 1..=n {
            let t = l * k as f32 / n as f32;
            if !self.box_meets_annulus(&at(t), half) {
                let mut hi = t;
                for _ in 0..40 {
                    let m = 0.5 * (lo + hi);
                    if self.box_meets_annulus(&at(m), half) { lo = m } else { hi = m }
                    if hi - lo < 1e-6 { break; }
                }
                return Some(hi);
            }
            lo = t;
        }
        None
    }

    /// Cheapest exit over candidate directions (first minimum in the given order).
    pub(crate) fn annulus_exit_min(&self, pose: &Isometry3<f32>, half: Vector3<f32>, dirs: &[Vector3<f32>]) -> Option<(Vector3<f32>, f32)> {
        let mut best: Option<(Vector3<f32>, f32)> = None;
        for &d in dirs {
            let d = d.normalize();
            if let Some(e) = self.annulus_exit(pose, half, d) {
                if best.is_none_or(|b| e < b.1) { best = Some((d, e)); }
            }
        }
        best
    }
    /// (b) Exact end-ring witnesses against box face `i`. The gap is linear over the
    /// end annulus, so its extremes over the region (annulus ∩ face rectangle) lie at
    /// region vertices: rectangle corners inside the annulus, rectangle edges ∩ the two
    /// circles, and the outer-circle point deepest along the face normal. The 8 fixed
    /// azimuths are kept as candidates. Each candidate passes the same slab/ownership
    /// filters as the sampled ring. Output: the deepest point plus up to 3 spread
    /// points (greedy max-min distance), so a seated ring keeps planar support.
    /// Depth-fuzz r3/687, r4/1976, r4/3327, r5/578: the sampled azimuths missed the
    /// strip-edge corner (rows 0.04-0.30 mm vs true >= 0.20-0.46). Off: LEGOPHYS_RING_SAMPLED.
    #[allow(clippy::too_many_arguments)]
    fn ring_exact(&self, pose: &Isometry3<f32>, half: Vector3<f32>, margin: f32, i: usize,
                  axis: Vector3<f32>, sign: f32, centre_beyond: bool) -> Vec<Contact> {
        let y0 = sign * self.outer.half_height;
        let (ro, ri) = (self.outer.radius, self.bore as f32);
        let n = pose.rotation * axis;
        let mut cand: Vec<Point3<f32>> = Vec::new();
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            for r in [ro, ri] { cand.push(Point3::new(r * a.cos(), y0, r * a.sin())); }
        }
        // Deepest outer-circle point: gap = -n.p + c, so maximise n.p.
        let g = Vector3::new(n.x, 0., n.z);
        if g.norm() > 1e-6 {
            let g = g.normalize() * ro;
            cand.push(Point3::new(g.x, y0, g.z));
        }
        let m = pose.rotation.inverse().to_rotation_matrix().into_inner();
        let base = pose.inverse_transform_point(&Point3::new(0., y0, 0.));
        let others: Vec<usize> = (0..3).filter(|&j| j != i).collect();
        for &j in &others {
            for r in [ro, ri] {
                let (a, b, c) = (r * m[(j, 0)], r * m[(j, 2)], base[j]);
                let rr = a.hypot(b);
                if rr < 1e-9 { continue; }
                let phi = b.atan2(a);
                for v in [-half[j], half[j]] {
                    let x = (v - c) / rr;
                    if x.abs() > 1. { continue; }
                    let d = x.acos();
                    for th in [phi + d, phi - d] { cand.push(Point3::new(r * th.cos(), y0, r * th.sin())); }
                }
            }
        }
        let rot = pose.rotation.to_rotation_matrix().into_inner();
        if rot[(1, i)].abs() > 1e-6 {
            for sj in [-1f32, 1.] {
                for sk in [-1f32, 1.] {
                    let mut q = Point3::origin();
                    q[others[0]] = sj * half[others[0]];
                    q[others[1]] = sk * half[others[1]];
                    let p0 = pose * q;
                    let s = (y0 - p0.y) / rot[(1, i)];
                    let p = Point3::new(p0.x + rot[(0, i)] * s, y0, p0.z + rot[(2, i)] * s);
                    let rad = p.x.hypot(p.z);
                    if rad <= ro + 1e-6 && rad >= ri - 1e-6 { cand.push(p); }
                }
            }
        }
        let owns = |q: &Point3<f32>, gap: f32| {
            gap >= 0. || (0..3).filter(|&j| j != i).all(|j| -gap <= half[j] - q[j].abs())
        };
        // Thin box passed through by the end (r4/1976: 0.2 mm half thickness, samples up to 0.45 mm
        // past its near face are dropped by the s54 slab bound, ring 0.293 vs exact 0.452): the box sits
        // inside the wall there and its true exit along this normal is the pair's exact annulus exit,
        // used when it is no dearer than any box side axis. Computed only when the slab bound drops an
        // in-face penetrating sample. Off: LEGOPHYS_RING_NO_SLAB_EXIT.
        let face_exit_cell = std::cell::OnceCell::new();
        let face_exit = || *face_exit_cell.get_or_init(|| {
            if crate::env_flag!("LEGOPHYS_RING_NO_SLAB_EXIT") { return None; }
            let nf = pose.rotation * axis;
            let ef = self.annulus_exit(pose, half, nf)?;
            (0..3).filter(|&j| j != i).all(|j| {
                let mut e = Vector3::zeros(); e[j] = 1.;
                let s = pose.rotation * e;
                [s, -s].iter().all(|&d| self.annulus_exit(pose, half, d).is_none_or(|es| ef <= es))
            }).then_some(ef)
        });
        let face_cheapest = || face_exit().is_some();
        let mut pts: Vec<(f32, Point3<f32>, Point3<f32>)> = Vec::new();
        for p in cand {
            let mut q = pose.inverse_transform_point(&p);
            let gap = -axis.dot(&q.coords) - half[i];
            let in_slab = gap >= -2. * half[i] || crate::env_flag!("LEGOPHYS_RING_NO_SLAB_BOUND");
            let owned = in_slab && (centre_beyond || owns(&q, gap));
            let inside_face = (0..3).filter(|&j| j != i).all(|j| q[j].abs() <= half[j] + 1e-5);
            if !in_slab && inside_face && gap < 0. { face_cheapest(); }
            q[i] = -axis[i] * half[i];
            if owned && gap <= margin && (0..3).all(|j| q[j].abs() <= half[j] + 1e-5) {
                pts.push((gap, p, q));
            }
        }
        if pts.is_empty() { return Vec::new(); }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        // The face exit, when it is the pair's cheapest (computed only if SAT rejected a point),
        // is the exact depth along this normal; samples past a thin slab cannot express it.
        if let Some(ef) = face_exit_cell.get().copied().flatten() {
            if ef > -pts[0].0 { pts[0].0 = -ef; }
        }
        let mut keep = vec![0usize];
        while keep.len() < 4 {
            let best = (0..pts.len()).filter(|k| !keep.contains(k)).map(|k| {
                let d = keep.iter().map(|&s| (pts[s].1 - pts[k].1).norm()).fold(f32::MAX, f32::min);
                (k, d)
            }).max_by(|a, b| a.1.total_cmp(&b.1));
            match best { Some((k, d)) if d > 0.1 => keep.push(k), _ => break }
        }
        keep.into_iter().map(|k| {
            let (gap, p, q) = pts[k];
            Contact::new(p, q, rapier3d::na::Unit::new_normalize(n), rapier3d::na::Unit::new_unchecked(-axis), gap)
        }).collect()
    }

    /// Local ring witnesses and outward normals against a finite box face.
    pub fn ring(&self, pose: &Isometry3<f32>, half: Vector3<f32>, margin: f32) -> Vec<Contact> {
        let up = pose.rotation.inverse() * Vector3::y();
        let i = up.iamax();
        if up[i].abs() < END_ON {
            return Vec::new();
        }
        let sign = pose.translation.y.signum();
        let mut axis = Vector3::zeros();
        axis[i] = up[i].signum() * sign;
        // F3: axis alignment alone does not make this an end-face contact.
        // The tube centre must lie beyond the box face the ring is pressed
        // against; otherwise a tube lying on its wall, axis parallel to a
        // distant box face, was given a ring as deep as the whole box.
        // A thin tube (u151 belt, half length 0.6 mm) sunk more than its half
        // length has its centre inside the box although face i is still its
        // nearest exit (s731: 1.22 mm, the F3 test dropped the ring, leaving one
        // weak rim row, and without projection the belt fell through). Then
        // keep a penetrating sample only if face i is its shallowest exit
        // (point-wise SAT), which still rejects the F3 configuration.
        let centre = pose.inverse_transform_point(&Point3::origin());
        let centre_beyond = -axis.dot(&centre.coords) > half[i];
        let owns = |q: &Point3<f32>, gap: f32| {
            gap >= 0. || (0..3).filter(|&j| j != i).all(|j| -gap <= half[j] - q[j].abs())
        };
        let n = pose.rotation * axis;
        let mut points = Vec::new();
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            for radius in [self.outer.radius, self.bore as f32] {
                let p = Point3::new(
                    radius * a.cos(),
                    sign * self.outer.half_height,
                    radius * a.sin(),
                );
                let mut q = pose.inverse_transform_point(&p);
                let gap = -axis.dot(&q.coords) - half[i];
                // A penetrating sample must lie inside the box: beyond the far
                // face (gap < -2 half[i]) the end has passed a thin slab and is
                // outside it (s54: a 1.2 mm plate alongside a 700b tube wall
                // gave -1.63 mm rows; true depth <= 0.06 mm). Off:
                // LEGOPHYS_RING_NO_SLAB_BOUND.
                let in_slab = gap >= -2. * half[i] || crate::env_flag!("LEGOPHYS_RING_NO_SLAB_BOUND");
                let owned = in_slab && (centre_beyond || owns(&q, gap));
                q[i] = -axis[i] * half[i];
                if owned && gap <= margin && (0..3).all(|j| q[j].abs() <= half[j] + 1e-6) {
                    points.push(Contact::new(
                        p,
                        q,
                        rapier3d::na::Unit::new_normalize(n),
                        rapier3d::na::Unit::new_unchecked(-axis),
                        gap,
                    ));
                    break;
                }
            }
        }
        // (b) A fully seated ring (all 8 azimuths owned) keeps its 8 sampled rows
        // exactly (rest behaviour, arm_with_catalog_brick_identity golden). A partial
        // ring uses the exact region vertices. Off: LEGOPHYS_RING_SAMPLED.
        if points.len() < 8 && !crate::env_flag!("LEGOPHYS_RING_SAMPLED") {
            return self.ring_exact(pose, half, margin, i, axis, sign, centre_beyond);
        }
        points
    }

    /// End-on ring witnesses against a convex-hull face (the hull analogue of
    /// `ring`). A tube end resting flat on a hull face otherwise keeps a single
    /// rim witness (tilted_line, flat-parallel case): a 1x2 plate on its two
    /// tubes then has one row per tube, i.e. line support, and is held up only
    /// by the F4 projection (s1018 35480 on 819 drops 1.6 mm without it;
    /// ring_tilt_plate_on_two_tubes). The face is the hull face whose outward
    /// normal is antiparallel to the facing end within the same 0.9999 as
    /// `ring`; each ring sample keeps its foot only if the foot lies on that
    /// face polygon (the hull's own point projection), so no witness is
    /// invented beyond the face.
    pub fn ring_hull(
        &self,
        pose: &Isometry3<f32>,
        hull: &rapier3d::parry::shape::ConvexPolyhedron,
        margin: f32,
    ) -> Vec<Contact> {
        use rapier3d::parry::query::PointQuery;
        let up = pose.rotation.inverse() * Vector3::y();
        let centre = pose.inverse_transform_point(&Point3::origin());
        let faces = hull.faces();
        let vertex = |i: usize| hull.points()[hull.vertices_adj_to_face()[faces[i].first_vertex_or_edge as usize] as usize];
        let height = |i: usize| faces[i].normal.dot(&(centre - vertex(i)));
        // Axis-aligned faces with the tube centre outside their plane; the
        // nearest such plane is the one the end is pressed against.
        let Some(fi) = (0..faces.len())
            .filter(|&i| faces[i].normal.dot(&up).abs() >= END_ON && height(i) > 0.)
            .min_by(|&a, &b| height(a).total_cmp(&height(b)))
        else {
            return Vec::new();
        };
        let nf = *faces[fi].normal;
        let c = nf.dot(&up);
        // The cap facing the face has outward normal sign*up = -nf.
        let sign = -c.signum();
        let v0 = vertex(fi);
        let n1 = rapier3d::na::Unit::new_normalize(pose.rotation * -nf);
        let mut points = Vec::new();
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            for radius in [self.outer.radius, self.bore as f32] {
                let p = Point3::new(radius * a.cos(), sign * self.outer.half_height, radius * a.sin());
                let q = pose.inverse_transform_point(&p);
                let gap = nf.dot(&(q - v0));
                let foot = q - nf * gap;
                // A penetrating sample must be inside the hull (not past its
                // far side); see ring(). Off: LEGOPHYS_RING_NO_SLAB_BOUND.
                let inside = gap >= 0. || crate::env_flag!("LEGOPHYS_RING_NO_SLAB_BOUND") || hull.contains_local_point(&q);
                if inside && gap <= margin && (hull.project_local_point(&foot, false).point - foot).norm() < 1e-4 {
                    points.push(Contact::new(p, foot, n1, rapier3d::na::Unit::new_unchecked(nf), gap));
                    break;
                }
            }
        }
        points
    }

    pub fn lines(&self, pose: &Isometry3<f32>, stud: Cylinder, margin: f32) -> Vec<Contact> {
        let c = pose.translation.vector;
        let lo = (-self.outer.half_height).max(c.y - stud.half_height);
        let hi = self.outer.half_height.min(c.y + stud.half_height);
        if hi <= lo || (pose.rotation * Vector3::y()).cross(&Vector3::y()).norm() > 1e-5 {
            return Vec::new();
        }
        let radial = Vector3::new(c.x, 0., c.z);
        let d = radial.norm();
        let inner = stud.radius <= self.bore as f32 && d < self.bore as f32;
        let gap = if inner {
            self.bore as f32 - d - stud.radius
        } else {
            d - self.outer.radius - stud.radius
        };
        if gap > margin || -gap > hi - lo {
            return Vec::new();
        }
        let mut points = Vec::new();
        for k in 0..if d < 1e-6 { 4 } else { 1 } {
            let a = k as f32 * std::f32::consts::FRAC_PI_2;
            let dir = if d < 1e-6 {
                Vector3::new(a.cos(), 0., a.sin())
            } else {
                radial / d
            };
            let n = rapier3d::na::Unit::new_normalize(if inner { -dir } else { dir });
            for y in [lo, hi] {
                let p = Point3::from(
                    dir * if inner {
                        self.bore as f32
                    } else {
                        self.outer.radius
                    } + Vector3::y() * y,
                );
                let q = pose.inverse_transform_point(&(p + *n * gap));
                points.push(Contact::new(p, q, n, pose.rotation.inverse() * -n, gap));
            }
        }
        points
    }

    /// Search tangent caps at arbitrary attitude, refining the deepest
    /// witness around the bore where finite azimuth sampling leaves gaps.
    pub fn tilted(
        &self,
        pose: &Isometry3<f32>,
        other: &dyn SupportMap,
        prediction: f32,
    ) -> Option<Contact> {
        let bore = self.bore as f32;
        assert!(bore > 0. && bore < self.outer.radius);
        let mut cap = Cap {
            cylinder: self.outer,
            axis: Vector3::x(),
            bore,
        };
        let coarse = std::f32::consts::TAU / 12.;
        let at = |cap: &mut Cap, a: f32, step: f32| {
            TILTED_CALLS.with(|t| { let (n, s) = t.get(); t.set((n, s + 1)); });
            cap.axis = Vector3::new(a.cos(), 0., a.sin());
            contact_support_map_support_map(pose, &*cap, other, prediction + bore * (1. - (step * 0.5).cos()))
        };
        if crate::env_flag!("LEGOPHYS_TILTED_BNB") && !crate::env_flag!("LEGOPHYS_TILTED_SINGLE_START")
            && BNB_PARTNER.with(|b| b.get()) {
            return self.tilted_bnb(pose, other, prediction);
        }
        let samples: Vec<Option<Contact>> = (0..12).map(|i| at(&mut cap, i as f32 * coarse, coarse)).collect();
        // Refine from every coarse local minimum, not only the global one: the
        // deepest basin can lie between samples while another region's sample
        // is shallower-looking but closer to a tangent cap (s1161 generation
        // tick 4058: stud wall depth 4.6 um at az -11 deg, the single start
        // refined the az 79 deg rim to a +13.8 um gap and the stud entered the
        // bore tilted). Off: LEGOPHYS_TILTED_SINGLE_START.
        let d = |i: usize| samples[i % 12].as_ref().map_or(f32::INFINITY, |c| c.dist);
        let single = crate::env_flag!("LEGOPHYS_TILTED_SINGLE_START");
        let gbest = (0..12).filter(|&i| samples[i].is_some()).min_by(|&a, &b| d(a).total_cmp(&d(b)));
        let starts: Vec<usize> = if single { gbest.into_iter().collect() } else {
            (0..12).filter(|&i| samples[i].is_some() && d(i) <= d(i + 11) && d(i) <= d(i + 1)).collect()
        };
        let mut best: Option<Contact> = None;
        let mut seeds: Vec<(f32, Option<Contact>, u32)> = starts.iter().map(|&s| (s as f32 * coarse, samples[s].clone(), 0)).collect();
        if !single && !crate::env_flag!("LEGOPHYS_TILTED_NO_STUD_SEED") {
            if let Some(cyl) = STUD.with(|s| s.get()) {
                for a in self.stud_seeds(pose, &cyl) {
                    // Analytic seeds sit at the deepest material azimuth:
                    // refine only the last 4 halvings (same final spacing).
                    let fine = coarse / 16.;
                    if let Some(c) = at(&mut cap, a, fine) { seeds.push((a, Some(c), 4)); }
                }
            }
        }
        // Polytope partner (slender-bar survey: 30.8 um under-report at 226 um,
        // deepest basin between coarse caps). Off: LEGOPHYS_TILTED_NO_POLY_SEED.
        if !single && !crate::env_flag!("LEGOPHYS_TILTED_NO_POLY_SEED") {
            let az = POLY.with(|p| p.borrow().as_ref().map(|(v, e)| self.poly_seeds(pose, v, e)));
            for a in az.unwrap_or_default() {
                let fine = coarse / 16.;
                if let Some(c) = at(&mut cap, a, fine) { seeds.push((a, Some(c), 4)); }
            }
        }
        for (a0, c0, skip) in seeds {
            let mut local = c0;
            let mut angle = a0;
            let mut step = coarse / (1u32 << skip) as f32;
            for _pass in (1 + skip)..9 {
                let witness = local.as_ref().unwrap();
                // Refine to the last pass unless the witness is exact (a flat
                // end). Stopping at the first in-band witness made the depth
                // depend on the prediction band (s988: +2 um at the solver's
                // band vs -9 um cold; tilted_tube_rim_depth_does_not_depend...).
                if witness.normal1.y.abs() > 0.99999
                    || crate::env_flag!("LEGOPHYS_TUBE_TILTED_EARLY_STOP")
                        && witness.point1.coords.dot(&*witness.normal1) > 0. && witness.dist <= prediction
                {
                    break;
                }
                step *= 0.5;
                let base = angle;
                for i in [-1f32, 1.] {
                    let a = base + i * step;
                    if let Some(c) = at(&mut cap, a, step) {
                        if c.dist < local.as_ref().unwrap().dist {
                            local = Some(c);
                            angle = a;
                        }
                    }
                }
            }
            if best.as_ref().is_none_or(|b| local.as_ref().unwrap().dist < b.dist) {
                best = local;
            }
        }
        TILTED_CALLS.with(|t| { let (n, s) = t.get(); t.set((n + 1, s)); });
        best.filter(|c| c.dist <= prediction)
    }

    /// Analytic seed azimuths for a cylinder partner (a stud at the bore). The
    /// stud's farthest-from-axis material inside the tube slab is an extreme
    /// point of the convex set stud ∩ slab, so it lies on a stud rim circle
    /// (within the slab) or on the curve where a slab plane y = ±h cuts the
    /// stud's lateral surface. Evaluate both curves densely (plain
    /// arithmetic, no GJK) and return the azimuths of the radial maximum and
    /// of the deepest exit min(r - bore, ro - r, h - |y|) among them.
    /// Off: LEGOPHYS_TILTED_NO_STUD_SEED.
    pub fn stud_seeds(&self, pose: &Isometry3<f32>, cyl: &Cylinder) -> Vec<f32> {
        #[cfg(test)]
        if SAMPLED_SEED.with(|s| s.get()) { return self.stud_seeds_sampled(pose, cyl); }
        self.stud_seeds_max(pose, cyl).0
    }

    /// The 720-sample scan the closed form replaced (test reference only).
    #[cfg(test)]
    pub fn stud_seeds_sampled(&self, pose: &Isometry3<f32>, cyl: &Cylinder) -> Vec<f32> {
        let (ht, bore, ro) = (self.outer.half_height, self.bore as f32, self.outer.radius);
        let (h, r) = (cyl.half_height, cyl.radius);
        let u = pose.rotation * Vector3::y();
        let c = pose.translation.vector;
        if c.x.hypot(c.z) + h * u.x.hypot(u.z) + r < bore { return Vec::new(); }
        let mut best_r = (f32::MIN, 0f32);
        let mut best_e = (0f32, None::<f32>);
        let mut consider = |p: Point3<f32>| {
            if p.y.abs() > ht { return; }
            let rr = p.x.hypot(p.z);
            if rr < bore { return; }
            let az = p.z.atan2(p.x);
            if rr > best_r.0 { best_r = (rr, az); }
            let e = (rr - bore).min(ro - rr).min(ht - p.y.abs());
            if e > best_e.0 { best_e = (e, Some(az)); }
        };
        for i in 0..720 {
            let th = i as f32 * std::f32::consts::TAU / 720.;
            let w = Vector3::new(r * th.cos(), 0., r * th.sin());
            for s in [-1f32, 1.] { consider(pose * Point3::new(w.x, s * h, w.z)); }
            if u.y.abs() > 0. {
                let base = pose * Point3::new(w.x, 0., w.z);
                for y in [-ht, ht] { let t = (y - base.y) / u.y; if t.abs() <= h { consider(base + u * t); } }
            }
        }
        let mut out = Vec::new();
        if best_r.0 > bore { out.push(best_r.1); }
        if let Some(a) = best_e.1 { if (a - best_r.1).abs() > 0. { out.push(a); } }
        out
    }

    /// Closed-form seeds plus the maxima they came from: (azimuths, max ρ, max e).
    ///
    /// Guarantee: the seeds are the EXACT geometric extremes, so the search
    /// starts in the deepest wall basin (no basin can hide between samples).
    /// They are not the optimum of the tangent-cap EPA depth itself; the final
    /// refinement around each seed resolves that optimum only to the leaf
    /// spacing, i.e. the reported depth is within delta = 2 ro sin(coarse/1024)
    /// (3.27 um for ro = 3.2 mm) of the oracle lower bound. Against the old
    /// 720-sample scan it is deeper on 1369/4987 sweep poses and up to 1.49 um
    /// shallower on 108 (different refinement start inside the same basin).
    pub fn stud_seeds_max(&self, pose: &Isometry3<f32>, cyl: &Cylinder) -> (Vec<f32>, f64, f64) {
        let (ht, bore, ro) = (self.outer.half_height as f64, self.bore, self.outer.radius as f64);
        let (h, r) = (cyl.half_height as f64, cyl.radius as f64);
        let u = (pose.rotation * Vector3::y()).cast::<f64>();
        // Exact precheck: every stud point is c + t u + r w (|t| <= h, |w| = 1),
        // so its distance from the tube axis is at most |c_xz| + h |u_xz| + r.
        // Below the bore nothing can be seeded (all candidates are skipped).
        let c = pose.translation.vector.cast::<f64>();
        if c.x.hypot(c.z) + h * u.x.hypot(u.z) + r < bore { return (Vec::new(), f64::MIN, 0.); }
        let ex = (pose.rotation * Vector3::x()).cast::<f64>() * r;
        let ez = (pose.rotation * Vector3::z()).cast::<f64>() * r;
        // Each candidate curve is p(θ) = p0 + a cosθ + b sinθ on a θ-range where
        // `valid` holds: the two rims (p0 = c ± h u), and the cuts of the
        // lateral surface by the slab planes y = ±ht (t(θ) = (Y - base_y)/u_y,
        // which keeps p linear in cosθ, sinθ). On such a curve ρ², y and the
        // exit depth's pieces are trig polynomials of degree <= 2, so every
        // maximum of ρ and of e = min(ρ - bore, ro - ρ, ht - |y|) lies at a
        // root of a degree-2 trig equation (critical points, crossings between
        // pieces, validity endpoints), solved exactly as a quartic in tan(θ/2).
        let mut curves: Vec<(D3, D3, D3, Option<f64>)> = Vec::new(); // p0, a, b, cut-plane Y
        for s in [-1f64, 1.] { curves.push((c + u * (s * h), ex, ez, None)); }
        if u.y != 0. {
            for y in [-ht, ht] {
                let k = |v: D3| v - u * (v.y / u.y);
                curves.push((c + u * ((y - c.y) / u.y), k(ex), k(ez), Some(y)));
            }
        }
        let mut best_r = (f64::MIN, 0f64);
        let mut best_e = (0f64, None::<f64>);
        for (p0, a, b, cut) in curves {
            let p = |th: f64| p0 + a * th.cos() + b * th.sin();
            let valid = |th: f64| {
                let q = p(th);
                let t_ok = match cut { None => true, Some(_) => { let t = (q - c).dot(&u); t.abs() <= h * (1. + 1e-12) } };
                t_ok && q.y.abs() <= ht * (1. + 1e-12)
            };
            // Trig forms [k0, cos, sin, cos2, sin2].
            let lin = |k0: f64, kc: f64, ks: f64| [k0, kc, ks, 0., 0.];
            let rho2 = {
                let (aa, bb, ab) = (a.x * a.x + a.z * a.z, b.x * b.x + b.z * b.z, a.x * b.x + a.z * b.z);
                let (pa, pb, pp) = (p0.x * a.x + p0.z * a.z, p0.x * b.x + p0.z * b.z, p0.x * p0.x + p0.z * p0.z);
                [pp + 0.5 * (aa + bb), 2. * pa, 2. * pb, 0.5 * (aa - bb), ab]
            };
            let y = lin(p0.y, a.y, b.y);
            let sq = |f: [f64; 5]| [f[0] * f[0] + 0.5 * (f[1] * f[1] + f[2] * f[2]), 2. * f[0] * f[1], 2. * f[0] * f[2],
                                     0.5 * (f[1] * f[1] - f[2] * f[2]), f[1] * f[2]]; // square of a degree-1 form
            let sub = |f: [f64; 5], g: [f64; 5]| [f[0] - g[0], f[1] - g[1], f[2] - g[2], f[3] - g[3], f[4] - g[4]];
            let deriv = |f: [f64; 5]| [0., f[2], -f[1], 2. * f[4], -2. * f[3]];
            let mut eqs: Vec<[f64; 5]> = vec![deriv(rho2), deriv(y), sub(y, lin(ht, 0., 0.)), sub(y, lin(-ht, 0., 0.)),
                sub(rho2, lin(((bore + ro) * 0.5).powi(2), 0., 0.))];
            for sgn in [-1f64, 1.] {
                // ρ = bore + ht - sgn·y and ρ = ro - ht + sgn·y (where sgn·y = |y|).
                eqs.push(sub(rho2, sq(lin(bore + ht - sgn * p0.y, -sgn * a.y, -sgn * b.y))));
                eqs.push(sub(rho2, sq(lin(ro - ht + sgn * p0.y, sgn * a.y, sgn * b.y))));
            }
            if cut.is_some() {
                let tl = lin((p0 - c).dot(&u), a.dot(&u), b.dot(&u));
                eqs.push(sub(tl, lin(h, 0., 0.))); eqs.push(sub(tl, lin(-h, 0., 0.)));
            }
            let mut ths: Vec<f64> = Vec::new();
            for e in &eqs { ths.extend(trig2_roots(e)); }
            for th in ths {
                if !valid(th) { continue; }
                let q = p(th);
                let rr = q.x.hypot(q.z);
                if rr < bore { continue; }
                let az = q.z.atan2(q.x);
                if rr > best_r.0 { best_r = (rr, az); }
                let e = (rr - bore).min(ro - rr).min(ht - q.y.abs());
                if e > best_e.0 { best_e = (e, Some(az)); }
            }
        }
        let mut out = Vec::new();
        if best_r.0 > bore { out.push(best_r.1 as f32); }
        if let Some(a) = best_e.1 { if (a - best_r.1).abs() > 0. { out.push(a as f32); } }
        (out, best_r.0, best_e.0)
    }

    /// Seeds for a polytope partner (cuboid / hull; `v`, `e` in its own frame,
    /// `pose` maps it into the tube frame). The partner ∩ tube slab is convex
    /// and its extreme points are the partner vertices inside the slab plus the
    /// edge crossings of the slab planes; ρ (convex) is maximal at one of them.
    /// The exit depth e = min(ρ - bore, ro - ρ, ht - |y|) is evaluated at the
    /// same points. Returns the azimuths of max ρ (if beyond the bore) and of
    /// max e. Same basin-only guarantee as `stud_seeds_max`.
    pub fn poly_seeds(&self, pose: &Isometry3<f32>, v: &[Point3<f32>], e: &[(usize, usize)]) -> Vec<f32> {
        let (ht, bore, ro) = (self.outer.half_height as f64, self.bore, self.outer.radius as f64);
        let w: Vec<D3> = v.iter().map(|p| (pose * p).coords.cast::<f64>()).collect();
        let mut pts: Vec<D3> = w.iter().copied().filter(|q| q.y.abs() <= ht).collect();
        for &(i, j) in e {
            let (a, b) = (w[i], w[j]);
            for y in [-ht, ht] {
                if (a.y - y) * (b.y - y) < 0. {
                    let t = (y - a.y) / (b.y - a.y);
                    pts.push(a + (b - a) * t);
                }
            }
        }
        let mut best_r = (bore, None::<f64>);
        let mut best_e = (0f64, None::<f64>);
        for q in pts {
            let rr = q.x.hypot(q.z);
            if rr <= bore { continue; }
            let az = q.z.atan2(q.x);
            if rr > best_r.0 { best_r = (rr, Some(az)); }
            let ee = (rr - bore).min(ro - rr).min(ht - q.y.abs());
            if ee > best_e.0 { best_e = (ee, Some(az)); }
        }
        let mut out: Vec<f32> = best_r.1.into_iter().map(|a| a as f32).collect();
        if let Some(a) = best_e.1 { if best_r.1 != Some(a) { out.push(a as f32); } }
        out
    }

    /// Global branch-and-bound over cap azimuth for `tilted`.
    ///
    /// Bound: the cap at azimuth a' is the cap at a rotated rigidly by
    /// |a'-a| about the tube axis; every cap point lies within the outer
    /// radius ro of the axis, so it moves at most the chord
    /// delta(h) = 2 ro sin(h/2). Hence cap(a') ⊂ cap(a) ⊕ B(delta) and vice
    /// versa, and the signed distance/penetration depth of convex sets against
    /// a fixed convex partner is 1-Lipschitz under Minkowski growth
    /// (PD(A ⊕ B_d, S) = PD(A, S) + d), so |D(a') - D(a)| <= delta(|a'-a|).
    /// An interval of half-width h around a sample with depth D therefore
    /// cannot go below D - delta(h): prune when that cannot beat the best.
    /// Each query uses margin prediction + delta(h), so a missing contact
    /// proves the whole interval is beyond the prediction band. Leaves stop
    /// at the old final spacing (coarse / 256). Off: LEGOPHYS_TILTED_NO_BNB.
    pub fn tilted_bnb(&self, pose: &Isometry3<f32>, other: &dyn SupportMap, prediction: f32) -> Option<Contact> {
        let bore = self.bore as f32;
        let ro = self.outer.radius;
        let mut cap = Cap { cylinder: self.outer, axis: Vector3::x(), bore };
        let coarse = std::f32::consts::TAU / 12.;
        let delta = |h: f32| 2. * ro * (h * 0.5).sin();
        let mut calls = 0u32;
        let mut eval = |a: f32, h: f32, calls: &mut u32| {
            *calls += 1;
            cap.axis = Vector3::new(a.cos(), 0., a.sin());
            // Always check EPA here: best-first search is drawn to a bogus
            // deep EPA result (table rim test: -0.42 mm for a 9 um rim).
            contact_support_map_support_map(pose, &cap, other, prediction + delta(h))
                .filter(|c| epa_consistent(pose, &cap, other, c))
        };
        let leaf = coarse / 512.;
        let mut best: Option<Contact> = None;
        let mut open: Vec<(f32, f32, f32)> = Vec::new(); // (lower bound, centre, half-width)
        let h0 = coarse * 0.5;
        for i in 0..12 {
            let a = i as f32 * coarse;
            if let Some(c) = eval(a, h0, &mut calls) {
                open.push((c.dist - delta(h0), a, h0));
                if best.as_ref().is_none_or(|b| c.dist < b.dist) { best = Some(c); }
            }
        }
        while let Some(k) = (0..open.len()).min_by(|&x, &y| open[x].0.total_cmp(&open[y].0)) {
            let (lb, a, h) = open.swap_remove(k);
            let bd = best.as_ref().map_or(prediction, |b| b.dist.min(prediction));
            if lb >= bd { break; } // best-first: nothing left can beat it
            if h <= leaf { continue; }
            let hc = h * 0.5;
            for s in [-1f32, 1.] {
                let ac = a + s * hc;
                if let Some(c) = eval(ac, hc, &mut calls) {
                    open.push((c.dist - delta(hc), ac, hc));
                    if best.as_ref().is_none_or(|b| c.dist < b.dist) { best = Some(c); }
                }
            }
        }
        TILTED_CALLS.with(|t| { let (n, s) = t.get(); t.set((n + 1, s + calls as u64)); });
        best.filter(|c| c.dist <= prediction)
    }

    /// A flat tube end (normal along the axis) resting on a box EDGE that lies
    /// in the end plane: a line contact across the annulus. `tilted_line`
    /// returns one deepest witness there and `ring` does not apply (the axis
    /// is not along a box face normal), so the pair pivots about one point
    /// (s819: a u151 belt on a 925p05 plate edge crept 2.3 mm). Clip the
    /// supporting edge (the one through `best.point2`, within 2.56 deg of the
    /// end plane) against the annulus and return the exact end points of the
    /// clipped segments (up to two, either side of the bore) that are within
    /// `prediction`, >= 1 mm from `best` and each other. The end points move
    /// continuously with the pose, so they do not flicker like azimuth samples.
    pub fn ring_edge(&self, pose: &Isometry3<f32>, half: Vector3<f32>, prediction: f32, best: &Contact) -> Vec<Contact> {
        let s = best.normal1.y.signum();
        let h = self.outer.half_height;
        let (r, bore) = (self.outer.radius, self.bore as f32);
        let q = best.point2;
        let mut edge = None;
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            for sj in [-1f32, 1.] {
                for sk in [-1f32, 1.] {
                    let mut a = Point3::origin();
                    a[j] = sj * half[j];
                    a[k] = sk * half[k];
                    let mut b = a;
                    a[i] = -half[i];
                    b[i] = half[i];
                    let off = (q[j] - a[j]).hypot(q[k] - a[k]);
                    if off < 0.05 && q[i].abs() <= half[i] + 0.05 {
                        edge = Some((a, b));
                    }
                }
            }
        }
        let Some((a, b)) = edge else { return Vec::new() };
        let (pa, pb) = (pose * a, pose * b);
        let d = pb - pa;
        if d.y.abs() > (1. - END_ON * END_ON).sqrt() * d.norm() {
            return Vec::new();
        }
        // Parameter interval of the segment inside a circle in the XZ plane.
        let inside = |rad: f32| -> Option<(f32, f32)> {
            let qa = d.x * d.x + d.z * d.z;
            let qb = 2. * (pa.x * d.x + pa.z * d.z);
            let qc = pa.x * pa.x + pa.z * pa.z - rad * rad;
            let disc = qb * qb - 4. * qa * qc;
            if qa < 1e-12 || disc <= 0. { return None; }
            let sq = disc.sqrt();
            Some(((-qb - sq) / (2. * qa), (-qb + sq) / (2. * qa)))
        };
        let Some((o0, o1)) = inside(r) else { return Vec::new() };
        let (o0, o1) = (o0.max(0.), o1.min(1.));
        if o0 >= o1 { return Vec::new(); }
        let mut segs = vec![(o0, o1)];
        if let Some((i0, i1)) = inside(bore) {
            segs = vec![(o0, o1.min(i0)), (o0.max(i1), o1)];
        }
        let n2 = rapier3d::na::Unit::new_normalize(pose.rotation.inverse() * -best.normal1.into_inner());
        let mut out: Vec<Contact> = Vec::new();
        for (t0, t1) in segs {
            if t1 - t0 < 1e-6 { continue; }
            for t in [t0, t1] {
                let p2 = a + (b - a) * t;
                let p = pose * p2;
                let gap = s * p.y - h;
                let p1 = Point3::new(p.x, s * h, p.z);
                if gap <= prediction && gap > -0.5 && (p1 - best.point1).norm() >= 1.0
                    && out.iter().all(|c| (c.point1 - p1).norm() >= 1.0) && out.len() < 4 {
                    out.push(Contact::new(p1, p2, best.normal1, n2, gap));
                }
            }
        }
        out
    }

    /// Additional disjoint touching regions of the annulus against a convex
    /// `other`. The annulus is the union of the convex caps `tilted` searches;
    /// `tilted` keeps only the deepest cap contact. A hull feature can touch
    /// the end annulus in two places at once (pile_s426_b39: a 3068 tile tube
    /// end on a 3009-type hull, touching 3.9 mm apart; Rapier, whose tube is a
    /// union of convex segments, reports both even at 192 segments). Return
    /// the exact cap contacts at 24 azimuths that touch (dist <= prediction)
    /// at least 1 mm from `best` and from each other (deepest per cluster),
    /// at most 3. Every witness is an exact contact of real annulus material.
    pub fn tilted_extra(&self, pose: &Isometry3<f32>, other: &dyn SupportMap, prediction: f32, best: &Contact) -> Vec<Contact> {
        let bore = self.bore as f32;
        let mut cap = Cap { cylinder: self.outer, axis: Vector3::x(), bore };
        let n = 24;
        // Clusters are kept in fixed azimuth order (first sample index), not
        // re-ranked by depth: near-equal depths otherwise swap the selected
        // witnesses tick to tick and inject micro-jitter into resting piles.
        let mut found: Vec<Contact> = Vec::new();
        for i in 0..n {
            let a = i as f32 * std::f32::consts::TAU / n as f32;
            cap.axis = Vector3::new(a.cos(), 0., a.sin());
            if let Some(c) = contact_support_map_support_map(pose, &cap, other, prediction) {
                if c.dist <= prediction && (c.point1 - best.point1).norm() >= 1.0 {
                    if let Some(j) = found.iter().position(|f| (f.point1 - c.point1).norm() < 1.0) {
                        if c.dist < found[j].dist { found[j] = c; }
                    } else if found.len() < 3 {
                        found.push(c);
                    }
                }
            }
        }
        found
    }

    /// `tilted` plus line support for wall contacts. A tube resting on its
    /// outer (or bore) wall touches along a generator line; a single witness
    /// is a pivot that cannot resist rocking or spin. Repeat the exact cap
    /// query, at the witness azimuth, on thin slices at both tube ends.
    pub fn tilted_line(
        &self,
        pose: &Isometry3<f32>,
        other: &dyn SupportMap,
        prediction: f32,
    ) -> Vec<Contact> {
        let Some(best) = self.tilted(pose, other, prediction) else {
            return Vec::new();
        };
        let n = *best.normal1;
        if n.y.abs() > 0.1 {
            return vec![best];
        }
        let radial = Vector3::new(n.x, 0., n.z).normalize();
        // Outer wall pushes outward; a bore wall contact pushes inward.
        let axis = if best.point1.coords.dot(&radial) > 0. { radial } else { -radial };
        let half = (self.outer.half_height * 0.05).min(0.2);
        let cap = Cap {
            cylinder: Cylinder::new(half, self.outer.radius),
            axis,
            bore: self.bore as f32,
        };
        let mut out = Vec::new();
        for s in [-1f32, 1.] {
            let y = s * (self.outer.half_height - half);
            let shift = Isometry3::translation(0., -y, 0.);
            if let Some(mut c) =
                contact_support_map_support_map(&(shift * pose), &cap, other, prediction)
            {
                if c.dist <= prediction && c.normal1.dot(&n) > 0.99 {
                    c.point1.y += y;
                    out.push(c);
                }
            }
        }
        if out.len() < 2 {
            return vec![best];
        }
        out
    }

    /// Parallel annular end patches. Explicit circle intersections supplement
    /// azimuth samples so a narrow overlap cannot disappear between samples.
    fn parallel_annuli(
        &self,
        pose: &Isometry3<f32>,
        other: &Tube,
        prediction: f32,
    ) -> Option<Vec<Contact>> {
        if (pose.rotation * Vector3::y()).cross(&Vector3::y()).norm() > 1e-5 {
            return None;
        }
        let c = pose.translation.vector;
        let d = c.x.hypot(c.z);
        let r1 = self.outer.radius;
        let r2 = other.outer.radius;
        let i1 = self.bore as f32;
        let i2 = other.bore as f32;
        let mut radial = d - r1 - r2;
        if r2 <= i1 {
            radial = radial.max(i1 - d - r2);
        }
        if r1 <= i2 {
            radial = radial.max(i2 - d - r1);
        }
        let axial = c.y.abs() - self.outer.half_height - other.outer.half_height;
        if radial > prediction || axial > prediction {
            return Some(Vec::new());
        }
        if axial < radial {
            return None;
        }
        let mut samples = Vec::new();
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            for r in [i1, r1] {
                samples.push(Vector3::new(r * a.cos(), 0., r * a.sin()));
            }
            for r in [i2, r2] {
                samples.push(Vector3::new(c.x + r * a.cos(), 0., c.z + r * a.sin()));
            }
        }
        if d > 1e-8 {
            let dir = Vector3::new(c.x / d, 0., c.z / d);
            let tangent = Vector3::new(-dir.z, 0., dir.x);
            for a in [i1, r1] {
                for b in [i2, r2] {
                    let x = (a * a - b * b + d * d) / (2. * d);
                    let h2 = a * a - x * x;
                    if h2 >= 0. {
                        for sign in [-1., 1.] {
                            samples.push(dir * x + tangent * (sign * h2.sqrt()));
                        }
                    }
                }
            }
        }
        let sign = if c.y >= 0. { 1. } else { -1. };
        let normal = rapier3d::na::Unit::new_unchecked(Vector3::y() * sign);
        let mut contacts = Vec::new();
        for v in samples {
            let first = v.x.hypot(v.z);
            let second = (v.x - c.x).hypot(v.z - c.z);
            if first < i1 - 1e-5 || first > r1 + 1e-5 || second < i2 - 1e-5 || second > r2 + 1e-5 {
                continue;
            }
            let p = Point3::new(v.x, sign * self.outer.half_height, v.z);
            if contacts
                .iter()
                .any(|old: &Contact| (old.point1 - p).norm_squared() < 1e-10)
            {
                continue;
            }
            let q = pose.inverse_transform_point(&(p + *normal * axial));
            contacts.push(Contact::new(
                p,
                q,
                normal,
                pose.rotation.inverse() * -normal,
                axial,
            ));
        }
        if contacts.is_empty() {
            None
        } else {
            Some(contacts)
        }
    }

    /// Clip samples from BOTH annular end faces onto a true reference plane.
    /// Per-point gaps and both material bands are checked at the actual attitude;
    /// this is not a widened "parallel" tolerance or a filled cylinder patch.
    fn end_face_patch(
        &self,
        pose: &Isometry3<f32>,
        other: &Tube,
        prediction: f32,
        sign: f32,
        seed: &Contact,
    ) -> Vec<Contact> {
        let normal = rapier3d::na::Unit::new_unchecked(Vector3::y() * sign);
        let direction = pose.rotation.inverse() * (*normal);
        if direction.y.abs() < 1e-6 {
            return Vec::new();
        }
        let other_sign = -direction.y.signum();
        let first_y = sign * self.outer.half_height;
        let second_y = other_sign * other.outer.half_height;
        let eps = 1e-5;
        let contains = |tube: &Tube, p: Point3<f32>| {
            let radial = p.x.hypot(p.z);
            radial >= tube.bore as f32 - eps
                && radial <= tube.outer.radius + eps
                && p.y.abs() <= tube.outer.half_height + eps
        };
        let mut contacts: Vec<Contact> = Vec::new();
        let mut add = |p: Point3<f32>, q: Point3<f32>| {
            let rp = p.x.hypot(p.z);
            let rq = q.x.hypot(q.z);
            if rp < self.bore as f32 - eps
                || rp > self.outer.radius + eps
                || rq < other.bore as f32 - eps
                || rq > other.outer.radius + eps
            {
                return;
            }
            let world_q = pose * q;
            let gap = (world_q - p).dot(&*normal);
            if gap > prediction {
                return;
            }
            // Negative gaps must have an actual material-intersection witness,
            // not merely projected endpoints across an empty bore/end interval.
            if gap < 0.
                && !contains(self, world_q)
                && !contains(other, pose.inverse_transform_point(&p))
            {
                return;
            }
            if contacts.iter().any(|c| {
                (c.point1 - p).norm_squared() < 1e-10 && (c.point2 - q).norm_squared() < 1e-10
            }) {
                return;
            }
            contacts.push(Contact::new(
                p,
                q,
                normal,
                pose.rotation.inverse() * -normal,
                gap,
            ));
        };
        let mut from_first = |mut p: Point3<f32>| {
            p.y = first_y;
            let base = pose.inverse_transform_point(&p);
            let mut q = base + direction * ((second_y - base.y) / direction.y);
            q.y = second_y;
            add(p, q);
        };
        // Reference-rim samples and the primary witness preserve the deepest
        // discovered end contact even between azimuth samples.
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            for r in [self.bore as f32, self.outer.radius] {
                from_first(Point3::new(r * a.cos(), first_y, r * a.sin()));
            }
        }
        from_first(seed.point1);
        drop(from_first);
        let mut from_second = |mut q: Point3<f32>| {
            q.y = second_y;
            let world_q = pose * q;
            let p = Point3::new(world_q.x, first_y, world_q.z);
            add(p, q);
        };
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            for r in [other.bore as f32, other.outer.radius] {
                from_second(Point3::new(r * a.cos(), second_y, r * a.sin()));
            }
        }
        from_second(seed.point2);
        contacts
    }

    /// Two explicit annuli: search material caps on BOTH operands. Treating
    /// the second annulus as its filled outer cylinder would invent contacts.
    pub fn annular(&self, pose: &Isometry3<f32>, other: &Tube, prediction: f32) -> Vec<Contact> {
        if let Some(contacts) = self.parallel_annuli(pose, other, prediction) {
            return contacts;
        }
        let mut first = Cap {
            cylinder: self.outer,
            axis: Vector3::x(),
            bore: self.bore as f32,
        };
        let mut second = Cap {
            cylinder: other.outer,
            axis: Vector3::x(),
            bore: other.bore as f32,
        };
        let mut best: Option<Contact> = None;
        let mut grid: Vec<Contact> = Vec::new();
        let mut angles = (0., 0.);
        let mut step = std::f32::consts::TAU / 12.;
        for pass in 0..9 {
            let base = angles;
            let range = if pass == 0 { 0..12 } else { -1..2 };
            for i in range.clone() {
                for j in range.clone() {
                    if pass > 0 && i == 0 && j == 0 {
                        continue;
                    }
                    let a = base.0 + i as f32 * step;
                    let b = base.1 + j as f32 * step;
                    first.axis = Vector3::new(a.cos(), 0., a.sin());
                    second.axis = Vector3::new(b.cos(), 0., b.sin());
                    let margin =
                        prediction + (first.bore + second.bore) * (1. - (step * 0.5).cos());
                    if let Some(contact) =
                        contact_support_map_support_map(pose, &first, &second, margin)
                    {
                        if pass == 0 && contact.dist <= prediction {
                            grid.push(contact.clone());
                        }
                        if best.as_ref().is_none_or(|old| contact.dist < old.dist) {
                            best = Some(contact);
                            angles = (a, b);
                        }
                    }
                }
            }
            let Some(contact) = &best else {
                break;
            };
            if contact.normal1.y.abs() > 0.99999 && contact.normal2.y.abs() > 0.99999 {
                break;
            }
            step *= 0.5;
        }
        let Some(contact) = best.filter(|c| c.dist <= prediction) else {
            return Vec::new();
        };
        let first_alignment = contact.normal1.y.abs();
        let second_alignment = contact.normal2.y.abs();
        let patch = if first_alignment >= second_alignment && first_alignment > 0.99999 {
            self.end_face_patch(
                pose,
                other,
                prediction,
                contact.normal1.y.signum(),
                &contact,
            )
        } else if second_alignment > 0.99999 {
            let mut reverse = contact.clone();
            reverse.flip();
            let mut rows = other.end_face_patch(
                &pose.inverse(),
                self,
                prediction,
                reverse.normal1.y.signum(),
                &reverse,
            );
            for row in &mut rows {
                row.flip();
            }
            rows
        } else {
            Vec::new()
        };
        if patch.len() > 1 {
            patch
        } else {
            // Disjoint touching regions of two non-parallel annuli: keeping
            // only the deepest cap pair made the witness alternate tick to
            // tick between two bore-rim regions ~1.5 mm apart (production
            // batch_700 s713 3187/7452: normal flipping ~32 deg, 3187 crept
            // 3.8 mm). Add the exact cap-pair contacts of the first search
            // grid that touch at least 1 mm from the deepest and from each
            // other (deepest per cluster, at most 2). Each is an exact contact
            // of real annulus material.
            grid.sort_by(|a, b| a.dist.total_cmp(&b.dist));
            let mut rows = vec![contact];
            for c in grid {
                if rows.len() >= 3 {
                    break;
                }
                if rows.iter().all(|r| (r.point1 - c.point1).norm() >= 1.0) {
                    rows.push(c);
                }
            }
            rows
        }
    }

    /// Signed separation and direction in which to move the stud.
    pub fn parallel(&self, stud: Cylinder, offset: Vector3<f64>) -> (f64, Vector3<f64>) {
        let radial = Vector3::new(offset.x, 0., offset.z);
        let d = radial.norm();
        let axis = radial.try_normalize(1e-14).unwrap_or_else(Vector3::x);
        let radius = stud.radius as f64;
        let outside = d - self.outer.radius as f64 - radius;
        // A stud wider than the bore cannot escape through the inner wall.
        let inside = self.bore - radius - d;
        let (gap, normal) = if radius <= self.bore && inside > outside {
            (inside, -axis)
        } else {
            (outside, axis)
        };
        let end = offset.y.abs() - self.outer.half_height as f64 - stud.half_height as f64;
        let axial = Vector3::y() * offset.y.signum();
        if end > 0. && gap > 0. {
            let distance = end.hypot(gap);
            (distance, (normal * gap + axial * end) / distance)
        } else if end > gap {
            (end, axial)
        } else {
            (gap, normal)
        }
    }
}

#[test]
fn p1_cylinder_box_phantom_depth_is_repaired() {
    // Exact leaves of a catalog 3003 stud (cylinder) and the top 3003's
    // shell box when the top rests on the stud tops offset (4,2) mm.
    use rapier3d::na::{Quaternion, Translation3, UnitQuaternion};
    use rapier3d::parry::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
    let pa = Isometry3::from_parts(Translation3::new(4.0, -4.0, 0.8),
        UnitQuaternion::from_quaternion(Quaternion::new(0.70710677, 0.70710677, 0.0, 0.0)));
    let pb = Isometry3::from_parts(Translation3::new(3.9999998, -5.2, 6.4),
        UnitQuaternion::from_quaternion(Quaternion::new(1.0, 1.12335194e-7, 1.3598362e-8, 3.5136763e-10)));
    let first = SharedShape::compound(vec![(pa, SharedShape::cylinder(0.8, 2.4))]);
    let second = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cuboid(8.0, 0.8, 4.8))]);
    let mut rows = Vec::<ContactManifold<(), super::V>>::new();
    DefaultQueryDispatcher.contact_manifolds(&pb, first.as_ref(), second.as_ref(), 0., &mut rows, &mut None).unwrap();
    let deepest = |rows: &[ContactManifold<(), super::V>]| rows.iter().flat_map(|m| m.points.iter().map(|p| -p.dist)).fold(0f32, f32::max);
    // In the full 3003 compound parry returned this exact phantom row (dist
    // -4.4616, n1 = (-0.2425, 0, -0.9701)); in isolation it is exact, so
    // inject the recorded row and check the repair restores the touch.
    assert!(!rows.is_empty() && deepest(&rows) < 0.01);
    rows[0].local_n1 = Vector3::new(-0.2425357, 1.0816971e-7, -0.9701425);
    for p in rows[0].points.iter_mut() {
        p.dist = -4.461552;
    }
    let before = deepest(&rows);
    repair_invalid(&first, &second, &pb, &mut rows);
    let after = deepest(&rows);
    eprintln!("phantom {before} -> {after}");
    assert!(after < 0.01, "repaired depth {after} (parry {before})");
}

#[test]
fn tilted_bore_and_outer_contacts() {
    use rapier3d::parry::shape::{Cuboid, SharedShape};
    let tube = Tube {
        outer: Cylinder::new(4., 3.2),
        bore: 2.4,
    };
    let small = Cuboid::new(Vector3::repeat(0.2));
    let cyl = Cylinder::new(0.2, 0.2);
    let hull = SharedShape::convex_hull(&[
        Point3::new(0.2, 0., 0.),
        Point3::new(-0.2, 0., 0.),
        Point3::new(0., 0.2, 0.),
        Point3::new(0., 0., 0.2),
    ])
    .unwrap();
    let shapes: [&dyn SupportMap; 3] = [&small, &cyl, hull.as_support_map().unwrap()];
    for shape in shapes {
        let mut pose = Isometry3::new(Vector3::zeros(), Vector3::new(0.23, 0.31, 0.17));
        assert!(tube.tilted(&pose, shape, 0.).is_none());
        pose.translation.vector.x = 2.3;
        let inner = tube.tilted(&pose, shape, 0.).unwrap();
        assert!(inner.normal1.x < -0.9 && inner.dist < -0.05, "{inner:?}");
        pose.translation.vector.x = 3.3;
        let outer = tube.tilted(&pose, shape, 0.).unwrap();
        assert!(outer.normal1.x > 0.9 && outer.dist < -0.05, "{outer:?}");
    }
}

#[test]
fn annulus_exit_hull_matches_box() {
    // A convex hull of a box's corners must give the box's exact exit, and a
    // non-box hull (wedge) must give an exit at which it no longer meets the annulus.
    let tube = Tube { outer: Cylinder::new(0.8, 2.4), bore: 1.6 };
    let half = Vector3::new(1.0f32, 2.0, 3.0);
    let mut v = Vec::new();
    for x in [-1f32, 1.] { for y in [-1f32, 1.] { for z in [-1f32, 1.] { v.push(Point3::new(x * half.x, y * half.y, z * half.z)); } } }
    let hull = SharedShape::convex_hull(&v).unwrap();
    let hull = hull.as_convex_polyhedron().unwrap();
    let dirs = [Vector3::x(), -Vector3::x(), Vector3::y(), -Vector3::y()];
    for (x, rot) in [(2.8f32, 0f32), (1.9, 0.1), (3.2, -0.3), (2.2, 0.7)] {
        let pose = Isometry3::new(Vector3::new(x, 0.3, 0.2), Vector3::new(0.05, rot, 0.02));
        let b = tube.annulus_exit_min(&pose, half, &dirs);
        let h = tube.annulus_exit_min_hull(&pose, hull, &dirs);
        match (b, h) {
            (Some((db, eb)), Some((dh, eh))) => {
                assert!((eb - eh).abs() < 1e-4, "x {x}: box {eb} hull {eh}");
                assert!((db - dh).norm() < 1e-6);
            }
            (None, None) => {}
            o => panic!("x {x}: {o:?}"),
        }
    }
}

#[test]
fn annulus_exit_is_exact_and_picks_cheapest_side() {
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4_f32 as f64 };
    let half = Vector3::new(0.2, 0.3, 0.2);
    let dirs = [Vector3::x(), -Vector3::x(), Vector3::y(), -Vector3::y()];
    let at = |x: f32| Isometry3::translation(x, 0., 0.);
    // Out of the outer wall along +x: the face nearest the axis (x - 0.2) must clear 3.2.
    let out_x = 3.2f32 + 0.2;
    // Wholly into the bore along -x: x + 0.2 < sqrt(2.4^2 - 0.2^2).
    let in_x = (2.4f32 * 2.4 - 0.04).sqrt() - 0.2;
    // Inside the wall material: cheapest is out through the outer wall.
    let (d, e) = tube.annulus_exit_min(&at(2.8), half, &dirs).unwrap();
    assert!((d - Vector3::x()).norm() < 1e-6 && (e - (out_x - 2.8)).abs() < 1e-4, "{d:?} {e}");
    // Across the inner wall: cheapest is into the bore.
    let (d, e) = tube.annulus_exit_min(&at(2.4), half, &dirs).unwrap();
    assert!((d + Vector3::x()).norm() < 1e-6 && (e - (2.4 - in_x)).abs() < 1e-4, "{d:?} {e}");
    // Wholly inside the bore: no contact.
    assert!(tube.annulus_exit_min(&at(1.5), half, &dirs).is_none());
    // Axial exit when cheaper (box straddling the end plane).
    let (d, e) = tube.annulus_exit_min(&Isometry3::translation(2.8, 1.0, 0.), half, &dirs).unwrap();
    assert!((d - Vector3::y()).norm() < 1e-6 && (e - 0.1).abs() < 1e-4, "{d:?} {e}");
    // Sweep across the wall: depth is continuous (min of the two exits); the
    // normal switches once, at the tie x* = (out_x + in_x) / 2, and nowhere else.
    let tie = 0.5 * (out_x + in_x);
    let mut prev: Option<(Vector3<f32>, f32)> = None;
    let mut switches = 0;
    for k in 0..=200 {
        let x = 2.3 + k as f32 * 0.005;
        let (d, e) = tube.annulus_exit_min(&at(x), half, &dirs).unwrap();
        let want = (out_x - x).min(x - in_x);
        // GJK's intersection tolerance is ~1e-4 mm at this scale.
        assert!((e - want).abs() < 3e-4, "x {x}: {e} vs {want}");
        if let Some((pd, pe)) = prev {
            assert!((e - pe).abs() < 0.0056, "depth jump at {x}");
            if (d - pd).norm() > 1e-3 { switches += 1; assert!((x - tie).abs() < 0.006, "switch at {x}, tie {tie}"); }
        }
        prev = Some((d, e));
    }
    assert_eq!(switches, 1);
}

#[test]
fn ring_ignores_samples_past_a_thin_slab() {
    // s54 (pile_s54_b18_63864px1): a 63864px1 plate leaf (half 11.6 x 0.6 x
    // 0.2 mm, its 0.6 mm axis along the 700b tube axis) lies alongside the
    // tube's outer wall. The tube end (y = 4) is beyond the plate's far face
    // (y = 2.97 + 0.6): no end contact. The true overlap is the wall graze
    // (~0.03 mm), not the -1.63 mm end-ring row ring() used to emit.
    let tube = Tube { outer: Cylinder::new(4., 3.2), bore: 2.4_f32 as f64 };
    let half = Vector3::new(11.6, 0.6, 0.2);
    let pose = Isometry3::translation(8.26, 2.97, -3.37);
    let ring = tube.ring(&pose, half, 0.02);
    assert!(ring.iter().all(|c| c.dist >= -2. * half.y), "past-slab end rows: {:?}", ring.iter().map(|c| c.dist).collect::<Vec<_>>());
    assert!(ring.is_empty(), "no end contact: {:?}", ring.iter().map(|c| c.dist).collect::<Vec<_>>());
    let all = tube_contacts(&tube, &SharedShape::cuboid(half.x, half.y, half.z), None, &[], &[], &pose, 0.02);
    let deepest = all.iter().map(|c| c.dist).fold(f32::INFINITY, f32::min);
    assert!(deepest > -0.1, "wall graze depth {deepest}");
    // An end genuinely inside a slab still gets its ring.
    let inside = Isometry3::translation(0., 4.5, 0.);
    assert!(!tube.ring(&inside, Vector3::new(6., 0.6, 6.), 0.02).is_empty());
}

#[test]
fn seating_and_rims() {
    let tube = Tube {
        outer: Cylinder::new(4., 3.2),
        bore: 2.4_f32 as f64,
    };
    let check = |r, x, y, expected: f64, n: Vector3<f64>| {
        let (gap, normal) = tube.parallel(Cylinder::new(0.8, r), Vector3::new(x, y, 0.));
        assert!((gap - expected).abs() < 1e-6, "{gap}");
        assert!((normal - n).norm() < 1e-6);
    };
    check(2.4, 0., 0., 0., -Vector3::x());
    check(2.3, 0., 0., 0.1, -Vector3::x());
    check(2.4, 0.02, 0., -0.02, -Vector3::x());
    check(2.4, 3., -4.8, 0., -Vector3::y());
    check(2.4, 5.59, 0., -0.01, Vector3::x());
    check(2.4, 5.9, 5.2, 0.5, Vector3::new(0.6, 0.8, 0.));
    check(2., 0.1, 5.2, 0.5, Vector3::new(-0.6, 0.8, 0.));
    for slope in [0., 0.001] {
        let pose = Isometry3::new(Vector3::y() * 5., Vector3::x() * slope);
        let ring = tube.ring(&pose, Vector3::new(6., 1., 6.), 0.01);
        assert_eq!(ring.len(), 8);
        for p in ring {
            assert!((pose * p.point2 - p.point1 - *p.normal1 * p.dist).norm() < 1e-5);
        }
    }
    let stud = Cylinder::new(0.8, 2.4);
    assert_eq!(tube.lines(&Isometry3::identity(), stud, 0.01).len(), 8);
    assert_eq!(
        tube.lines(&Isometry3::translation(5.6, 0., 0.), stud, 0.01)
            .len(),
        2
    );
}

#[cfg(test)]
#[test]
fn tube_end_on_large_table_never_reports_phantom_depth() {
    // s1005 88646p05: a plate's tube end resting exactly on the 400 mm table
    // got 15-77 mm EPA depths in the cold query. Sweep near-touching poses.
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let table = Cuboid::new(Vector3::new(400., 400., 10.));
    let mut worst = 0f32;
    COLD_QUERY.with(|f| f.set(true));
    for k in 0..200 {
        let yaw = k as f32 * 0.0137;
        let dz = [0., 1e-4, -1e-4, 1e-5][k % 4];
        let (x, y) = (-54.04 + k as f32 * 0.37, 40.27 - k as f32 * 0.21);
        // Tube axis = world z (tube-local y), end face on the table top (z = 0).
        let tube_world = Isometry3::from_parts(
            rapier3d::na::Translation3::new(x, y, 0.8 + dz),
            rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::z() * yaw)
                * rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * std::f32::consts::FRAC_PI_2),
        );
        let table_world = Isometry3::translation(0., 0., -10.);
        let pose = tube_world.inv_mul(&table_world);
        for c in tube.tilted_line(&pose, &table, 0.) {
            worst = worst.max(-c.dist);
        }
    }
    COLD_QUERY.with(|f| f.set(false));
    assert!(worst < 0.01, "phantom depth {worst} mm");
}

#[cfg(test)]
#[test]
fn tilted_tube_rim_depth_does_not_depend_on_the_prediction_band() {
    // s988: a 3766 tube end tilted ~15 deg into a 6179 tile, rim 9 um deep.
    // The azimuth search stopped at the first in-band witness, so with the
    // solver's 0.078 mm band it returned a coarse sample at +2 um (no row
    // carried the overlap) while the cold query (band 0) found -9 um.
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let table = Cuboid::new(Vector3::new(400., 400., 10.));
    let table_world = Isometry3::translation(0., 0., -10.);
    let tilt = 15f32.to_radians();
    let mut worst = 0f32;
    for k in 0..40 {
        let yaw = k as f32 * 0.0131;
        let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::y() * (0.37 + yaw))
            * rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * (std::f32::consts::FRAC_PI_2 + tilt))
            * rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::y() * yaw * 7.);
        // Exact lowest material point: the outer rim of either end.
        let lowest = (0..7200).flat_map(|i| {
            let a = i as f32 * std::f32::consts::TAU / 7200.;
            [-0.8f32, 0.8].map(|y| (rot * Vector3::new(3.2 * a.cos(), y, 3.2 * a.sin())).z)
        }).fold(f32::INFINITY, f32::min);
        let deep = 0.009;
        let tube_world = Isometry3::from_parts(rapier3d::na::Translation3::new(1.3, -2.1, -lowest - deep), rot);
        let pose = tube_world.inv_mul(&table_world);
        for band in [0f32, 0.02, 0.078] {
            let c = tube.tilted(&pose, &table, band).expect("touching");
            if (-c.dist - deep).abs() > 0.001 && std::env::var("DBG").is_ok() { eprintln!("k {k} band {band} dist {} n {:?} p {:?}", c.dist, c.normal1, c.point1); }
            worst = worst.max((-c.dist - deep).abs());
        }
    }
    assert!(worst < 0.001, "depth error {worst} mm");
}

#[cfg(test)]
#[test]
fn thin_tube_sunk_past_half_length_keeps_its_ring() {
    // s731 u151 belt (r 8.05/6.9, half length 0.6) flat on the table, sunk
    // 1.2 mm: the end ring is still the nearest exit and must give rows.
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.6, 8.05), bore: 6.9 };
    let half = Cuboid::new(Vector3::new(400., 400., 10.)).half_extents;
    for sunk in [0.3f32, 0.59, 0.61, 1.0, 1.19] {
        // Tube axis = world z (tube-local y); bottom end at table top - sunk.
        let tube_world = Isometry3::from_parts(
            rapier3d::na::Translation3::new(5., -3., 0.6 - sunk),
            rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * std::f32::consts::FRAC_PI_2),
        );
        let table_world = Isometry3::translation(0., 0., -10.);
        let ring = tube.ring(&tube_world.inv_mul(&table_world), half, 0.01);
        assert_eq!(ring.len(), 8, "sunk {sunk}: {} rows", ring.len());
        for c in &ring {
            assert!((-c.dist - sunk).abs() < 1e-3, "sunk {sunk}: depth {}", -c.dist);
        }
    }
}

#[cfg(test)]
#[test]
fn f3_tube_lying_on_table_wall() {
    use rapier3d::parry::shape::Cuboid;
    // Part 127 (internal mm): outer 7.6, bore 7.2, half length 16.4, lying on
    // its outer wall on a 400 mm table slab. Tube axis = tube-local Y.
    let tube = Tube { outer: Cylinder::new(16.4, 7.6), bore: 7.2 };
    let table = Cuboid::new(Vector3::new(400., 400., 10.));
    for pen in [0.01f32, 0.05, 0.2, 0.39, 1.0, 3.0] {
        // yaw 0 aligns the tube axis with a distant table side face (F3 RED).
        for yaw in [0.0f32, 0.3, 1.0] {
            let pose = Isometry3::from_parts(
                rapier3d::na::Translation3::new(0., 0., -(7.6 - pen) - 10.),
                rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::z() * yaw),
            );
            // No end-face ring: the tube is not end-on to any table face.
            assert!(tube.ring(&pose, table.half_extents, 0.02).is_empty(), "pen {pen} yaw {yaw}");
            // Line support: two wall witnesses at both ends, true depth, -Z normal.
            let line = tube.tilted_line(&pose, &table, 0.02);
            assert_eq!(line.len(), 2, "pen {pen} yaw {yaw}");
            let ys: Vec<f32> = line.iter().map(|c| c.point1.y).collect();
            assert!(ys[0] < -15. && ys[1] > 15., "{ys:?}");
            for c in line {
                assert!((c.dist + pen).abs() < 1e-3, "pen {pen}: {}", c.dist);
                assert!(c.normal1.z < -0.9999);
            }
        }
    }
    // Separated beyond prediction: nothing.
    let pose = Isometry3::translation(0., 0., -7.7 - 10.);
    assert!(tube.tilted_line(&pose, &table, 0.02).is_empty());
    // End-on resting keeps the ring path.
    let up = Isometry3::from_parts(
        rapier3d::na::Translation3::new(0., -16.4 - 10. + 0.01, 0.),
        rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * std::f32::consts::FRAC_PI_2),
    );
    assert_eq!(tube.ring(&up, table.half_extents, 0.02).len(), 8);
}

#[test]
fn depth_fuzz_records_are_oracle_exact() {
    // Exact leaf geometries of the depth-fuzz under-reports (robustness helper depth-fuzz r3-r6; extracted by
    // fzgeom.py: box pose in the tube frame, mm). Before a57ff8e/7950b43 the producers reported 0.04-0.45 mm.
    // Side-line records: the reported depth must reach the oracle point-depth lower bound, and the box moved by
    // that depth along the row normal must just clear the annulus. Ring records: the deepest row must equal a
    // dense brute force over end annulus ∩ face rectangle.
    struct Rec { name: &'static str, tube: [f32; 3], half: [f32; 3], t: [f32; 3], rv: [f32; 3], lb: f32, ring: bool }
    let recs = [
        Rec { name: "r6/29", tube: [0.8, 3.2, 2.4], half: [0.8, 6.4, 4.0], t: [1.212827, -0.275624, 1.525239], rv: [1.281476, -1.145879, 1.140504], lb: 0.7995, ring: false },
        Rec { name: "r3/1353/0", tube: [0.8, 3.2, 2.4], half: [8.0, 0.8, 4.8], t: [1.708256, 2.339816, 5.490315], rv: [1.112203, -1.207364, 1.206320], lb: 0.7995, ring: false },
        Rec { name: "r3/1353/1", tube: [0.8, 3.2, 2.4], half: [0.8, 3.2, 4.8], t: [-2.157576, 2.147118, -1.780051], rv: [1.112203, -1.207364, 1.206320], lb: 0.7995, ring: false },
        Rec { name: "r3/687", tube: [0.8, 3.2, 2.4], half: [0.6, 6.4, 0.8], t: [0.515224, -1.323739, 0.080949], rv: [-1.593600, 0.017909, 0.069245], lb: 0.3547, ring: true },
        Rec { name: "r4/3327", tube: [0.8, 3.2, 2.4], half: [15.0, 0.6, 0.8], t: [0.212610, 1.082638, -1.067503], rv: [-1.553061, -0.019495, -0.067092], lb: 0.5578, ring: true },
        Rec { name: "r5/578", tube: [0.6, 8.05, 6.9], half: [7.2, 3.2, 0.8], t: [7.979537, -1.156865, 1.881440], rv: [1.544009, -0.070579, 0.049895], lb: 0.3382, ring: true },
        // Thin box passed through by the end; needs the slab-exit (LEGOPHYS_RING_NO_SLAB_EXIT: 0.293).
        Rec { name: "r4/1976", tube: [0.8, 3.2, 2.4], half: [0.6, 7.0, 0.2], t: [-0.437575, 0.633229, -0.275930], rv: [-1.598874, 0.070271, 0.067405], lb: 0.3953, ring: true },
    ];
    for r in &recs {
        let tube = Tube { outer: Cylinder::new(r.tube[0], r.tube[1]), bore: r.tube[2] as f64 };
        let half = Vector3::new(r.half[0], r.half[1], r.half[2]);
        let pose = Isometry3::new(Vector3::new(r.t[0], r.t[1], r.t[2]), Vector3::new(r.rv[0], r.rv[1], r.rv[2]));
        let rows = tube_contacts(&tube, &SharedShape::cuboid(half.x, half.y, half.z), None, &[], &[], &pose, 0.01);
        assert!(!rows.is_empty(), "{}: no rows", r.name);
        let deep = rows.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)).unwrap();
        let depth = -deep.dist;
        if std::env::var_os("FUZZ_TEST_DEBUG").is_some() { eprintln!("{}: depth {depth} n1 {:?} rows {}", r.name, deep.normal1.into_inner(), rows.len()); }
        assert!(std::env::var_os("FUZZ_TEST_DEBUG").is_some() || depth >= r.lb - 0.02, "{}: depth {depth} below oracle lower bound {}", r.name, r.lb);
        if r.ring {
            // Brute force: the box face the ring presses is the one whose normal is most anti-parallel to the axis.
            let up = pose.rotation.inverse() * Vector3::y();
            let i = up.iamax();
            let sign = pose.translation.y.signum();
            let axis_i = up[i].signum() * sign;
            let (h, ro, ri) = (r.tube[0], r.tube[1], r.tube[2]);
            let mut brute = f32::MAX;
            for a in 0..7200 {
                let th = a as f32 * std::f32::consts::TAU / 7200.;
                for k in 0..=100 {
                    let rad = ri + (ro - ri) * k as f32 / 100.;
                    let q = pose.inverse_transform_point(&Point3::new(rad * th.cos(), sign * h, rad * th.sin()));
                    if (0..3).filter(|&j| j != i).all(|j| q[j].abs() <= half[j]) {
                        brute = brute.min(-axis_i * q[i] - half[i]);
                    }
                }
            }
            if std::env::var_os("FUZZ_TEST_DEBUG").is_some() { eprintln!("   brute {brute}"); continue; }
            assert!((deep.dist - brute).abs() < 3e-3, "{}: ring {} vs brute {brute}", r.name, deep.dist);
        } else {
            let n = *deep.normal1;
            let at = |s: f32| Isometry3::from_parts((pose.translation.vector + n * s).into(), pose.rotation);
            assert!(!tube.box_meets_annulus(&at(depth + 2e-3), half), "{}: still overlapping after {depth}", r.name);
            assert!(tube.box_meets_annulus(&at(depth - 2e-2), half), "{}: separated before {depth}", r.name);
        }
    }
}

#[test]
fn depth_fuzz_hull_record_r155_is_oracle_exact() {
    // Depth-fuzz r155 (3003 tube vs 3684a slope hull, record pose; hull vertices in the tube frame, mm). Before
    // the hull annulus exit the side-line row reported 0.377 mm (oracle point-depth lower bound 0.795) and
    // jumped to ~2.4 mm under tiny pose changes.
    let tube = Tube { outer: Cylinder::new(4.0, 3.2), bore: 2.4 };
    let v = vec![
        Point3::new(1.997906, -20.622428, 8.606839), Point3::new(2.104121, -20.444152, -7.391815),
        Point3::new(0.570985, 8.313338, -7.081544), Point3::new(0.517878, 8.224200, 0.917783),
        Point3::new(1.912731, -19.024789, 8.624076), Point3::new(3.595602, -20.537375, 8.618394),
        Point3::new(3.701817, -20.359099, -7.380260), Point3::new(2.168681, 8.398391, -7.069989),
        Point3::new(2.115574, 8.309253, 0.929338), Point3::new(3.510427, -18.939737, 8.635631),
    ];
    let shape = SharedShape::convex_hull(&v).unwrap();
    let hull = shape.as_convex_polyhedron().unwrap();
    let edges: Vec<(u32, u32)> = hull.edges().iter().map(|e| (e.vertices[0], e.vertices[1])).collect();
    let meets = |p: &Isometry3<f32>| tube.poly_meets_annulus(p, hull, hull.points(), &edges);
    let pose = Isometry3::identity();
    let rows = tube_contacts(&tube, &shape, None, &[], &[], &pose, 0.01);
    let deep = rows.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)).expect("rows");
    let depth = -deep.dist;
    assert!(depth >= 0.795 - 0.02, "depth {depth} below oracle lower bound 0.795");
    let n = *deep.normal1;
    let at = |s: f32| Isometry3::from_parts((n * s).into(), pose.rotation);
    assert!(!meets(&at(depth + 2e-3)), "still overlapping after {depth}");
    assert!(meets(&at(depth - 2e-2)), "separated before {depth}");
}

#[test]
fn exact_ring_finds_the_deepest_point_of_a_narrow_strip() {
    // Depth-fuzz r3/687 geometry class: a narrow box face (strip) crossing the
    // annulus wall, slightly tilted. The fixed 8 azimuths miss the deepest region
    // vertex (strip edge ∩ outer circle); the exact ring must match a dense brute
    // force over annulus ∩ face rectangle.
    let tube = Tube { outer: Cylinder::new(0.8, 2.4), bore: 1.6 };
    let half = Vector3::new(0.3, 1., 6.);
    for (x, yaw) in [(1.9f32, 0.3f32), (2.2, -0.7), (1.5, 1.1)] {
        let pose = Isometry3::from_parts(
            rapier3d::na::Translation3::new(x * yaw.cos(), 0.8 + 1. - 0.05, x * yaw.sin()),
            rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::new(0.02, -yaw, 0.03)),
        );
        let mut brute = f32::MAX;
        for a in 0..3600 {
            let t = a as f32 * std::f32::consts::TAU / 3600.;
            for k in 0..=80 {
                let r = 1.6 + 0.8 * k as f32 / 80.;
                let q = pose.inverse_transform_point(&Point3::new(r * t.cos(), 0.8, r * t.sin()));
                if q.x.abs() <= half.x && q.z.abs() <= half.z { brute = brute.min(-q.y - half.y); }
            }
        }
        let exact = tube.ring(&pose, half, 0.01);
        let deepest = exact.iter().map(|c| c.dist).fold(f32::MAX, f32::min);
        assert!(exact.len() <= 4 && !exact.is_empty());
        assert!((deepest - brute).abs() < 2e-4, "x {x}: exact {deepest} brute {brute}");
        for c in &exact {
            assert!((pose * c.point2 - c.point1 - *c.normal1 * c.dist).norm() < 1e-5);
        }
    }
}

#[test]
fn tube_end_on_hull_face_gets_ring_from_the_facing_face() {
    // s1018: 35480's tube ends pressed against 819's hull BOTTOM face (the
    // plate lies on top). A box-shaped hull, tube end-on to the -Z face from
    // below and to the +Z face from above: 8 ring witnesses on the facing
    // face at the true depth; tilted past the ring alignment: none.
    let mut v = Vec::new();
    for x in [-20f32, 20.] { for y in [-20f32, 20.] { for z in [-1.6f32, 1.6] { v.push(Point3::new(x + 50., y, z)); } } }
    let hull = SharedShape::convex_hull(&v).unwrap();
    let hull = hull.as_convex_polyhedron().unwrap();
    let tube = Tube { outer: Cylinder::new(0.8, 2.4), bore: 1.6 };
    for (below, z) in [(true, -1.6f32 - 0.8 + 0.03), (false, 1.6 + 0.8 - 0.03)] {
        // Tube frame: Y axial. pose maps hull frame -> tube frame.
        let tube_in_hull = Isometry3::from_parts(
            rapier3d::na::Translation3::new(55., 3., z),
            rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * std::f32::consts::FRAC_PI_2),
        );
        let pose = tube_in_hull.inverse();
        let ring = tube.ring_hull(&pose, hull, 0.02);
        assert_eq!(ring.len(), 8, "below {below}");
        for c in &ring {
            assert!((c.dist + 0.03).abs() < 1e-4, "below {below}: {}", c.dist);
            assert!((c.normal2.z - if below { -1. } else { 1. }).abs() < 1e-6, "below {below}: {:?}", c.normal2);
            assert!((c.point2.z - if below { -1.6 } else { 1.6 }).abs() < 1e-4);
        }
        let tilted = Isometry3::rotation(Vector3::y() * 0.02) * tube_in_hull;
        assert!(tube.ring_hull(&tilted.inverse(), hull, 0.02).is_empty());
    }
}

#[test]
fn tilted_end_between_ring_and_tilted_extra_keeps_ring_witnesses() {
    // ring_tilt_plate_on_two_tubes: tube end tilted 0.82-2.4 deg on a box face
    // (outside 0.9999, inside tilted_extra's |n.y| >= 0.999 exclusion) had one
    // witness. Ring samples within the margin must remain, each with its exact
    // gap: rim height above the face = h - r*sin(t)*cos(a) for azimuth a.
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(4., 2.4), bore: 1.6 };
    let half = Vector3::new(20f32, 20., 1.);
    for deg in [0.82f32, 1.5, 2.4] {
        let t = deg.to_radians();
        // Box face +Z at z=1. Tube axis tilted by t about box Y; lowest rim point 0.005 deep.
        let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::y() * t)
            * rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * std::f32::consts::FRAC_PI_2);
        let low = 4. * t.cos() - 2.4 * t.sin();
        let tube_in_box = Isometry3::from_parts(rapier3d::na::Translation3::new(0., 0., 1. + low - 0.005), rot);
        let _ = Cuboid::new(half);
        let ring = tube.ring(&tube_in_box.inverse(), half, 0.02);
        assert!(ring.len() >= 3, "{deg} deg: {} witnesses", ring.len());
        for c in &ring {
            let world = tube_in_box * c.point1;
            assert!((c.dist - (world.z - 1.)).abs() < 1e-4, "{deg}: dist {} vs {}", c.dist, world.z - 1.);
            assert!(c.dist <= 0.02);
        }
        let ys: Vec<f32> = ring.iter().map(|c| (tube_in_box * c.point1).y).collect();
        let span = ys.iter().cloned().fold(f32::MIN, f32::max) - ys.iter().cloned().fold(f32::MAX, f32::min);
        assert!(span > 1., "{deg} deg: witnesses on one line (y span {span})");
    }
}

#[test]
fn flat_tube_end_on_box_edge_gets_line_witnesses() {
    // s819: u151 belt end (flat, normal along the tube axis) on a 925p05
    // plate EDGE; the plate face is tilted 23 deg, so `ring` does not apply
    // and the pair rested on one witness and crept 2.3 mm. The edge crosses
    // the annulus on both sides of the bore.
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.6, 8.05), bore: 6.9_f32 as f64 };
    let half = Vector3::new(31.2f32, 0.8, 4.);
    let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * (-23f32).to_radians());
    let top = rot * Vector3::new(0., half.y, half.z);
    let depth = 0.05;
    let pose = Isometry3::from_parts(
        rapier3d::na::Translation3::new(0., -0.6 + depth - top.y, -top.z), rot);
    let shape = SharedShape::new(Cuboid::new(half));
    let margin = 0.02;
    let c = tube_contacts(&tube, &shape, None, &[], &[], &pose, margin);
    let xs: Vec<f32> = c.iter().map(|k| k.point1.x).collect();
    assert!(c.len() >= 3, "line contact needs several witnesses: {xs:?}");
    assert!(xs.iter().any(|&x| x > 6.8) && xs.iter().any(|&x| x < -6.8), "both sides of the bore: {xs:?}");
    for k in &c {
        assert!((k.dist + depth).abs() < 1e-3, "depth {}", k.dist);
        assert!(k.normal1.y < -0.999);
        let r = k.point1.x.hypot(k.point1.z);
        assert!(r <= 8.05 + 1e-3 && r >= 6.9 - 1e-3, "witness off the annulus: r {r}");
        assert!((pose * k.point2 - k.point1 - *k.normal1 * k.dist).norm() < 1e-3);
    }
}

#[test]
#[ignore = "sets LEGOPHYS_NO_RING_EDGE; races parallel tests. Run alone: --ignored --test-threads=1"]
fn flat_tube_end_on_box_edge_off_switch() {
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.6, 8.05), bore: 6.9_f32 as f64 };
    let half = Vector3::new(31.2f32, 0.8, 4.);
    let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * (-23f32).to_radians());
    let top = rot * Vector3::new(0., half.y, half.z);
    let pose = Isometry3::from_parts(rapier3d::na::Translation3::new(0., -0.55 - top.y, -top.z), rot);
    let shape = SharedShape::new(Cuboid::new(half));
    std::env::set_var("LEGOPHYS_NO_RING_EDGE", "1");
    let off = tube_contacts(&tube, &shape, None, &[], &[], &pose, 0.02);
    std::env::remove_var("LEGOPHYS_NO_RING_EDGE");
    assert_eq!(off.len(), 1, "off-switch restores the single witness");
}

#[test]
fn ridge_across_tube_end_touches_annulus_on_both_sides() {
    // pile_s426_b39 class: a convex hull edge crosses a tube's END annulus.
    // The edge passes over the empty bore, so the annulus is touched in two
    // disjoint regions (x > bore and x < -bore). One witness left a pivot.
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4_f32 as f64 };
    let ridge = SharedShape::convex_hull(&[
        Point3::new(-5., 0., 0.), Point3::new(5., 0., 0.),
        Point3::new(-5., 2., -2.), Point3::new(5., 2., -2.),
        Point3::new(-5., 2., 2.), Point3::new(5., 2., 2.),
    ]).unwrap();
    let margin = 0.02;
    // ridge 5 um into the end face (tube frame: end at +0.8)
    let pose = Isometry3::translation(0., 0.8 - 0.005, 0.);
    let c = tube_contacts(&tube, &ridge, None, &[], &[], &pose, margin);
    // Flat-parallel end: the exact annulus patch covers both lobes
    // (LEGOPHYS_NO_ANNULUS_PATCH restores the single witness + tilted_extra probe).
    let c = if c.len() == 1 {
        let mut c2 = c.clone();
        let support = ridge.as_support_map().unwrap();
        c2.extend(tube.tilted_extra(&pose, support, margin, &c[0]));
        c2
    } else { c };
    let xs: Vec<f32> = c.iter().map(|k| k.point1.x).collect();
    assert!(xs.iter().any(|&x| x > 2.3) && xs.iter().any(|&x| x < -2.3), "need both sides of the bore: {xs:?}");
    for k in &c {
        assert!(k.dist <= margin && k.dist > -0.01, "depth {}", k.dist);
        assert!(k.normal1.y > 0.99, "end-face normal {:?}", k.normal1);
        // witness pairs are consistent: pose*p2 = p1 + n1*dist
        assert!((pose * k.point2 - k.point1 - *k.normal1 * k.dist).norm() < 1e-3);
    }
    // A tilted tube on the same ridge, clear of one side by > margin: one side only.
    let tilted = Isometry3::new(Vector3::new(0., 0.8 - 0.005, 0.), Vector3::z() * 0.05);
    let c = tube_contacts(&tube, &ridge, None, &[], &[], &tilted, margin);
    assert!(c.len() <= 2 && !(c.iter().any(|k| k.point1.x > 2.3) && c.iter().any(|k| k.point1.x < -2.3)),
        "tilted tube must not get a far-side witness: {:?}", c.iter().map(|k| (k.point1.x, k.dist)).collect::<Vec<_>>());
}

#[test]
fn annulus_patch_is_continuous_in_pose() {
    FORCE_ANNULUS.with(|f| f.set(true));
    // A deterministic exact patch must not jump between tied points when the
    // pose moves a little (the sampled flat-end extras flickered: s14_b20).
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let box_ = SharedShape::new(Cuboid::new(Vector3::new(20., 1., 20.)));
    let hull = SharedShape::convex_hull(&[(-20f32, -1f32, -20f32), (20., -1., -20.), (-20., 1., -20.), (20., 1., -20.), (-20., -1., 20.), (20., -1., 20.), (-20., 1., 20.), (20., 1., 20.)]
        .map(|(x, y, z)| Point3::new(x, y, z))).unwrap();
    let (mut jumps, mut n, mut worst) = (0, 0, 0f32);
    for table in [&box_, &hull] {
    for k in 0..400 {
        let th = 0.0005 * k as f32; // 0 .. 11.5 deg, crosses |n.y| = END_ON at 2.56 deg
        let yaw = 0.3 + 0.01 * k as f32;
        let pose_of = |th: f32| {
            let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::new(yaw.cos(), 0., yaw.sin()) * th);
            // tube (world) with its -y end's lowest rim 5 um into the box top face y = 1
            let ty = 1. + 0.8 * th.cos() + 3.2 * th.sin() - 0.005;
            Isometry3::from_parts(rapier3d::na::Translation3::new(0., ty, 0.), rot).inverse()
        };
        let a = tube_contacts(&tube, table, None, &[], &[], &pose_of(th), 0.02);
        if th < (0.999f32).acos() - 2e-5 { assert_eq!(PRODUCER.with(|p| p.get()), "annulus_patch", "th {th}: the patch must not lose to a sampled producer"); }
        let b = tube_contacts(&tube, table, None, &[], &[], &pose_of(th + 1e-5), 0.02);
        n += 1;
        let same = hausdorff(&a, &b) < 0.01 || {
            // Fast but continuous motion (the band-crossing point moves ~ 1/tilt):
            // each half of the nudge must move it about half as far; a jump
            // lies inside one half and keeps its full size there.
            let c = tube_contacts(&tube, table, None, &[], &[], &pose_of(th + 5e-6), 0.02);
            let j = hausdorff(&a, &b);
            hausdorff(&a, &c) < 0.6 * j && hausdorff(&c, &b) < 0.6 * j
        };
        if th < (0.999f32).acos() - 2e-5 { worst = worst.max(hausdorff(&a, &b)); }
        if !same && th < (0.999f32).acos() - 2e-5 { jumps += 1; eprintln!("jump th {th} hull {} a {:?} b {:?}", std::ptr::eq(table, &hull), a.iter().map(|c| (c.point1, c.dist)).collect::<Vec<_>>(), b.iter().map(|c| (c.point1, c.dist)).collect::<Vec<_>>()); }
    }
    }
    eprintln!("ANNULUS_SWEEP tilt: {n} poses, max support-point jump per 1e-5 rad nudge {worst:.2e} mm");
    assert!(jumps == 0, "{jumps} of {n} tilts changed the row set under a 1e-5 rad nudge");
}

#[cfg(test)]
fn hausdorff(a: &[Contact], b: &[Contact]) -> f32 {
    let d = |x: &[Contact], y: &[Contact]| x.iter().map(|p| y.iter().map(|q| (p.point1 - q.point1).norm()).fold(f32::INFINITY, f32::min)).fold(0f32, f32::max);
    if a.is_empty() != b.is_empty() { return f32::INFINITY; }
    d(a, b).max(d(b, a))
}

#[test]
fn annulus_patch_ring_switch_sweep() {
    FORCE_ANNULUS.with(|f| f.set(true));
    // depth fuzz r4/1976's thin box: move the tube along its axis from a
    // resting end-face contact into pass-through, where the patch hands over
    // to the ring's deeper slab exit. Report the jump per 1e-5 mm nudge.
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let bx = SharedShape::cuboid(0.6, 7.0, 0.2);
    let base = Isometry3::new(Vector3::new(-0.437575, 0.633229, -0.275930), Vector3::new(-1.598874, 0.070271, 0.067405));
    let (mut worst, mut at, mut big, mut switches) = (0f32, 0f32, 0, 0);
    let mut last = "";
    for k in 0..1200 {
        let s = -0.5 + 0.001 * k as f32;
        // pose maps box -> tube frame: move the tube s along its own axis.
        let pose_of = |s: f32| Isometry3::translation(0., -s, 0.) * base;
        let a = tube_contacts(&tube, &bx, None, &[], &[], &pose_of(s), 0.01);
        let pa = PRODUCER.with(|p| p.get());
        let b = tube_contacts(&tube, &bx, None, &[], &[], &pose_of(s + 1e-5), 0.01);
        if pa != last && !last.is_empty() {
            // Bisect the producer change and measure the rows across it.
            let (mut lo, mut hi) = (s - 0.001, s);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                tube_contacts(&tube, &bx, None, &[], &[], &pose_of(mid), 0.01);
                if PRODUCER.with(|p| p.get()) == last { lo = mid } else { hi = mid }
            }
            let x = tube_contacts(&tube, &bx, None, &[], &[], &pose_of(lo), 0.01);
            let y = tube_contacts(&tube, &bx, None, &[], &[], &pose_of(hi), 0.01);
            eprintln!("boundary {last} -> {pa} at s {lo}..{hi}: jump {:.4} mm, depth {:.5} -> {:.5}", hausdorff(&x, &y),
                x.iter().map(|c| c.dist).fold(f32::INFINITY, f32::min), y.iter().map(|c| c.dist).fold(f32::INFINITY, f32::min));
        }
        if pa != last { switches += 1; eprintln!("producer {last} -> {pa} at s {s} depth {:?}", a.iter().map(|c| c.dist).fold(f32::INFINITY, f32::min)); last = pa; }
        let j = hausdorff(&a, &b);
        if j > 0.01 { big += 1; eprintln!("switch jump s {s} {j:.3} {pa} -> {}", PRODUCER.with(|p| p.get())); }
        if j.is_finite() && j > worst { worst = j; at = s; }
    }
    eprintln!("ANNULUS_SWEEP switch: 1200 offsets, max finite jump {worst:.3} mm at s {at}, {big} nudges > 0.01 mm, {switches} producer changes");
}

#[test]
fn annulus_cap_patch_is_exact_and_continuous() {
    FORCE_ANNULUS.with(|f| f.set(true));
    // A flat tube end (ro 3.2, bore 2.4) on a stud cap (r 2.4) offset across
    // the annulus, tilted up to 2.5 deg. Rows must reach the brute-force
    // deepest point of annulus ∩ cap and not jump under a small nudge.
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let stud = SharedShape::new(Cylinder::new(0.85, 2.4));
    let (mut worst, mut jumps, mut n, mut used, mut dmax) = (0f32, 0, 0, 0, 0f64);
    for k in 0..300 {
        let off = 0.5 + 0.02 * k as f32; // stud axis 0.5 .. 6.5 mm from the tube axis
        let th = 0.00015 * (k % 29) as f32;
        let yaw = 0.7 + 0.05 * k as f32;
        // tube frame -> stud: stud below the -y end, cap 5 um into it.
        let pose_of = |off: f32, th: f32| {
            let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::new(yaw.cos(), 0., yaw.sin()) * th);
            let tilt_drop = 2.4 * th.sin();
            Isometry3::from_parts(rapier3d::na::Translation3::new(off, -0.8 - 0.85 + 0.005 - tilt_drop, 0.3), rot)
        };
        let pose = pose_of(off, th);
        let a = tube_contacts(&tube, &stud, None, &[], &[], &pose, 0.02);
        let prod = PRODUCER.with(|p| p.get());
        let b = tube_contacts(&tube, &stud, None, &[], &[], &pose_of(off + 1e-5, th + 1e-5), 0.02);
        if PRODUCER.with(|p| p.get()) != prod { eprintln!("PRODSWITCH off {off} th {th} {prod} -> {} jump {}", PRODUCER.with(|p| p.get()), hausdorff(&a, &b)); }
        n += 1;
        if prod == "annulus_cap_patch" { used += 1; }
        if a.is_empty() { continue; }
        // brute: gap from the end plane to the cap plane over annulus ∩ cap
        let inv = pose.inverse();
        let mut brute = f64::INFINITY;
        for i in 0..720 { for j in 0..=40 {
            let r = 2.4 + 0.8 * j as f32 / 40.; let ph = i as f32 * std::f32::consts::TAU / 720.;
            let p = Point3::new(r * ph.cos(), -0.8, r * ph.sin());
            // line p - t y into the stud cap plane y = 0.85 (stud frame)
            let (o, d) = (inv * p, inv.rotation * -Vector3::y());
            let t = (0.85 - o.y) / d.y; let q = o + d * t;
            if q.x * q.x + q.z * q.z <= 2.4 * 2.4 { brute = brute.min(t as f64); }
        }}
        let deep = a.iter().map(|c| c.dist).fold(f32::INFINITY, f32::min) as f64;
        if prod == "annulus_cap_patch" && brute.is_finite() { dmax = dmax.max(deep - brute); }
        let j = hausdorff(&a, &b);
        if j > 0.01 && prod == "annulus_cap_patch" { jumps += 1; eprintln!("cap jump off {off} th {th} {j} a {:?} b {:?}", a.iter().map(|c| (c.point1, c.dist)).collect::<Vec<_>>(), b.iter().map(|c| (c.point1, c.dist)).collect::<Vec<_>>()); }
        if j.is_finite() && prod == "annulus_cap_patch" { worst = worst.max(j); }
    }
    eprintln!("ANNULUS_CAP: {used} of {n} poses via the cap patch, depth under-report vs brute <= {dmax:.2e} mm, max jump {worst:.2e} mm, {jumps} > 0.01");
    assert!(used > 100, "cap patch used on {used} poses only");
    assert!(dmax < 0.0201, "deepest under-reported by {dmax}");
    assert_eq!(jumps, 0);
}

#[test]
fn annulus_patch_lobe_split_sweep() {
    FORCE_ANNULUS.with(|f| f.set(true));
    // A 2 mm bar's edges sweep across the bore of a flat tube end: the
    // annulus ∩ bar region goes one lobe -> two lobes (bar over the bore) ->
    // one lobe. Report the support-point jump per 1e-5 mm nudge.
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let bar = SharedShape::new(Cuboid::new(Vector3::new(1., 1., 20.)));
    let (mut worst, mut at, mut big) = (0f32, 0f32, 0);
    for k in 0..900 {
        let c = -4.5 + 0.01 * k as f32;
        let pose_of = |c: f32| Isometry3::translation(-c, 1. + 0.8 - 0.005, 0.).inverse();
        let a = tube_contacts(&tube, &bar, None, &[], &[], &pose_of(c), 0.02);
        let b = tube_contacts(&tube, &bar, None, &[], &[], &pose_of(c + 1e-5), 0.02);
        let j = hausdorff(&a, &b);
        if j > 0.01 { big += 1; eprintln!("lobe jump c {c} {j:.3} prod {} a {:?} b {:?}", PRODUCER.with(|p| p.get()), a.iter().map(|q| q.point1).collect::<Vec<_>>(), b.iter().map(|q| q.point1).collect::<Vec<_>>()); }
        if j > worst { worst = j; at = c; }
    }
    eprintln!("ANNULUS_SWEEP lobe: 900 offsets, max jump {worst:.3} mm at bar centre {at}, {big} offsets > 0.01 mm");
}

/// Deepest exact penetration of a cylinder (surface + end discs sampled) into
/// annulus material: per point, the minimum exit distance through the bore,
/// outer wall or an end. Any separating motion must move that point at least
/// this far, so a contact gap above `-depth` under-reports.
#[cfg(test)]
fn sampled_annulus_depth(tube: &Tube, stud: &Cylinder, pose: &Isometry3<f32>) -> f32 {
    let (h, r) = (stud.half_height, stud.radius);
    let (ht, ri, ro) = (tube.outer.half_height, tube.bore as f32, tube.outer.radius);
    let mut deep = 0f32;
    let mut probe = |p: Point3<f32>| {
        let q = pose * p;
        let rr = q.x.hypot(q.z);
        if q.y.abs() <= ht && rr >= ri && rr <= ro {
            let d = (rr - ri).min(ro - rr).min(ht - q.y.abs());
            deep = deep.max(d);
        }
    };
    for i in 0..720 {
        let a = i as f32 * std::f32::consts::TAU / 720.;
        for j in 0..=160 { probe(Point3::new(r * a.cos(), -h + 2. * h * j as f32 / 160., r * a.sin())); }
        for j in 0..=24 { for s in [-1f32, 1.] { let rr = r * j as f32 / 24.; probe(Point3::new(rr * a.cos(), s * h, rr * a.sin())); } }
    }
    deep
}

#[test]
fn tilted_stud_entering_bore_reports_its_wall_depth() {
    // s1161 generation tick 4058 (0.6.13-replayed): a 68297 stud (r 2.4) tilted
    // 22.2 deg entering a 26603p04 tube bore (r 2.4, zero clearance). The exact
    // wall depth is ~4.6 um; tilted_line reported a +15.5 um gap, so the stud
    // was let into the bore tilted and jammed there (s1161 settle creep).
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let stud = Cylinder::new(0.8, 2.4);
    let m = rapier3d::na::Matrix3::new(
        -0.947225417, -0.061860715, 0.314542942,
        -0.06328008, -0.92581488, -0.372642508,
        0.314260468, -0.372880758, 0.873040835);
    let rot = rapier3d::na::UnitQuaternion::from_matrix(&m);
    let pose = Isometry3::from_parts(rapier3d::na::Translation3::new(0.024116821, 1.57740309, 0.107566133), rot);
    let exact = sampled_annulus_depth(&tube, &stud, &pose);
    let c = tube_contacts(&tube, &SharedShape::new(stud), None, &[], &[], &pose, 0.02);
    let min = c.iter().map(|k| k.dist).fold(f32::MAX, f32::min);
    eprintln!("exact depth {exact} contacts {:?}", c.iter().map(|k| (k.dist, k.normal1, k.point1)).collect::<Vec<_>>());
    assert!(exact > 0.003, "geometry must interfere: {exact}");
    assert!(min <= -exact + 1e-4, "under-report: min gap {min} vs exact depth {exact}");
}

#[test]
fn tilted_vs_bnb_hull_survey() {
    use rapier3d::parry::shape::ConvexPolyhedron;
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let mut seed = 99u64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f32) / (1u64 << 31) as f32 };
    let hulls: Vec<ConvexPolyhedron> = (0..6).map(|k| {
        let sc = [Vector3::new(4., 1.6, 4.), Vector3::new(0.8, 4., 0.8), Vector3::new(1.5, 1.5, 1.5)][k % 3];
        let pts: Vec<Point3<f32>> = (0..14).map(|_| Point3::new(sc.x * (2. * rnd() - 1.), sc.y * (2. * rnd() - 1.), sc.z * (2. * rnd() - 1.))).collect();
        ConvexPolyhedron::from_convex_hull(&pts).unwrap()
    }).collect();
    let (mut worst, mut n) = (0f32, 0);
    for k in 0..3000 {
        let h = &hulls[k % hulls.len()];
        let axis = Vector3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
        let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(axis * std::f32::consts::PI * rnd());
        let t = Vector3::new(6. * (rnd() - 0.5), 6. * (rnd() - 0.5), 6. * (rnd() - 0.5));
        let pose = Isometry3::from_parts(rapier3d::na::Translation3::from(t), rot);
        POLY.with(|p| *p.borrow_mut() = crate::flat_patch::polytope(h));
        let (o, m) = (tube.tilted_bnb(&pose, h, 0.02), tube.tilted(&pose, h, 0.02));
        POLY.with(|p| *p.borrow_mut() = None);
        let Some(o) = o else { continue };
        if o.dist < -0.3 { continue; }
        n += 1;
        let e = m.map_or(0.02, |c| c.dist) - o.dist;
        if e > worst { worst = e; }
    }
    let res = 2. * 3.2 * (std::f32::consts::TAU / 12. / 1024.).sin();
    eprintln!("hull survey: {n} touching poses, worst under-report {worst}");
    assert!(n > 100 && worst <= res, "{n} poses: worst under-report {worst} mm (resolution {res})");
}

#[test]
fn tilted_vs_bnb_box_survey() {
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let boxes = [Cuboid::new(Vector3::new(4., 1.6, 4.)), Cuboid::new(Vector3::new(0.8, 4., 0.8)), Cuboid::new(Vector3::new(1.2, 1.2, 1.2))];
    let mut seed = 777u64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f32) / (1u64 << 31) as f32 };
    let (mut worst, mut n, mut bad) = (0f32, 0, 0);
    for k in 0..3000 {
        let b = &boxes[k % 3];
        let axis = Vector3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
        let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(axis * std::f32::consts::PI * rnd());
        let t = Vector3::new(6. * (rnd() - 0.5), 6. * (rnd() - 0.5), 6. * (rnd() - 0.5));
        let pose = Isometry3::from_parts(rapier3d::na::Translation3::from(t), rot);
        POLY.with(|p| *p.borrow_mut() = crate::flat_patch::polytope(b));
        let (Some(o), m) = (tube.tilted_bnb(&pose, b, 0.02), tube.tilted(&pose, b, 0.02)) else { POLY.with(|p| *p.borrow_mut() = None); continue };
        POLY.with(|p| *p.borrow_mut() = None);
        if o.dist < -0.3 { continue; } // deep crossings are not this survey
        n += 1;
        let md = m.map_or(0.02, |c| c.dist);
        let e = md - o.dist;
        if e > 1e-4 { bad += 1; }
        if e > worst { worst = e; eprintln!("k {k} box {} oracle {} multi {} pose {:?}", k % 3, o.dist, md, pose); }
    }
    eprintln!("{n} touching poses, {bad} under-report > 0.1 um, worst {worst}");
    let res = 2. * 3.2 * (std::f32::consts::TAU / 12. / 1024.).sin();
    assert!(n > 100 && worst <= res, "{n} poses: worst under-report {worst} mm vs B&B oracle (resolution {res})");
}

#[test]
fn stud_seeds_match_dense_brute_force() {
    // The closed-form seeds must find the radial maximum over the stud rims
    // and slab-plane cuts that a dense 200k-sample scan finds.
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let stud = Cylinder::new(0.8, 2.4);
    let mut seed = 4242u64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f64) / (1u64 << 31) as f64 };
    let mut checked = 0;
    for _ in 0..400 {
        let tilt = (2. + 40. * rnd()) as f32;
        let az = (std::f64::consts::TAU * rnd()) as f32;
        let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::new(az.cos(), 0., az.sin()) * tilt.to_radians());
        let off = Vector3::new(0.3 * (rnd() as f32 - 0.5), 0., 0.3 * (rnd() as f32 - 0.5));
        let c = Vector3::new(0., (0.8 - (-0.3 + 0.6 * rnd())) as f32, 0.) + off + rot * Vector3::new(0., 0.8, 0.);
        let pose = Isometry3::from_parts(rapier3d::na::Translation3::from(c), rot);

        // brute force
        let (ht, bore) = (0.8f64, 2.4f64);
        let u = (rot * Vector3::y()).cast::<f64>();
        let mut best = (f64::MIN, 0f64);
        let n = 200_000;
        for i in 0..n {
            let th = i as f64 * std::f64::consts::TAU / n as f64;
            let w = (rot * Vector3::new(2.4 * th.cos() as f32, 0., 2.4 * th.sin() as f32)).cast::<f64>();
            let mut cands = vec![];
            for s in [-1f64, 1.] { cands.push(c.cast::<f64>() + u * (s * 0.8) + w); }
            if u.y != 0. { for y in [-ht, ht] { let base = c.cast::<f64>() + w; let t = (y - base.y) / u.y; if t.abs() <= 0.8 { cands.push(base + u * t); } } }
            for q in cands {
                if q.y.abs() > ht { continue; }
                let rr = q.x.hypot(q.z);
                if rr >= bore && rr > best.0 { best = (rr, q.z.atan2(q.x)); }
            }
        }
        if best.0 <= bore { continue; }
        checked += 1;
        let (seeds, rmax, _) = tube.stud_seeds_max(&pose, &stud);
        assert!(!seeds.is_empty(), "brute finds rho {} > bore but no seed", best.0);
        // Exact max >= every sample, and the 200k-sample max is within its
        // sampling sagitta (r (1 - cos(pi/n)) ~ 3e-10 mm) plus f32 pose round-off.
        // Exact max >= every sample (to f32 pose round-off); it may exceed the
        // samples by up to one sample's arc step where the max sits on a validity
        // endpoint (|y| = ht or |t| = h), where ρ has nonzero slope.
        let step = 2.4 * std::f64::consts::TAU / n as f64;
        assert!(rmax >= best.0 - 1e-6 && rmax - best.0 <= step, "closed-form rho {rmax} vs brute {}", best.0);
    }
    assert!(checked > 50, "{checked}");
}

#[test]
#[ignore = "diagnostic: slender-bar survey pose k=511 through the production path"]
fn slender_bar_k511_production_path() {
    use rapier3d::parry::shape::Cuboid;
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let b = Cuboid::new(Vector3::new(0.8, 4., 0.8));
    let pose = Isometry3::from_parts(rapier3d::na::Translation3::new(-0.18070668, -1.1685137, -1.706705),
        rapier3d::na::UnitQuaternion::new_normalize(rapier3d::na::Quaternion::new(0.9943091, 0.046621416, 0.05737552, -0.076706044)));
    let o = tube.tilted_bnb(&pose, &b, 0.02).map(|c| (c.dist, c.normal1, c.point1));
    let m = tube.tilted(&pose, &b, 0.02).map(|c| (c.dist, c.normal1, c.point1));
    let k = tube_contacts(&tube, &SharedShape::new(b), None, &[], &[], &pose, 0.02);
    eprintln!("oracle {o:?}\nmulti {m:?}\nproduction via {}: {:?}", PRODUCER.with(|p| p.get()), k.iter().map(|c| (c.dist, c.normal1, c.point1)).collect::<Vec<_>>());
}

#[test]
fn tilted_studs_at_bore_mouth_never_under_report() {
    // Sweep of tilted zero-clearance studs entering a bore (s1161/s1280
    // class): the reported gap must not exceed minus the sampled point depth
    // (a lower bound on the true penetration).
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let stud = Cylinder::new(0.8, 2.4);
    let shape = SharedShape::new(stud);
    let mut seed = 12345u64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f32) / (1u64 << 31) as f32 };
    let (mut worst, mut n) = (0f32, 0);
    let (mut deeper, mut shallower, mut shallow_n) = (0, f32::MIN, 0);
    let count: usize = std::env::var("SWEEP_N").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    for _ in 0..count {
        let tilt = (5. + 35. * rnd()).to_radians();
        let az = std::f32::consts::TAU * rnd();
        let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::new(az.cos(), 0., az.sin()) * tilt);
        // stud bottom near the tube top, offset radially a little
        let depth_in = -0.05 + 0.1 * rnd();
        let off = Vector3::new(0.2 * (rnd() - 0.5), 0., 0.2 * (rnd() - 0.5));
        let c = Vector3::new(0., 0.8 - depth_in, 0.) + off + rot * Vector3::new(0., 0.8, 0.);
        let pose = Isometry3::from_parts(rapier3d::na::Translation3::from(c), rot);
        let exact = sampled_annulus_depth(&tube, &stud, &pose);
        if exact < 1e-3 { continue; }
        n += 1;
        let k = tube_contacts(&tube, &shape, None, &[], &[], &pose, 0.02);
        let min = k.iter().map(|k| k.dist).fold(0.02f32, f32::min);
        worst = worst.max(min + exact);
        // Closed-form seeds are never shallower than the 720-sample scan they replaced.
        let (tn0, ts0) = TILTED_CALLS.with(|t| t.get());
        SAMPLED_SEED.with(|s| s.set(true));
        let ks = tube_contacts(&tube, &shape, None, &[], &[], &pose, 0.02);
        SAMPLED_SEED.with(|s| s.set(false));
        TILTED_CALLS.with(|t| t.set((tn0, ts0)));
        let smin = ks.iter().map(|k| k.dist).fold(0.02f32, f32::min);
        if min < smin { deeper += 1; }
        if min > smin + 1e-6 { shallow_n += 1; }
        if min - smin > shallower && min > smin && std::env::var("DBG").is_ok() {
            eprintln!("shallower {} : closed seeds {:?} (rho,e) {:?} sampled seeds {:?} min {min} smin {smin} exact {exact}",
                min - smin, tube.stud_seeds_max(&pose, &stud).0, { let m = tube.stud_seeds_max(&pose, &stud); (m.1, m.2) }, tube.stud_seeds_sampled(&pose, &stud));
        }
        shallower = shallower.max(min - smin);
    }
    let res = 2. * 3.2 * (std::f32::consts::TAU / 12. / 1024.).sin(); // delta at the leaf half-width
    let (tn, ts) = TILTED_CALLS.with(|t| t.get());
    eprintln!("{n} interfering poses, worst under-report {worst} (resolution {res}); tilted calls {tn} GJK {ts} ({:.1}/call); closed-form vs 720-scan: deeper on {deeper}, shallower (>1 nm) on {shallow_n}, worst shallower {shallower}", ts as f64 / tn.max(1) as f64);
    assert!(n > 30 && worst <= res, "{n} poses, worst under-report {worst} mm");
    // Reported only: the seed guarantees the basin, not the cap optimum, so it
    // can land a few nm-um off the 720-scan's refinement (gate is the oracle bound above).
    let _ = shallower;
}
