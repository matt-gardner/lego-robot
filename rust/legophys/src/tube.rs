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
        if let Some(c) = crate::guarded::contact(&pos1, a.as_ref(), &pos2, b.as_ref(), 0.) {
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

/// All θ in (-π, π] with k0 + k1 cosθ + k2 sinθ + k3 cos2θ + k4 sin2θ = 0: with
/// t = tan(θ/2) this is a quartic times (1+t²)²; θ = π is checked directly.
fn trig2_roots(k: &[f64; 5]) -> impl Iterator<Item = f64> {
    let [k0, k1, k2, k3, k4] = *k;
    // (1+t²)² f: cos = (1-t²)/(1+t²), sin = 2t/(1+t²), cos2 = ((1-t²)² - 4t²)/(1+t²)², sin2 = 4t(1-t²)/(1+t²)².
    let c = [k0 + k1 + k3, 2. * k2 + 4. * k4, 2. * k0 - 6. * k3, 2. * k2 - 4. * k4, k0 - k1 + k3];
    let found = crate::poly_roots::roots(&c);
    (0..found.len()).map(move |i| 2. * found[i].atan()).chain([std::f64::consts::PI])
}
thread_local! {
    /// The real-time step's searches (pile/fast_contacts.rs): micrometres are enough.
    pub(crate) static QUICK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether some direction proves that `other` is farther than `margin` from the cylinder. parry's query answers "none" also
/// where it fails, now and then for a tube that just touches the table; only with this proof does "none" mean apart.
pub(crate) fn surely_apart(pose: &Isometry3<f32>, cylinder: &dyn SupportMap, other: &dyn SupportMap, margin: f32) -> bool {
    let turn = pose.rotation.to_rotation_matrix();
    let axes = [Vector3::y(), turn * Vector3::x(), turn * Vector3::y(), turn * Vector3::z()];
    let beyond = |d: Vector3<f32>| {
        let near = pose * other.local_support_point(&pose.inverse_transform_vector(&-d));
        d.dot(&near.coords) - d.dot(&cylinder.local_support_point(&d).coords) > margin
    };
    let between = (pose * other.local_support_point(&pose.inverse_transform_vector(&-pose.translation.vector))).coords;
    axes.iter().any(|a| beyond(*a) || beyond(-a)) || [between, Vector3::new(between.x, 0., between.z)].iter().any(|d| d.norm() > 1e-6 && beyond(d.normalize()))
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

fn tube_contacts(t:&Tube,other:&SharedShape,other_tube:Option<&Tube>,clips:&[crate::collision::ClipPlane],
    other_clips:&[crate::collision::ClipPlane],pose:&Isometry3<f32>,margin:f32)->Vec<Contact> {
    if !clips.is_empty() || !other_clips.is_empty() {
        set_prod("clipped");
        if other_tube.is_none() && !other_clips.is_empty() {
            let Some(solid)=other.as_cylinder().and_then(|c|clipped::SolidClip::new(c,other_clips)) else {return Vec::new();};
            return clipped::contact(t,clips,pose,&solid,None,margin);
        }
        return crate::hull_support::support_map(other.as_ref()).map_or_else(Vec::new,|support|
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
        if other.as_support_map().is_some() {
            contacts.extend(tilted_memo(t,other,pose,margin));
        }
    }
    contacts
}

/// Exact memo of `tilted_block`: a pure function of the tube, the other
/// shape (held alive by the entry, so its address cannot be reused), the
/// pose, the margin and the cold-query flag. Every switch the block or its
/// callees read (e.g. LEGOPHYS_TUBE_TILTED_EARLY_STOP, NO_RING_EDGE,
/// NO_ANNULUS_EXIT, NO_ANNULUS_EXIT_HULL) is an
/// env_flag! fixed per process outside unit tests, so it cannot change
/// between a store and a hit. The only side effects are the write-only
/// EPA_PANICS/EPA_INCONSISTENT counters and the PRODUCER diagnostic label;
/// the label is stored with the entry and restored on a hit. Resting bodies
/// repeat bitwise-identical queries every tick (rest88: 43% of tilted
/// calls). The cache policy only decides when to recompute, never what is
/// returned. LEGOPHYS_NO_TILTED_MEMO=1 disables it. Off in unit tests
/// (switches are read live there) unless a test forces it via MEMO_FORCE.
fn tilted_memo(t:&Tube,other:&SharedShape,pose:&Isometry3<f32>,margin:f32)->Vec<Contact> {
    if QUICK.with(|q| q.get()) || (cfg!(test) && !MEMO_FORCE.with(|f|f.get())) || crate::env_flag!("LEGOPHYS_NO_TILTED_MEMO") {
        return tilted_block(t,other,pose,margin);
    }
    type Key=([u32;10],u64,usize,bool);
    type Entry=(SharedShape,Vec<Contact>,&'static str);
    thread_local! {
        static MEMO: std::cell::RefCell<std::collections::HashMap<Key,Entry>> = Default::default();
    }
    let v=pose.translation.vector;let q=pose.rotation.coords;
    let bits=[v.x,v.y,v.z,q.x,q.y,q.z,q.w,margin,t.outer.radius,t.outer.half_height].map(f32::to_bits);
    let key:Key=(bits,t.bore.to_bits(),std::sync::Arc::as_ptr(&other.0) as *const u8 as usize,COLD_QUERY.with(|f|f.get()));
    if let Some((hit,prod))=MEMO.with(|m|m.borrow().get(&key).map(|(_,c,p)|(c.clone(),*p))) {
        set_prod(prod);
        MEMO_HITS.with(|h|h.set(h.get()+1));
        return hit;
    }
    let out=tilted_block(t,other,pose,margin);
    let prod=PRODUCER.with(|p|p.get());
    MEMO.with(|m|{
        let mut m=m.borrow_mut();
        // Bounded: a full table is dropped (moving piles rarely repeat).
        if m.len()>=8192 { m.clear(); }
        m.insert(key,(other.clone(),out.clone(),prod));
    });
    out
}
thread_local! {
    /// Unit tests only: run tilted_memo's cache under cfg(test).
    static MEMO_FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static MEMO_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn tilted_block(t:&Tube,other:&SharedShape,pose:&Isometry3<f32>,margin:f32)->Vec<Contact> {
    let mut contacts=Vec::new();
    {
        {
            let support=crate::hull_support::support_map(other.as_ref()).unwrap();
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
    contacts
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

/// Whether the boxes around two leaves, along the axes of either one, are farther apart than `margin`: then the leaves
/// have no contact, and the exact queries, which take far longer, need not be asked. Those have errors of their own: for
/// a small tube above the 2 m table one gave a gap 0.04 mm too small. The room left here keeps every such answer.
pub(crate) fn apart(first: &SharedShape, second: &SharedShape, second_in_first: &Isometry3<f32>, margin: f32) -> bool {
    use rapier3d::parry::bounding_volume::Aabb;
    let (a, b) = (first.compute_local_aabb(), second.compute_local_aabb());
    let room = if a.half_extents().amax().max(b.half_extents().amax()) > 100. { 1. } else { 0.1 };
    let far = |p: &Aabb, q: &Aabb| (0..3).any(|k| (p.mins[k] - q.maxs[k]).max(q.mins[k] - p.maxs[k]) > margin + room);
    far(&a, &second.compute_aabb(second_in_first)) || far(&first.compute_aabb(&second_in_first.inverse()), &b)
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
    let prev: &[_] = if crate::env_flag!("LEGOPHYS_NO_TUBE_WARM") { &[] } else { prev };
    let mut used = vec![false; prev.len()];
    use rapier3d::parry::{query::TrackedContact, shape::PackedFeatureId};
    let mut extra = Vec::new();
    for m in manifolds.iter_mut() {
        // Tube leaves are refined even when parry's solid-leaf manifold came
        // back empty: parry's solid cylinder query can drop a slot for one
        // tick while the annular rim still touches (s974 u8101 ticks 505/607:
        // rim at -0.32 um vanished, body dropped 5 um, projection re-lifted
        // it; pile-defects-b/projqp/s974_mani615.txt). Zero cost where the
        // slot is never empty (gen30/rest88 bit-identical).
        // Off: LEGOPHYS_NO_TUBE_REFINE_EMPTY (0/false/off/no = not set, see env_on).
        if m.points.is_empty() && crate::env_flag!("LEGOPHYS_NO_TUBE_REFINE_EMPTY") {
            continue;
        }
        let a = tube(first, first_annuli, m.subshape1);
        let b = tube(second, second_annuli, m.subshape2);
        let first_clips=first_annuli.end_clips(m.subshape1);
        let second_clips=second_annuli.end_clips(m.subshape2);
        let local = m.subshape_pos1.unwrap_or_default().inverse()
            * relative
            * m.subshape_pos2.unwrap_or_default();
        if (a.is_some() || b.is_some() || !first_clips.is_empty() || !second_clips.is_empty())
            && apart(leaf(first, m.subshape1), leaf(second, m.subshape2), &local, margin)
        {
            m.points.clear();
            continue;
        }
        let timed = (QUICK.with(|q| q.get()) && crate::env_flag!("LEGOPHYS_DIAG_TUBE_PRODUCER")).then(|| {
            let kind = |s: &SharedShape, t: bool, clips: usize| format!("{}{}", if t { "tube" } else if s.as_cylinder().is_some() { "cyl" } else if s.as_cuboid().is_some() { "box" } else { "hull" }, if clips > 0 { format!("/{clips}") } else { String::new() });
            (std::time::Instant::now(), format!("{} {}", kind(leaf(first, m.subshape1), a.is_some(), first_clips.len()), kind(leaf(second, m.subshape2), b.is_some(), second_clips.len())))
        });
        let (contacts,swap)=match (a,b) {
            (Some(t),b)=>(tube_contacts(&t,leaf(second,m.subshape2),b.as_ref(),first_clips,second_clips,&local,margin),false),
            (None,Some(t))=>(tube_contacts(&t,leaf(first,m.subshape1),None,second_clips,first_clips,&local.inverse(),margin),true),
            (None,None) if !first_clips.is_empty() || !second_clips.is_empty()=>
                (clipped::solid_contact(leaf(first,m.subshape1),first_clips,leaf(second,m.subshape2),second_clips,&local,margin),false),
            _=>continue,
        };
        if let Some((clock, kinds)) = timed {
            eprintln!("TUBEQ \t{:.2}\t{kinds} via {}\t{}", clock.elapsed().as_secs_f64() * 1e6, PRODUCER.with(|p| p.get()), contacts.len());
        } else if crate::env_flag!("LEGOPHYS_DIAG_TUBE_PRODUCER") {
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
        if crate::env_flag!("LEGOPHYS_NO_EPA_FALLBACK") { None } else { support_mtd(pos12, g1, g2, prediction) }
    })
    .and_then(|c| {
        // EPA consistency: a penetration along n cannot exceed the shapes'
        // directional overlap h1(n) + h2(-n). Near exact touching against a
        // much larger convex (the 400 mm table) EPA returned 15-77 mm depths
        // for a 1.6 mm tube end (s1005 88646p05 phantom, cold query).
        // An inconsistent result is replaced by the exact support_mtd, in
        // the cold query AND the solver (was: dropped in the cold query,
        // used unchecked in the solver). Off (old behaviour):
        // LEGOPHYS_NO_EPA_CONSISTENT_MTD=1. Counters: EPA_INCONSISTENT
        // (cold), EPA_INCONSISTENT_SOLVER (solver).
        if c.dist >= 0. {
            return Some(c);
        }
        let cold = COLD_QUERY.with(|f| f.get());
        let fix = !crate::env_flag!("LEGOPHYS_NO_EPA_CONSISTENT_MTD");
        if !cold && !fix {
            return Some(c);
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
        if -c.dist <= overlap + 1e-3 {
            return Some(c);
        }
        if cold { &EPA_INCONSISTENT } else { &EPA_INCONSISTENT_SOLVER }.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if fix { support_mtd(pos12, g1, g2, prediction) } else { None }
    })
}

/// EPA consistency (bool form, used by the curved-anchor stud-cap path, which
/// drops an inconsistent row): a penetration along n cannot exceed the shapes'
/// directional overlap min over n and both frames' axes of h1(d) + h2(-d).
fn epa_consistent<G1, G2>(pos12: &rapier3d::parry::math::Isometry<rapier3d::parry::math::Real>, g1: &G1, g2: &G2, c: &Contact) -> bool
where
    G1: ?Sized + SupportMap,
    G2: ?Sized + SupportMap,
{
    if c.dist >= 0. {
        return true;
    }
    let n = *c.normal1;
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

/// Count of solver-path EPA results failing the directional-overlap bound.
pub static EPA_INCONSISTENT_SOLVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Count of EPA results rejected by the directional-overlap consistency check.
pub static EPA_INCONSISTENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Non-panicking replacement for a panicked parry EPA (the row was dropped).
/// For convex g1, g2 the signed distance is -min over unit d of the
/// directional overlap h1(d) + h2(-d) (support-function duality: max
/// separation over axes = distance when apart; min overlap = penetration
/// depth when overlapping). Minimised from the 26 cube directions of both
/// frames, then refined on the sphere by halving tangent steps to f32
/// resolution. Witnesses are the supports along +-d. Off (drop as before):
/// LEGOPHYS_NO_EPA_FALLBACK=1. Counted in EPA_FALLBACKS.
pub(crate) fn support_mtd<G1, G2>(
    pos12: &rapier3d::parry::math::Isometry<rapier3d::parry::math::Real>,
    g1: &G1,
    g2: &G2,
    prediction: f32,
) -> Option<Contact>
where
    G1: ?Sized + SupportMap,
    G2: ?Sized + SupportMap,
{
    EPA_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let overlap = |d: &Vector3<f32>| {
        let h1 = g1.local_support_point(d).coords.dot(d);
        let d2 = pos12.inverse_transform_vector(&-d);
        h1 + (pos12 * g2.local_support_point(&d2)).coords.dot(&-d)
    };
    let mut starts: Vec<(f32, Vector3<f32>)> = Vec::new();
    // Dense start set (only runs after an EPA panic): 2000 Fibonacci-sphere
    // directions in frame 1 plus the 26 cube directions of both frames;
    // the overlap is not convex on the sphere, so the best 8 are refined
    // and the least kept (a single local descent reported a 120 um local
    // minimum where the global one was a 17 um gap, s1351 tick 1925).
    let n = 2000;
    for i in 0..n {
        let z = 1. - (2 * i + 1) as f32 / n as f32;
        let r = (1. - z * z).max(0.).sqrt();
        let a = i as f32 * 2.399_963_2;
        let d = Vector3::new(r * a.cos(), r * a.sin(), z);
        starts.push((overlap(&d), d));
    }
    for x in -1i32..=1 {
        for y in -1i32..=1 {
            for z in -1i32..=1 {
                if x == 0 && y == 0 && z == 0 { continue; }
                let e = Vector3::new(x as f32, y as f32, z as f32).normalize();
                for d in [e, pos12.transform_vector(&e)] {
                    starts.push((overlap(&d), d));
                }
            }
        }
    }
    starts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut best: Option<(f32, Vector3<f32>)> = None;
    for &(o0, d0) in starts.iter().take(8) {
        let (mut o, mut d) = (o0, d0);
        let mut step = 0.05f32;
        while step > 1e-7 {
            let t1 = if d.x.abs() < 0.9 { d.cross(&Vector3::x()) } else { d.cross(&Vector3::y()) }.normalize();
            let t2 = d.cross(&t1);
            let mut moved = false;
            for t in [t1, -t1, t2, -t2] {
                let c = (d + t * step).normalize();
                let oc = overlap(&c);
                if oc < o { o = oc; d = c; moved = true; }
            }
            if !moved { step *= 0.5; }
        }
        if best.is_none_or(|b| o < b.0) { best = Some((o, d)); }
    }
    let (o, d) = best?;
    let dist = -o;
    if crate::env_flag!("LEGOPHYS_DIAG_EPA_FALLBACK") {
        eprintln!("EPA_FALLBACK dist {dist} n1 {:?} prediction {prediction}", d.as_slice());
    }
    if dist > prediction || !dist.is_finite() { return None; }
    let p1 = g1.local_support_point(&d);
    let n2 = pos12.inverse_transform_vector(&-d);
    let p2 = g2.local_support_point(&n2);
    Some(Contact::new(p1, p2, rapier3d::na::Unit::new_normalize(d), rapier3d::na::Unit::new_normalize(n2), dist))
}
/// Count of EPA panics answered by `support_mtd`.
pub static EPA_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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
        let fast = crate::hull_support::Fast::of(hull);
        let project = |q: &Point3<f32>, solid: bool| fast.map_or_else(|| hull.project_local_point(q, solid), |f| f.project_local_point(q, solid));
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
                let inside = gap >= 0. || crate::env_flag!("LEGOPHYS_RING_NO_SLAB_BOUND") || project(&q, true).is_inside;
                if inside && gap <= margin && (project(&foot, false).point - foot).norm() < 1e-4 {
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

    /// Whether a shallow contact of the solid outer cylinder lies on material of the tube, not over the bore.
    pub(crate) fn shows(&self, at: &Point3<f32>, dist: f32) -> bool {
        dist > -0.3 && (at.x.hypot(at.z) >= self.bore as f32 - 1e-3)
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
        let quick = QUICK.with(|q| q.get());
        if quick {
            // The tube is part of its solid cylinder: no contact there is none here, and a point there on material of
            // the tube is the tube's own. Deep ones are left to the search, the partner may be inside the bore.
            match contact_support_map_support_map(pose, &self.outer, other, prediction) {
                None if surely_apart(pose, &self.outer, other, prediction) => return None,
                Some(c) if self.shows(&c.point1, c.dist) => return Some(c),
                _ => {}
            }
        }
        let at = |cap: &mut Cap, a: f32, step: f32| {
            TILTED_CALLS.with(|t| { let (n, s) = t.get(); t.set((n, s + 1)); });
            cap.axis = Vector3::new(a.cos(), 0., a.sin());
            let reach = prediction + bore * (1. - (step * 0.5).cos());
            // All of this cap lies beyond the bore along its axis: a partner that ends before it is out of reach.
            if quick && (pose * other.local_support_point(&pose.inverse_transform_vector(&cap.axis))).coords.dot(&cap.axis) < bore - reach {
                return None;
            }
            contact_support_map_support_map(pose, &*cap, other, reach)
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
        if crate::env_on("LEGOPHYS_DIAG_TILTED_STATS") {
            Self::tilted_stats(pose, other, prediction, self);
        }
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
            // Quick: down to a degree, which leaves less than a micrometre of a stud's wall.
            for _pass in (1 + skip)..if quick { 6 } else { 9 } {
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
            // The whole curve outside the slab, beyond the ends of the stud or short of the bore has no candidate. The
            // spare millionths leave every close case to the tests of the single points below.
            let swing = |x: f64, y: f64| x.hypot(y) * (1. + 1e-6) + 1e-6;
            if p0.y.abs() * (1. - 1e-6) - swing(a.y, b.y) > ht
                || (p0.x.hypot(p0.z) + swing(a.x.hypot(a.z), b.x.hypot(b.z))) * (1. + 1e-6) < bore
                || cut.is_some() && (p0 - c).dot(&u).abs() * (1. - 1e-6) - swing(a.dot(&u), b.dot(&u)) - 1e-9 * (p0 - c).norm() > h
            {
                continue;
            }
            let p = |th: f64| p0 + a * th.cos() + b * th.sin();
            let valid = |q: &D3| {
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
            for th in eqs.iter().flat_map(trig2_roots) {
                let q = p(th);
                if !valid(&q) { continue; }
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

    fn tilted_stats(pose: &Isometry3<f32>, other: &dyn SupportMap, prediction: f32, t: &Tube) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static SAME: AtomicU64 = AtomicU64::new(0);
    thread_local! {
        static SEEN: std::cell::RefCell<std::collections::HashSet<Vec<u32>>> = Default::default();
    }
    let mut k: Vec<u32> = pose.translation.vector.iter().chain(pose.rotation.coords.iter()).map(|x| x.to_bits()).collect();
    k.push(prediction.to_bits());
    k.push(t.outer.radius.to_bits());
    k.push(t.outer.half_height.to_bits());
    let p = other as *const dyn SupportMap as *const u8 as usize as u64;
    k.push(p as u32);
    k.push((p >> 32) as u32);
    let hit = SEEN.with(|s| !s.borrow_mut().insert(k));
    let n = CALLS.fetch_add(1, Relaxed) + 1;
    if hit {
        SAME.fetch_add(1, Relaxed);
    }
    if n % 500 == 0 {
        eprintln!("TILTED calls {} repeat {}", n, SAME.load(Relaxed));
    }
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
        if QUICK.with(|q| q.get()) {
            // Both sides of the witness along the rim, as far as the tilt lets the rim come close.
            let (slope, from) = (best.normal1.x.hypot(best.normal1.z), best.point1.z.atan2(best.point1.x));
            return [-2f32, -0.8, 0.8, 2.].iter().filter_map(|turn| {
                if best.dist + slope * self.outer.radius * (1. - turn.cos()) > prediction { return None; }
                cap.axis = Vector3::new((from + turn).cos(), 0., (from + turn).sin());
                contact_support_map_support_map(pose, &cap, other, prediction)
                    .filter(|c| c.dist <= prediction && (c.point1 - best.point1).norm() >= 1.)
            }).collect();
        }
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
        let mut passes = 0..9;
        if QUICK.with(|q| q.get()) {
            // As in `tilted`.
            match contact_support_map_support_map(pose, &self.outer, &other.outer, prediction) {
                None if surely_apart(pose, &self.outer, &other.outer, prediction) => return Vec::new(),
                Some(c) if self.shows(&c.point1, c.dist) && other.shows(&c.point2, c.dist) => {
                    best = Some(c);
                    passes = 0..0;
                }
                _ => {}
            }
        }
        for pass in passes {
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
fn a_tube_that_just_touches_the_table_is_never_said_to_be_apart() {
    QUICK.with(|q| q.set(true));
    let tube = Tube { outer: Cylinder::new(0.8, 2.4), bore: 1.6 };
    let table = rapier3d::parry::shape::Cuboid::new(Vector3::new(400., 400., 10.));
    // The table's pose in the tube's frame in the tick in which a falling 7452 lost this contact and sank 0.7 mm.
    let turn = rapier3d::na::UnitQuaternion::new_unchecked(rapier3d::na::Quaternion::new(0.320337f32, 0.35884234, 0.6357691, -0.60366714));
    let pose = Isometry3::from_parts(Vector3::new(6.552539f32, 11.484451, -10.21748).into(), turn);
    assert!(contact_support_map_support_map(&pose, &tube.outer, &table, 1.).is_none(), "parry no longer fails here: choose another pose");
    let found = tube.tilted(&pose, &table, 1.).expect("touching tube missed");
    assert!((found.dist + 0.0164).abs() < 2e-3, "{}", found.dist);
    QUICK.with(|q| q.set(false));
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
fn tilted_memo_returns_bitwise_fresh_output() {
    fn bits(c: &[Contact]) -> Vec<u32> {
        c.iter().flat_map(|c| {
            c.point1.coords.iter().chain(c.point2.coords.iter()).chain(c.normal1.iter()).chain(c.normal2.iter())
                .copied().chain([c.dist]).map(f32::to_bits).collect::<Vec<_>>()
        }).collect()
    }
    let run = |t: &Tube, s: &SharedShape, p: &Isometry3<f32>, forced: bool| {
        MEMO_FORCE.with(|f| f.set(forced));
        let r = tube_contacts(t, s, None, &[], &[], p, 0.078);
        MEMO_FORCE.with(|f| f.set(false));
        (r, PRODUCER.with(|x| x.get()))
    };
    let mut cases: Vec<(Tube, SharedShape, Isometry3<f32>)> = Vec::new();
    // Tilted rim on a box (tilted_line/box), several yaws.
    let tube = Tube { outer: Cylinder::new(0.8, 3.2), bore: 2.4 };
    let table = SharedShape::cuboid(400., 400., 10.);
    for k in 0..6 {
        let yaw = k as f32 * 0.0131;
        let rot = rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::y() * (0.37 + yaw))
            * rapier3d::na::UnitQuaternion::from_scaled_axis(Vector3::x() * (std::f32::consts::FRAC_PI_2 + 15f32.to_radians()));
        let tube_world = Isometry3::from_parts(rapier3d::na::Translation3::new(1.3, -2.1, 3.0), rot);
        let table_world = Isometry3::translation(0., 0., -10.);
        cases.push((Tube { outer: tube.outer, bore: tube.bore }, table.clone(), tube_world.inv_mul(&table_world)));
    }
    // Hull partner through the exact annulus exit (depth-fuzz r155).
    let v = vec![
        Point3::new(1.997906, -20.622428, 8.606839), Point3::new(2.104121, -20.444152, -7.391815),
        Point3::new(0.570985, 8.313338, -7.081544), Point3::new(0.517878, 8.224200, 0.917783),
        Point3::new(1.912731, -19.024789, 8.624076), Point3::new(3.595602, -20.537375, 8.618394),
        Point3::new(3.701817, -20.359099, -7.380260), Point3::new(2.168681, 8.398391, -7.069989),
        Point3::new(2.115574, 8.309253, 0.929338), Point3::new(3.510427, -18.939737, 8.635631),
    ];
    cases.push((Tube { outer: Cylinder::new(4.0, 3.2), bore: 2.4 }, SharedShape::convex_hull(&v).unwrap(), Isometry3::identity()));
    let mut tilted_seen = 0;
    for (t, s, p) in &cases {
        let (fresh, fp) = run(t, s, p, false);
        if fp.starts_with("tilted_line") {
            tilted_seen += 1;
        }
        let h0 = MEMO_HITS.with(|h| h.get());
        let (miss, mp) = run(t, s, p, true);
        let (hit, hp) = run(t, s, p, true);
        assert_eq!(MEMO_HITS.with(|h| h.get()), h0 + u64::from(fp.starts_with("tilted_line")), "repeat must hit");
        assert_eq!(bits(&miss), bits(&fresh));
        assert_eq!(bits(&hit), bits(&fresh));
        assert_eq!((mp, hp), (fp, fp), "producer label restored on a hit");
        // One-ulp pose perturbation: a different key, fresh output.
        let mut q = *p;
        q.translation.vector.x = f32::from_bits(q.translation.vector.x.to_bits() + 1);
        let (pf, _) = run(t, s, &q, false);
        let h1 = MEMO_HITS.with(|h| h.get());
        let (pm, _) = run(t, s, &q, true);
        assert_eq!(MEMO_HITS.with(|h| h.get()), h1, "perturbed pose must miss");
        assert_eq!(bits(&pm), bits(&pf));
    }
    assert!(tilted_seen >= 2, "cases must reach the memoised tilted block ({tilted_seen})");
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
    // Flat-parallel end: tube_contacts deliberately keeps ONE witness (extra
    // flat-end witnesses destabilised pile_s14_b20 under PGS).
    assert_eq!(c.len(), 1, "flat end keeps a single witness");
    // tilted_extra itself finds the disjoint region across the bore.
    let mut c2 = c.clone();
    let support = ridge.as_support_map().unwrap();
    c2.extend(tube.tilted_extra(&pose, support, margin, &c[0]));
    let c = c2;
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

#[test]
fn support_mtd_matches_exact_box_depth_and_distance() {
    use rapier3d::na::{Translation3, UnitQuaternion};
    use rapier3d::parry::shape::{Ball, Cuboid};
    let a = Cuboid::new(Vector3::new(2.0, 1.0, 0.5));
    let b = Cuboid::new(Vector3::new(1.0, 1.0, 1.0));
    // Overlap 0.3 along z (the least overlap axis).
    let pos = Isometry3::from_parts(Translation3::new(0.4, 0.2, 1.2), UnitQuaternion::identity());
    let c = support_mtd(&pos, &a, &b, 0.).unwrap();
    assert!((c.dist + 0.3).abs() < 1e-5, "{}", c.dist);
    assert!((c.normal1.into_inner() - Vector3::z()).norm() < 1e-3);
    // Separated sphere: exact distance 0.25 along x.
    let s = Ball::new(0.5);
    let pos = Isometry3::from_parts(Translation3::new(2.75, 0., 0.), UnitQuaternion::identity());
    let c = support_mtd(&pos, &a, &s, 1.).unwrap();
    assert!((c.dist - 0.25).abs() < 1e-4, "{}", c.dist);
    assert!(support_mtd(&pos, &a, &s, 0.1).is_none());
}
