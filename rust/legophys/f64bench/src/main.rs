//! Hull(slab)-vs-cuboid contact normal at nm gaps and narrow-phase cost, parry3d (f32) vs
//! parry3d-f64, same version 0.17.6. Units mm (as legophys).
use std::time::Instant;

macro_rules! run {
    ($p:ident, $t:ty, $label:expr) => {{
        use $p::math::{Isometry, Point, Vector};
        use $p::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
        use $p::shape::SharedShape;
        let th: $t = (35.0 as $t).to_radians();
        let (s, c) = th.sin_cos();
        let d = Vector::new(c, 0., s);
        let n = Vector::new(-s, 0., c);
        let o = Point::new(-100., 0., 8.);
        let mut v = vec![];
        for a in [o, o + d * 240., o - n * 6., o + d * 240. - n * 6.] {
            for y in [-20., 20.] {
                v.push(a + Vector::new(0., y, 0.));
            }
        }
        let slab = SharedShape::convex_hull(&v).unwrap();
        let cube = SharedShape::cuboid(4., 4., 4.);
        let rot = $p::na::UnitQuaternion::from_axis_angle(&Vector::y_axis(), -th);
        let base = o + d * 200. + n * 4.;
        println!("== {}", $label);
        let mut bad = 0;
        for g in [0.0, 1e-6, 4.4e-6, 4.9e-6, 5.4e-6, 5.9e-6, 6.4e-6, 6.85e-6, 7.3e-6, 1e-3] {
            let pos = Isometry::from_parts((base + n * (g as $t)).coords.into(), rot);
            let mut m: Vec<ContactManifold<(), ()>> = vec![];
            let mut ws = None;
            DefaultQueryDispatcher.contact_manifolds(&pos, slab.as_ref(), cube.as_ref(), 0.02, &mut m, &mut ws).unwrap();
            let nn = m.iter().find(|m| !m.points.is_empty()).map(|m| m.local_n1);
            let ok = nn.map_or(false, |x| (x - n).norm() < 1e-3);
            if !ok { bad += 1; }
            println!("  g {:>9.2e} mm normal {:?} dist {:?} {}", g, nn.map(|x| [x.x, x.y, x.z]),
                m.iter().flat_map(|m| m.points.iter().map(|p| p.dist)).next(), if ok { "" } else { "BAD" });
        }
        let pos = Isometry::from_parts((base + n * (0.001 as $t)).coords.into(), rot);
        let t = Instant::now();
        let mut m: Vec<ContactManifold<(), ()>> = vec![];
        let mut ws = None;
        for _ in 0..200000 {
            m.clear();
            DefaultQueryDispatcher.contact_manifolds(&pos, slab.as_ref(), cube.as_ref(), 0.02, &mut m, &mut ws).unwrap();
        }
        println!("  bad {bad}; {:.3} us per contact_manifolds", t.elapsed().as_secs_f64() / 200000. * 1e6);
    }};
}

fn main() {
    run!(parry3d, f32, "parry3d f32");
    run!(parry3d_f64, f64, "parry3d-f64");
}
