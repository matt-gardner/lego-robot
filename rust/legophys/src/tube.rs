//! Annulus narrow phase in Parry's cylinder frame (Y axial, millimetres).
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::{
    query::{details::contact_support_map_support_map, Contact},
    shape::{Cylinder, SupportMap},
};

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

impl Tube {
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
        let mut best: Option<Contact> = None;
        let mut angle = 0.;
        let mut step = std::f32::consts::TAU / 12.;
        for pass in 0..9 {
            let base = angle;
            let range = if pass == 0 { 0..12 } else { -1..2 };
            for i in range {
                if pass != 0 && i == 0 {
                    continue;
                }
                let a = base + i as f32 * step;
                cap.axis = Vector3::new(a.cos(), 0., a.sin());
                let margin = prediction + bore * (1. - (step * 0.5).cos());
                if let Some(c) = contact_support_map_support_map(pose, &cap, other, margin) {
                    if best.as_ref().is_none_or(|old| c.dist < old.dist) {
                        best = Some(c);
                        angle = a;
                    }
                }
            }
            let witness = best.as_ref()?;
            if witness.normal1.y.abs() > 0.99999
                || witness.point1.coords.dot(&*witness.normal1) > 0. && witness.dist <= prediction
            {
                break;
            }
            step *= 0.5;
        }
        best.filter(|c| c.dist <= prediction)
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
}
