//! Parallel-axis narrow phase in Parry's cylinder frame (Y axial, millimetres).
use rapier3d::na::Vector3;
use rapier3d::parry::shape::Cylinder;

pub struct Tube {
    pub outer: Cylinder,
    pub bore: f64,
}

impl Tube {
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
