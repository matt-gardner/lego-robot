//! Rounded stud tops (catalog role "stud"): the sharp cylinder's +Y cap edge
//! replaced by a torus of tube radius `rf` (LDraw stud-logo4.dat). Applied per
//! contact row to witnesses the sharp-cylinder producer placed in the corner
//! zone (radius > R = r - rf and height > yc = h - rf), so a tube rim or wall
//! edge landing on the stud's edge gets the inclined normal of the rounding
//! (the lead-in that lets a slightly misaligned brick self-seat) and a flat
//! face over the edge sees the rounding's lower surface.
use rapier3d::na::{Isometry3, Point3, Vector3};
use rapier3d::parry::shape::{Cylinder, Shape};

/// Result for one witness: outward normal of the CYLINDER leaf (its frame),
/// signed gap (mm), and the cylinder-side witness (its frame).
pub(crate) struct Rounded {
    pub(crate) normal: Vector3<f32>,
    pub(crate) gap: f32,
    pub(crate) witness: Point3<f32>,
}

/// `pc`: the producer's cylinder-side witness, `q`: the other leaf's witness,
/// `n`: the producer's outward cylinder normal, all in the cylinder frame;
/// `other_to_cyl`: the other leaf's frame in the cylinder frame.
pub(crate) fn round(
    cyl: &Cylinder,
    rf: f32,
    pc: Point3<f32>,
    q: Point3<f32>,
    n: Vector3<f32>,
    gap: f32,
    other: &dyn Shape,
    other_to_cyl: &Isometry3<f32>,
) -> Option<Rounded> {
    let (r, h) = (cyl.radius, cyl.half_height);
    let (rr, yc) = (r - rf, h - rf);
    let radial = |p: &Point3<f32>| (p.x * p.x + p.z * p.z).sqrt();
    let core = |p: &Point3<f32>| -> Option<Point3<f32>> {
        let rho = radial(p);
        (rho > 1e-6).then(|| Point3::new(rr * p.x / rho, yc, rr * p.z / rho))
    };
    if !(pc.y > yc && radial(&pc) > rr) {
        return None;
    }
    // (A) The other witness is a point feature (rim edge, box edge/corner)
    // over the rounding: exact torus normal and gap from its core circle.
    if let Some(c) = core(&q) {
        let d = q - c;
        let rho_dir = Vector3::new(q.x, 0., q.z).normalize();
        if let Some(na) = d.try_normalize(1e-9) {
            if na.y >= 0. && na.dot(&rho_dir) >= 0. {
                // q must be the other leaf's support along -na (to the 5 um
                // contact slop): otherwise the other side is a face there.
                let sm = crate::hull_support::support_map(other)?;
                let dir_o = other_to_cyl.rotation.inverse() * -na;
                let s = other_to_cyl * sm.local_support_point(&dir_o);
                if (-na).dot(&(s - q)) <= 0.005 {
                    return Some(Rounded { normal: na, gap: d.norm() - rf, witness: c + na * rf });
                }
            }
        }
    }
    // (B) A face of the other leaf over the corner: keep its normal; the
    // cylinder witness moves to the closest point of the rounding and the
    // gap grows by the corner material removed along that normal.
    let c = core(&pc)?;
    let u = (pc - c).try_normalize(1e-9)?;
    let w = c + u * rf;
    Some(Rounded { normal: n, gap: gap + n.dot(&(pc - w)), witness: w })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::parry::shape::Cuboid;
    #[test]
    fn rim_edge_on_rounded_corner_gets_torus_normal_and_flat_face_gets_lowered_gap() {
        let cyl = Cylinder::new(0.8, 2.4);
        let rf = 0.16;
        // A box edge touching the rounding at 45 degrees: box rotated 45 deg
        // about z so its lower edge is a line along z through q.
        let c = Point3::new(2.24f32, 0.64, 0.);
        let n45 = Vector3::new(1f32, 1., 0.).normalize();
        let q = c + n45 * rf;
        let he = 1.0f32;
        let bx = Cuboid::new(Vector3::new(he, he, he));
        let rot = rapier3d::na::UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f32::consts::FRAC_PI_4);
        let centre = q + Vector3::new(0., he * std::f32::consts::SQRT_2, 0.);
        let iso = Isometry3::from_parts(centre.coords.into(), rot);
        // Sharp producer: cap normal, cylinder witness at the rim under q.
        let pc = Point3::new(2.4, 0.8, 0.);
        let out = round(&cyl, rf, pc, q, Vector3::y(), 0.0, &bx, &iso).unwrap();
        assert!((out.normal - n45).norm() < 1e-4, "torus normal {:?}", out.normal);
        assert!(out.gap.abs() < 1e-4, "touching the rounding: gap {}", out.gap);
        // A horizontal box face resting on the cap edge region: case B.
        let flat = Isometry3::translation(2.0, 0.8 + he, 0.);
        let out = round(&cyl, rf, Point3::new(2.4, 0.8, 0.), Point3::new(2.4, 0.8, 0.), Vector3::y(), 0.0, &bx, &flat).unwrap();
        assert_eq!(out.normal, Vector3::y());
        assert!((out.gap - rf * (1. - std::f32::consts::FRAC_1_SQRT_2)).abs() < 1e-4, "rim lowered: {}", out.gap);
        // Witness outside the corner zone: untouched.
        assert!(round(&cyl, rf, Point3::new(1.0, 0.8, 0.), Point3::new(1.0, 0.8, 0.), Vector3::y(), 0.0, &bx, &flat).is_none());
    }
}
