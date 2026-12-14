use super::*;
use crate::collision::{Annuli, SOLID};
use rapier3d::{
    na::{Isometry3, UnitQuaternion},
    parry::shape::{Cylinder, SharedShape},
};

fn query(
    first: &SharedShape,
    second: &SharedShape,
    a: &Annuli,
    b: &Annuli,
    pose: &Isometry3<f64>,
) -> Option<(f64, V, rapier3d::na::Point3<f64>)> {
    deepest_contact_with_annuli(first, second, a, b, pose)
}

#[test]
fn declared_bore_clearance_inner_outer_wall_and_rim() {
    let tube = SharedShape::cylinder(4., 5.);
    let stud = SharedShape::cylinder(1., 1.);
    let metadata = Annuli::from([(0, 3.)]);
    assert!(query(&tube, &stud, &metadata, &SOLID, &Isometry3::identity()).is_none());
    assert!(query(&tube, &stud, &SOLID, &SOLID, &Isometry3::identity()).is_some()); // Filled-bore negative control.
    let inside = query(
        &tube,
        &stud,
        &metadata,
        &SOLID,
        &Isometry3::translation(2.2, 0., 0.),
    )
    .unwrap();
    assert!(
        (inside.0 - 0.2).abs() < 1e-5 && inside.1.dot(&(-V::x())) > 0.99999,
        "{inside:?}"
    );
    let outside = query(
        &tube,
        &stud,
        &metadata,
        &SOLID,
        &Isometry3::translation(5.8, 0., 0.),
    )
    .unwrap();
    assert!(
        (outside.0 - 0.2).abs() < 1e-5 && outside.1.dot(&V::x()) > 0.99999,
        "{outside:?}"
    );
    let rim = query(
        &tube,
        &stud,
        &metadata,
        &SOLID,
        &Isometry3::translation(4., 4.8, 0.),
    )
    .unwrap();
    assert!((rim.0 - 0.2).abs() < 0.002 && rim.1.y > 0.999, "{rim:?}");
    assert!(query(
        &tube,
        &stud,
        &metadata,
        &SOLID,
        &Isometry3::translation(6.2, 0., 0.)
    )
    .is_none());
}

#[test]
fn tilted_bore_clearance_and_wall_witness_are_material_not_filled_hull() {
    let tube = SharedShape::cylinder(4., 5.);
    let stud = SharedShape::cylinder(1., 1.);
    let metadata = Annuli::from([(0, 3.)]);
    let rotation = UnitQuaternion::from_scaled_axis(V::new(0.6, 0.2, -0.1));
    let centered = Isometry3::from_parts(V::zeros().into(), rotation);
    assert!(query(&tube, &stud, &metadata, &SOLID, &centered).is_none());
    assert!(query(&tube, &stud, &SOLID, &SOLID, &centered).is_some());
    let physical = crate::tube::Tube {
        outer: Cylinder::new(4., 5.),
        bore: 3.,
    };
    let pose = Isometry3::from_parts(V::new(2.6, 0., 0.).into(), rotation).cast::<f32>();
    let contact = physical
        .tilted(&pose, stud.as_support_map().unwrap(), 0.)
        .unwrap();
    let radius = contact.point1.x.hypot(contact.point1.z);
    assert!(
        radius >= 3. - 1e-4 && radius <= 5. + 1e-4 && contact.point1.y.abs() <= 4. + 1e-4,
        "{contact:?}"
    );
    let signed = (pose * contact.point2 - contact.point1).dot(&*contact.normal1);
    assert!((signed - contact.dist).abs() < 1e-4 && contact.dist < 0.);
}

#[test]
fn arbitrary_leaf_id_and_child_transform_do_not_infer_or_lose_bores() {
    let local = Isometry3::from_parts(
        V::new(13., -7., 4.).into(),
        UnitQuaternion::from_scaled_axis(V::new(0.3, -0.5, 0.7)),
    );
    let mut children: Vec<_> = (0..23)
        .map(|i| {
            (
                Isometry3::translation(100. + i as f32, 0., 0.),
                SharedShape::cuboid(0.1, 0.1, 0.1),
            )
        })
        .collect();
    children[19] = (local.cast(), SharedShape::cylinder(4., 5.));
    let shape = SharedShape::compound(children);
    let metadata = Annuli::from([(19, 3.)]);
    let stud = SharedShape::cylinder(1., 1.);
    let placement = local * Isometry3::translation(2.2, 0., 0.);
    let contact = query(&shape, &stud, &metadata, &SOLID, &placement).unwrap();
    assert!((contact.0 - 0.2).abs() < 1e-4);
    assert!(contact.1.dot(&(local.rotation * (-V::x()))) > 0.9999);
    assert!(query(&shape, &stud, &metadata, &SOLID, &local).is_none());
    assert!(query(
        &shape,
        &stud,
        &metadata,
        &SOLID,
        &Isometry3::translation(2.2, 0., 0.)
    )
    .is_none()); // Wrong transform control.
    assert!(query(&shape, &stud, &SOLID, &SOLID, &local).is_some()); // No metadata means solid, at any index/count.
}

#[test]
fn two_annuli_honor_both_bores_and_have_finite_rim_support() {
    let small = SharedShape::cylinder(1., 2.);
    let large = SharedShape::cylinder(4., 5.);
    let small_meta = Annuli::from([(0, 1.)]);
    let large_meta = Annuli::from([(0, 3.)]);
    assert!(query(
        &small,
        &large,
        &small_meta,
        &large_meta,
        &Isometry3::identity()
    )
    .is_none());
    assert!(query(&small, &large, &small_meta, &SOLID, &Isometry3::identity()).is_some()); // Filled second bore is NOT equivalent.
    let tilted = Isometry3::rotation(V::new(0.2, 0.1, 0.));
    assert!(query(&small, &large, &small_meta, &large_meta, &tilted).is_none());
    let ring = crate::tube::Tube {
        outer: Cylinder::new(1., 5.),
        bore: 3.,
    };
    let pose = Isometry3::translation(0., 1.8, 0.);
    let contacts = ring.annular(&pose, &ring, 0.);
    assert!(contacts.len() >= 4);
    for contact in contacts {
        assert!((contact.dist + 0.2).abs() < 1e-5 && contact.normal1.y > 0.99999);
        assert!(contact.point1.x.hypot(contact.point1.z) >= 3. - 1e-5);
        assert!(contact.point2.x.hypot(contact.point2.z) >= 3. - 1e-5);
        assert!(
            ((pose * contact.point2 - contact.point1).dot(&*contact.normal1) - contact.dist).abs()
                < 1e-5
        );
    }
}

#[test]
fn tilted_annular_end_faces_keep_material_support_patches() {
    let tube = crate::tube::Tube {
        outer: Cylinder::new(1., 5.),
        bore: 3.,
    };
    let pose = Isometry3::new(
        V::new(0., 1.99, 0.).cast::<f32>(),
        V::new(0.0002, 0., 0.).cast::<f32>(),
    );
    assert!(
        (pose.rotation * rapier3d::na::Vector3::y())
            .cross(&rapier3d::na::Vector3::y())
            .norm()
            > 1e-5
    );
    let contacts = tube.annular(&pose, &tube, 0.02);
    assert!(
        contacts.len() >= 4,
        "Only {} witnesses for tilted overlapping end faces",
        contacts.len()
    );
    for contact in contacts {
        assert!((contact.point1.y - 1.).abs() < 1e-4 && (contact.point2.y + 1.).abs() < 1e-4);
        for p in [contact.point1, contact.point2] {
            let r = p.x.hypot(p.z);
            assert!(r >= 3. - 1e-4 && r <= 5. + 1e-4);
        }
        assert!(contact.normal1.y > 0.99999 && contact.normal2.y < -0.99999);
        assert!(
            ((pose * contact.point2 - contact.point1).dot(&*contact.normal1) - contact.dist).abs()
                < 1e-4
        );
        assert!(contact.dist < 0. && contact.dist >= -0.012);
    }
}
