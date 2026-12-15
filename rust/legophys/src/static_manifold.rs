//! f64 static-box-face / convex incident-face clipping for native solver rows.
//! Edge-axis contacts and curved/hollow populations remain explicitly unsupported.
use super::{
    cold_static::{leaves, pair_axis, Poly},
    V,
};
use rapier3d::{
    na::{Isometry3, Point3},
    parry::{
        query::{ContactManifold, TrackedContact},
        shape::{PackedFeatureId, SharedShape},
    },
};

fn flat(shape: &SharedShape) -> bool {
    shape
        .as_compound()
        .is_none_or(|c| c.shapes().iter().all(|(_, s)| s.as_compound().is_none()))
}

fn clip(input: Vec<Point3<f64>>, axis: usize, sign: f64, bound: f64) -> Vec<Point3<f64>> {
    let mut output = Vec::new();
    if input.is_empty() {
        return output;
    }
    let mut previous = *input.last().unwrap();
    let mut old_distance = previous[axis] * sign - bound;
    for current in input {
        let distance = current[axis] * sign - bound;
        if (distance <= 0.) != (old_distance <= 0.) {
            output
                .push(previous + (current - previous) * (old_distance / (old_distance - distance)));
        }
        if distance <= 0. {
            output.push(current);
        }
        previous = current;
        old_distance = distance;
    }
    output
}

fn patch(
    a: &Poly,
    b: &Poly,
    normal: V,
    prediction: f64,
) -> Option<(Vec<(Point3<f64>, Point3<f64>, f64)>, usize, usize)> {
    let h = a.box_half?;
    let local_normal = a.pose.rotation.inverse() * normal;
    let axis = (0..3).max_by(|&i, &j| local_normal[i].abs().total_cmp(&local_normal[j].abs()))?;
    if local_normal[axis].abs() < 1. - 1e-12
        || (0..3).any(|i| i != axis && local_normal[i].abs() > 1e-12)
    {
        return None;
    }
    let sign = local_normal[axis].signum();
    let reference = axis * 2 + usize::from(sign < 0.);
    let incident = b
        .face_normals
        .iter()
        .enumerate()
        .min_by(|(_, x), (_, y)| x.dot(&normal).total_cmp(&y.dot(&normal)))?
        .0;
    let mut polygon: Vec<_> = b.faces[incident]
        .iter()
        .map(|&i| a.pose.inverse() * b.points[i])
        .collect();
    for side in 0..3 {
        if side != axis {
            polygon = clip(clip(polygon, side, 1., h[side]), side, -1., h[side]);
        }
    }
    let mut points = Vec::new();
    for dynamic in polygon {
        let gap = sign * dynamic[axis] - h[axis];
        if gap > prediction {
            continue;
        }
        let mut fixed = dynamic;
        fixed[axis] = sign * h[axis];
        let p1 = a.pose * fixed;
        let p2 = a.pose * dynamic;
        if !points
            .iter()
            .any(|(_, old, _): &(Point3<f64>, Point3<f64>, f64)| (old - p2).norm_squared() < 1e-20)
        {
            points.push((p1, p2, gap));
        }
    }
    if points.is_empty() {
        None
    } else {
        Some((points, reference, incident))
    }
}

/// One-to-one local-witness matching prevents a cached impulse being duplicated
/// across multiple newly clipped contacts. Large moves/normal changes go cold.
/// Rolling catalog pairs (rapier mode): parry's forced regeneration loses the
/// feature-id warm transfer for regenerated curved-support points. Fill only
/// points that came back cold from the nearest unused old point (same
/// sub-shapes and normal, both witnesses within `prediction`).
pub(crate) fn warm_missing(new: &mut ContactManifold<(), V>, old: &[ContactManifold<(), V>], prediction: f64) {
    let Some(old) = old.iter().find(|m| {
        m.subshape1 == new.subshape1
            && m.subshape2 == new.subshape2
            && m.local_n1.dot(&new.local_n1) > 0.99999
    }) else {
        return;
    };
    let mut used: Vec<bool> = old.points.iter().map(|p| new.points.iter().any(|q| q.data != V::zeros() && q.data == p.data)).collect();
    let limit = prediction.max(1e-6).powi(2);
    for point in new.points.iter_mut().filter(|p| p.data == V::zeros()) {
        let candidate = old
            .points
            .iter()
            .enumerate()
            .filter(|(i, p)| !used[*i] && p.data != V::zeros())
            .map(|(i, p)| {
                let distance = (point.local_p1 - p.local_p1)
                    .norm_squared()
                    .max((point.local_p2 - p.local_p2).norm_squared())
                    as f64;
                (i, distance)
            })
            .filter(|(_, distance)| *distance < limit)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, _)) = candidate {
            used[i] = true;
            point.data = old.points[i].data;
        }
    }
}

fn warm(new: &mut ContactManifold<(), V>, old: &[ContactManifold<(), V>], prediction: f64) {
    let Some(old) = old.iter().find(|m| {
        m.subshape1 == new.subshape1
            && m.subshape2 == new.subshape2
            && m.local_n1.dot(&new.local_n1) > 0.99999
    }) else {
        return;
    };
    let mut used = vec![false; old.points.len()];
    let limit = prediction.max(1e-6).powi(2);
    for point in &mut new.points {
        let candidate = old
            .points
            .iter()
            .enumerate()
            .filter(|(i, _)| !used[*i])
            .map(|(i, p)| {
                let distance = (point.local_p1 - p.local_p1)
                    .norm_squared()
                    .max((point.local_p2 - p.local_p2).norm_squared())
                    as f64;
                (i, distance)
            })
            .filter(|(_, distance)| *distance < limit)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, _)) = candidate {
            used[i] = true;
            point.data = old.points[i].data;
        }
    }
}

/// None denotes unsupported population or a non-static-face minimum axis;
/// Some(empty) denotes a genuinely separated supported population.
pub(crate) fn generate(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f64>,
    prediction: f64,
    previous: &[ContactManifold<(), V>],
) -> Option<Vec<ContactManifold<(), V>>> {
    generate_cached(first, second, relative, prediction, previous, None)
}
pub(crate) fn generate_cached(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f64>,
    prediction: f64,
    previous: &[ContactManifold<(), V>],
    prepared: Option<&crate::cold_static::GeometryCache>,
) -> Option<Vec<ContactManifold<(), V>>> {
    let _total = crate::narrow_profile::Span::new(0);
    if !flat(first) || !flat(second) {
        return None;
    }
    let mut a = Vec::new();
    let b;
    {
        let _stage = crate::narrow_profile::Span::new(1);
        leaves(first, &Isometry3::identity(), true, &mut a).ok()?;
    }
    {
        let _stage = crate::narrow_profile::Span::new(2);
        if let Some(prepared) = prepared {
            b = prepared
                .place_candidates(second, relative, &a, prediction)
                .ok()?;
        } else {
            let mut all = Vec::new();
            leaves(second, relative, false, &mut all).ok()?;
            b = all.into_iter().enumerate().collect();
        }
    }
    if crate::narrow_profile::enabled() {
        let sizes = b
            .iter()
            .map(|(_, p)| p.profile_sizes())
            .fold((0, 0, 0), |(x, y, z), (a, b, c)| (x + a, y + b, z + c));
        crate::narrow_profile::polys(a.len(), b.len(), sizes.0, sizes.1, sizes.2);
    }
    let mut output = Vec::new();
    for (ia, first_part) in a.iter().enumerate() {
        for (ib, second_part) in &b {
            let axis = {
                let _stage = crate::narrow_profile::Span::new(3);
                pair_axis(first_part, second_part, prediction)
            };
            let Some((_, normal)) = axis else {
                continue;
            };
            let (points, reference, incident) = {
                let _stage = crate::narrow_profile::Span::new(4);
                patch(first_part, second_part, normal, prediction)?
            };
            let mut manifold = ContactManifold::with_data(ia as u32, *ib as u32, ());
            manifold.local_n1 = (first_part.pose.rotation.inverse() * normal).cast();
            manifold.local_n2 = (second_part.pose.rotation.inverse() * (-normal)).cast();
            manifold.subshape_pos1 = first.as_compound().map(|_| first_part.pose.cast());
            manifold.subshape_pos2 = second
                .as_compound()
                .map(|_| (relative.inverse() * second_part.pose).cast());
            for (p1, p2, gap) in points {
                manifold.points.push(TrackedContact::new(
                    (first_part.pose.inverse() * p1).cast(),
                    (second_part.pose.inverse() * p2).cast(),
                    PackedFeatureId::face(reference as u32),
                    PackedFeatureId::face(incident as u32),
                    gap as f32,
                ));
            }
            warm(&mut manifold, previous, prediction);
            output.push(manifold);
        }
    }
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_exact_bounds_preserve_child_ids_thresholds_and_warm_rows() {
        let table = SharedShape::cuboid(10., 10., 1.);
        let block = SharedShape::cuboid(1., 1., 1.);
        let body = SharedShape::compound(vec![
            (Isometry3::translation(0., 0., 30.), block.clone()),
            (Isometry3::translation(0., 0., 1.9), block.clone()),
            (Isometry3::translation(0., 0., 40.), block.clone()),
            (Isometry3::translation(4., 0., 1.9), block.clone()),
        ]);
        let cache = crate::cold_static::GeometryCache::default();
        let mut previous = generate(&table, &body, &Isometry3::identity(), 0.02, &[]).unwrap();
        assert_eq!(
            previous.iter().map(|m| m.subshape2).collect::<Vec<_>>(),
            vec![1, 3]
        );
        for m in &mut previous {
            for p in &mut m.points {
                p.data = V::repeat(m.subshape2 as f64 + 1.);
            }
        }
        for pose in [
            Isometry3::identity(),
            Isometry3::translation(0.000123, -0.00017, -0.00001),
            Isometry3::translation(0., 0., 100.),
        ] {
            let plain = generate(&table, &body, &pose, 0.02, &previous);
            let early = generate_cached(&table, &body, &pose, 0.02, &previous, Some(&cache));
            assert_eq!(format!("{plain:?}"), format!("{early:?}"));
        }
        let near = crate::cold_static::GeometryCache::default();
        for gap in [0., 0.02, 0.0200000001, -0.01, -0.05] {
            let pose = Isometry3::translation(0., 0., 2. + gap);
            assert_eq!(
                format!("{:?}", generate(&table, &block, &pose, 0.02, &[])),
                format!(
                    "{:?}",
                    generate_cached(&table, &block, &pose, 0.02, &[], Some(&near))
                )
            );
        }
    }

    #[test]
    fn early_culling_does_not_hide_unsupported_geometry() {
        let table = SharedShape::cuboid(10., 10., 1.);
        let mixed = SharedShape::compound(vec![
            (
                Isometry3::translation(0., 0., 1.9),
                SharedShape::cuboid(1., 1., 1.),
            ),
            (
                Isometry3::translation(0., 0., 100.),
                SharedShape::cylinder(1., 1.),
            ),
        ]);
        let cache = crate::cold_static::GeometryCache::default();
        assert!(generate(&table, &mixed, &Isometry3::identity(), 0.02, &[]).is_none());
        assert!(generate_cached(
            &table,
            &mixed,
            &Isometry3::identity(),
            0.02,
            &[],
            Some(&cache)
        )
        .is_none());
    }

    #[test]
    fn clipped_patch_has_valid_witnesses_support_and_unique_warm_tracking() {
        let table = SharedShape::compound(vec![(
            Isometry3::translation(0., 0., -1.),
            SharedShape::cuboid(2., 2., 1.),
        )]);
        let body = SharedShape::cuboid(3., 3., 0.1);
        let pose = Isometry3::translation(0., 0., 0.05);
        let mut rows = generate(&table, &body, &pose, 0.02, &[]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].points.len(), 4); // A finite 4-corner support patch, not a single hinge.
        for (i, p) in rows[0].points.iter_mut().enumerate() {
            let fixed = rows_pose(&table) * p.local_p1.cast::<f64>();
            let dynamic = pose * p.local_p2.cast::<f64>();
            assert!(
                fixed.x.abs() <= 2. + 1e-8 && fixed.y.abs() <= 2. + 1e-8 && fixed.z.abs() < 1e-8
            );
            assert!((dynamic.z + 0.05).abs() < 1e-8);
            assert!((p.dist as f64 - (dynamic - fixed).z).abs() < 1e-8);
            p.data = V::new(i as f64 + 1., 0., 0.);
        }
        assert_eq!(rows[0].local_n1, V::z().cast::<f32>());
        let warm_rows = generate(&table, &body, &pose, 0.02, &rows).unwrap();
        let mut impulses: Vec<_> = warm_rows[0]
            .points
            .iter()
            .map(|p| p.data.x as u64)
            .collect();
        impulses.sort();
        assert_eq!(impulses, vec![1, 2, 3, 4]);
        rows[0].local_n1 = -rows[0].local_n1;
        let invalid = generate(&table, &body, &pose, 0.02, &rows).unwrap();
        assert!(invalid[0].points.iter().all(|p| p.data == V::zeros()));
        let result = deepest(&table, &body, &pose).unwrap().unwrap();
        assert!((result.0 - 0.05).abs() < 1e-8 && result.1 == V::z());
        assert!(generate(&table, &SharedShape::cylinder(1., 1.), &pose, 0.02, &[]).is_none());
    }
    fn rows_pose(table: &SharedShape) -> Isometry3<f64> {
        table.as_compound().unwrap().shapes()[0].0.cast()
    }

    #[test]
    fn separated_compound_gap_and_unsupported_edge_contacts_are_distinct() {
        let block = SharedShape::cuboid(1., 1., 1.);
        let split = SharedShape::compound(vec![
            (Isometry3::translation(-3., 0., 0.), block.clone()),
            (Isometry3::translation(3., 0., 0.), block.clone()),
        ]);
        assert!(generate(&split, &block, &Isometry3::identity(), 0.02, &[])
            .unwrap()
            .is_empty());
        let rod = SharedShape::cuboid(2., 0.1, 0.1);
        let pose = Isometry3::from_parts(
            V::new(0., 0.25 * 0.816496580927726, 0.25 * 0.577350269189626).into(),
            rapier3d::na::UnitQuaternion::from_euler_angles(
                0.,
                std::f64::consts::FRAC_PI_4,
                std::f64::consts::FRAC_PI_4,
            ),
        );
        assert!(crate::cold_static::depth(&rod, &rod, &pose)
            .unwrap()
            .is_some());
        assert!(generate(&rod, &rod, &pose, 0.02, &[]).is_none()); // Not silently reinterpreted as a face patch.
    }
}

pub(crate) fn deepest(
    first: &SharedShape,
    second: &SharedShape,
    relative: &Isometry3<f64>,
) -> Option<Option<(f64, V, Point3<f64>)>> {
    let rows = generate(first, second, relative, 0., &[])?;
    let mut result = None;
    let mut deepest = 0.;
    for m in rows {
        let local = m.subshape_pos1.unwrap_or_default().cast::<f64>();
        for point in m.points {
            if point.dist < deepest {
                deepest = point.dist;
                result = Some((
                    -deepest as f64,
                    local.rotation * m.local_n1.cast::<f64>(),
                    local * point.local_p1.cast::<f64>(),
                ));
            }
        }
    }
    Some(result)
}
