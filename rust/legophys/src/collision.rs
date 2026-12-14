//! Explicit per-leaf collision semantics. Shape layout never implies a bore.
use rapier3d::parry::shape::SharedShape;
use std::{collections::BTreeMap, ops::Deref};

/// Inner radii in internal millimetres, keyed by an explicit compound leaf ID.
pub type Annuli = BTreeMap<u32, f32>;
pub(crate) static SOLID: Annuli = BTreeMap::new();

#[derive(Clone)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
pub struct CollisionShape {
    pub(crate) outer: SharedShape,
    pub(crate) annuli: Annuli,
}
impl Deref for CollisionShape {
    type Target = SharedShape;
    fn deref(&self) -> &SharedShape {
        &self.outer
    }
}
impl From<SharedShape> for CollisionShape {
    fn from(outer: SharedShape) -> Self {
        Self {
            outer,
            annuli: Annuli::new(),
        }
    }
}
impl CollisionShape {
    pub fn with_annuli(outer: SharedShape, annuli: Annuli) -> Result<Self, String> {
        validate(&outer, &annuli)?;
        Ok(Self { outer, annuli })
    }
    pub fn annuli(&self) -> &Annuli {
        &self.annuli
    }
    pub fn outer(&self) -> &SharedShape {
        &self.outer
    }
}

pub(crate) fn leaf(shape: &SharedShape, index: u32) -> Option<&SharedShape> {
    if let Some(compound) = shape.as_compound() {
        compound.shapes().get(index as usize).map(|p| &p.1)
    } else if index == 0 {
        Some(shape)
    } else {
        None
    }
}
pub fn validate(shape: &SharedShape, annuli: &Annuli) -> Result<(), String> {
    if !annuli.is_empty()
        && shape.as_compound().is_some_and(|c| {
            c.shapes()
                .iter()
                .any(|(_, child)| child.as_support_map().is_none())
        })
    {
        return Err("annular metadata requires flat convex/support-map collision leaves".into());
    }
    for (&index, &inner) in annuli {
        let cylinder = leaf(shape, index)
            .and_then(|s| s.as_cylinder())
            .ok_or_else(|| format!("annular metadata leaf {index} is not a cylinder"))?;
        if !inner.is_finite()
            || inner <= 0.
            || !cylinder.radius.is_finite()
            || inner >= cylinder.radius
            || !cylinder.half_height.is_finite()
            || cylinder.half_height <= 0.
        {
            return Err(format!(
                "invalid annular radii or half length at leaf {index}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::na::Isometry3;

    #[test]
    fn only_explicit_leaf_metadata_makes_an_annulus() {
        let children: Vec<_> = (0..16)
            .map(|_| (Isometry3::identity(), SharedShape::cylinder(4., 3.2)))
            .collect();
        let outer = SharedShape::compound(children);
        let solid = CollisionShape::from(outer.clone());
        assert!(solid.annuli().is_empty());
        let hollow = CollisionShape::with_annuli(outer, Annuli::from([(11, 2.4)])).unwrap();
        let removed = crate::tube::mass(&solid).mass() - crate::tube::mass(&hollow).mass();
        let expected = std::f32::consts::PI * 2.4f32.powi(2) * 8.;
        assert!((removed - expected).abs() < 0.01);
        let declared = crate::tube::brick();
        assert_eq!(declared.annuli().len(), 3);
    }

    #[test]
    fn malformed_or_undeclared_leaf_geometry_is_rejected() {
        let cylinder = SharedShape::cylinder(4., 5.);
        for (index, radius) in [(0, 0.), (0, -1.), (0, 5.), (0, 6.), (0, f32::NAN), (7, 2.)] {
            assert!(
                CollisionShape::with_annuli(cylinder.clone(), Annuli::from([(index, radius)]))
                    .is_err()
            );
        }
        assert!(CollisionShape::with_annuli(
            SharedShape::cuboid(1., 1., 1.),
            Annuli::from([(0, 0.5)])
        )
        .is_err());
        // Parry itself forbids nested composites at construction. A valid
        // flat but non-support-map leaf must also be rejected by our boundary.
        let unsupported = SharedShape::compound(vec![
            (
                Isometry3::identity(),
                SharedShape::halfspace(rapier3d::na::Vector3::y_axis()),
            ),
            (Isometry3::identity(), cylinder),
        ]);
        assert!(CollisionShape::with_annuli(unsupported, Annuli::from([(1, 2.)])).is_err());
    }
}
