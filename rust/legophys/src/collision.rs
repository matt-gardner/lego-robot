//! Explicit per-leaf collision semantics. Shape layout never implies a bore.
use rapier3d::parry::shape::SharedShape;
use std::{collections::BTreeMap, ops::{Deref,DerefMut}};

/// A leaf-local outward halfspace, n dot p <= offset_mm. Catalog input is BODY
/// frame SI and is transformed explicitly at the loader boundary.
#[derive(Clone,Debug)]
#[cfg_attr(feature="python",derive(serde::Serialize,serde::Deserialize))]
pub struct ClipPlane {pub normal:[f64;3],pub offset_mm:f64}

/// Explicit inner radii plus optional native end clipping; layout implies neither.
/// `stud_fillets`: leaf -> top-edge (+Y cap) fillet radius in mm, only for
/// catalog leaves tagged role "stud" (LDraw stud-logo4.dat rounded top).
#[derive(Clone,Default)]
#[cfg_attr(feature="python",derive(serde::Serialize,serde::Deserialize))]
pub struct Annuli {radii:BTreeMap<u32,f32>,end_clips:BTreeMap<u32,Vec<ClipPlane>>,
    #[cfg_attr(feature="python",serde(serialize_with="crate::pile::legacy_snapshot::ser_fillets",deserialize_with="crate::pile::legacy_snapshot::de_fillets"))]
    stud_fillets:BTreeMap<u32,f32>}
impl Annuli {
    pub const fn new()->Self {Self{radii:BTreeMap::new(),end_clips:BTreeMap::new(),stud_fillets:BTreeMap::new()}}
    pub(crate) fn set_stud_fillet(&mut self,leaf:u32,radius_mm:f32) {self.stud_fillets.insert(leaf,radius_mm);}
    /// Top-edge fillet radius (mm) of a role-"stud" cylinder leaf; None when
    /// untagged or with LEGOPHYS_NO_STUD_FILLET=1.
    pub(crate) fn stud_fillet(&self,leaf:u32)->Option<f32> {
        if self.stud_fillets.is_empty() || crate::env_flag!("LEGOPHYS_NO_STUD_FILLET") {return None;}
        self.stud_fillets.get(&leaf).copied()
    }
    pub(crate) fn stud_fillets(&self)->&BTreeMap<u32,f32> {&self.stud_fillets}
    pub(crate) fn set_end_clips(&mut self,leaf:u32,planes:Vec<ClipPlane>) {self.end_clips.insert(leaf,planes);}
    pub(crate) fn end_clips(&self,leaf:u32)->&[ClipPlane] {self.end_clips.get(&leaf).map_or(&[],Vec::as_slice)}
    pub(crate) fn has_end_clips(&self)->bool {self.end_clips.values().any(|v|!v.is_empty())}
    pub fn is_empty(&self)->bool {self.radii.is_empty() && !self.has_end_clips()}
}
impl Deref for Annuli {type Target=BTreeMap<u32,f32>;fn deref(&self)->&Self::Target {&self.radii}}
impl DerefMut for Annuli {fn deref_mut(&mut self)->&mut Self::Target {&mut self.radii}}
impl<const N:usize> From<[(u32,f32);N]> for Annuli {fn from(v:[(u32,f32);N])->Self {Self{radii:BTreeMap::from(v),end_clips:BTreeMap::new(),stud_fillets:BTreeMap::new()}}}
impl<'a> IntoIterator for &'a Annuli {type Item=(&'a u32,&'a f32);type IntoIter=std::collections::btree_map::Iter<'a,u32,f32>;fn into_iter(self)->Self::IntoIter {self.radii.iter()}}
pub(crate) static SOLID: Annuli = Annuli::new();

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
    for (&index,planes) in &annuli.end_clips {
        let inner=annuli.get(&index).copied().unwrap_or(0.);
        let cylinder=leaf(shape,index).and_then(|s|s.as_cylinder()).ok_or("end clips require cylinder leaf")?;
        crate::tube::clipped::well_formed(cylinder,inner,planes)?;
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
