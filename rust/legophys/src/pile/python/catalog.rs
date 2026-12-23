//! Strict SI part-manifest admission. No arm, MJCF compiler, or dynamics fallback.
use super::*;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pose {
    xyz: [f64; 3],
    quat: [f64; 4],
}
impl Pose {
    fn iso(&self) -> Result<Isometry3<f64>, String> {
        let q = rotation(self.quat)?;
        if self
            .xyz
            .iter()
            .any(|x| !x.is_finite() || !(x * 1000.).is_finite())
        {
            return Err("nonfinite catalog pose".into());
        }
        let pose = Isometry3::from_parts((V::from(self.xyz) * 1000.).into(), q);
        if pose
            .cast::<f32>()
            .translation
            .vector
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("catalog pose exceeds collision precision range".into());
        }
        Ok(pose)
    }
}
fn rotation(q: [f64; 4]) -> Result<UnitQuaternion<f64>, String> {
    let quaternion = Quaternion::new(q[0], q[1], q[2], q[3]);
    if q.iter().any(|v| !v.is_finite()) || (quaternion.norm_squared() - 1.).abs() > 1e-6 {
        return Err("catalog quaternion must be finite and unit wxyz".into());
    }
    Ok(UnitQuaternion::new_normalize(quaternion))
}
#[derive(Deserialize)]
struct Units {
    length: String,
    mass: String,
    inertia: String,
}
#[derive(Deserialize)]
struct Frame {
    up: String,
    handedness: String,
    ldraw_to_body: [[f64; 3]; 3],
    metres_per_ldu: f64,
}
#[derive(Deserialize)]
struct Inertial {
    mass_kg: f64,
    center_of_mass_m: [f64; 3],
    principal_axes_wxyz: [f64; 4],
    diagonal_kg_m2: [f64; 3],
    model: String,
}
#[derive(Deserialize)]
struct Material {
    density_kg_m3: f64,
    friction: f64,
    measured: bool,
    /// Optional rolling-resistance length (m); default rolling::NOMINAL_M.
    #[serde(default)]
    rolling_resistance_m: Option<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EndClipPlane {
    normal: [f64;3],
    offset_m: f64,
}
#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Shape {
    #[serde(rename = "box")]
    Box {
        pose: Pose,
        half_extents_m: [f64; 3],
    },
    #[serde(rename = "cylinder")]
    Cylinder {
        pose: Pose,
        radius_m: f64,
        half_length_m: f64,
        #[serde(default)]
        end_clip_planes: Vec<EndClipPlane>,
        /// Catalog semantics: "stud" for shapes built from LDraw p/stud.dat.
        #[serde(default)]
        role: Option<String>,
        /// Source primitive of a role-tagged shape (provenance only).
        #[serde(default)]
        #[allow(dead_code)]
        primitive: Option<String>,
    },
    #[serde(rename = "annular_tube")]
    AnnularTube {
        pose: Pose,
        axis: String,
        outer_radius_m: f64,
        inner_radius_m: f64,
        half_length_m: f64,
        #[serde(default)]
        end_clip_planes: Vec<EndClipPlane>,
        /// Catalog semantics: "stud" for hollow top studs (LDraw p/stud2.dat).
        #[serde(default)]
        role: Option<String>,
        /// Source primitive of a role-tagged shape (provenance only).
        #[serde(default)]
        #[allow(dead_code)]
        primitive: Option<String>,
    },
    #[serde(rename = "convex_hull")]
    ConvexHull {
        pose: Pose,
        vertices_m: Vec<[f64; 3]>,
    },
}
#[derive(Deserialize)]
struct Manifest {
    schema: String,
    schema_version: u32,
    part_id: String,
    units: Units,
    frame: Frame,
    inertial: Inertial,
    material: Material,
    shapes: Vec<Shape>,
    provenance: serde_json::Value,
}

fn millimetres(value: f64) -> Result<f32, String> {
    let result = (value * 1000.) as f32;
    if !value.is_finite() || !result.is_finite() {
        return Err("nonfinite or unrepresentable collision coordinate".into());
    }
    Ok(result)
}
/// Top-edge rounding of a catalog stud, mm. Source: LDraw official
/// p/stud-logo4.dat ("Stud with LEGO Logo - 3D with Rounded Top"): a 6 LDU
/// cylinder to 3.4 LDU, then torus t01o0714 scaled 5.6 LDU (tube radius
/// 6 - 5.6 = 0.4 LDU) to the 5.6 LDU top disc; 0.4 LDU x 0.4 mm/LDU = 0.16 mm.
pub(crate) const STUD_TOP_FILLET_MM: f32 = 0.16;

fn dimension(value: f64) -> Result<f32, String> {
    let result = millimetres(value)?;
    if result <= 0. {
        return Err("catalog dimensions must be strictly positive".into());
    }
    Ok(result)
}

fn local_clip_planes(clips:Vec<EndClipPlane>,pose:&Isometry3<f64>)->Result<Vec<crate::collision::ClipPlane>,String> {
    if clips.len()>4 {return Err("round primitives support at most four end_clip_planes".into());}
    let mut result=Vec::new();
    for clip in clips {
        let normal=V::from(clip.normal);
        if !normal.iter().all(|v|v.is_finite()) || !clip.offset_m.is_finite() || (normal.norm_squared()-1.).abs()>1e-8 {
            return Err("end_clip_planes require finite unit outward BODY-frame normals and offsets".into());
        }
        let local=pose.rotation.inverse()*normal;
        let offset=clip.offset_m*1000.-normal.dot(&pose.translation.vector);
        if !offset.is_finite() || !(offset as f32).is_finite() {return Err("unrepresentable end_clip_planes offset".into());}
        result.push(crate::collision::ClipPlane{normal:local.into(),offset_mm:offset});
    }
    Ok(result)
}

pub(super) struct Loaded {
    id: String,
    pub(super) part: Part,
    body: Body,
}

pub(super) fn parse(text: &str) -> Result<Loaded, String> {
    if text.len() > 64 * 1024 * 1024 {
        return Err("catalog manifest exceeds 64 MiB limit".into());
    }
    let m: Manifest =
        serde_json::from_str(text).map_err(|e| format!("invalid catalog manifest: {e}"))?;
    if m.schema != "rust-catalog-part-v1" || m.schema_version != 1 {
        return Err("unsupported catalog schema (requires rust-catalog-part-v1 version 1)".into());
    }
    if m.part_id.trim().is_empty()
        || m.part_id.len() > 256
        || m.part_id.chars().any(char::is_control)
    {
        return Err("invalid catalog part_id".into());
    }
    if m.units.length != "m" || m.units.mass != "kg" || m.units.inertia != "kg*m^2" {
        return Err("catalog units must be m, kg, kg*m^2".into());
    }
    if m.frame.up != "+Z"
        || m.frame.handedness != "right"
        || m.frame.ldraw_to_body != [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
        || m.frame.metres_per_ldu != 0.0004
    {
        return Err(
            "unsupported catalog frame; shapes must already be in right-handed Z-up body metres"
                .into(),
        );
    }
    if !m.provenance.is_object() || m.provenance.as_object().unwrap().is_empty() {
        return Err("catalog provenance must be a nonempty object (retained by caller)".into());
    }
    let p = m.inertial;
    if !p.mass_kg.is_finite()
        || p.mass_kg <= 0.
        || p.model.trim().is_empty()
        || p.center_of_mass_m
            .iter()
            .any(|v| !v.is_finite() || !(v * 1000.).is_finite())
        || p.diagonal_kg_m2.iter().any(|v| !v.is_finite() || *v <= 0.)
    {
        return Err("invalid catalog mass, COM, principal inertia or model provenance".into());
    }
    for i in 0..3 {
        let others = p.diagonal_kg_m2[(i + 1) % 3] + p.diagonal_kg_m2[(i + 2) % 3];
        if p.diagonal_kg_m2[i] > others * (1. + 1e-9) {
            return Err("catalog principal inertia violates triangle inequality".into());
        }
    }
    let principal = rotation(p.principal_axes_wxyz)?.to_rotation_matrix();
    let unit = arm::coupled::BRICK_KG;
    let inverse_inertia = principal
        * M::from_diagonal(&V::from(p.diagonal_kg_m2.map(|v| unit * 1e-6 / v)))
        * principal.inverse();
    let inverse_mass = unit / p.mass_kg;
    if !inverse_mass.is_finite()
        || inverse_mass <= 0.
        || inverse_inertia.iter().any(|v| !v.is_finite())
        || inverse_inertia.try_inverse().is_none()
    {
        return Err("unrepresentable catalog mass or inertia".into());
    }
    if !m.material.friction.is_finite()
        || m.material.friction < 0.
        || !m.material.density_kg_m3.is_finite()
        || m.material.density_kg_m3 <= 0.
        || m.material.rolling_resistance_m.is_some_and(|r| !r.is_finite() || r < 0. || r > 1e-3)
    {
        return Err("invalid catalog material".into());
    }
    // Measured/provenance labels are caller evidence, not engine certification.
    let _measured = m.material.measured;
    if m.shapes.is_empty() || m.shapes.len() > 4096 {
        return Err("catalog requires 1..4096 shapes".into());
    }
    let mut children = Vec::with_capacity(m.shapes.len());
    let mut annuli = crate::collision::Annuli::new();
    let mut vertex_count = 0usize;
    for s in m.shapes {
        let (pose, shape) = match s {
            Shape::Box {
                pose,
                half_extents_m: h,
            } => (
                pose.iso()?,
                SharedShape::cuboid(dimension(h[0])?, dimension(h[1])?, dimension(h[2])?),
            ),
            Shape::Cylinder {
                pose,
                radius_m,
                half_length_m,
                end_clip_planes,
                role,
                ..
            } => {
                // Manifest cylinders are Z-axial; Parry cylinders are Y-axial.
                let pose = pose.iso()? * Isometry3::rotation(V::x() * std::f64::consts::FRAC_PI_2);
                let clips=local_clip_planes(end_clip_planes,&pose)?;
                crate::tube::clipped::well_formed_dimensions(radius_m*1000.,half_length_m*1000.,0.,&clips)?;
                let shape=SharedShape::cylinder(dimension(half_length_m)?,dimension(radius_m)?);
                crate::tube::clipped::well_formed(shape.as_cylinder().unwrap(),0.,&clips)?;
                if !clips.is_empty() {annuli.set_end_clips(children.len() as u32,clips);}
                match role.as_deref() {
                    None => {}
                    Some("stud") => {
                        if STUD_TOP_FILLET_MM >= dimension(radius_m)?.min(2. * dimension(half_length_m)?) {
                            return Err("role stud: cylinder smaller than the stud top fillet".into());
                        }
                        annuli.set_stud_fillet(children.len() as u32, STUD_TOP_FILLET_MM);
                    }
                    Some(r) => return Err(format!("unknown cylinder role {r:?}")),
                }
                (pose,shape)
            }
            Shape::AnnularTube {
                pose,
                axis,
                outer_radius_m,
                inner_radius_m,
                half_length_m,
                end_clip_planes,
                role,
                ..
            } => {
                if end_clip_planes.len()>4 {
                    return Err("annular_tube supports at most four end_clip_planes".into());
                }
                if axis != "+Z" {
                    return Err("annular_tube axis must be explicit '+Z'; use pose quaternion for other attitudes".into());
                }
                let outer = dimension(outer_radius_m)?;
                let inner = dimension(inner_radius_m)?;
                if inner >= outer {
                    return Err("annular_tube requires 0 < inner_radius_m < outer_radius_m".into());
                }
                let pose=pose.iso()? * Isometry3::rotation(V::x() * std::f64::consts::FRAC_PI_2);
                let local_clips=local_clip_planes(end_clip_planes,&pose)?;
                // Admission uses declared f64 SI dimensions as well as native
                // f32 bounds: rounding a nominal end must not invent a sliver.
                crate::tube::clipped::well_formed_dimensions(outer_radius_m*1000.,half_length_m*1000.,inner_radius_m*1000.,&local_clips)?;
                let shape=SharedShape::cylinder(dimension(half_length_m)?,outer);
                crate::tube::clipped::well_formed(shape.as_cylinder().unwrap(),inner,&local_clips)?;
                annuli.insert(children.len() as u32,inner);
                if !local_clips.is_empty() {annuli.set_end_clips(children.len() as u32,local_clips);}
                match role.as_deref() {
                    None => {}
                    // Hollow stud (p/stud2.dat): LDraw stud2-logo4.dat rounds
                    // only the OUTER top edge (same t01o0714 x 5.6 torus).
                    Some("stud") => {
                        if STUD_TOP_FILLET_MM >= (outer - inner).min(2. * dimension(half_length_m)?) {
                            return Err("role stud: annular wall thinner than the stud top fillet".into());
                        }
                        annuli.set_stud_fillet(children.len() as u32, STUD_TOP_FILLET_MM);
                    }
                    Some(r) => return Err(format!("unknown annular_tube role {r:?}")),
                }
                (pose,shape)
            }
            Shape::ConvexHull { pose, vertices_m } => {
                vertex_count += vertices_m.len();
                if !(4..=100_000).contains(&vertices_m.len()) || vertex_count > 1_000_000 {
                    return Err(
                        "catalog convex vertex budget exceeded or fewer than four vertices".into(),
                    );
                }
                let points = vertices_m
                    .into_iter()
                    .map(|v| {
                        Ok(Point3::new(
                            millimetres(v[0])?,
                            millimetres(v[1])?,
                            millimetres(v[2])?,
                        ))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let shape =
                    crate::face_normal::convex_hull(&points).ok_or("degenerate catalog convex hull")?;
                let volume = shape.mass_properties(1.).mass();
                if !volume.is_finite() || volume <= 0. {
                    return Err("zero-volume catalog convex hull".into());
                }
                (pose.iso()?, shape)
            }
        };
        let geometric = shape.mass_properties(1.);
        if !geometric.mass().is_finite()
            || geometric.mass() <= 0.
            || geometric
                .reconstruct_inertia_matrix()
                .iter()
                .any(|v| !v.is_finite())
        {
            return Err("catalog geometry has unrepresentable or zero-volume mass bounds".into());
        }
        children.push((pose.cast(), shape));
    }
    let shape = SharedShape::compound(children);
    crate::collision::validate(&shape, &annuli)?;
    let aabb = shape.compute_local_aabb();
    if aabb
        .mins
        .iter()
        .chain(aabb.maxs.iter())
        .any(|v| !v.is_finite())
    {
        return Err("catalog compound has nonfinite collision bounds".into());
    }
    let center = V::from(p.center_of_mass_m) * 1000.;
    if (0..3)
        .any(|i| center[i] < aabb.mins[i] as f64 - 1e-5 || center[i] > aabb.maxs[i] as f64 + 1e-5)
    {
        return Err("catalog COM lies outside collision-compound bounds".into());
    }
    Ok(Loaded {
        id: m.part_id,
        part: Part {
            shape,
            annuli,
            center: Point3::from(center),
            inverse_inertia,
            friction: m.material.friction,
            rolling_resistance: m.material.rolling_resistance_m.unwrap_or(crate::rolling::NOMINAL_M) * 1000.,
            narrow_geometry: Default::default(),
        },
        body: Body {
            velocity: V::zeros(),
            spin: V::zeros(),
            inverse_mass,
            inverse_inertia,
        },
    })
}

pub(super) fn append(
    world: &mut World,
    text: &str,
    xyz: [f64; 3],
    wxyz: [f64; 4],
) -> PyResult<usize> {
    // A compiled MJCF scene already has one authoritative Part per free body.
    // Robot presence is not an incompatibility. Keep every native body slot
    // aligned and reject legacy homogeneous multi-body worlds explicitly.
    if world.parts.len() + 1 != world.poses.len()
        || world.bodies.len() != world.poses.len()
        || world.body_names.len() + 1 != world.poses.len()
        || world.qpos_offsets.len() > world.body_names.len()
    {
        return Err(PyValueError::new_err(
            "catalog append requires aligned per-body geometry, poses, bodies and names; legacy homogeneous bodies must use typed scene loading",
        ));
    }
    let loaded = parse(text).map_err(PyValueError::new_err)?;
    let pose = Pose { xyz, quat: wxyz }
        .iso()
        .map_err(PyValueError::new_err)?;
    let id = world.poses.len();
    // Native-only catalog bodies have no compiled MJCF qpos address. Preserve
    // qpos_offsets as its original compiled-body prefix, never invent a slot.
    world.body_names.push(format!("{}#{id}", loaded.id));
    world.parts.push(loaded.part);
    world.bodies.push(loaded.body);
    world.poses.push(pose);
    world.restart_settlement("spawn");
    Ok(id)
}

#[cfg(test)]
mod runtime_annular_tests {
    use super::*;
    fn fixture()->serde_json::Value {
        serde_json::json!({"schema":"rust-catalog-part-v1","schema_version":1,"part_id":"annular_runtime_pure",
            "units":{"length":"m","mass":"kg","inertia":"kg*m^2"},
            "frame":{"up":"+Z","handedness":"right","metres_per_ldu":0.0004,
                "ldraw_to_body":[[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]},
            "inertial":{"mass_kg":0.00267,"center_of_mass_m":[0.0001,-0.0002,0.0003],
                "principal_axes_wxyz":[(0.15f64).cos(),0.,0.,(0.15f64).sin()],
                "diagonal_kg_m2":[2e-8,3e-8,4e-8],"model":"test_explicit_not_geometry_derived"},
            "material":{"density_kg_m3":1050.,"friction":0.5,"measured":false},
            "shapes":[{"kind":"annular_tube","axis":"+Z","pose":{"xyz":[0.,0.,0.],"quat":[1.,0.,0.,0.]},
                "outer_radius_m":0.0024,"inner_radius_m":0.0016,"half_length_m":0.0008,"end_clip_planes":[]}],
            "provenance":{"test":"stage1 runtime annular, zero dynamics"}})
    }
    #[test]
    fn pure_annular_empty_clips_and_authoritative_inertials() {
        let manifest=fixture();let text=manifest.to_string();let loaded=parse(&text).unwrap();
        let supplied:Manifest=serde_json::from_str(&text).unwrap();let p=supplied.inertial;
        let unit=arm::coupled::BRICK_KG;
        assert_eq!(loaded.body.inverse_mass.to_bits(),(unit/p.mass_kg).to_bits());
        let expected=V::from(p.center_of_mass_m)*1000.;
        for i in 0..3 {assert_eq!(loaded.part.center[i].to_bits(),expected[i].to_bits());}
        let rot=rotation(p.principal_axes_wxyz).unwrap().to_rotation_matrix();
        let tensor=rot*M::from_diagonal(&V::from(p.diagonal_kg_m2.map(|v|unit*1e-6/v)))*rot.inverse();
        for r in 0..3 {for c in 0..3 {assert_eq!(loaded.part.inverse_inertia[(r,c)].to_bits(),tensor[(r,c)].to_bits());}}
        assert_eq!(loaded.part.annuli.len(),1);
        let mut nofield=manifest.clone();nofield["shapes"][0].as_object_mut().unwrap().remove("end_clip_planes");
        assert!(parse(&nofield.to_string()).is_ok());
    }
    #[test]
    fn pure_solid_cylinder_clips_use_body_frame_and_supplied_inertials() {
        let mut v=fixture();
        v["shapes"][0]=serde_json::json!({"kind":"cylinder","radius_m":0.0024,"half_length_m":0.0008,
            "pose":{"xyz":[0.001,0.,0.002],"quat":[(0.5f64).sqrt(),(0.5f64).sqrt(),0.,0.]},
            "end_clip_planes":[{"normal":[0.,0.,1.],"offset_m":0.0015}]});
        let loaded=parse(&v.to_string()).unwrap();assert!(loaded.part.annuli.has_end_clips());
        assert_eq!(loaded.part.annuli.len(),0,"a clipped solid is NOT an annulus");
        let original=parse(&fixture().to_string()).unwrap();
        assert_eq!(loaded.body.inverse_mass.to_bits(),original.body.inverse_mass.to_bits());
        for r in 0..3 {assert_eq!(loaded.part.center[r].to_bits(),original.part.center[r].to_bits());
            for c in 0..3 {assert_eq!(loaded.part.inverse_inertia[(r,c)].to_bits(),original.part.inverse_inertia[(r,c)].to_bits());}}
        let clip=&loaded.part.annuli.end_clips(0)[0];let child=&loaded.part.shape.as_compound().unwrap().shapes()[0].0;
        for point in [V::zeros(),V::new(1.,2.,-1.)] {
            let body=child.cast::<f64>()*Point3::from(point);
            let local=V::from(clip.normal).dot(&point)-clip.offset_mm;
            assert!((local-(body.z-1.5)).abs()<1e-6,"clip offset must be BODY frame, not tube local");
        }
    }
    #[test]
    fn pure_annular_accepts_valid_body_clips_and_rejects_invalid_geometry() {
        let mut v=fixture();v["shapes"][0]["end_clip_planes"]=serde_json::json!([{"normal":[0.,0.,1.],"offset_m":0.}]);
        let clipped=parse(&v.to_string()).unwrap();assert_eq!(clipped.part.annuli.end_clips(0).len(),1);
        let original=parse(&fixture().to_string()).unwrap();
        assert_eq!(clipped.body.inverse_mass.to_bits(),original.body.inverse_mass.to_bits());
        for r in 0..3 {assert_eq!(clipped.part.center[r].to_bits(),original.part.center[r].to_bits());
            for c in 0..3 {assert_eq!(clipped.part.inverse_inertia[(r,c)].to_bits(),original.part.inverse_inertia[(r,c)].to_bits());}}
        let mut bad=v.clone();bad["shapes"][0]["end_clip_planes"][0]["normal"]=serde_json::json!([0.,0.,0.]);
        assert!(parse(&bad.to_string()).is_err());
        let mut bad=v.clone();bad["shapes"][0]["end_clip_planes"][0]["offset_m"]=serde_json::json!(-0.0008);
        assert!(parse(&bad.to_string()).is_err());
        for key in ["inner_radius_m","outer_radius_m","half_length_m"] {
            let mut v=fixture();v["shapes"][0][key]=serde_json::json!(0.);assert!(parse(&v.to_string()).is_err());
        }
        let mut v=fixture();v["shapes"][0]["axis"]=serde_json::json!("+Y");assert!(parse(&v.to_string()).is_err());
    }
}
