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
    },
    #[serde(rename = "annular_tube")]
    AnnularTube {
        pose: Pose,
        axis: String,
        outer_radius_m: f64,
        inner_radius_m: f64,
        half_length_m: f64,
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
fn dimension(value: f64) -> Result<f32, String> {
    let result = millimetres(value)?;
    if result <= 0. {
        return Err("catalog dimensions must be strictly positive".into());
    }
    Ok(result)
}

pub(super) struct Loaded {
    id: String,
    part: Part,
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
            } => {
                // Manifest cylinders are Z-axial; Parry cylinders are Y-axial.
                let pose = pose.iso()? * Isometry3::rotation(V::x() * std::f64::consts::FRAC_PI_2);
                (
                    pose,
                    SharedShape::cylinder(dimension(half_length_m)?, dimension(radius_m)?),
                )
            }
            Shape::AnnularTube {
                pose,
                axis,
                outer_radius_m,
                inner_radius_m,
                half_length_m,
            } => {
                if axis != "+Z" {
                    return Err("annular_tube axis must be explicit '+Z'; use pose quaternion for other attitudes".into());
                }
                let outer = dimension(outer_radius_m)?;
                let inner = dimension(inner_radius_m)?;
                if inner >= outer {
                    return Err("annular_tube requires 0 < inner_radius_m < outer_radius_m".into());
                }
                annuli.insert(children.len() as u32, inner);
                (
                    pose.iso()? * Isometry3::rotation(V::x() * std::f64::consts::FRAC_PI_2),
                    SharedShape::cylinder(dimension(half_length_m)?, outer),
                )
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
                    SharedShape::convex_hull(&points).ok_or("degenerate catalog convex hull")?;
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
    if world.robot.is_some() || world.parts.len() + 1 != world.poses.len() {
        return Err(PyValueError::new_err(
            "catalog append requires an arm-free empty or typed-parts world",
        ));
    }
    let loaded = parse(text).map_err(PyValueError::new_err)?;
    let pose = Pose { xyz, quat: wxyz }
        .iso()
        .map_err(PyValueError::new_err)?;
    let id = world.poses.len();
    world.body_names.push(format!("{}#{id}", loaded.id));
    world.parts.push(loaded.part);
    world.bodies.push(loaded.body);
    world.poses.push(pose);
    world.restart_settlement("spawn");
    Ok(id)
}
