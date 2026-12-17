use super::*;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pose {
    xyz: [f64; 3],
    quat: [f64; 4],
}
impl Pose {
    fn valid(&self) -> bool {
        self.xyz.iter().chain(&self.quat).all(|x| x.is_finite())
            && self.quat.iter().map(|x| x * x).sum::<f64>() > 1e-20
    }
    fn iso(&self) -> Isometry3<f64> {
        let [w, x, y, z] = self.quat;
        Isometry3::from_parts(
            (V::from(self.xyz) * 1000.).into(),
            UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)),
        )
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Geom {
    pose: Pose,
    kind: String,
    size: [f32; 3],
    vertices: Vec<[f32; 3]>,
}
fn compound(geoms: Vec<Geom>) -> PyResult<SharedShape> {
    if geoms.is_empty() {
        return Err(PyValueError::new_err("empty collision group"));
    }
    let mut parts = Vec::with_capacity(geoms.len());
    for geom in geoms {
        if !geom.pose.valid()
            || geom.size.iter().any(|x| !x.is_finite() || *x < 0.)
            || geom.vertices.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(PyValueError::new_err(
                "invalid geometry pose, dimensions or vertices",
            ));
        }
        let required = match geom.kind.as_str() {
            "box" => 3,
            "capsule" | "cylinder" => 2,
            "sphere" => 1,
            _ => 0,
        };
        if geom.size[..required].iter().any(|x| *x <= 0.) {
            return Err(PyValueError::new_err("non-positive shape dimensions"));
        }
        let [x, y, z] = geom.size.map(|n| n * 1000.);
        let mut pose = geom.pose.iso();
        let shape = match geom.kind.as_str() {
            "mesh" => {
                let points: Vec<_> = geom
                    .vertices
                    .into_iter()
                    .map(|v| Point3::from(v) * 1000.)
                    .collect();
                SharedShape::convex_hull(&points)
                    .ok_or_else(|| PyValueError::new_err("degenerate collision mesh"))?
            }
            "box" => SharedShape::cuboid(x, y, z),
            "plane" => {
                // Finite backing slab covers the robot workspace.
                pose *= Isometry3::translation(0., 0., -10.);
                SharedShape::cuboid(x.max(1000.), y.max(1000.), 10.)
            }
            "capsule" => SharedShape::capsule_z(y, x),
            "sphere" => SharedShape::ball(x),
            "cylinder" => {
                pose *= Isometry3::rotation(V::x() * std::f64::consts::FRAC_PI_2);
                SharedShape::cylinder(y, x)
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported geometry {other}"
                )))
            }
        };
        parts.push((pose.cast(), shape));
    }
    Ok(SharedShape::compound(parts))
}
#[derive(Deserialize)]
struct Object {
    pose: Pose,
    inertial: Pose,
    mass: f64,
    diagonal: [f64; 3],
    friction: f64,
    geoms: Vec<Geom>,
}
#[derive(Deserialize)]
struct CompiledInertial {
    mass: f64,
    center: [f64; 3],
    tensor: [[f64; 3]; 3],
}
#[derive(Deserialize)]
struct Description {
    dt: f64,
    #[serde(default)]
    body_names: Vec<String>,
    #[serde(default)]
    joint_names: Vec<String>,
    #[serde(default)]
    link_names: Vec<String>,
    #[serde(default)]
    qpos_offsets: Vec<usize>,
    base: Pose,
    q: [f64; 6],
    fixed: Vec<Geom>,
    links: Vec<Vec<Geom>>,
    link_inertials: [CompiledInertial; 6],
    allowed: std::collections::BTreeSet<(usize, usize, u32, u32)>,
    objects: Vec<Object>,
}

pub(super) fn load(xml: &str, description: &str) -> PyResult<World> {
    let d: Description =
        serde_json::from_str(description).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if !d.dt.is_finite()
        || d.dt <= 0.
        || !d.base.valid()
        || d.q.iter().any(|x| !x.is_finite())
    {
        return Err(PyValueError::new_err("invalid timestep, base pose or joint state"));
    }
    let n = d.objects.len();
    if (!d.body_names.is_empty() && d.body_names.len() != n)
        || (!d.qpos_offsets.is_empty() && d.qpos_offsets.len() != n)
        || (!d.joint_names.is_empty() && d.joint_names.len() != 6)
        || (!d.link_names.is_empty() && d.link_names.len() != 6)
    {
        return Err(PyValueError::new_err("invalid mapping dimensions"));
    }
    let table = compound(d.fixed)?;
    let mut poses = vec![Isometry3::identity()];
    let mut bodies = vec![Body {
        velocity: V::zeros(),
        spin: V::zeros(),
        inverse_mass: 0.,
        inverse_inertia: M::zeros(),
    }];
    let mut parts = vec![];
    // One simulator mass unit is the arm solver's reference mass. Body
    // mass ratios and all inertia tensors come from the compiled model.
    let unit = arm::coupled::BRICK_KG;
    for object in d.objects {
        if !object.mass.is_finite()
            || object.mass <= 0.
            || !object.pose.valid()
            || !object.inertial.valid()
            || !object.friction.is_finite()
            || object.friction < 0.
            || object.diagonal.iter().any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err(PyValueError::new_err("invalid mass properties"));
        }
        let inertial = object.inertial.iso();
        let r = inertial.rotation.to_rotation_matrix();
        let inv =
            r * M::from_diagonal(&V::from(object.diagonal.map(|v| unit * 1e-6 / v))) * r.inverse();
        poses.push(object.pose.iso());
        bodies.push(Body {
            velocity: V::zeros(),
            spin: V::zeros(),
            inverse_mass: unit / object.mass,
            inverse_inertia: inv,
        });
        parts.push(Part {
            center: Point3::from(inertial.translation.vector),
            inverse_inertia: inv,
            shape: compound(object.geoms)?,
            annuli: crate::collision::Annuli::new(),
            friction: object.friction,
            rolling_resistance: 0.,
            narrow_geometry: Default::default(),
        });
    }
    let links = d
        .links
        .into_iter()
        .map(compound)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err("expected six arm links"))?;
    let model = std::panic::catch_unwind(|| arm::Arm::load(xml))
        .map_err(|_| PyValueError::new_err("unsupported SO-101 arm schema"))?;
    let inertials = d
        .link_inertials
        .map(|p| (p.mass, V::from(p.center), M::from_fn(|r, c| p.tensor[r][c])));
    model
        .validate_compiled_inertials(&inertials)
        .map_err(PyValueError::new_err)?;
    let robot = arm::coupled::Robot::driven(model, d.base.iso(), links, d.q, d.allowed);
    Ok(World {
        parts,
        dt: d.dt,
        robot: Some(robot),
        robot_step: 0,
        tick: 0,
        body_names: if d.body_names.is_empty() {
            (1..=n).map(|i| format!("body_{i}")).collect()
        } else {
            d.body_names
        },
        joint_names: d.joint_names,
        link_names: d.link_names,
        qpos_offsets: d.qpos_offsets,
        shape: table.clone(),
        annuli: crate::collision::Annuli::new(),
        table,
        poses,
        bodies,
        cache: BTreeMap::new(),
        settlement: crate::settlement::Monitor::default(),
        statics: vec![],
        static_parts: vec![],
        table_leaves: vec![],
        table_annuli: crate::collision::Annuli::new(),
        static_leaves: None,
        impulse_observer: crate::impulse_ledger::Observer::default(),
        poisoned: None,
    })
}

/// World.attach_arm: give an existing arm-free world (typically World.restore of a pile snapshot from the SAME
/// native) the SO-101 of a compiled (xml, description). The world keeps everything it has: bodies, poses,
/// velocities, warm contact cache, table, static boxes/parts, settlement, tick and dt (the arm is integrated inside
/// the pile's substeps, so the pile keeps its own step). From the description only the arm is taken: base pose,
/// initial joints, link collision groups, link inertials, allowed self/arm pairs. Rejected: worlds that already have
/// an arm, poisoned worlds, descriptions with objects (bodies come from the world) or mapping fields. The compiled
/// `fixed` geometry and dt are ignored. Place the arm relative to the pile through description["base"].
pub(super) fn attach(world: &mut World, xml: &str, description: &str) -> PyResult<()> {
    if world.robot.is_some() {
        return Err(PyValueError::new_err("attach_arm: the world already has an arm"));
    }
    if let Some(why) = &world.poisoned {
        return Err(PyValueError::new_err(format!("attach_arm: world is poisoned ({why})")));
    }
    let d: Description =
        serde_json::from_str(description).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if !d.base.valid() || d.q.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("invalid base pose or joint state"));
    }
    if !d.objects.is_empty() || !d.body_names.is_empty() || !d.qpos_offsets.is_empty() {
        return Err(PyValueError::new_err(
            "attach_arm takes an arm-only description (no objects / body_names / qpos_offsets): the bodies come from the world"));
    }
    if (!d.joint_names.is_empty() && d.joint_names.len() != 6) || (!d.link_names.is_empty() && d.link_names.len() != 6) {
        return Err(PyValueError::new_err("invalid mapping dimensions"));
    }
    let links = d
        .links
        .into_iter()
        .map(compound)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err("expected six arm links"))?;
    let model = std::panic::catch_unwind(|| arm::Arm::load(xml))
        .map_err(|_| PyValueError::new_err("unsupported SO-101 arm schema"))?;
    let inertials = d
        .link_inertials
        .map(|p| (p.mass, V::from(p.center), M::from_fn(|r, c| p.tensor[r][c])));
    model
        .validate_compiled_inertials(&inertials)
        .map_err(PyValueError::new_err)?;
    world.robot = Some(arm::coupled::Robot::driven(model, d.base.iso(), links, d.q, d.allowed));
    world.robot_step = 0;
    world.joint_names = d.joint_names;
    world.link_names = d.link_names;
    Ok(())
}
