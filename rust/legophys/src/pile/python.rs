use super::*;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict},
};
use rapier3d::na::Point3;
pyo3::create_exception!(_native, EngineError, pyo3::exceptions::PyRuntimeError, "A Rust panic inside the engine (e.g. a non-finite body), raised instead of pyo3's PanicException. The world state after it is undefined.");
mod catalog;
mod scene;
#[cfg(test)]
mod arm_catalog_append;
#[cfg(test)]
mod static_parts;
#[cfg(test)]
mod overlap_query;
#[cfg(test)]
mod arm_pile_unify;
#[cfg(test)]
mod snapshot_legacy;
#[cfg(test)]
pub(crate) mod target52;

/// First reported id of a static box (ids are STATIC_ID_BASE + k, never body ids).
pub(crate) const STATIC_ID_BASE: usize = 1_000_000;
/// Snapshot trailer carrying static boxes (present only when there are any).
const STATICS_TRAILER: &[u8] = b"LPSTATICS\x01";
/// Snapshot trailer carrying what the world remembers of pieces at rest (rest.rs), present only when there is any.
const REST_TRAILER: &[u8] = b"LPRESTMEM\x01";
/// Benchmark table: fixed cuboid, half extents (mm), centre (mm, world).
const TABLE_HALF_MM: [f32; 3] = [400., 400., 10.];
const TABLE_CENTER_MM: [f64; 3] = [0., 0., -13.];
/// Table material friction (Geometry::friction(0)).
const TABLE_FRICTION: f64 = 1.;

/// A fixed, infinite-mass cuboid added with World.add_static_box. Stored in
/// scene mm, world frame. It becomes leaf k+1 of the table (body 0) compound,
/// so every table code path (static face rows, F1, projection with infinite
/// mass, warm starts keyed by pair) treats it exactly like the table.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct StaticBox {
    center: [f64; 3],
    half: [f64; 3],
    wxyz: [f64; 4],
    friction: f64,
}

/// A fixed, infinite-mass catalog part added with
/// World.add_static_catalog_part: every collision leaf of the manifest
/// (hulls, boxes, cylinders, annular tubes with their end clips) becomes a
/// further leaf of the table compound, after the static boxes. The manifest
/// text is kept so snapshots can rebuild the per-leaf collision semantics.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct StaticPart {
    manifest: String,
    /// World pose, scene mm / wxyz.
    xyz_mm: [f64; 3],
    wxyz: [f64; 4],
    friction: f64,
}
/// First reported id of a static catalog part (STATIC_PART_ID_BASE + j).
pub(crate) const STATIC_PART_ID_BASE: usize = STATIC_ID_BASE + 500_000;
const STATIC_PARTS_TRAILER: &[u8] = b"LPSTATPRT\x01";
/// Ticks for which the arm still counts as pressing (direct.rs), one byte; only written if not 0.
const PRESSING_TRAILER: &[u8] = b"LPPRESSNG\x01";
/// Contacts and impulses that the real-time step remembers (realtime.rs); only written if it has run.
const REALTIME_TRAILER: &[u8] = b"LPREALTIM\x01";

#[pyclass(module = "legophys._native")]
#[derive(serde::Serialize, serde::Deserialize)]
struct World {
    parts: Vec<Part>,
    dt: f64,
    robot: Option<arm::coupled::Robot>,
    robot_step: usize,
    tick: u64,
    body_names: Vec<String>,
    joint_names: Vec<String>,
    link_names: Vec<String>,
    qpos_offsets: Vec<usize>,
    shape: SharedShape,
    annuli: crate::collision::Annuli,
    table: SharedShape,
    poses: Vec<Isometry3<f64>>,
    bodies: Vec<Body>,
    cache: BTreeMap<(usize, usize), Pair>,
    settlement: crate::settlement::Monitor,
    /// Fixed cuboids appended to the table compound (World.add_static_box).
    /// Empty: the table is the plain benchmark cuboid, exactly as before.
    /// Not part of the bincode body (so snapshots without statics stay
    /// byte-identical and old fixtures still load); save() appends them as a
    /// trailer only when present.
    #[serde(skip)]
    statics: Vec<StaticBox>,
    /// Static catalog parts (World.add_static_catalog_part), leaves after
    /// the boxes. Empty: no change anywhere. Own snapshot trailer.
    #[serde(skip)]
    static_parts: Vec<StaticPart>,
    /// Derived from statics/static_parts (rebuilt on add and restore):
    /// reported id and friction of table leaf k+1, and the table compound's
    /// per-leaf annuli/end clips.
    #[serde(skip)]
    table_leaves: Vec<(usize, f64)>,
    #[serde(skip)]
    table_annuli: crate::collision::Annuli,
    #[serde(skip)]
    static_leaves: Option<crate::pile::StaticLeaves>,
    #[serde(skip)]
    impulse_observer: crate::impulse_ledger::Observer,
    /// N1: set when a step panicked or left a non-finite pose/velocity.
    /// Further steps refuse with EngineError instead of carrying NaN forward;
    /// reset()/restore() of a good snapshot clears it. Not serialised.
    #[serde(skip)]
    poisoned: Option<String>,
    /// LEGOPHYS_INITIAL_REPAIR: the one-time initial-state repair has run for this world (fresh or restored; not
    /// serialised, so a restored world is repaired once before its first step).
    #[serde(skip)]
    initial_repaired: bool,
    /// Pairs the initial repair depenetrated: (a, b, depth mm before), for World.initial_repairs().
    #[serde(skip)]
    initial_repairs: Vec<(usize, usize, f64)>,
    /// Solves remembered for groups at rest (LEGOPHYS_REST_REUSE=1, rest.rs); snapshots carry it in a trailer.
    #[serde(skip)]
    rest: rest::Memory,
}

impl World {
    /// Framed snapshot (see save()).
    fn snapshot_bytes(&self) -> PyResult<Vec<u8>> {
        let data = bincode::serialize(self).map_err(|e| PyValueError::new_err(e.to_string()))?;
        // Format 10: Pair gained `nstale_last` / `nstale_degenerate`; format 9: Annuli gained `stud_fillets`; format 8: Pair gained
        // `curved_warm`. Older formats are read only (see restore()).
        let mut framed = vec![b'L', b'E', b'G', b'O', b'P', b'H', b'Y', b'S', 0, super::legacy_snapshot::CURRENT];
        framed.extend(data);
        if !self.statics.is_empty() {
            framed.extend_from_slice(STATICS_TRAILER);
            framed.extend(bincode::serialize(&self.statics).map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        if !self.static_parts.is_empty() {
            framed.extend_from_slice(STATIC_PARTS_TRAILER);
            framed.extend(bincode::serialize(&self.static_parts).map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        if !self.rest.is_empty() {
            framed.extend_from_slice(REST_TRAILER);
            framed.extend(bincode::serialize(&self.rest).map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        if self.rest.pressing > 0 {
            framed.extend_from_slice(PRESSING_TRAILER);
            framed.push(self.rest.pressing.min(255) as u8);
        }
        if let Some(saved) = self.rest.realtime.save() {
            framed.extend_from_slice(REALTIME_TRAILER);
            framed.extend(bincode::serialize(&saved).map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        Ok(framed)
    }
    /// Table shape: the plain cuboid when there are no statics (unchanged
    /// default path), else a compound of the table cuboid (leaf 0) and the
    /// static boxes (leaves 1..), in the table body frame.
    fn rebuild_table(&mut self) {
        if self.statics.is_empty() && self.static_parts.is_empty() {
            self.table = SharedShape::cuboid(TABLE_HALF_MM[0], TABLE_HALF_MM[1], TABLE_HALF_MM[2]);
            self.table_leaves.clear();
            self.table_annuli = crate::collision::Annuli::new();
            return;
        }
        let mut leaves = self.box_leaves();
        for (local, leaf) in self.static_part_leaves() {
            leaves.push((local, leaf));
        }
        self.table = SharedShape::compound(leaves);
        self.rebuild_table_metadata();
        // Table pairs hold manifolds/workspaces for the old shape.
        self.cache.retain(|&(a, _), _| a != 0);
    }
    /// Plain table (leaf 0) + static boxes (leaves 1..), table body frame.
    fn box_leaves(&self) -> Vec<(Isometry3<f32>, SharedShape)> {
        let table_pose = self.poses[0];
        let mut leaves = vec![(Isometry3::identity(), SharedShape::cuboid(TABLE_HALF_MM[0], TABLE_HALF_MM[1], TABLE_HALF_MM[2]))];
        for s in &self.statics {
            let world = Isometry3::from_parts(
                rapier3d::na::Translation3::new(s.center[0], s.center[1], s.center[2]),
                UnitQuaternion::from_quaternion(Quaternion::new(s.wxyz[0], s.wxyz[1], s.wxyz[2], s.wxyz[3])),
            );
            let local: Isometry3<f32> = table_pose.inv_mul(&world).cast();
            leaves.push((local, SharedShape::cuboid(s.half[0] as f32, s.half[1] as f32, s.half[2] as f32)));
        }
        leaves
    }
    /// Static catalog part leaves in the table body frame, in order.
    fn static_part_leaves(&self) -> Vec<(Isometry3<f32>, SharedShape)> {
        let table_pose = self.poses[0];
        let mut out = vec![];
        for p in &self.static_parts {
            // Parsed again from the stored manifest: identical leaves on
            // add and on restore (validated at add time).
            let loaded = catalog::parse(&p.manifest).expect("static part manifest validated at add");
            let world = Isometry3::from_parts(
                rapier3d::na::Translation3::new(p.xyz_mm[0], p.xyz_mm[1], p.xyz_mm[2]),
                UnitQuaternion::from_quaternion(Quaternion::new(p.wxyz[0], p.wxyz[1], p.wxyz[2], p.wxyz[3])),
            );
            let frame = table_pose.inv_mul(&world);
            match loaded.part.shape.as_compound() {
                Some(c) => {
                    for (pose, leaf) in c.shapes() {
                        out.push(((frame * pose.cast::<f64>()).cast(), leaf.clone()));
                    }
                }
                None => out.push((frame.cast(), loaded.part.shape.clone())),
            }
        }
        out
    }
    /// Reported ids, frictions and annuli of table leaves 1.. (derived state;
    /// the table shape itself travels in snapshots).
    fn rebuild_table_metadata(&mut self) {
        // Contacts and solves remembered against the old table no longer hold.
        self.rest.forget();
        self.table_leaves.clear();
        self.table_annuli = crate::collision::Annuli::new();
        self.static_leaves = if self.static_parts.is_empty() {
            None
        } else {
            let boxes = self.box_leaves();
            let prefix = if boxes.len() == 1 { boxes[0].1.clone() } else { SharedShape::compound(boxes) };
            let table_pose: Isometry3<f32> = self.poses[0].cast();
            let bounds = self.static_part_leaves().iter().map(|(local, leaf)| leaf.compute_aabb(&(table_pose * local))).collect();
            Some(crate::pile::StaticLeaves { prefix, bounds })
        };
        for (k, s) in self.statics.iter().enumerate() {
            self.table_leaves.push((STATIC_ID_BASE + k, s.friction));
        }
        for (j, p) in self.static_parts.iter().enumerate() {
            let loaded = catalog::parse(&p.manifest).expect("static part manifest validated at add");
            let count = loaded.part.shape.as_compound().map_or(1, |c| c.shapes().len()) as u32;
            let first = self.table_leaves.len() as u32 + 1;
            for leaf in 0..count {
                if let Some(&inner) = loaded.part.annuli.get(&leaf) {
                    self.table_annuli.insert(first + leaf, inner);
                }
                let clips = loaded.part.annuli.end_clips(leaf);
                if !clips.is_empty() {
                    self.table_annuli.set_end_clips(first + leaf, clips.to_vec());
                }
                self.table_leaves.push((STATIC_PART_ID_BASE + j, p.friction));
            }
        }
    }
    /// Collision semantics of table leaf `k` as a standalone shape (key 0).
    fn table_leaf_annuli(&self, k: u32) -> crate::collision::Annuli {
        let mut out = crate::collision::Annuli::new();
        if let Some(&inner) = self.table_annuli.get(&k) {
            out.insert(0, inner);
        }
        let clips = self.table_annuli.end_clips(k);
        if !clips.is_empty() {
            out.set_end_clips(0, clips.to_vec());
        }
        out
    }
    fn has_statics(&self) -> bool {
        !self.statics.is_empty() || !self.static_parts.is_empty()
    }
    /// Reported id of body-0 leaf `sub` (0 = table, else its static's id).
    fn table_leaf_id(&self, sub: u32) -> usize {
        if sub == 0 { 0 } else { self.table_leaves.get(sub as usize - 1).map_or(0, |l| l.0) }
    }
    /// Cached pairs with body-0 manifolds split by reported id (table / each
    /// static box). Without statics this is exactly the cache, in order.
    fn reported_pairs(&self) -> Vec<((usize, usize), bool, Vec<&ContactManifold<(), V>>)> {
        let mut out: Vec<((usize, usize), bool, Vec<&ContactManifold<(), V>>)> = Vec::new();
        for (&(a, b), pair) in &self.cache {
            if a != 0 || !self.has_statics() {
                out.push(((a, b), pair.static_face_rows, pair.manifolds.iter().collect()));
                continue;
            }
            let mut groups: BTreeMap<usize, Vec<&ContactManifold<(), V>>> = BTreeMap::new();
            for m in &pair.manifolds {
                groups.entry(self.table_leaf_id(m.subshape1)).or_default().push(m);
            }
            if groups.is_empty() {
                groups.insert(0, Vec::new());
            }
            for (id, ms) in groups {
                out.push(((id, b), pair.static_face_rows, ms));
            }
        }
        out
    }
    fn static_frictions(&self) -> Vec<f64> {
        self.table_leaves.iter().map(|l| l.1).collect()
    }
}

impl World {
    fn with_shape(shape: SharedShape) -> Self {
        Self {
            parts: vec![],
            dt: 0.002,
            robot: None,
            robot_step: 0,
            tick: 0,
            body_names: vec![],
            joint_names: vec![],
            link_names: vec![],
            qpos_offsets: vec![],
            shape,
            annuli: crate::collision::Annuli::new(),
            table: SharedShape::cuboid(400., 400., 10.),
            poses: vec![Isometry3::translation(0., 0., -13.)],
            bodies: vec![Body {
                velocity: V::zeros(),
                spin: V::zeros(),
                inverse_mass: 0.,
                inverse_inertia: M::zeros(),
            }],
            cache: BTreeMap::new(),
            settlement: crate::settlement::Monitor::default(),
            statics: vec![],
            static_parts: vec![],
            table_leaves: vec![],
            table_annuli: crate::collision::Annuli::new(),
            static_leaves: None,
            impulse_observer: crate::impulse_ledger::Observer::default(),
            poisoned: None,
            initial_repaired: false,
            initial_repairs: Vec::new(),
            rest: Default::default(),
        }
    }
    fn body_annuli(&self, id: usize) -> &crate::collision::Annuli {
        if id == 0 {
            &self.table_annuli
        } else if self.parts.is_empty() {
            &self.annuli
        } else {
            &self.parts[id - 1].annuli
        }
    }
    fn settlement_states(&self) -> Vec<crate::settlement::State> {
        self.poses()
            .into_iter()
            .zip(self.velocities())
            .chain(self.arm_poses().into_iter().zip(self.arm_velocities()))
            .map(|(pose, velocity)| crate::settlement::State { pose, velocity })
            .collect()
    }
    fn settlement_specs(&self) -> Vec<crate::settlement::BodySpec> {
        let mut specs: Vec<_> = (1..self.poses.len())
            .map(|id| {
                let shape = if self.parts.is_empty() {
                    &self.shape
                } else {
                    &self.parts[id - 1].shape
                };
                crate::settlement::BodySpec {
                    kind: "body",
                    id,
                    name: self.body_names[id - 1].clone(),
                    radius_m: crate::settlement::collision_radius(shape),
                }
            })
            .collect();
        if let Some(robot) = &self.robot {
            specs.extend(
                robot
                    .settlement_radii()
                    .into_iter()
                    .enumerate()
                    .map(|(id, radius_m)| crate::settlement::BodySpec {
                        kind: "arm_link",
                        id,
                        name: self
                            .link_names
                            .get(id)
                            .cloned()
                            .unwrap_or_else(|| format!("link_{id}")),
                        radius_m,
                    }),
            );
        }
        specs
    }
    fn restart_settlement(&mut self, reason: &str) {
        if matches!(reason, "spawn" | "arm_added" | "restore" | "reset") {
            self.impulse_observer.invalidate();
        }
        let (specs, states) = if self.settlement.enabled() {
            (self.settlement_specs(), self.settlement_states())
        } else {
            (vec![], vec![])
        };
        self.settlement.restart(self.tick, specs, states, reason);
    }
}

#[pymethods]
impl World {
    #[new]
    fn new(solids: Vec<Vec<[f32; 3]>>) -> PyResult<Self> {
        if solids.is_empty() {
            return Err(PyValueError::new_err("empty compound"));
        }
        let mut parts = vec![];
        for hull in solids {
            let points: Vec<_> = hull.into_iter().map(|p| Point3::from(p) * 1000.).collect();
            if points.len() < 4 || points.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
                return Err(PyValueError::new_err("invalid hull"));
            }
            parts.push((
                Isometry3::identity(),
                crate::face_normal::convex_hull(&points)
                    .ok_or_else(|| PyValueError::new_err("degenerate hull"))?,
            ));
        }
        Ok(Self::with_shape(SharedShape::compound(parts)))
    }
    #[staticmethod]
    fn primitive_3001() -> Self {
        let declared = tube::brick();
        let mut world = Self::with_shape(declared.outer);
        world.annuli = declared.annuli;
        world
    }
    /// A typed SI catalog body on the benchmark table, without an arm or MJCF.
    #[staticmethod]
    #[pyo3(signature=(manifest, *, xyz=None, wxyz=None))]
    fn from_catalog_part(
        manifest: &str,
        xyz: Option<[f64; 3]>,
        wxyz: Option<[f64; 4]>,
    ) -> PyResult<Self> {
        let mut world = Self::with_shape(SharedShape::ball(1.));
        catalog::append(
            &mut world,
            manifest,
            xyz.unwrap_or([0., 0., 0.05]),
            wxyz.unwrap_or([1., 0., 0., 0.]),
        )?;
        Ok(world)
    }
    fn add_catalog_part(
        &mut self,
        manifest: &str,
        xyz: [f64; 3],
        wxyz: [f64; 4],
    ) -> PyResult<usize> {
        catalog::append(self, manifest, xyz, wxyz)
    }
    /// Actual solver mass properties, expressed in the body frame and SI.
    fn body_mass_properties<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let homogeneous = tube::mass_with_annuli(&self.shape, &self.annuli);
        let homogeneous_inverse: M =
            (homogeneous.reconstruct_inverse_inertia_matrix() * homogeneous.mass()).cast();
        let unit = arm::coupled::BRICK_KG;
        (1..self.poses.len())
            .map(|id| {
                let (shape, center, inverse, friction) = if self.parts.is_empty() {
                    (
                        &self.shape,
                        homogeneous.local_com.cast::<f64>(),
                        homogeneous_inverse,
                        0.5,
                    )
                } else {
                    let p = &self.parts[id - 1];
                    (&p.shape, p.center, p.inverse_inertia, p.friction)
                };
                let tensor = inverse
                    .try_inverse()
                    .ok_or_else(|| PyValueError::new_err("singular body inertia"))?
                    * (unit * 1e-6);
                let bounds = shape.compute_local_aabb();
                let row = PyDict::new(py);
                row.set_item("id", id)?;
                row.set_item("name", &self.body_names[id - 1])?;
                row.set_item("mass_kg", unit / self.bodies[id].inverse_mass)?;
                row.set_item(
                    "center_of_mass_m",
                    [center.x * 0.001, center.y * 0.001, center.z * 0.001],
                )?;
                row.set_item(
                    "tensor_kg_m2",
                    std::array::from_fn::<_, 3, _>(|r| {
                        std::array::from_fn::<_, 3, _>(|c| tensor[(r, c)])
                    }),
                )?;
                row.set_item("friction", friction)?;
                row.set_item(
                    "collision_radius_m",
                    crate::settlement::collision_radius(shape),
                )?;
                let bounds_m: [[f64; 3]; 2] = [
                    bounds.mins.coords.map(|x| x as f64 * 0.001).into(),
                    bounds.maxs.coords.map(|x| x as f64 * 0.001).into(),
                ];
                row.set_item("collision_bounds_m", bounds_m)?;
                let mut declarations = Vec::new();
                for (&leaf_id, &inner) in self.body_annuli(id) {
                    let cylinder = crate::collision::leaf(shape, leaf_id)
                        .and_then(|s| s.as_cylinder())
                        .ok_or_else(|| {
                            PyValueError::new_err("invalid stored annular collision metadata")
                        })?;
                    let local = shape.as_compound().map_or_else(Isometry3::identity, |c| {
                        c.shapes()[leaf_id as usize].0.cast::<f64>()
                    });
                    let public =
                        local * Isometry3::rotation(V::x() * (-std::f64::consts::FRAC_PI_2));
                    let t = public.translation.vector * 0.001;
                    let q = public.rotation.quaternion();
                    let declaration = PyDict::new(py);
                    declaration.set_item("leaf_id", leaf_id)?;
                    declaration.set_item("axis", "+Z")?;
                    declaration.set_item("pose_xyz_wxyz", [t.x, t.y, t.z, q.w, q.i, q.j, q.k])?;
                    declaration.set_item("inner_radius_m", inner as f64 * 0.001)?;
                    declaration.set_item("outer_radius_m", cylinder.radius as f64 * 0.001)?;
                    declaration.set_item("half_length_m", cylinder.half_height as f64 * 0.001)?;
                    declarations.push(declaration);
                }
                row.set_item("annular_shapes", declarations)?;
                Ok(row)
            })
            .collect()
    }
    /// Add a fixed, infinite-mass cuboid (SI: centre m, half extents m, wxyz).
    /// Friction defaults to the table material (1.0). Returns its static id
    /// (STATIC_ID_BASE + k), reported in contacts instead of body ids. There is
    /// no restitution parameter: the engine's contacts are inelastic.
    #[pyo3(signature = (center_xyz, half_extents, wxyz, friction=None))]
    fn add_static_box(&mut self, center_xyz: [f64; 3], half_extents: [f64; 3], wxyz: [f64; 4], friction: Option<f64>) -> PyResult<usize> {
        if self.parts.is_empty() {
            return Err(PyValueError::new_err("add_static_box requires a catalog world (from_catalog_part)"));
        }
        let finite = center_xyz.iter().chain(&half_extents).chain(&wxyz).all(|v| v.is_finite());
        let n = wxyz.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !finite || half_extents.iter().any(|&h| h <= 0.) || (n - 1.).abs() > 1e-6 {
            return Err(PyValueError::new_err("static box needs finite centre, positive half extents and a unit wxyz"));
        }
        let friction = friction.unwrap_or(TABLE_FRICTION);
        if !friction.is_finite() || friction < 0. {
            return Err(PyValueError::new_err("friction must be finite and >= 0"));
        }
        self.statics.push(StaticBox {
            center: center_xyz.map(|v| v * 1000.),
            half: half_extents.map(|v| v * 1000.),
            wxyz,
            friction,
        });
        self.rebuild_table();
        Ok(STATIC_ID_BASE + self.statics.len() - 1)
    }
    /// Add a fixed, infinite-mass catalog part (manifest JSON text, world
    /// pose: xyz m, unit wxyz). Every collision leaf of the manifest (hulls,
    /// boxes, cylinders, annular tubes and their end clips) becomes a leaf
    /// of the table compound, so it takes the same static paths as the table
    /// and static boxes (T1 swept prediction, static face rows where the
    /// leaf is a box, infinite-mass projection). Friction defaults to the
    /// manifest material. Returns its static id (STATIC_PART_ID_BASE + j),
    /// reported in contacts instead of a body id. The manifest's inertial
    /// data is ignored (the part never moves).
    #[pyo3(signature = (manifest, xyz, wxyz, friction=None))]
    fn add_static_catalog_part(&mut self, manifest: &str, xyz: [f64; 3], wxyz: [f64; 4], friction: Option<f64>) -> PyResult<usize> {
        if self.parts.is_empty() {
            return Err(PyValueError::new_err("add_static_catalog_part requires a catalog world (from_catalog_part)"));
        }
        let n = wxyz.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !xyz.iter().chain(&wxyz).all(|v| v.is_finite()) || (n - 1.).abs() > 1e-6 {
            return Err(PyValueError::new_err("static part needs a finite position and a unit wxyz"));
        }
        let loaded = catalog::parse(manifest).map_err(PyValueError::new_err)?;
        let friction = friction.unwrap_or(loaded.part.friction);
        if !friction.is_finite() || friction < 0. {
            return Err(PyValueError::new_err("friction must be finite and >= 0"));
        }
        if loaded.part.shape.as_compound().is_some_and(|c| c.shapes().iter().any(|(_, s)| s.as_compound().is_some())) {
            return Err(PyValueError::new_err("static part leaves must be flat (no nested compounds)"));
        }
        self.static_parts.push(StaticPart { manifest: manifest.to_owned(), xyz_mm: xyz.map(|v| v * 1000.), wxyz, friction });
        self.rebuild_table();
        Ok(STATIC_PART_ID_BASE + self.static_parts.len() - 1)
    }
    /// Static catalog parts as (id, xyz m, wxyz, friction, leaf count).
    fn static_catalog_parts(&self) -> Vec<(usize, [f64; 3], [f64; 4], f64, usize)> {
        self.static_parts
            .iter()
            .enumerate()
            .map(|(j, p)| {
                let id = STATIC_PART_ID_BASE + j;
                (id, p.xyz_mm.map(|v| v * 0.001), p.wxyz, p.friction, self.table_leaves.iter().filter(|l| l.0 == id).count())
            })
            .collect()
    }
    /// Static boxes as (id, centre m, half extents m, wxyz, friction).
    fn static_boxes(&self) -> Vec<(usize, [f64; 3], [f64; 3], [f64; 4], f64)> {
        self.statics
            .iter()
            .enumerate()
            .map(|(k, s)| (STATIC_ID_BASE + k, s.center.map(|v| v * 0.001), s.half.map(|v| v * 0.001), s.wxyz, s.friction))
            .collect()
    }
    /// Benchmark table (read-only): (centre m, half extents m, friction).
    fn table_extents(&self) -> ([f64; 3], [f64; 3], f64) {
        (TABLE_CENTER_MM.map(|v| v * 0.001), TABLE_HALF_MM.map(|v| v as f64 * 0.001), TABLE_FRICTION)
    }
    fn add(&mut self, xyz: [f64; 3], wxyz: [f64; 4]) -> PyResult<usize> {
        if !self.parts.is_empty() {
            return Err(PyValueError::new_err(
                "cannot append untyped bodies to a compiled model",
            ));
        }
        let [w, x, y, z] = wxyz;
        let rot = Quaternion::new(w, x, y, z);
        if xyz.iter().chain(wxyz.iter()).any(|v| !v.is_finite()) || rot.norm() < 1e-10 {
            return Err(PyValueError::new_err("invalid pose"));
        }
        self.body_names.push(format!("body_{}", self.poses.len()));
        self.poses.push(Isometry3::from_parts(
            (V::from(xyz) * 1000.).into(),
            UnitQuaternion::new_normalize(rot),
        ));
        self.bodies.push(Body {
            velocity: V::zeros(),
            spin: V::zeros(),
            inverse_mass: 1.,
            inverse_inertia: M::zeros(),
        });
        self.restart_settlement("spawn");
        Ok(self.poses.len() - 1)
    }
    fn poses(&self) -> Vec<[f64; 7]> {
        self.poses[1..]
            .iter()
            .map(|p| {
                let t = p.translation.vector / 1000.;
                let q = p.rotation.quaternion();
                [t.x, t.y, t.z, q.w, q.i, q.j, q.k]
            })
            .collect()
    }
    fn add_event(&mut self, placements: &str) -> PyResult<()> {
        #[derive(serde::Deserialize)]
        struct Placement {
            position_m: [f64; 3],
            quaternion: [f64; 4],
        }
        let entries: Vec<Placement> =
            serde_json::from_str(placements).map_err(|e| PyValueError::new_err(e.to_string()))?;
        for p in entries {
            self.add(p.position_m, p.quaternion)?;
        }
        Ok(())
    }
    /// Pairs depenetrated by the one-time initial-state repair (LEGOPHYS_INITIAL_REPAIR, set by
    /// LEGOPHYS_PROFILE=exact): list of (body_a, body_b, depth_m before). Empty if nothing needed repair or it is off.
    fn initial_repairs(&self) -> Vec<(usize, usize, f64)> {
        self.initial_repairs.iter().map(|&(a, b, d)| (a, b, d * 1e-3)).collect()
    }
    /// Steps `count` ticks. A panic inside the engine raises
    /// legophys.EngineError (a RuntimeError) with the tick and message.
    fn step(&mut self, count: usize) -> PyResult<f32> {
        if let Some(why) = &self.poisoned {
            return Err(EngineError::new_err(format!(
                "world is poisoned ({why}); reset() or restore() a good snapshot before stepping")));
        }
        let start = self.tick;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.step_inner(count)));
        let finite = self.poses.iter().all(|p| p.translation.vector.iter().chain(p.rotation.coords.iter()).all(|x| x.is_finite()))
            && self.bodies.iter().all(|b| b.velocity.iter().chain(b.spin.iter()).all(|x| x.is_finite()));
        match result {
            Ok(depth) if finite => Ok(depth),
            Ok(_) => {
                let msg = format!("non-finite pose or velocity after step({count}) from tick {start} (now tick {})", self.tick);
                self.poisoned = Some(msg.clone());
                Err(EngineError::new_err(msg))
            }
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "unknown panic".into());
                let msg = format!("engine panic during step({count}) from tick {start} (now tick {}): {msg}", self.tick);
                self.poisoned = Some(msg.clone());
                Err(EngineError::new_err(msg))
            }
        }
    }
    /// Process-wide counters of panics caught inside the engine (and their
    /// exact fallbacks), for tests that require them to be 0 per scene:
    /// epa_panics (tube/annular support-map EPA), epa_fallbacks (answered by
    /// the exact support-function MTD instead of dropped), epa_inconsistent
    /// (cold-query EPA rows rejected), manifold_warm_retries (pile pair
    /// manifold recomputed cold after a caught panic). reset=True zeroes them.
    #[staticmethod]
    #[pyo3(signature=(reset=false))]
    fn caught_panic_counters(reset: bool) -> std::collections::BTreeMap<&'static str, u64> {
        use std::sync::atomic::Ordering::Relaxed;
        let c = [("epa_panics", &crate::tube::EPA_PANICS), ("epa_fallbacks", &crate::tube::EPA_FALLBACKS),
                 ("epa_inconsistent", &crate::tube::EPA_INCONSISTENT), ("epa_inconsistent_solver", &crate::tube::EPA_INCONSISTENT_SOLVER), ("manifold_warm_retries", &crate::pile::WARM_RETRIES), ("panics_repeated", &crate::guarded::PANICS)];
        c.iter().map(|(k, v)| (*k, if reset { v.swap(0, Relaxed) } else { v.load(Relaxed) })).collect()
    }
    /// Toggle observational recording only; this does not change solver quality. `substeps=True` also
    /// records substep-resolved detail (row `substep` tags, one row per substep, `body_velocities`) for exact
    /// per-row work; default off keeps the per-tick aggregate (tick-total rows, the pre-substep field set).
    #[pyo3(signature=(enabled=true, substeps=false))]
    fn configure_impulse_ledger(&mut self, enabled: bool, substeps: bool) {
        self.impulse_observer.configure_substeps(enabled, substeps);
    }
    fn clear_impulse_ledger(&mut self) {
        self.impulse_observer.invalidate();
    }
    /// What pushed one body in the last tick, straight from the impulse ledger: `(contacts, gravity)`, or None without a
    /// recorded tick. A contact is `(body_is_a, other_kind, other_id, impulse_on_b, normal_impulse_on_b)` in the ledger's
    /// order, with its values in N s (world axes); `other_kind` is "arm", "static" or "pile" and `other_id` the link or
    /// body ID. Reading a body this way skips the export of everything else that `impulse_ledger` does first.
    #[allow(clippy::type_complexity)]
    fn last_contact_impulses(&self, body_id: usize) -> PyResult<Option<(Vec<(bool, &'static str, Option<usize>, [f64; 3], [f64; 3])>, [f64; 3])>> {
        if body_id >= self.bodies.len() {
            return Err(PyValueError::new_err("unknown body ID (arm link IDs use a separate namespace)"));
        }
        let Some(last) = &self.impulse_observer.last else { return Ok(None) };
        let me = Some(body_id);
        let contacts = last.all_pairs().filter(|r| r.a.body_id == me || r.b.body_id == me).map(|r| {
            let body_is_a = r.a.body_id == me;
            let other = if body_is_a { &r.b } else { &r.a };
            (body_is_a, other.kind, other.link_id.or(other.body_id), r.impulse_on_b_world_ns, r.normal_impulse_on_b_world_ns)
        });
        let gravity = last.gravity.iter().filter(|g| g.body_id == body_id).fold([0.; 3], |s, g| std::array::from_fn(|k| s[k] + g.impulse_world_ns[k]));
        Ok(Some((contacts.collect(), gravity)))
    }
    /// Last ONE native interval, not a batch average or a fresh force sensor.
    #[pyo3(signature=(body_id=None))]
    fn impulse_ledger<'py>(&self, py: Python<'py>, body_id: Option<usize>) -> PyResult<Bound<'py, PyAny>> {
        if body_id.is_some_and(|id| id >= self.bodies.len()) {
            return Err(PyValueError::new_err("unknown body ID (arm link IDs use a separate namespace)"));
        }
        let mut last = serde_json::to_value(self.impulse_observer.last.as_ref().map(|l| l.complete()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let detail = self.impulse_observer.last.as_ref().is_some_and(|l| l.substep_detail);
        if let (false, Some(object)) = (detail, last.as_object_mut()) {
            // Per-tick aggregate export: exactly the pre-substep-resolution field set.
            object.remove("substeps");
            object.remove("body_velocities");
            if object.get("discarded_attempts").and_then(|v| v.as_u64()) == Some(0) {
                object.remove("discarded_attempts");
            }
            if let Some(rows) = object.get_mut("pairs").and_then(|v| v.as_array_mut()) {
                for row in rows.iter_mut() {
                    if let Some(r) = row.as_object_mut() { r.remove("substep"); }
                }
            }
        }
        if let (Some(id), Some(object)) = (body_id, last.as_object_mut()) {
            if let Some(rows) = object.get_mut("pairs").and_then(|v| v.as_array_mut()) {
                rows.retain(|row| row["a"]["body_id"].as_u64() == Some(id as u64)
                    || row["b"]["body_id"].as_u64() == Some(id as u64));
            }
            if let Some(rows) = object.get_mut("pose_corrections").and_then(|v| v.as_array_mut()) {
                rows.retain(|row| row["endpoint"]["body_id"].as_u64() == Some(id as u64));
            }
            if let Some(rows) = object.get_mut("gravity").and_then(|v| v.as_array_mut()) {
                rows.retain(|row| row["body_id"].as_u64() == Some(id as u64));
            }
            if let Some(rows) = object.get_mut("integration_steps").and_then(|v| v.as_array_mut()) {
                rows.retain(|row| row["body_id"].as_u64() == Some(id as u64));
            }
            if let Some(rows) = object.get_mut("body_velocities").and_then(|v| v.as_array_mut()) {
                rows.retain(|row| row["body_id"].as_u64() == Some(id as u64));
            }
        }
        let value = serde_json::json!({"enabled": self.impulse_observer.enabled,
            "instance_id": self.impulse_observer.instance_id, "epoch": self.impulse_observer.epoch,
            "filtered_body_id": body_id, "body_names": &self.body_names, "link_names": &self.link_names,
            "static_body_id": 0, "global_arm_channels_are_not_direct_body_forces": true,
            "last_native_interval": last});
        py.import("json")?.call_method1("loads", (value.to_string(),))
    }
    #[staticmethod]
    fn from_compiled(xml: &str, description: &str) -> PyResult<Self> {
        scene::load(xml, description)
    }
    fn control(&mut self, goal: [f64; 6]) -> PyResult<()> {
        let driver = self
            .robot
            .as_mut()
            .and_then(|r| r.external.as_mut())
            .ok_or_else(|| PyValueError::new_err("no externally driven arm"))?;
        if !goal.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("invalid goal"));
        }
        driver.goal = goal.into();
        Ok(())
    }
    fn joints(&self) -> Option<[f64; 6]> {
        self.robot.as_ref().map(|r| r.q.into())
    }
    /// Native forward kinematics: the six link frames (x, y, z m, w, x, y, z)
    /// at joint vector `q`, or the world pose of a site on `link` at
    /// `local_xyz_m`/`local_wxyz` when `link` is given. Pure: no state change.
    #[pyo3(signature=(q, link=None, local_xyz_m=[0.;3], local_wxyz=[1.,0.,0.,0.]))]
    fn arm_fk(&self, q: [f64; 6], link: Option<usize>, local_xyz_m: [f64; 3], local_wxyz: [f64; 4]) -> PyResult<Vec<[f64; 7]>> {
        let robot = self.robot.as_ref().ok_or_else(|| PyValueError::new_err("no arm"))?;
        if !q.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("invalid joint vector"));
        }
        let frames = robot.frames_at(q);
        let out = |p: &Isometry3<f64>| {
            let t = p.translation.vector / 1000.;
            let r = p.rotation.quaternion();
            [t.x, t.y, t.z, r.w, r.i, r.j, r.k]
        };
        match link {
            None => Ok(frames.iter().map(out).collect()),
            Some(l) if l < 6 => Ok(vec![out(&arm::kinematics::site(&frames, l, &local_pose(local_xyz_m, local_wxyz)))]),
            Some(_) => Err(PyValueError::new_err("link must be 0..5")),
        }
    }
    /// Native damped-least-squares IK (robot_sim.ik algorithm) for a site on
    /// `link`: reach `position_m` with the site body's rotation equal to
    /// `desired_rot` (3x3 row-major; default yaw-about-vertical from `yaw`).
    /// Returns (q[6], position error m, rotation error rad, converged).
    #[pyo3(signature=(position_m, yaw=0., seed=None, link=4, local_xyz_m=[0.,0.,-0.096], local_wxyz=[1.,0.,0.,0.],
                      desired_rot=None, position_tolerance_m=2e-4, rotation_tolerance=0.01, iterations=180, restarts=11))]
    #[allow(clippy::too_many_arguments)]
    fn arm_ik(&self, position_m: [f64; 3], yaw: f64, seed: Option<[f64; 6]>, link: usize, local_xyz_m: [f64; 3],
              local_wxyz: [f64; 4], desired_rot: Option<[[f64; 3]; 3]>, position_tolerance_m: f64,
              rotation_tolerance: f64, iterations: usize, restarts: usize) -> PyResult<([f64; 6], f64, f64, bool)> {
        let robot = self.robot.as_ref().ok_or_else(|| PyValueError::new_err("no arm"))?;
        if link > 5 || !position_m.iter().chain(&[yaw]).all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("invalid IK request"));
        }
        let desired = match desired_rot {
            Some(m) => M::from_fn(|r, c| m[r][c]),
            None => *rapier3d::na::Rotation3::from_axis_angle(&V::z_axis(), yaw).matrix(),
        };
        let req = arm::kinematics::IkRequest {
            link,
            local: local_pose(local_xyz_m, local_wxyz),
            position: V::from(position_m) * 1000.,
            desired,
            seed: seed.unwrap_or(robot.q.into()),
            position_tolerance: position_tolerance_m * 1000.,
            rotation_tolerance,
            rotation_weight: 60.,
            iterations,
            restarts,
        };
        let (q, ep, er, ok) = arm::kinematics::ik(|q| robot.frames_at(q), robot.limits(), &req);
        Ok((q, ep / 1000., er, ok))
    }
    fn arm_limits(&self) -> Option<[[f64; 2]; 6]> {
        self.robot.as_ref().map(|r| r.limits())
    }
    /// Joint torques (N m) the servos must supply to hold pose `q` at rest (the arm model's gravity torque) and the
    /// servo position gain kp (N m/rad). Controller feedforward ("aim high"): q_cmd = q* + G(q*)/kp. Pure.
    fn arm_gravity_torque(&self, q: [f64; 6]) -> PyResult<([f64; 6], f64)> {
        let robot = self.robot.as_ref().ok_or_else(|| PyValueError::new_err("no arm"))?;
        if !q.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("invalid joint vector"));
        }
        Ok((robot.gravity_torque(q), robot.servo_kp()))
    }
    /// Seconds per native tick, not the trainer action interval.
    #[getter]
    fn dt(&self) -> f64 {
        self.dt
    }
    #[getter]
    fn tick(&self) -> u64 {
        self.tick
    }
    #[getter]
    fn time(&self) -> f64 {
        self.tick as f64 * self.dt
    }
    fn mapping<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("body_names", &self.body_names)?;
        d.set_item("body_ids", (1..self.poses.len()).collect::<Vec<_>>())?;
        d.set_item("joint_names", &self.joint_names)?;
        d.set_item("link_names", &self.link_names)?;
        d.set_item("qpos_offsets", &self.qpos_offsets)?;
        d.set_item("static_body_id", 0)?;
        Ok(d)
    }
    fn joint_velocities(&self) -> Option<[f64; 6]> {
        self.robot.as_ref().map(|r| r.joint_velocities())
    }
    /// Signed world-space COM linear m/s and angular rad/s, in poses() order.
    /// Set every body's velocity: same convention as `velocities()` (poses()
    /// order, world frame, linear m/s of the centre of mass, angular rad/s).
    /// Writes body velocity/spin only: no warm-start impulses, caches or
    /// settlement state are touched.
    fn set_velocities(&mut self, velocities: Vec<[f64; 6]>) -> PyResult<()> {
        if velocities.len() != self.bodies.len() - 1 {
            return Err(PyValueError::new_err(format!(
                "expected {} velocities, got {}", self.bodies.len() - 1, velocities.len())));
        }
        if velocities.iter().flatten().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("non-finite velocity"));
        }
        for (b, v) in self.bodies[1..].iter_mut().zip(velocities) {
            b.velocity = V::new(v[0], v[1], v[2]) * 1000.;
            b.spin = V::new(v[3], v[4], v[5]);
        }
        Ok(())
    }
    fn velocities(&self) -> Vec<[f64; 6]> {
        self.bodies[1..]
            .iter()
            .map(|b| {
                let v = b.velocity * 0.001;
                [v.x, v.y, v.z, b.spin.x, b.spin.y, b.spin.z]
            })
            .collect()
    }
    /// Signed world-space link-frame origin linear m/s and angular rad/s.
    fn arm_velocities(&self) -> Vec<[f64; 6]> {
        self.robot
            .as_ref()
            .map_or_else(Vec::new, |r| r.link_velocities().to_vec())
    }
    /// Cold geometry query at exactly the current poses, without changing caches.
    /// Negative signed gaps in metres; overlaps only (no positive near contacts).
    fn current_contacts(&self) -> Vec<(usize, usize, f64)> {
        self.current_contacts_with_methods()
            .into_iter()
            .map(|(a, b, gap, _)| (a, b, gap))
            .collect()
    }
    /// Same cold query with explicit algorithm identity; all depths are proxies.
    fn current_contacts_with_methods(&self) -> Vec<(usize, usize, f64, &'static str)> {
        if let Some(found) = self.step_overlaps(false) {
            return found.into_iter().map(|(a, b, gap)| (a, b, gap, "step-search")).collect();
        }
        let shape = |i: usize| {
            if i == 0 {
                &self.table
            } else if self.parts.is_empty() {
                &self.shape
            } else {
                &self.parts[i - 1].shape
            }
        };
        let boxes: Vec<_> = self
            .poses
            .iter()
            .enumerate()
            .map(|(i, p)| shape(i).compute_aabb(&p.cast()))
            .collect();
        let mut hits = vec![];
        for b in 1..self.poses.len() {
            for a in 0..b {
                if !boxes[a].intersects(&boxes[b]) {
                    continue;
                }
                let rel = self.poses[a].inv_mul(&self.poses[b]);
                let narrow = || {
                    deepest_contact_with_annuli(
                        shape(a),
                        shape(b),
                        self.body_annuli(a),
                        self.body_annuli(b),
                        &rel,
                    )
                    .map(|h| h.0)
                };
                let method = if self.body_annuli(a).has_end_clips() || self.body_annuli(b).has_end_clips() {
                    "native-clipped-round-support"
                } else if !self.body_annuli(a).is_empty() || !self.body_annuli(b).is_empty() {
                    "native-annular-finite-search"
                } else {
                    "f32-parry-manifold"
                };
                let (depth, method) = if a == 0 && self.parts.is_empty() {
                    (
                        table_overlap(shape(a), shape(b), &rel).map(|h| h.0),
                        "benchmark-table-support",
                    )
                } else if a == 0 && self.has_statics() {
                    // Table and each static separately, reported under their own ids
                    // (a static catalog part: its deepest leaf).
                    let leaves = self.table.as_compound().map(|c| c.shapes().to_vec()).unwrap_or_default();
                    let mut deepest: BTreeMap<usize, f64> = BTreeMap::new();
                    for (k, (leaf_pose, leaf)) in leaves.iter().enumerate() {
                        let leaf_rel = leaf_pose.cast::<f64>().inv_mul(&rel);
                        let leaf_annuli = self.table_leaf_annuli(k as u32);
                        let d = if !leaf_annuli.is_empty() {
                            deepest_contact_with_annuli(leaf, shape(b), &leaf_annuli, self.body_annuli(b), &leaf_rel).map(|h| h.0)
                        } else {
                            match crate::cold_static::depth(leaf, shape(b), &leaf_rel) {
                                Ok(d) => d,
                                Err(()) => {
                                    // Exact SAT on the polyhedral leaves; parry (with tube
                                    // refinement) only for the round leaves it cannot do
                                    // (s1715 r3: parry's hull-vs-box manifold reported a
                                    // 3.35 mm phantom for a wall hull resting on the table).
                                    match crate::cold_static::depth_partial(leaf, shape(b), &leaf_rel) {
                                        Ok((poly, round)) if !crate::env_on("LEGOPHYS_NO_COLD_PARTIAL") => {
                                            let round_depth = crate::deepest_contacts_per_leaf(leaf, shape(b), &crate::collision::SOLID, self.body_annuli(b), &leaf_rel)
                                                .into_iter().filter(|c| round.contains(&c.1)).map(|c| c.2).fold(None, |m: Option<f64>, d| Some(m.map_or(d, |x| x.max(d))));
                                            match (poly, round_depth) { (Some(a), Some(r)) => Some(a.max(r)), (a, r) => a.or(r) }
                                        }
                                        _ => deepest_contact_with_annuli(leaf, shape(b), &crate::collision::SOLID, self.body_annuli(b), &leaf_rel).map(|h| h.0),
                                    }
                                }
                            }
                        };
                        if let Some(d) = d {
                            let e = deepest.entry(self.table_leaf_id(k as u32)).or_insert(d);
                            *e = e.max(d);
                        }
                    }
                    for (id, d) in deepest {
                        hits.push((id, b, -d * 0.001, "f64-static-polyhedral-sat"));
                    }
                    continue;
                } else if a == 0 {
                    match crate::cold_static::depth(shape(a), shape(b), &rel) {
                        Ok(depth) => (depth, "f64-static-polyhedral-sat"),
                        Err(()) => (narrow(), method),
                    }
                } else {
                    (narrow(), method)
                };
                if let Some(depth) = depth {
                    hits.push((a, b, -depth * 0.001, method));
                }
            }
        }
        hits
    }
    /// Which links touch which bodies (0: the table) at exactly the current poses; signed gaps in metres, below 0 where
    /// they overlap. In the real-time step up to 3 um apart counts as touching, for even a firm grip overlaps by far less.
    fn current_arm_contacts(&self) -> Vec<(usize, usize, f64)> {
        if let Some(found) = self.step_overlaps(true) {
            return found;
        }
        self.robot.as_ref().map_or_else(Vec::new, |r| {
            r.current_contacts(
                &self.poses,
                &self.table,
                &self.shape,
                &self.annuli,
                &self.parts,
            )
        })
    }
    fn current_self_contacts(&self) -> Vec<(usize, usize, f64)> {
        self.robot
            .as_ref()
            .map_or_else(Vec::new, |r| r.current_self_contacts())
    }
    /// perf (coordinator, generation): while `on`, the stick/exact path (STICK_FIRST, STICK_EXACT and so
    /// COLLAPSE/SKIP) and DIAG_NO_PROJ are ignored and the stock solver runs. PROCESS-WIDE, not per world.
    fn set_stock_override(&self, on: bool) {
        crate::set_stock_override(on);
    }
    /// Enable a rolling cumulative sampled-motion budget; never changes dynamics.
    #[pyo3(signature=(window_s, max_motion_m=0.0001))]
    fn configure_settlement(&mut self, window_s: f64, max_motion_m: f64) -> PyResult<()> {
        let specs = self.settlement_specs();
        let states = self.settlement_states();
        self.settlement
            .configure(window_s, max_motion_m, self.dt, self.tick, specs, states)
            .map_err(PyValueError::new_err)
    }
    fn clear_settlement(&mut self) {
        self.restart_settlement("cleared");
    }
    #[pyo3(signature=(criterion="path"))]
    fn settlement<'py>(&self, py: Python<'py>, criterion: &str) -> PyResult<Bound<'py, PyDict>> {
        use crate::settlement::Criterion;
        let selected = match criterion {
            "path" => Criterion::Path,
            "envelope" => Criterion::Envelope,
            _ => {
                return Err(PyValueError::new_err(
                    "criterion must be 'path' or 'envelope'",
                ))
            }
        };
        let r = self.settlement.report_for(selected);
        let d = PyDict::new(py);
        d.set_item("settled", r.settled)?;
        d.set_item("status", r.status)?;
        d.set_item(
            "criterion",
            match r.criterion {
                Criterion::Path => "path",
                Criterion::Envelope => "envelope",
            },
        )?;
        d.set_item("path_status", r.path_status)?;
        d.set_item("envelope_status", r.envelope_status)?;
        d.set_item("path_settled", r.path_status == "settled")?;
        d.set_item("envelope_settled", r.envelope_status == "settled")?;
        d.set_item("worst_path_index", r.worst_path_index)?;
        d.set_item("worst_envelope_index", r.worst_envelope_index)?;
        d.set_item(
            "worst_path_m",
            r.worst_path_index.map(|i| r.bodies[i].path_bound_m),
        )?;
        d.set_item(
            "worst_envelope_m",
            r.worst_envelope_index.map(|i| r.bodies[i].envelope_bound_m),
        )?;
        d.set_item(
            "observed_poses",
            if r.bodies.is_empty() {
                0
            } else {
                r.observed_ticks + 1
            },
        )?;
        d.set_item("complete", r.complete)?;
        d.set_item("finite", r.finite)?;
        d.set_item("epoch", r.epoch)?;
        d.set_item("last_invalidation", r.invalidation)?;
        d.set_item("start_tick", r.start_tick)?;
        d.set_item("end_tick", r.end_tick)?;
        d.set_item("observed_ticks", r.observed_ticks)?;
        d.set_item("observed_s", r.observed_ticks as f64 * self.dt)?;
        d.set_item("dt", self.dt)?;
        d.set_item("window_s", r.config.as_ref().map(|c| c.window_s))?;
        d.set_item(
            "required_ticks",
            r.config.as_ref().map(|c| c.required_ticks),
        )?;
        d.set_item(
            "required_s",
            r.config.as_ref().map(|c| c.required_ticks as f64 * c.dt),
        )?;
        d.set_item("max_motion_m", r.config.as_ref().map(|c| c.max_motion_m))?;
        d.set_item("body_count", r.bodies.len())?;
        d.set_item("worst_index", r.worst_index)?;
        let mut bodies = vec![];
        for b in &r.bodies {
            let row = PyDict::new(py);
            row.set_item("kind", b.spec.kind)?;
            row.set_item("id", b.spec.id)?;
            row.set_item("name", &b.spec.name)?;
            row.set_item("radius_m", b.spec.radius_m)?;
            row.set_item("finite", b.finite)?;
            row.set_item("translation_path_m", b.translation_path_m)?;
            row.set_item("rotation_path_rad", b.rotation_path_rad)?;
            row.set_item("motion_bound_m", b.motion_bound_m)?;
            row.set_item("path_bound_m", b.path_bound_m)?;
            row.set_item("translation_envelope_m", b.translation_envelope_m)?;
            row.set_item("rotation_envelope_rad", b.rotation_envelope_rad)?;
            row.set_item("envelope_bound_m", b.envelope_bound_m)?;
            bodies.push(row);
        }
        d.set_item("bodies", bodies)?;
        d.set_item(
            "worst_motion_m",
            r.worst_index.map(|i| r.bodies[i].motion_bound_m),
        )?;
        Ok(d)
    }
    /// Diagnostic: drain per-sweep solver residual records (sweep, max squared update, worst row pair).
    fn solver_curves(&self) -> Vec<(u32, f64, [usize; 2])> {
        crate::narrow_profile::take_curves()
    }
    /// Opt-in current-thread inner narrowphase counters; not snapshot/physical state.
    #[pyo3(signature=(reset=false))]
    fn narrow_profile<'py>(&self, py: Python<'py>, reset: bool) -> PyResult<Bound<'py, PyDict>> {
        let stats = crate::narrow_profile::snapshot(reset);
        let result = PyDict::new(py);
        result.set_item("enabled", crate::narrow_profile::enabled())?;
        result.set_item("scope","current thread; nested wall timings; reset/capture immediately around step for step-only attribution")?;
        let stages = PyDict::new(py);
        for (i, name) in crate::narrow_profile::NAMES.iter().enumerate() {
            let row = PyDict::new(py);
            row.set_item("calls", stats.calls[i])?;
            row.set_item("wall_s", stats.seconds[i])?;
            stages.set_item(name, row)?;
        }
        result.set_item("stages", stages)?;
        result.set_item("static_polys_prepared", stats.static_polys)?;
        result.set_item("dynamic_polys_prepared", stats.dynamic_polys)?;
        result.set_item("dynamic_points_prepared", stats.dynamic_points)?;
        result.set_item("dynamic_normals_prepared", stats.dynamic_normals)?;
        result.set_item("dynamic_edges_prepared", stats.dynamic_edges)?;
        result.set_item("local_cache_hits", stats.cache_hits)?;
        result.set_item("local_cache_builds", stats.cache_builds)?;
        result.set_item("local_cache_identity_misses", stats.cache_identity_misses)?;
        result.set_item("exact_bounds_tests", stats.exact_bounds_tests)?;
        result.set_item("exact_bounds_rejects", stats.exact_bounds_rejects)?;
        result.set_item("points_for_exact_bounds", stats.points_for_exact_bounds)?;
        result.set_item("solver_rows", stats.solver_rows)?;
        result.set_item("candidate_pairs", stats.candidate_pairs)?;
        result.set_item("sweeps", stats.sweeps)?;
        result.set_item("islands", stats.islands)?;
        result.set_item("largest_island_rows", stats.largest_island_rows)?;
        result.set_item("row_updates", stats.row_updates)?;
        result.set_item("zero_delta_updates", stats.zero_delta_updates)?;
        result.set_item("rows_computed", stats.rows_computed)?;
        result.set_item("roll_rows", stats.roll_rows)?;
        result.set_item("roll_active", stats.roll_active)?;
        result.set_item("zero_plus_hits", stats.zero_plus_hits)?;
        result.set_item("rounds", stats.rounds)?;
        result.set_item("woken_by_arm", stats.woken_by_arm)?;
        result.set_item("direct_solved_given_up", stats.direct.to_vec())?;
        result.set_item("rounds_ended_settled_stuck_limit", stats.rounds_ended)?;
        {
            let pr: Vec<(usize, usize, u64, u64, u64)> = crate::narrow_profile::PAIR_ROWS.with(|m| {
                let mut v: Vec<_> = m.borrow().iter().map(|(k, c)| (k[0], k[1], c[0], c[1], c[2])).collect();
                if reset { m.borrow_mut().clear(); }
                v.sort_unstable();
                v
            });
            result.set_item("pair_rows", pr)?;
        }
        Ok(result)
    }
    fn profile(&self) -> Option<[f64; 7]> {
        self.robot.as_ref()?.external.as_ref().map(|d| d.profile)
    }
    fn jaw_balance(&self) -> Option<[f64; 9]> {
        self.robot.as_ref()?.external.as_ref().map(|d| d.balance)
    }
    fn self_contacts(&self) -> Vec<(usize, usize, f64)> {
        self.robot
            .iter()
            .filter_map(|r| r.external.as_ref())
            .flat_map(|d| d.self_contacts.iter())
            .map(|&(a, b, gap)| (a, b, gap * 0.001))
            .collect()
    }
    fn arm_depth(&self) -> f64 {
        self.robot.as_ref().map_or(0., |r| r.depth * 0.001)
    }
    /// Normal force (N) of the two jaws on `body` in the last solver step, whose length is dt / substeps.
    fn jaw_loads(&self, body: usize) -> PyResult<[f64; 2]> {
        if body == 0 || body >= self.bodies.len() {
            return Err(PyValueError::new_err("unknown dynamic body"));
        }
        Ok(self.robot.as_ref().map_or([0.; 2], |r| {
            r.jaw_loads(body, self.dt / arm_solver_steps(r, !self.parts.is_empty()) as f64)
        }))
    }
    /// Groups of touching pieces whose last solve was reused, and groups solved, since this world was built or
    /// restored (LEGOPHYS_REST_REUSE=1; zeros when off).
    fn rest_counts(&self) -> (u64, u64) {
        self.rest.counts
    }
    /// Pieces the last tick left out because nothing changes in their groups (pile/sleep.rs).
    fn pieces_left_out(&self) -> usize {
        self.rest.sleep.out.iter().filter(|&&group| group != 0).count()
    }
    fn speeds(&self) -> Vec<(f64, f64)> {
        self.bodies[1..]
            .iter()
            .map(|b| (b.velocity.norm() * 0.001, b.spin.norm()))
            .collect()
    }
    #[pyo3(signature=(mjcf, *, accessible=false, paired=false))]
    fn start_pick(&mut self, mjcf: &str, accessible: bool, paired: bool) -> PyResult<()> {
        if self.poses.len() != 101 || self.robot.is_some() {
            return Err(PyValueError::new_err(
                "requires settled after-100 fixture without arm",
            ));
        }
        if accessible
            && !self.poses[1..]
                .iter()
                .any(|p| (p.rotation * V::z()).z >= 0.999)
        {
            return Err(PyValueError::new_err("no upright target"));
        }
        self.joint_names = (0..6).map(|i| format!("joint_{i}")).collect();
        self.link_names = (0..6).map(|i| format!("link_{i}")).collect();
        self.robot = Some(
            arm::coupled::Robot::load(
                std::path::Path::new(mjcf),
                &self.poses,
                &self.shape,
                false,
                accessible,
                paired,
            )
            .map_err(|e| EngineError::new_err(format!("start_pick: {e}")))?,
        );
        self.restart_settlement("arm_added");
        Ok(())
    }
    fn pick_state(&self) -> Option<(usize, f64)> {
        self.robot
            .as_ref()
            .filter(|r| r.external.is_none())
            .map(|r| (r.target, r.slip * 0.001))
    }
    fn arm_poses(&self) -> Vec<[f64; 7]> {
        self.robot
            .iter()
            .flat_map(|r| r.frames())
            .map(|p| {
                let t = p.translation.vector / 1000.;
                let q = p.rotation.quaternion();
                [t.x, t.y, t.z, q.w, q.i, q.j, q.k]
            })
            .collect()
    }
    fn arm_contacts(&self) -> Vec<(usize, usize, f64)> {
        self.robot
            .iter()
            .flat_map(|r| r.contacts.iter())
            .map(|&(link, b, d)| (link, b, d / 1000.))
            .collect()
    }
    /// Last solve's PRE-integration pile witnesses, not fresh terminal geometry.
    /// Points/normals are in each body frame; callers need pre-step poses.
    /// Impulses are last-solver world Ns estimates, not a validated force sensor.
    fn cached_pile_contact_geometry<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut rows = Vec::new();
        for ((a, b), _, manifolds) in self.reported_pairs() {
            for manifold in manifolds {
                let first = manifold.subshape_pos1.unwrap_or_default();
                let second = manifold.subshape_pos2.unwrap_or_default();
                let n1: [f64; 3] = (first.rotation * manifold.local_n1).cast::<f64>().into();
                let n2: [f64; 3] = (second.rotation * manifold.local_n2).cast::<f64>().into();
                for point in &manifold.points {
                    let p1: [f64; 3] = (first * point.local_p1)
                        .coords
                        .map(|v| v as f64 * 0.001)
                        .into();
                    let p2: [f64; 3] = (second * point.local_p2)
                        .coords
                        .map(|v| v as f64 * 0.001)
                        .into();
                    let impulse: [f64; 3] = (point.data * (arm::coupled::BRICK_KG * 0.001)).into();
                    let row = PyDict::new(py);
                    row.set_item("pair", [a, b])?;
                    row.set_item("subshapes", [manifold.subshape1, manifold.subshape2])?;
                    row.set_item("point_body1_m", p1)?;
                    row.set_item("point_body2_m", p2)?;
                    row.set_item("normal_body1", n1)?;
                    row.set_item("normal_body2", n2)?;
                    row.set_item("signed_gap_m", point.dist as f64 * 0.001)?;
                    row.set_item("solver_eligible", point.dist <= 0.005)?;
                    row.set_item("solver_impulse_world_ns", impulse)?;
                    rows.push(row);
                }
            }
        }
        Ok(rows)
    }
    /// Producer identity for cached pile/static rows, not arm/self rows.
    fn solver_contact_methods(&self) -> Vec<(usize, usize, &'static str)> {
        self.reported_pairs()
            .into_iter()
            .filter(|(_, _, ms)| ms.iter().any(|m| !m.points.is_empty()))
            .map(|((a, b), static_face_rows, _)| {
                let a0 = if a >= STATIC_ID_BASE { 0 } else { a };
                (
                    a,
                    b,
                    if static_face_rows {
                        "f64-static-face-clipping"
                    } else if !self.body_annuli(a0).is_empty() || !self.body_annuli(b).is_empty() {
                        "native-annular-finite-search"
                    } else {
                        "f32-parry-manifold"
                    },
                )
            })
            .collect()
    }
    fn contacts(&self) -> Vec<(usize, usize, f32)> {
        self.reported_pairs()
            .into_iter()
            .filter_map(|((a, b), _, ms)| {
                ms.iter()
                    .flat_map(|m| m.points.iter())
                    .map(|p| p.dist)
                    .filter(|d| *d <= 0.005)
                    .min_by(f32::total_cmp)
                    .map(|d| (a, b, d / 1000.))
            })
            .collect()
    }
    fn deepest_feature(&self, a: usize, b: usize) -> Option<(u32, u32, f32, [f32; 3])> {
        self.reported_pairs()
            .into_iter()
            .find(|(p, _, _)| *p == (a, b))?
            .2
            .into_iter()
            .flat_map(|m| {
                let normal = m.subshape_pos1.unwrap_or_default().rotation * m.local_n1;
                m.points
                    .iter()
                    .map(move |p| (m.subshape1, m.subshape2, p.dist * 0.001, normal.into()))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
    }
    // Current COM, velocity (mm, s), rotational plus linear energy (J).
    fn pile_motion(&self) -> PyResult<Vec<[f64; 7]>> {
        if !self.parts.is_empty() || self.robot.is_some() {
            return Err(PyValueError::new_err("requires homogeneous arm-free pile"));
        }
        let center = tube::mass_with_annuli(&self.shape, &self.annuli)
            .local_com
            .cast::<f64>();
        Ok(self
            .poses
            .iter()
            .zip(&self.bodies)
            .skip(1)
            .map(|(p, b)| {
                let x = p * center;
                let v = b.velocity;
                let ke = 0.5
                    * arm::coupled::BRICK_KG
                    * 1e-6
                    * (v.norm_squared()
                        + b.spin.dot(
                            &(b.inverse_inertia
                                .try_inverse()
                                .expect("step pile before measuring motion")
                                * b.spin),
                        ));
                [x.x, x.y, x.z, v.x, v.y, v.z, ke]
            })
            .collect())
    }
    fn fresh_depth_mm(&self) -> PyResult<(f64, usize, usize)> {
        if !self.parts.is_empty() || self.robot.is_some() {
            return Err(PyValueError::new_err("requires homogeneous arm-free pile"));
        }
        let shape = |i| if i == 0 { &self.table } else { &self.shape };
        let boxes: Vec<_> = self
            .poses
            .iter()
            .enumerate()
            .map(|(i, p)| shape(i).compute_aabb(&p.cast()))
            .collect();
        let mut best = (0., 0, 0);
        for b in 1..self.poses.len() {
            for a in 0..b {
                if !boxes[a].intersects(&boxes[b]) {
                    continue;
                }
                let relative = self.poses[a].inv_mul(&self.poses[b]);
                let hit = if a == 0 {
                    table_overlap(shape(a), shape(b), &relative)
                } else {
                    deepest_contact(shape(a), shape(b), &relative)
                };
                if let Some((depth, _, _)) = hit {
                    if depth > best.0 {
                        best = (depth, a, b);
                    }
                }
            }
        }
        Ok(best)
    }
    fn support_impulses(&self, id: usize) -> Vec<(usize, f64)> {
        self.reported_pairs()
            .into_iter()
            .filter_map(|((a, b), _, ms)| {
                if id != a && id != b {
                    return None;
                }
                let z = ms
                    .iter()
                    .flat_map(|m| &m.points)
                    .map(|p| p.data.z)
                    .sum::<f64>();
                Some(if id == a { (b, -z) } else { (a, z) })
            })
            .collect()
    }
    fn save<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.snapshot_bytes()?))
    }
    /// Restore a trusted same-build snapshot in place, including tick and controls.
    fn reset(&mut self, data: &[u8]) -> PyResult<()> {
        let mut restored = Self::restore(data)?;
        restored.settlement.set_epoch_floor(self.settlement.epoch());
        restored.impulse_observer.enabled = self.impulse_observer.enabled;
        restored.impulse_observer.instance_id = self.impulse_observer.instance_id;
        restored.impulse_observer.epoch = self.impulse_observer.epoch;
        restored.restart_settlement("reset");
        *self = restored;
        Ok(())
    }
    #[staticmethod]
    fn restore(data: &[u8]) -> PyResult<Self> {
        // Format 7 (0.6.12): Arm gained `damping`. Format 6 has the identical
        // layout for arm-free worlds (robot = None), so those still restore;
        // a format-6 world with an arm is rejected (never silently defaulted).
        // Format 8: Pair gained `curved_warm`; formats 6/7 lack it and restore
        // with it empty (a cold start of the curved-anchor warm rows only).
        // Format 9: Annuli gained `stud_fillets` (restored empty from <= 8).
        // Format 10: Pair gained `nstale_last` / `nstale_degenerate` (restored empty from <= 9).
        let (data, legacy, version) = if let Some(d) = data.strip_prefix(b"LEGOPHYS\x00\x0a") {
            (d, false, 10)
        } else if let Some(d) = data.strip_prefix(b"LEGOPHYS\x00\x09") {
            (d, false, 9)
        } else if let Some(d) = data.strip_prefix(b"LEGOPHYS\x00\x08") {
            (d, false, 8)
        } else if let Some(d) = data.strip_prefix(b"LEGOPHYS\x00\x07") {
            (d, false, 7)
        } else if let Some(d) = data.strip_prefix(b"LEGOPHYS\x00\x06") {
            (d, true, 7)
        } else {
            return Err(PyValueError::new_err("unsupported snapshot format (requires legophys 0.6 same exact native build)"));
        };
        let mut cursor = std::io::Cursor::new(data);
        let parsed: Result<Self, _> = super::legacy_snapshot::with_version(version, || bincode::deserialize_from(&mut cursor));
        crate::face_normal::hulls_built();
        if legacy && !parsed.as_ref().is_ok_and(|w| w.robot.is_none()) {
            return Err(PyValueError::new_err(
                "snapshot format 6 with an arm is not restorable on format 7 (0.6.12 arm servo damping layout); rebuild the arm world from its robot file",
            ));
        }
        let mut world: Self = parsed.map_err(|e| PyValueError::new_err(e.to_string()))?;
        // Static boxes / static catalog parts ride in optional trailers.
        let mut rest = &data[cursor.position() as usize..];
        if let Some(t) = rest.strip_prefix(STATICS_TRAILER) {
            let mut c = std::io::Cursor::new(t);
            world.statics = bincode::deserialize_from(&mut c).map_err(|e| PyValueError::new_err(e.to_string()))?;
            rest = &t[c.position() as usize..];
        }
        if let Some(t) = rest.strip_prefix(STATIC_PARTS_TRAILER) {
            let mut c = std::io::Cursor::new(t);
            let parts: Vec<StaticPart> = bincode::deserialize_from(&mut c).map_err(|e| PyValueError::new_err(e.to_string()))?;
            for p in &parts {
                catalog::parse(&p.manifest).map_err(PyValueError::new_err)?;
            }
            world.static_parts = parts;
            rest = &t[c.position() as usize..];
        }
        let mut memory = rest::Memory::default();
        if let Some(t) = rest.strip_prefix(REST_TRAILER) {
            let mut c = std::io::Cursor::new(t);
            memory = bincode::deserialize_from(&mut c).map_err(|e| PyValueError::new_err(e.to_string()))?;
            rest = &t[c.position() as usize..];
        }
        if let Some((&ticks, after)) = rest.strip_prefix(PRESSING_TRAILER).and_then(|t| t.split_first()) {
            memory.pressing = ticks.into();
            rest = after;
        }
        if let Some(t) = rest.strip_prefix(REALTIME_TRAILER) {
            let mut c = std::io::Cursor::new(t);
            let saved = bincode::deserialize_from(&mut c).map_err(|e| PyValueError::new_err(e.to_string()))?;
            memory.realtime = super::realtime::Memory::load(saved);
            rest = &t[c.position() as usize..];
        }
        if !rest.is_empty() {
            return Err(PyValueError::new_err("trailing bytes after snapshot"));
        }
        // Derived leaf ids/frictions/annuli; the table shape itself was saved.
        world.rebuild_table_metadata();
        world.rest = memory;
        crate::collision::validate(&world.shape, &world.annuli).map_err(PyValueError::new_err)?;
        for part in &world.parts {
            crate::collision::validate(&part.shape, &part.annuli).map_err(PyValueError::new_err)?;
        }
        world.restart_settlement("restore");
        // Coordinator: restore = continuation. A restored mid-run exact-path state can legitimately carry pairs
        // deeper than the skin (up to the 150 um latch), so the initial-state repair never runs on restore unless
        // a tool opts in explicitly (LEGOPHYS_INITIAL_REPAIR_ON_RESTORE=1).
        world.initial_repaired = !crate::env_on("LEGOPHYS_INITIAL_REPAIR_ON_RESTORE");
        Ok(world)
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // Named config preset (LEGOPHYS_PROFILE) is applied before any engine flag is read; the
    // effective config is printed once per process and exposed as legophys._native.CONFIG.
    let config = crate::apply_profile().map_err(pyo3::exceptions::PyValueError::new_err)?;
    // Stock processes stay silent (production stderr unchanged); any profile or stick flag prints.
    if !config.ends_with("(stock)") {
        eprintln!("{config}");
    }
    module.add("CONFIG", config)?;
    module.add("EngineError", module.py().get_type::<EngineError>())?;
    // Single version source: Cargo.toml (pyproject's version is dynamic).
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_class::<World>()
}

fn local_pose(xyz_m: [f64; 3], wxyz: [f64; 4]) -> Isometry3<f64> {
    let [w, x, y, z] = wxyz;
    Isometry3::from_parts(
        (V::from(xyz_m) * 1000.).into(),
        UnitQuaternion::new_normalize(rapier3d::na::Quaternion::new(w, x, y, z)),
    )
}

impl World {
    /// Overlaps as the step's own search finds them at these poses: of bodies with each other, or of links (first) with
    /// bodies; signed gaps in metres. None where the step is not made for the world, or static parts need their own ids.
    fn step_overlaps(&self, of_arm: bool) -> Option<Vec<(usize, usize, f64)>> {
        if self.parts.is_empty() || self.has_statics() {
            return None;
        }
        let static_friction = self.static_frictions();
        let geometry = Geometry {
            table: &self.table,
            shape: &self.shape,
            annuli: &self.annuli,
            center: Point3::origin(),
            inertia: M::zeros(),
            parts: &self.parts,
            static_friction: &static_friction,
            table_annuli: &self.table_annuli,
            static_parts: self.static_leaves.as_ref(),
        };
        let (n, robot) = (self.poses.len(), self.robot.as_ref().filter(|_| of_arm));
        Some(crate::pile::realtime::overlaps(&geometry, &self.poses, robot).into_iter().filter(|([_, b], _)| (*b >= n) == of_arm)
            .map(|([a, b], depth)| if of_arm { (b - n, a, -depth * 0.001) } else { (a, b, -depth * 0.001) }).collect())
    }

    fn step_inner(&mut self, count: usize) -> f32 {
        let (center, inertia) = if self.parts.is_empty() {
            let mass = tube::mass_with_annuli(&self.shape, &self.annuli);
            (
                mass.local_com.cast(),
                (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast(),
            )
        } else {
            (Point3::origin(), M::zeros())
        };
        let static_friction = self.static_frictions();
        let geometry = Geometry {
            table: &self.table,
            shape: &self.shape,
            annuli: &self.annuli,
            center,
            inertia,
            parts: &self.parts,
            static_friction: &static_friction,
            table_annuli: &self.table_annuli,
            static_parts: self.static_leaves.as_ref(),
        };
        let mut depth = 0f32;
        if !self.initial_repaired && crate::pile::initial_repair_on() && !self.parts.is_empty() {
            self.initial_repaired = true;
            self.initial_repairs = crate::pile::repair_initial_overlaps(&geometry, &mut self.poses, &mut self.bodies, &mut self.cache, self.dt, 20);
            for (a, b, d) in &self.initial_repairs {
                eprintln!("INITIAL_REPAIR tick {} pair ({a}, {b}) depth_um {:.1}", self.tick, d * 1e3);
            }
        }
        rest::lend(&mut self.rest);
        for _ in 0..count {
            let capture = if self.impulse_observer.enabled {
                self.impulse_observer.last = None;
                Some(crate::impulse_ledger::Capture::begin(&self.impulse_observer,
                    self.tick, self.dt, self.bodies.len()-1, self.robot.is_some()))
            } else { None };
            depth = depth.max(crate::pile::advance_scene_cc1(
                &geometry,
                &mut self.poses,
                &mut self.bodies,
                &mut self.cache,
                self.dt,
                -9810. * V::z(),
                self.robot
                    .as_mut()
                    .map(|r| (r, self.robot_step as f64 * self.dt)),
            ));
            if let Some(capture) = capture {
                self.impulse_observer.last = Some(capture.finish());
            }
            self.tick += 1;
            if self.settlement.enabled() {
                let states = self.settlement_states();
                self.settlement.observe(self.tick, states);
            }
            if self.robot.is_some() {
                self.robot_step += 1;
            }
        }
        self.rest = rest::reclaim();
        depth / 1000.
    }
}
