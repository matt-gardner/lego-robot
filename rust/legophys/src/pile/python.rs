use super::*;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict},
};
use rapier3d::na::Point3;
mod catalog;
mod scene;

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
    table: SharedShape,
    poses: Vec<Isometry3<f64>>,
    bodies: Vec<Body>,
    cache: BTreeMap<(usize, usize), Pair>,
    settlement: crate::settlement::Monitor,
    #[serde(skip)]
    impulse_observer: crate::impulse_ledger::Observer,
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
            impulse_observer: crate::impulse_ledger::Observer::default(),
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
                SharedShape::convex_hull(&points)
                    .ok_or_else(|| PyValueError::new_err("degenerate hull"))?,
            ));
        }
        Ok(Self::with_shape(SharedShape::compound(parts)))
    }
    #[staticmethod]
    fn primitive_3001() -> Self {
        Self::with_shape(tube::brick())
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
        let homogeneous = tube::mass(&self.shape);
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
                Ok(row)
            })
            .collect()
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
    fn step(&mut self, count: usize) -> f32 {
        let (center, inertia) = if self.parts.is_empty() {
            let mass = tube::mass(&self.shape);
            (
                mass.local_com.cast(),
                (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast(),
            )
        } else {
            (Point3::origin(), M::zeros())
        };
        let geometry = Geometry {
            table: &self.table,
            shape: &self.shape,
            center,
            inertia,
            parts: &self.parts,
        };
        let mut depth = 0f32;
        for _ in 0..count {
            let capture = if self.impulse_observer.enabled {
                self.impulse_observer.last = None;
                Some(crate::impulse_ledger::Capture::begin(&self.impulse_observer,
                    self.tick, self.dt, self.bodies.len()-1, self.robot.is_some()))
            } else { None };
            depth = depth.max(advance_scene(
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
        depth / 1000.
    }
    /// Toggle observational recording only; this does not change solver quality.
    #[pyo3(signature=(enabled=true))]
    fn configure_impulse_ledger(&mut self, enabled: bool) {
        self.impulse_observer.configure(enabled);
    }
    fn clear_impulse_ledger(&mut self) {
        self.impulse_observer.invalidate();
    }
    /// Last ONE native interval, not a batch average or a fresh force sensor.
    #[pyo3(signature=(body_id=None))]
    fn impulse_ledger<'py>(&self, py: Python<'py>, body_id: Option<usize>) -> PyResult<Bound<'py, PyAny>> {
        if body_id.is_some_and(|id| id >= self.bodies.len()) {
            return Err(PyValueError::new_err("unknown body ID (arm link IDs use a separate namespace)"));
        }
        let mut last = serde_json::to_value(&self.impulse_observer.last)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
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
        }
        let value = serde_json::json!({"enabled": self.impulse_observer.enabled,
            "instance_id": self.impulse_observer.instance_id, "epoch": self.impulse_observer.epoch,
            "filtered_body_id": body_id, "body_names": &self.body_names, "link_names": &self.link_names,
            "static_body_id": 0, "global_arm_channels_are_not_direct_body_forces": true,
            "last_native_interval": last});
        py.import("json")?.call_method1("loads", (value.to_string(),))
    }
    /// Replay trusted numeric rows with the existing 256-sweep ceiling, not a World restore.
    fn replay_frozen_local_constraints(&self, packet: &str) -> PyResult<String> {
        self.robot.as_ref().ok_or_else(|| PyValueError::new_err("requires an arm template"))?
            .replay_local_json(packet).map_err(PyValueError::new_err)
    }
    /// Original retained-row warm start and disconnected 24/24/256 solve schedule.
    fn replay_frozen_prewarm(&self, before: &str, prepared: &str) -> PyResult<String> {
        self.robot.as_ref().ok_or_else(|| PyValueError::new_err("requires an arm template"))?
            .replay_prewarm_json(before, prepared).map_err(PyValueError::new_err)
    }
    /// One unchanged-quality step with the existing text contact audit enabled.
    fn audit_step(&mut self) -> PyResult<f32> {
        if std::env::args().any(|arg| arg == "--convergence-probe") {
            return Err(PyValueError::new_err("audit_step forbids solver-budget overrides"));
        }
        let prior = AUDIT.with(|slot| slot.replace(Some(self.robot_step)));
        let peak = self.step(1);
        AUDIT.with(|slot| slot.set(prior));
        Ok(peak)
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
                let (depth, method) = if a == 0 && self.parts.is_empty() {
                    (
                        table_overlap(shape(a), shape(b), &rel).map(|h| h.0),
                        "benchmark-table-support",
                    )
                } else if a == 0 {
                    match crate::cold_static::depth(shape(a), shape(b), &rel) {
                        Ok(depth) => (depth, "f64-static-polyhedral-sat"),
                        Err(()) => (
                            deepest_contact(shape(a), shape(b), &rel).map(|h| h.0),
                            "f32-parry-manifold",
                        ),
                    }
                } else {
                    (
                        deepest_contact(shape(a), shape(b), &rel).map(|h| h.0),
                        "f32-parry-manifold",
                    )
                };
                if let Some(depth) = depth {
                    hits.push((a, b, -depth * 0.001, method));
                }
            }
        }
        hits
    }
    fn current_arm_contacts(&self) -> Vec<(usize, usize, f64)> {
        self.robot.as_ref().map_or_else(Vec::new, |r| {
            r.current_contacts(&self.poses, &self.table, &self.shape, &self.parts)
        })
    }
    fn current_self_contacts(&self) -> Vec<(usize, usize, f64)> {
        self.robot
            .as_ref()
            .map_or_else(Vec::new, |r| r.current_self_contacts())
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
    /// Pure pre-step recomputation of goal/control, bias and clipped motor torque.
    fn arm_command_diagnostic<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(robot) = &self.robot else { return Ok(None); };
        let [goal, control, bias, motor] = robot.command_diagnostic(self.robot_step as f64 * self.dt);
        let result = PyDict::new(py);
        result.set_item("robot_step", self.robot_step)?;
        result.set_item("time_s", self.robot_step as f64 * self.dt)?;
        result.set_item("external", robot.external.is_some())?;
        result.set_item("goal_rad", goal)?;
        result.set_item("clipped_control_rad", control)?;
        result.set_item("bias_nm", bias)?;
        result.set_item("motor_nm", motor)?;
        Ok(Some(result))
    }
    /// Last solve only, not terminal contacts; use saved pre-step link/body poses.
    fn cached_arm_contact_geometry<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut result = Vec::new();
        if let Some(robot) = &self.robot {
            for contact in robot.contact_diagnostics() {
                let row = PyDict::new(py);
                row.set_item("link_id", contact.link)?;
                row.set_item("body_id", contact.body)?;
                row.set_item("subshapes", contact.subshapes)?;
                row.set_item("row_slot", contact.row_slot)?;
                row.set_item("feature_ids", contact.feature_ids)?;
                row.set_item("point_link_m", contact.point_link_m)?;
                row.set_item("point_body_m", contact.point_body_m)?;
                row.set_item("normal_link", contact.normal_link)?;
                row.set_item("normal_body", contact.normal_body)?;
                row.set_item("normal_world", contact.normal_world)?;
                row.set_item("signed_gap_m", contact.gap_m)?;
                row.set_item("speculative_approach_m_s", contact.approach_m_s)?;
                row.set_item("solver_impulse_world_ns", contact.impulse_ns)?;
                row.set_item("solver_angular_impulse_world_nms", contact.angular_impulse_nms)?;
                result.push(row);
            }
        }
        Ok(result)
    }
    fn arm_depth(&self) -> f64 {
        self.robot.as_ref().map_or(0., |r| r.depth * 0.001)
    }
    fn jaw_loads(&self, body: usize) -> PyResult<[f64; 2]> {
        if body == 0 || body >= self.bodies.len() {
            return Err(PyValueError::new_err("unknown dynamic body"));
        }
        Ok(self
            .robot
            .as_ref()
            .map_or([0.; 2], |r| r.jaw_loads(body, self.dt)))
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
        self.robot = Some(arm::coupled::Robot::load(
            std::path::Path::new(mjcf),
            &self.poses,
            &self.shape,
            false,
            accessible,
            paired,
        ));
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
    /// Producer identity for cached pile/static rows, not arm/self rows.
    fn solver_contact_methods(&self) -> Vec<(usize, usize, &'static str)> {
        self.cache
            .iter()
            .filter(|(_, pair)| pair.manifolds.iter().any(|m| !m.points.is_empty()))
            .map(|(&(a, b), pair)| {
                (
                    a,
                    b,
                    if pair.static_face_rows {
                        "f64-static-face-clipping"
                    } else {
                        "f32-parry-manifold"
                    },
                )
            })
            .collect()
    }
    fn contacts(&self) -> Vec<(usize, usize, f32)> {
        self.cache
            .iter()
            .filter_map(|(&(a, b), pair)| {
                pair.manifolds
                    .iter()
                    .flat_map(|m| m.points.iter())
                    .map(|p| p.dist)
                    .filter(|d| *d <= 0.005)
                    .min_by(f32::total_cmp)
                    .map(|d| (a, b, d / 1000.))
            })
            .collect()
    }
    fn deepest_feature(&self, a: usize, b: usize) -> Option<(u32, u32, f32, [f32; 3])> {
        self.cache
            .get(&(a, b))?
            .manifolds
            .iter()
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
        let center = tube::mass(&self.shape).local_com.cast::<f64>();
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
        self.cache
            .iter()
            .filter_map(|(&(a, b), pair)| {
                if id != a && id != b {
                    return None;
                }
                let z = pair
                    .manifolds
                    .iter()
                    .flat_map(|m| &m.points)
                    .map(|p| p.data.z)
                    .sum::<f64>();
                Some(if id == a { (b, -z) } else { (a, z) })
            })
            .collect()
    }
    fn save<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data = bincode::serialize(self).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut framed = b"LEGOPHYS\x00\x04".to_vec();
        framed.extend(data);
        Ok(PyBytes::new(py, &framed))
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
        let data = data.strip_prefix(b"LEGOPHYS\x00\x04").ok_or_else(|| {
            PyValueError::new_err("unsupported snapshot format (requires legophys 0.4 same build)")
        })?;
        let mut world: Self =
            bincode::deserialize(data).map_err(|e| PyValueError::new_err(e.to_string()))?;
        world.restart_settlement("restore");
        Ok(world)
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<World>()
}
