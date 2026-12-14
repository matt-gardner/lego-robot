use super::*;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use rapier3d::na::Point3;
mod scene;

#[pyclass]
#[derive(serde::Serialize, serde::Deserialize)]
struct World {
    parts: Vec<Part>,
    dt: f64,
    robot: Option<arm::coupled::Robot>,
    robot_step: usize,
    shape: SharedShape,
    table: SharedShape,
    poses: Vec<Isometry3<f64>>,
    bodies: Vec<Body>,
    cache: BTreeMap<(usize, usize), Pair>,
}

impl World {
    fn with_shape(shape: SharedShape) -> Self {
        Self {
            parts: vec![],
            dt: 0.002,
            robot: None,
            robot_step: 0,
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
        }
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
            if self.robot.is_some() {
                self.robot_step += 1;
            }
        }
        depth / 1000.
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
        self.robot = Some(arm::coupled::Robot::load(
            std::path::Path::new(mjcf),
            &self.poses,
            &self.shape,
            false,
            accessible,
            paired,
        ));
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
        Ok(PyBytes::new(py, &data))
    }
    #[staticmethod]
    fn restore(data: &[u8]) -> PyResult<Self> {
        bincode::deserialize(data).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymodule]
fn legophys(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<World>()
}
