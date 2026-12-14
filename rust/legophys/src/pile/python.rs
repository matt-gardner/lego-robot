use super::*;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use rapier3d::na::Point3;

#[pyclass]
#[derive(serde::Serialize, serde::Deserialize)]
struct World {
    robot: Option<arm::coupled::Robot>,
    robot_step: usize,
    shape: SharedShape,
    table: SharedShape,
    poses: Vec<Isometry3<f64>>,
    bodies: Vec<Body>,
    cache: BTreeMap<(usize, usize), Pair>,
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
        Ok(Self {
            robot: None,
            robot_step: 0,
            shape: SharedShape::compound(parts),
            table: SharedShape::cuboid(400., 400., 10.),
            poses: vec![Isometry3::translation(0., 0., -13.)],
            bodies: vec![Body {
                velocity: V::zeros(),
                spin: V::zeros(),
                inverse_mass: 0.,
                inverse_inertia: M::zeros(),
            }],
            cache: BTreeMap::new(),
        })
    }
    fn add(&mut self, xyz: [f64; 3], wxyz: [f64; 4]) -> PyResult<usize> {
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
        let mass = self.shape.mass_properties(1.);
        let mut depth = 0f32;
        for _ in 0..count {
            depth = depth.max(advance(
                &self.table,
                &self.shape,
                &mut self.poses,
                &mut self.bodies,
                &mut self.cache,
                mass.local_com.cast(),
                (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast(),
                0.002,
                -9810. * V::z(),
                self.robot
                    .as_mut()
                    .map(|r| (r, self.robot_step as f64 * 0.002)),
            ));
            if self.robot.is_some() {
                self.robot_step += 1;
            }
        }
        depth / 1000.
    }
    fn start_pick(&mut self, mjcf: &str) -> PyResult<()> {
        if self.poses.len() != 101 || self.robot.is_some() {
            return Err(PyValueError::new_err(
                "requires settled after-100 fixture without arm",
            ));
        }
        self.robot = Some(arm::coupled::Robot::load(
            std::path::Path::new(mjcf),
            &self.poses,
            &self.shape,
            false,
        ));
        Ok(())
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
