use super::dynamics::{jacobians, Jacobian, Q};
use super::*;
mod normal_block;
mod row_sweep;
#[cfg(all(test, feature="python"))]
mod local256_numeric;
#[cfg(all(test, feature = "python"))]
mod reliability;
#[cfg(all(test, feature = "python"))]
mod finite_integration;
#[cfg(test)]
mod angular_block;
#[cfg(test)]
mod active_chart;
#[cfg(test)]
mod unreachable_pick;
use rapier3d::parry::{bounding_volume::BoundingVolume, query::ContactManifoldsWorkspace};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

fn geometry(n: Node, assets: &Path) -> (Isometry3<f32>, SharedShape) {
    let mut pose = Pose::translation(0., 0., 0.);
    pose.translation.vector = V::from(values::<3>(n, "pos")) * 1000.;
    if n.has_attribute("quat") {
        pose = frame(n);
    }
    if n.has_attribute("euler") {
        let [x, y, z] = values(n, "euler");
        pose.rotation = UnitQuaternion::from_euler_angles(x, y, z);
    }
    let shape = match n.attribute("type").unwrap() {
        "box" => {
            let [x, y, z] = values::<3>(n, "size").map(|a| (a * 1000.) as f32);
            SharedShape::cuboid(x, y, z)
        }
        "sphere" => SharedShape::ball((values::<1>(n, "size")[0] * 1000.) as f32),
        "capsule" => {
            let [r, h] = values::<2>(n, "size").map(|a| (a * 1000.) as f32);
            SharedShape::capsule_z(h, r)
        }
        "mesh" => {
            let mesh = n.attribute("mesh").unwrap();
            assert!(mesh.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
            let data = std::fs::read(assets.join(format!("{mesh}.stl"))).unwrap();
            let count = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
            assert_eq!(data.len(), 84 + 50 * count);
            let points: Vec<_> = data[84..]
                .chunks_exact(50)
                .flat_map(|triangle| triangle[12..48].chunks_exact(12))
                .map(|v| {
                    rapier3d::na::Point3::from(std::array::from_fn::<_, 3, _>(|i| {
                        1000. * f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap())
                    }))
                })
                .collect();
            crate::face_normal::convex_hull(&points).unwrap()
        }
        kind => panic!("unknown geometry {kind}"),
    };
    (pose.cast(), shape)
}

#[derive(Default, Clone)]
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
struct Cache {
    start: Pose,
    gap: f64,
    manifolds: Vec<ContactManifold<(), V>>,
    workspace: Option<ContactManifoldsWorkspace>,
}

/// A row of the arm as the direct solver sees it.
pub(crate) struct Touch {
    /// Link of the arm; 6 and more: between two links.
    pub link: usize,
    pub gap: f64,
    pub body: usize,
    /// Resists turning as well, up to this length times the load across the normal.
    pub turns: Option<f64>,
    pub arm: V,
    pub normal: V,
    pub approach: f64,
    pub mu: f64,
    pub jac: Jacobian,
    pub angular: Jacobian,
    pub impulse: V,
    pub torque: V,
}

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone)]
struct Row {
    approach_speed: f64,
    angular: Jacobian,
    spin_response: Jacobian,
    torque: V,
    gap: f64,
    slot: (usize, usize, usize, usize),
    arm: V,
    normal: V,
    jac: Jacobian,
    response: Jacobian,
    k: M,
    impulse: V,
    /// Sliding friction coefficient of this row (tangent impulse cap = mu * normal load). Arm::contact_friction.
    mu: f64,
}
#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone)]
pub(crate) struct External {
    pub profile: [f64; 7],
    pub balance: [f64; 9],
    pub goal: Q,
    pub allowed: BTreeSet<(usize, usize, u32, u32)>,
    pub self_contacts: Vec<(usize, usize, f64)>,
    /// Servo firmware internal target (rate-limited toward `goal`); None until the first tick.
    #[cfg_attr(feature = "python", serde(default))]
    pub smooth_goal: Option<Q>,
}

#[cfg_attr(feature = "python", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone)]
pub(crate) struct Robot {
    pub external: Option<External>,
    model: Arm,
    shapes: [SharedShape; 6],
    cache: BTreeMap<(usize, usize), Cache>,
    rows: Vec<Row>,
    base: V,
    pub q: Q,
    dq: Q,
    pub depth: f64,
    pub worst: (usize, usize, u32, f64),
    pub original: bool,
    pub legacy: bool,
    pub contacts: Vec<(usize, usize, f64)>,
    pub target: usize,
    origin: Pose,
    wrist_goal: f64,
    paired: bool,
    hold: Option<Pose>,
    pub slip: f64,
    /// Inverse of the joints' mass matrix in this step, for the direct solver.
    #[cfg_attr(feature = "python", serde(skip))]
    inverse: super::dynamics::Mass,
}

#[cfg(test)]
thread_local! { static REFERENCE_EXPECTED_TORQUE: std::cell::RefCell<Option<Q>> = const { std::cell::RefCell::new(None) }; }

pub(crate) const BRICK_KG: f64 = 0.00267006731413;
fn servo_implicit() -> bool {
    // 0.6.12: MuJoCo position-actuator semantics are the default. The old
    // explicit servo path: LEGOPHYS_SERVO_EXPLICIT=1 (or LEGOPHYS_SERVO_IMPLICIT=0).
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("LEGOPHYS_SERVO_IMPLICIT").ok().as_deref() != Some("0")
            && std::env::var("LEGOPHYS_SERVO_EXPLICIT").ok().as_deref() != Some("1")
    })
}
/// Post-integration geometric repair against a dynamic body splits the
/// position and velocity correction over arm and body (the existing coupled
/// pass law) from the first pass. Off: LEGOPHYS_NO_ARM_COUPLED_GEOMETRIC=1
/// restores arm-only passes 0-3.
pub(crate) fn coupled_geometric() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| !crate::env_flag!("LEGOPHYS_NO_ARM_COUPLED_GEOMETRIC"))
}
/// Off-switch for the unified arm band law: restores the 5 um speculative cut.
pub(crate) fn unified_part() -> u32 {
    // DIAG LEGOPHYS_DIAG_UNIFIED_PART bitmask (restore one old ingredient each):
    // 1 zero warm on rows > 5 um, 2 no friction > 5 um, 4 no torsion > 5 um,
    // 8 zero approach for 0 < gap <= 5 um.
    static S: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_DIAG_UNIFIED_PART").ok().and_then(|s| s.parse().ok()).unwrap_or(0))
}
pub(crate) fn arm_speculative_cliff() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("LEGOPHYS_ARM_SPECULATIVE_CLIFF").ok().as_deref() == Some("1"))
}
/// Row is in contact for the solver's pairing heuristics (squeeze, normal block):
/// unified law -> within the 5 um band by gap; old law -> zero approach speed.
fn touching(r: &Row, legacy: bool) -> bool {
    if legacy || arm_speculative_cliff() { r.approach_speed == 0. } else { r.gap <= 0.005 }
}
const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
const GRIP_HEIGHT: f64 = 96.;
#[cfg(all(test, feature="python"))]
use crate::pile::python::target52::stage_accounting as stage;
#[cfg(all(test, feature="python"))]
#[derive(serde::Serialize)]
struct PassiveRobot<'a>{model:&'a Arm,q:&'a Q,dq:&'a Q,rows:&'a[Row],contacts:&'a[(usize,usize,f64)],
    depth:f64,worst:(usize,usize,u32,f64),target:usize,base:&'a V,origin:&'a Pose,wrist_goal:f64,
    hold:&'a Option<Pose>,slip:f64,original:bool,legacy:bool,paired:bool}
#[cfg(all(test, feature="python"))]
#[derive(serde::Serialize)]
struct PassivePacket<'a,T:serde::Serialize>{robot:PassiveRobot<'a>,poses:Option<&'a[Pose]>,bodies:&'a[Body],extra:&'a T}
impl Robot {
    #[cfg(all(test, feature="python"))]
    pub(crate) fn passive_stage<T:serde::Serialize>(&self,event:stage::Event,poses:Option<&[Pose]>,bodies:&[Body],extra:&T){
        stage::record(event,||PassivePacket{robot:PassiveRobot{model:&self.model,q:&self.q,dq:&self.dq,rows:&self.rows,contacts:&self.contacts,
            depth:self.depth,worst:self.worst,target:self.target,base:&self.base,origin:&self.origin,wrist_goal:self.wrist_goal,
            hold:&self.hold,slip:self.slip,original:self.original,legacy:self.legacy,paired:self.paired},poses,bodies,extra});
    }

    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_snapshot_inspection()->serde_json::Value{
        let (normal,counts,warm)=normal_block::inspection_flags();
        serde_json::json!({"normal_block_enabled":normal,"normal_block_counts":counts,
            "projected_warm_flag":warm,"angular_block_enabled":angular_block::enabled(),
            "old_active_chart_enabled":active_chart::enabled(),"finite_stage_enabled":finite_integration::enabled()})
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_finite_configure(enabled:bool){finite_integration::configure(enabled);}
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_finite_stats()->serde_json::Value{finite_integration::stats()}
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_finite_event_count()->usize{finite_integration::event_count()}
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_finite_step(&mut self,bodies:&mut[Body],pile_empty:bool,limit:usize)->Option<(usize,Option<f64>)>{
        finite_integration::step(self,bodies,pile_empty,limit)
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_finite_finish(sweeps:usize,residual:f64){finite_integration::finish(sweeps,residual);}
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_all_finite(&self)->bool{
        self.q.iter().chain(self.dq.iter()).all(|v|v.is_finite())
            &&self.rows.iter().all(|r|r.impulse.iter().chain(r.torque.iter()).chain(r.normal.iter()).chain(r.arm.iter())
                .chain(r.jac.iter()).chain(r.response.iter()).chain(r.angular.iter()).chain(r.spin_response.iter())
                .chain(r.k.iter()).chain([&r.approach_speed,&r.gap]).all(|v|v.is_finite()))
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_active_configure(enabled:bool){active_chart::configure(enabled);}
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_active_multiplier(enabled:bool){active_chart::configure_multiplier(enabled);}
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_active_stats()->serde_json::Value{active_chart::stats()}
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_active_step(&mut self,bodies:&mut[Body],pile_empty:bool,limit:usize)->(usize,Option<f64>){
        active_chart::step(self,bodies,pile_empty,limit)
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_geometry_linear_modes(&mut self,packet:&serde_json::Value,path:&std::path::Path)->bool{
        reliability::geometry_linear_modes(self,packet,path)
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_pgs_chart_hybrid(&mut self,packet:&serde_json::Value,path:&std::path::Path)->bool{
        reliability::pgs_chart_hybrid(self,packet,path)
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_original_pgs_trace(&mut self,packet:&serde_json::Value,path:&std::path::Path){
        reliability::original_pgs_trace(self,packet,path);
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_native_chart(&mut self, packet:&serde_json::Value,comparison:&serde_json::Value) {
        reliability::native_chart(self,packet,comparison,false);
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_native_multiplier_chart(&mut self, packet:&serde_json::Value,comparison:&serde_json::Value) {
        reliability::native_chart(self,packet,comparison,true);
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_root(&mut self, packet: &serde_json::Value, witness: &serde_json::Value) {
        reliability::replay_root(self,packet,witness);
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_warm(enabled: bool) { normal_block::project_warm_config(enabled); }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_warm_enabled() -> bool { normal_block::project_warm_enabled() }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_angular(enabled: bool) { angular_block::configure(enabled); }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_angular_enabled() -> bool { angular_block::enabled() }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_context(step: Option<usize>, label: &str) {
        reliability::set(step,label);
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_dump(&self, stage: &str, bodies: &[Body], pile_rows: usize, residual: Option<f64>) {
        reliability::dump(self,stage,bodies,pile_rows,residual);
    }
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn reliability_block(enabled: bool) -> [usize;2] {
        normal_block::test_config(enabled)
    }
    // Regression-only physical initial conditions. No serialized World/cache input.
    #[cfg(all(test, feature = "python"))]
    pub(crate) fn from_reliability_fixture(
        path: &Path,
        poses: &[Pose],
        brick: &SharedShape,
        initial: &serde_json::Value,
    ) -> Self {
        let mut robot = Self::load(path, poses, brick, false, false, true).expect("reliability fixture: robot loads");
        let q: [f64; 6] = serde_json::from_value(initial["joint_positions_rad"].clone()).unwrap();
        let dq: [f64; 6] = serde_json::from_value(initial["joint_velocities_rad_s"].clone()).unwrap();
        let first: [f64; 7] = serde_json::from_value(initial["arm_poses_m_wxyz"][0].clone()).unwrap();
        robot.q = Q::from(q);
        robot.dq = Q::from(dq);
        robot.base = V::new(first[0], first[1], first[2]) * 1000.
            - robot.model.frames(q)[0].translation.vector;
        robot.target = initial["target"].as_u64().unwrap() as usize;
        robot.origin = poses[robot.target];
        robot.wrist_goal = q[4];
        robot
    }
    pub fn frames(&self) -> [Pose; 6] {
        self.frames_at(self.q.into())
    }
    /// The speed of a link's points at `origin` (mm), and its spin, from the joints' speeds.
    pub(crate) fn link_speed(frames: &[Pose; 6], link: usize, origin: &V) -> [[f64; 6]; 6] {
        let (linear, angular) = jacobians(frames, link, origin * 0.001);
        std::array::from_fn(|i| std::array::from_fn(|j| if i < 3 { linear[(i, j)] * 1000. } else { angular[(i - 3, j)] }))
    }
    /// Contacts between the arm's own links that may touch: links i and j, unit normal from i to j, gap (mm), point (mm)
    /// and sub-shapes. `shapes` stand for the links' own.
    /// Links, normal, gap, point, and the parts that meet with a number that the point keeps from tick to tick.
    pub(crate) fn self_touches(&mut self, frames: &[Pose; 6], shapes: &[SharedShape]) -> Vec<(usize, usize, V, f64, V, [u32; 3])> {
        const MARGIN: f32 = 0.3;
        let mut out = Vec::new();
        let Some(driver) = &mut self.external else { return out };
        driver.self_contacts.clear();
        let boxes: Vec<_> = (0..6).map(|i| shapes[i].compute_aabb(&frames[i].cast()).loosened(MARGIN)).collect();
        for i in 0..6 {
            for j in 0..i {
                if !driver.allowed.iter().any(|a| (a.0, a.1) == (i, j)) || !boxes[i].intersects(&boxes[j]) {
                    continue;
                }
                let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
                crate::guarded::manifolds(&DefaultQueryDispatcher, &frames[i].inv_mul(&frames[j]).cast(), shapes[i].as_ref(), shapes[j].as_ref(), MARGIN, &mut manifolds, &mut None);
                for m in manifolds.iter().filter(|m| driver.allowed.contains(&(i, j, m.subshape1, m.subshape2))) {
                    let local = m.subshape_pos1.unwrap_or_default();
                    let Some(normal) = (frames[i].rotation * (local.rotation * m.local_n1).cast::<f64>()).try_normalize(0.) else { continue };
                    for p in m.points.iter().filter(|p| p.dist <= MARGIN) {
                        if p.dist <= 0.005 {
                            driver.self_contacts.push((i, j, p.dist as f64));
                        }
                        let mut id = [m.subshape1, m.subshape2, p.fid1.0, p.fid2.0].iter().fold(0x811c_9dc5u32, |h, x| (h ^ x).wrapping_mul(0x0100_0193).rotate_left(13));
                        while out.iter().rev().take_while(|o: &&(usize, usize, V, f64, V, [u32; 3])| (o.0, o.1) == (i, j)).any(|o| o.5[2] == id) {
                            id = id.wrapping_add(1);
                        }
                        out.push((i, j, normal, p.dist as f64, (frames[i] * (local * p.local_p1).cast::<f64>()).coords, [m.subshape1, m.subshape2, id]));
                    }
                }
            }
        }
        out
    }
    /// Keep what the real-time step found at the arm for those who ask: link, body, normal and impulse (on the body),
    /// gap and point (mm).
    pub(crate) fn record(&mut self, frames: &[Pose; 6], dt: f64, found: impl Iterator<Item = (usize, usize, V, V, f64, V)>) {
        self.rows.clear();
        self.contacts.clear();
        for (link, body, normal, impulse, gap, point) in found {
            if gap <= 0.005 {
                self.contacts.push((link, body, gap));
            }
            if -gap > self.depth {
                self.depth = -gap;
            }
            if let (5, Some(driver)) = (link, &mut self.external) {
                let factor = BRICK_KG * 1e-6 / dt;
                let j: V = (jacobians(frames, link, point * 0.001).0.column(5) * 1000.).into();
                let along = normal * normal.dot(&impulse);
                driver.balance[4] -= factor * j.dot(&along);
                driver.balance[5] -= factor * j.dot(&(impulse - along));
                driver.balance[7] += factor * 1000. * normal.dot(&impulse);
                driver.balance[8] += factor * 1000. * normal.dot(&impulse) * j.dot(&normal).abs();
            }
            self.rows.push(Row {
                approach_speed: 0., angular: Jacobian::zeros(), spin_response: Jacobian::zeros(), torque: V::zeros(), gap, slot: (link, body, 0, 0),
                arm: V::zeros(), normal, jac: Jacobian::zeros(), response: Jacobian::zeros(), k: M::zeros(), impulse, mu: 0.,
            });
        }
    }
    pub(crate) fn link_shapes(&self) -> &[SharedShape] {
        &self.shapes
    }
    pub(crate) fn link_friction(&self, link: usize) -> f64 {
        self.model.contact_friction(link)
    }
    /// Link frames (mm) at an arbitrary joint vector; pure, no state change.
    pub fn frames_at(&self, q: [f64; 6]) -> [Pose; 6] {
        self.model.frames(q).map(|mut p| {
            p.translation.vector += self.base;
            p
        })
    }
    pub fn limits(&self) -> [[f64; 2]; 6] {
        self.model.limits()
    }
    /// Joint torques (N m) the servos must supply to hold pose `q` at rest: the arm model's dynamics bias at dq = 0
    /// (gravity; the same term non-external mode feeds forward as bias/kp). Pure.
    pub fn gravity_torque(&self, q: [f64; 6]) -> [f64; 6] {
        let frames = self.model.frames(q);
        let (_, bias) = self.model.dynamics(&frames, Q::zeros());
        std::array::from_fn(|i| bias[i])
    }
    /// Position gain of the servo model (N m/rad).
    pub fn servo_kp(&self) -> f64 {
        self.model.kp
    }
    /// Dry friction of every joint, N m.
    pub(crate) fn joint_friction(&self) -> f64 {
        self.model.frictionloss
    }
    /// Static-friction band of the servo model: frictionloss / kp (rad).
    pub fn servo_friction_band(&self) -> f64 {
        self.model.frictionloss / self.model.kp
    }
    #[cfg(feature = "python")]
    pub fn settlement_radii(&self) -> [f64; 6] {
        std::array::from_fn(|i| crate::settlement::collision_radius(&self.shapes[i]))
    }
    #[cfg(feature = "python")]
    pub fn joint_velocities(&self) -> [f64; 6] {
        self.dq.into()
    }
    #[cfg(feature = "python")]
    pub fn link_velocities(&self) -> [[f64; 6]; 6] {
        let frames = self.frames();
        std::array::from_fn(|i| {
            let (jv, jw) = jacobians(&frames, i, frames[i].translation.vector * 0.001);
            let v = jv * self.dq;
            let w = jw * self.dq;
            [v.x, v.y, v.z, w.x, w.y, w.z]
        })
    }
    #[cfg(feature = "python")]
    pub fn current_contacts(
        &self,
        poses: &[Pose],
        table: &SharedShape,
        homogeneous: &SharedShape,
        homogeneous_annuli: &crate::collision::Annuli,
        parts: &[pile::Part],
    ) -> Vec<(usize, usize, f64)> {
        let mut hits = vec![];
        for (i, f) in self.frames().iter().enumerate() {
            let bounds = self.shapes[i].compute_aabb(&f.cast());
            for (b, p) in poses.iter().enumerate() {
                let shape = if b == 0 {
                    table
                } else if parts.is_empty() {
                    homogeneous
                } else {
                    &parts[b - 1].shape
                };
                if !bounds.intersects(&shape.compute_aabb(&p.cast())) {
                    continue;
                }
                let annuli = if b == 0 {
                    &crate::collision::SOLID
                } else if parts.is_empty() {
                    homogeneous_annuli
                } else {
                    &parts[b - 1].annuli
                };
                if let Some((depth, _, _)) = deepest_contact_with_annuli(
                    &self.shapes[i],
                    shape,
                    &crate::collision::SOLID,
                    annuli,
                    &f.inv_mul(p),
                ) {
                    hits.push((i, b, -depth * 0.001));
                }
            }
        }
        hits
    }
    #[cfg(feature = "python")]
    pub fn current_self_contacts(&self) -> Vec<(usize, usize, f64)> {
        let Some(driver) = &self.external else {
            return vec![];
        };
        let frames = self.frames();
        let mut hits = vec![];
        for i in 0..6 {
            for j in 0..i {
                if !self.shapes[i]
                    .compute_aabb(&frames[i].cast())
                    .intersects(&self.shapes[j].compute_aabb(&frames[j].cast()))
                {
                    continue;
                }
                let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
                crate::guarded::manifolds(
                    &DefaultQueryDispatcher,
                    &frames[i].inv_mul(&frames[j]).cast(),
                    self.shapes[i].as_ref(),
                    self.shapes[j].as_ref(),
                    0.,
                    &mut manifolds,
                    &mut None,
                );
                let gap = manifolds
                    .iter()
                    .filter(|m| driver.allowed.contains(&(i, j, m.subshape1, m.subshape2)))
                    .flat_map(|m| &m.points)
                    .map(|p| p.dist)
                    .filter(|d| *d < 0.)
                    .min_by(f32::total_cmp);
                if let Some(gap) = gap {
                    hits.push((i, j, f64::from(gap) * 0.001));
                }
            }
        }
        hits
    }
    pub fn load(
        path: &Path,
        poses: &[Pose],
        brick: &SharedShape,
        original: bool,
        accessible: bool,
        paired: bool,
    ) -> Result<Self, String> {
        let xml = std::fs::read_to_string(path).unwrap();
        let model = Arm::load(&xml);
        model.check_dynamics();
        let doc = roxmltree::Document::parse(&xml).unwrap();
        let assets = path.parent().unwrap().join("assets");
        let shapes: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("joint") && n.attribute("type") == Some("hinge"))
            .map(|joint| {
                let body = joint.parent().unwrap();
                let parts = body
                    .descendants()
                    .filter(|n| {
                        n.has_tag_name("geom")
                            && matches!(
                                n.attribute("class"),
                                Some("collision" | "collision_gripper" | "collision_gripper_mesh")
                            )
                            && n.ancestors().find(|p| {
                                p.has_tag_name("body")
                                    && p.children().any(|j| j.has_tag_name("joint"))
                            }) == Some(body)
                    })
                    .map(|n| geometry(n, &assets))
                    .collect();
                SharedShape::compound(parts)
            })
            .collect();
        let target = 85;
        let origin = poses[target];
        let yaw = origin.rotation.euler_angles().2 + if original { HALF_PI } else { -HALF_PI };
        let mut q = Q::new(
            0.,
            0.4,
            0.,
            HALF_PI - 0.4,
            yaw + 0.048679515,
            if original { 0.09 } else { 0.04 },
        );
        let base = V::new(
            origin.translation.x - 244.,
            origin.translation.y + 0.1778,
            0.,
        ) - (if original { 0. } else { 0.85 }) * V::new(yaw.cos(), yaw.sin(), 0.);
        let seed = q;
        if let Err(e) = Self::ik(&model, &mut q, origin.translation.z + GRIP_HEIGHT + 65.) {
            // The default target only seeds the accessible search, which
            // picks its own reachable target; otherwise it is the target.
            if original || !accessible {
                return Err(e);
            }
            q = seed;
        }
        let mut robot = Self {
            external: None,
            model,
            shapes: shapes.try_into().ok().unwrap(),
            cache: BTreeMap::new(),
            rows: vec![],
            base,
            q,
            dq: Q::zeros(),
            depth: 0.,
            worst: (0, 0, 0, 0.),
            original,
            legacy: original && std::env::args().any(|v| v == "--unprojected"),
            contacts: vec![],
            target,
            origin,
            wrist_goal: q[4],
            paired,
            hold: None,
            slip: 0.,
            inverse: super::dynamics::Mass::zeros(),
        };
        if !original && accessible {
            let mut best = None;
            for (i, p) in poses.iter().enumerate().skip(1) {
                if (p.rotation * V::z()).z < 0.999 {
                    continue;
                }
                for side in [-1., 1.] {
                    let angle = p.rotation.euler_angles().2 + side * HALF_PI;
                    let angle = angle.sin().atan2(angle.cos());
                    if angle.abs() > 2.6 {
                        continue;
                    }
                    robot.origin = *p;
                    robot.q = q;
                    robot.q[4] = angle + 0.048679515;
                    robot.base = V::new(p.translation.x - 244., p.translation.y + 0.1778, 0.)
                        - 0.85 * V::new(angle.cos(), angle.sin(), 0.);
                    // A target with no IK solution (approach or grip
                    // height) is excluded, never planned.
                    if Self::ik(
                        &robot.model,
                        &mut robot.q,
                        p.translation.z + GRIP_HEIGHT + 65.,
                    )
                    .is_err()
                    {
                        continue;
                    }
                    let Ok(score) = robot.clear_approach(poses, brick) else {
                        continue;
                    };
                    if best.is_none_or(|(cost, _, _, _)| score < cost) {
                        best = Some((score, i, robot.q, robot.base));
                    }
                }
            }
            let Some((cost, i, q, base)) = best else {
                return Err("no reachable upright target".into());
            };
            println!("selected {i} cost {cost}");
            robot.target = i;
            robot.origin = poses[i];
            robot.q = q;
            robot.wrist_goal = q[4];
            robot.base = base;
        } else if !original {
            robot.clear_approach(poses, brick)?;
        }
        println!(
            "target {} up {:?}",
            robot.target,
            robot.origin.rotation * V::z()
        );
        Ok(robot)
    }
    #[cfg(test)]
    pub(crate) fn reference_command(&mut self, u: [f64;6]) -> ([f64;6],[f64;6]) {
        let before: [f64;6] = self.dq.into();
        let mut applied = [0.;6];
        for i in 0..6 {
            let goal = self.q[i] + u[i]/self.model.kp;
            let [lo,hi] = self.model.limits[i];
            assert!(goal > lo && goal < hi, "reference command would hit control limit");
            self.external.as_mut().unwrap().goal[i] = goal;
            let actual = (self.model.kp*(goal-self.q[i])-self.model.kv*self.dq[i])
                .clamp(-self.model.torque,self.model.torque);
            let expected = u[i]-self.model.kv*self.dq[i];
            assert!((actual-expected).abs()<1e-12 && expected.abs()<self.model.torque,
                "reference command torque algebra/clamp mismatch");
            applied[i] = actual;
        }
        REFERENCE_EXPECTED_TORQUE.with(|slot| { assert!(slot.borrow().is_none()); *slot.borrow_mut()=Some(Q::from(applied)); });
        (before,applied)
    }
    #[cfg(test)]
    pub(crate) fn reference_state(&self) -> ([f64;6],[f64;6],usize) {
        REFERENCE_EXPECTED_TORQUE.with(|slot|assert!(slot.borrow().is_none(),"actual actuation hook not consumed"));
        for i in 0..6 { let [lo,hi]=self.model.limits[i];
            assert!(self.q[i]>lo+1e-6 && self.q[i]<hi-1e-6,"reference joint limit hit"); }
        assert!(self.rows.is_empty() && self.contacts.is_empty(),"unexpected reference robot contact");
        assert!(self.external.as_ref().unwrap().self_contacts.is_empty(),"reference self contact");
        (self.q.into(), self.dq.into(),self.rows.len())
    }

    #[cfg(any(test, feature = "python"))]
    pub fn driven(
        mut model: Arm,
        base: Pose,
        shapes: [SharedShape; 6],
        initial: [f64; 6],
        allowed: BTreeSet<(usize, usize, u32, u32)>,
    ) -> Self {
        model.links[0] = base * model.links[0];
        let q = Q::from(initial);
        Self {
            model,
            shapes,
            q,
            dq: Q::zeros(),
            base: V::zeros(),
            external: Some(External {
                profile: [0.; 7],
                balance: [0.; 9],
                goal: q,
                allowed,
                self_contacts: vec![],
                smooth_goal: None,
            }),
            cache: BTreeMap::new(),
            rows: vec![],
            depth: 0.,
            worst: (0, 0, 0, 0.),
            original: false,
            legacy: false,
            contacts: vec![],
            target: 0,
            origin: Pose::identity(),
            wrist_goal: q[4],
            paired: false,
            hold: None,
            slip: 0.,
            inverse: super::dynamics::Mass::zeros(),
        }
    }
    /// `solver_step`: the time (s) the rows' impulses act over.
    #[cfg(feature = "python")]
    pub fn jaw_loads(&self, body: usize, solver_step: f64) -> [f64; 2] {
        let mut forces = [0.; 2];
        for row in &self.rows {
            let (link, b, _, _) = row.slot;
            if b == body && (4..6).contains(&link) && row.gap <= 0.1 {
                let force = row.normal.dot(&row.impulse) * BRICK_KG * 0.001 / solver_step;
                if force > 1e-5 {
                    forces[link - 4] += force;
                }
            }
        }
        forces
    }
    fn clear_approach(&mut self, poses: &[Pose], brick: &SharedShape) -> Result<f64, String> {
        let mut q = self.q;
        Self::ik(&self.model, &mut q, self.origin.translation.z + GRIP_HEIGHT)?;
        let frames = self.model.frames(q.into());
        let bounds: Vec<_> = poses
            .iter()
            .map(|p| brick.compute_aabb(&p.cast()))
            .collect();
        let mut best = (f64::INFINITY, self.base);
        for index in -18i32..=18 {
            let shift = index as f64 * 0.5;
            let base = self.base + frames[4].rotation * V::y() * shift;
            let mut cost = shift.abs() * 0.001;
            for i in [4, 5] {
                for h in (0..=48).step_by(2) {
                    let mut f = frames[i];
                    f.translation.vector += base + V::z() * h as f64;
                    let aabb = self.shapes[i].compute_aabb(&f.cast());
                    for (j, p) in poses.iter().enumerate().skip(1) {
                        if !aabb.intersects(&bounds[j]) {
                            continue;
                        }
                        if let Some(c) = rapier3d::parry::query::contact(
                            &f.cast(),
                            self.shapes[i].as_ref(),
                            &p.cast(),
                            brick.as_ref(),
                            0.05,
                        )
                        .unwrap()
                        {
                            cost += (0.05 - c.dist as f64).max(0.);
                        }
                    }
                }
            }
            if cost < best.0 {
                best = (cost, base);
            }
        }
        println!("approach shift {:?} cost {}", best.1 - self.base, best.0);
        self.base = best.1;
        Ok(best.0)
    }
    /// Planar IK for the gripper at height `z`. Returns Err (q left at the
    /// last iterate) when no solution converges, e.g. a target above reach.
    fn ik(model: &Arm, q: &mut Q, z: f64) -> Result<(), String> {
        for _ in 0..12 {
            q[3] = HALF_PI - q[1] - q[2];
            let frames = model.frames((*q).into());
            let p = frames[4].translation.vector;
            let error = rapier3d::na::Vector2::new(244. - p.x, z - p.z);
            if error.norm() < 1e-7 {
                return Ok(());
            }
            let (j, _) = jacobians(&frames, 4, p * 0.001);
            let jac =
                rapier3d::na::Matrix2::from_fn(|r, c| 1000. * (j[(2 * r, 1 + c)] - j[(2 * r, 3)]));
            let Some(inverse) = jac.try_inverse() else {
                return Err(format!("unreachable z {z} q {q:?} (singular)"));
            };
            let delta = inverse * error;
            q[1] += delta[0];
            q[2] += delta[1];
        }
        Err(format!("unreachable z {z} q {q:?}"))
    }
    pub fn prepare(
        &mut self,
        t: f64,
        dt: f64,
        poses: &[Pose],
        bodies: &mut [Body],
        geometry: &pile::Geometry,
    ) {
        let smooth = |x: f64| {
            let u = x.clamp(0., 1.);
            u * u * (3. - 2. * u)
        };
        let height = 65. * (1. - smooth(t / 1.2) + smooth((t - 1.9) / 1.4));
        let mut goal = self.q;
        if let Some(driver) = &mut self.external {
            goal = driver.goal;
            // STS3215 firmware: its P loop tracks an internal target that moves toward the commanded goal at most
            // max_velocity (BAM feetech/actuator.py q_target_smooth; fitted 4.92 rad/s at 12 V). Seeded at q.
            let vmax = self.model.servo_max_target_velocity;
            if vmax > 0. && !crate::env_flag!("LEGOPHYS_NO_SERVO_SLEW") {
                let mut s = driver.smooth_goal.unwrap_or(self.q);
                for i in 0..6 {
                    s[i] += (goal[i] - s[i]).clamp(-vmax * dt, vmax * dt);
                }
                driver.smooth_goal = Some(s);
                goal = s;
            }
        } else {
            // Runtime goal: on no solution keep the previous goal (the
            // selected target was checked reachable at both end heights).
            let previous = goal;
            if Self::ik(
                &self.model,
                &mut goal,
                self.origin.translation.z + GRIP_HEIGHT + height,
            )
            .is_err()
            {
                goal = previous;
            }
            goal[0] = 0.;
            goal[4] = self.wrist_goal;
            goal[5] = 0.04 - 0.035 * smooth((t - 1.25) / 0.55);
            if self.original {
                goal[5] = 0.09 - 0.094 * smooth((t - 1.25) / 0.55);
            }
        }
        let dyn_span = crate::narrow_profile::Span::new(crate::narrow_profile::ARM_PREP_DYNAMICS);
        let mut frames = self.model.frames(self.q.into());
        let frames_mass = self.model.dynamics(&frames, self.dq);
        let (mut mass, bias) = frames_mass;
        let implicit = servo_implicit();
        // LEGOPHYS_SERVO_IMPLICIT=1 (experiment, changes arm numerics): MuJoCo
        // position-actuator semantics. The forcerange clamp applies to the
        // actuator force kp*e - kv_act*dq only; passive joint damping is NOT
        // clamped; damping (always) and kv_act (while unsaturated) are
        // integrated implicitly (implicitfast): M' = M + dt*diag(D_eff).
        let kv_act = if implicit { self.model.kv - self.model.damping } else { self.model.kv };
        let mut saturated = [false; 6];
        let motor = Q::from_fn(|i, _| {
            let [lo, hi] = self.model.limits[i];
            let control = (goal[i]
                + if self.external.is_some() {
                    0.
                } else {
                    bias[i] / self.model.kp
                })
            .clamp(lo, hi);
            // Firmware dead zone: no position torque while |error| <= deadband (Cornier: ~1.5 ticks = 2.3 mrad).
            let mut err = control - self.q[i];
            if err.abs() <= self.model.servo_deadband && !crate::env_flag!("LEGOPHYS_NO_SERVO_DEADBAND") {
                err = 0.;
            }
            let raw = self.model.kp * err - kv_act * self.dq[i];
            let clamped = raw.clamp(-self.model.torque_limit(i), self.model.torque_limit(i));
            saturated[i] = clamped != raw;
            if implicit {
                clamped - self.model.damping * self.dq[i]
            } else {
                clamped
            }
        });
        if implicit {
            for i in 0..6 {
                mass[(i, i)] += dt * (self.model.damping + if saturated[i] { 0. } else { kv_act });
            }
        }
        let inv = mass.try_inverse().unwrap();
        self.inverse = inv;
        #[cfg(test)]
        REFERENCE_EXPECTED_TORQUE.with(|slot| { if let Some(expected)=slot.borrow_mut().take() {
            assert!(self.external.is_some(), "reference requires external mode: no bias feedforward");
            assert!((motor-expected).amax()<1e-12,"actual full six-axis motor differs from frozen open-loop/damping algebra");
        }});
        if let Some(driver) = &mut self.external {
            driver.balance = [self.q[5], self.dq[5], motor[5], bias[5], 0., 0., 0., 0., 0.];
        }
        if crate::impulse_ledger::active() {
            crate::impulse_ledger::actuation(t, dt, self.q.into(), self.dq.into(), motor.into(), bias.into(),
                std::array::from_fn(|r| std::array::from_fn(|c| mass[(r,c)])));
        }
        #[cfg(all(test, feature="python"))]
        self.passive_stage(stage::Event::BeforeActuation,Some(poses),bodies,&(t,dt,&goal,&mass,&bias,&motor));
        // Joint dry friction is passive, outside motor saturation. This stage
        // is qualified only without simultaneous contact/limit constraints.
        let kick_span = crate::narrow_profile::Span::new(crate::narrow_profile::ARM_PREP_KICK);
        // The real-time step takes it into the solve with the contacts instead.
        let passive = if crate::joints_in_solve() { 0. } else { self.model.frictionloss };
        super::dry_friction::kick(&mut self.dq, inv, motor, bias, dt, [passive;6])
            .expect("invalid coupled joint dry-friction step");
        drop(kick_span);
        #[cfg(all(test, feature="python"))]
        self.passive_stage(stage::Event::AfterActuation,Some(poses),bodies,&(t,dt,&goal,&mass,&bias,&motor));
        for f in &mut frames {
            f.translation.vector += self.base;
        }
        drop(dyn_span);
        let relative = frames[4].inv_mul(&poses[self.target]);
        if self.external.is_none() && t >= 1.9 {
            let held = self.hold.get_or_insert(relative);
            self.slip = self
                .slip
                .max(held.inv_mul(&relative).translation.vector.norm());
        }
        self.contacts.clear();
        self.rows.clear();
        if crate::realtime() {
            // The real-time step finds and solves the contacts itself (pile/realtime.rs).
            return;
        }
        let margin = if self.legacy { 0.01 } else { 0.6 };
        let bounds_span = crate::narrow_profile::Span::new(crate::narrow_profile::ARM_PREP_BOUNDS);
        let bounds: Vec<_> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| geometry.shape(i).compute_aabb(&p.cast()).loosened(margin))
            .collect();
        let links: Vec<_> = frames
            .iter()
            .enumerate()
            .map(|(i, f)| self.shapes[i].compute_aabb(&f.cast()))
            .collect();
        self.cache
            .retain(|&(i, b), _| links[i].intersects(&bounds[b]));
        drop(bounds_span);
        for (i, f) in frames.iter().enumerate() {
            for (b, p) in poses.iter().enumerate() {
                if !links[i].intersects(&bounds[b]) {
                    continue;
                }
                let pair = self.cache.entry((i, b)).or_default();
                pair.start = f.inv_mul(p);
                pair.gap = f64::from(margin);
                let manifold_span = crate::narrow_profile::Span::new(crate::narrow_profile::ARM_PREP_MANIFOLDS);
                let arm_face_clip = !self.legacy && !crate::env_flag!("LEGOPHYS_NO_ARM_FACE_CLIP");
                let old_manifolds = if arm_face_clip { pair.manifolds.clone() } else { Vec::new() };
                crate::guarded::manifolds(
                    &crate::hull_support::Dispatcher,
                    &f.inv_mul(p).cast(),
                    self.shapes[i].as_ref(),
                    geometry.shape(b).as_ref(),
                    margin,
                    &mut pair.manifolds,
                    &mut pair.workspace,
                );
                // parry 0.17 pfm_pfm (3D) always appends GJK's closest point
                // (UNKNOWN features) after the clipped feature contacts, with
                // no duplicate check: on a vertex-face contact it is the same
                // point twice (push_pile_v4_0001: jaw link 4 vs 3010, two
                // bit-identical rows; PGS split the load and launched the brick
                // at 0.66 m/s). Drop exactly that duplicate at the producer.
                if crate::env_flag!("LEGOPHYS_DIAG_DUMP_GJK_DUP") {
                    use rapier3d::parry::shape::PackedFeatureId;
                    for m in pair.manifolds.iter() {
                        let dup = m.points.iter().any(|p| p.fid1 == PackedFeatureId::UNKNOWN && m.points.iter().any(|q| q.fid1 != PackedFeatureId::UNKNOWN && q.local_p1 == p.local_p1 && q.local_p2 == p.local_p2));
                        if dup {
                            let leaf = |s: &dyn rapier3d::parry::shape::Shape, k: u32| s.as_compound().map(|c| (c.shapes()[k as usize].0, c.shapes()[k as usize].1.clone()));
                            if let (Some((p1, l1)), Some((p2, l2))) = (leaf(self.shapes[i].as_ref(), m.subshape1), leaf(geometry.shape(b).as_ref(), m.subshape2)) {
                                let rel = p1.inverse() * f.inv_mul(p).cast::<f32>() * p2;
                                eprintln!("GJKDUP {}", serde_json::json!({
                                    "hull": l1.as_convex_polyhedron().map(|h| h.points().iter().map(|v| [v.x, v.y, v.z]).collect::<Vec<_>>()),
                                    "cuboid": l2.as_cuboid().map(|c| [c.half_extents.x, c.half_extents.y, c.half_extents.z]),
                                    "rel_t": [rel.translation.x, rel.translation.y, rel.translation.z],
                                    "rel_q": [rel.rotation.w, rel.rotation.i, rel.rotation.j, rel.rotation.k],
                                    "n1": [m.local_n1.x, m.local_n1.y, m.local_n1.z],
                                }));
                            }
                        }
                    }
                }
                if !crate::env_flag!("LEGOPHYS_NO_GJK_DUPLICATE_DROP") {
                    crate::pile::drop_gjk_duplicates(&mut pair.manifolds);
                }
                if !self.legacy {
                    refresh_deep_pair(
                        &self.shapes[i],
                        geometry.shape(b),
                        &pair.start.cast(),
                        &mut pair.manifolds,
                        &mut pair.workspace,
                    );
                    crate::tube::repair_invalid(&self.shapes[i], geometry.shape(b), &pair.start.cast(), &mut pair.manifolds);
                }
                crate::tube::refine(
                    &self.shapes[i],
                    geometry.shape(b),
                    &crate::collision::SOLID,
                    geometry.annuli(b),
                    &pair.start.cast(),
                    margin,
                    &mut pair.manifolds,
                );
                if arm_face_clip {
                    // Real jaw hulls touch parts face-on-face. parry keeps a 4-vertex sliver of a hull face (or
                    // one EPA witness when the faces interpenetrate), so the jaw manifold alternated between a
                    // 4-point patch at +1..5 um and ONE row held at the 5 um slop; each switch moved the load and
                    // the gripped part crept 2.7 mm in 3.5 s (pile_pick_top_ramped, 1419 switches; MJCF ball pads:
                    // 0). Same producer pass as catalog pile pairs (pile.rs): exact SAT face normal (FN2), then the
                    // full-face clipped patch with warm starts carried by position. Off: LEGOPHYS_NO_ARM_FACE_CLIP.
                    let rel: Isometry3<f32> = pair.start.cast();
                    crate::face_normal::correct_poly(self.shapes[i].as_ref(), geometry.shape(b).as_ref(), &rel, margin, &mut pair.manifolds);
                    crate::face_clip::refine(self.shapes[i].as_ref(), geometry.shape(b).as_ref(), &rel, margin, &mut pair.manifolds, &old_manifolds);
                }
                if crate::arm::seam::enabled() {
                    crate::arm::seam::fix(self.shapes[i].as_ref(), geometry.shape(b).as_ref(), &pair.start.cast(), &mut pair.manifolds);
                }
                drop(manifold_span);
                for (mi, m) in pair.manifolds.iter_mut().enumerate() {
                    let local = m.subshape_pos1.unwrap_or_default();
                    if i >= 4 && crate::env_flag!("LEGOPHYS_DIAG_ARM_MANIFOLD_LOG") && !m.points.is_empty() {
                        let kind = |s: &dyn rapier3d::parry::shape::Shape, k: u32| {
                            let l = s.as_compound().map(|c| c.shapes()[k as usize].1.as_ref()).unwrap_or(s);
                            format!("{:?}", l.shape_type())
                        };
                        eprintln!(
                            "ARM_MANIFOLD t {:.4} link {} sub {} {} vs body {} sub {} {} n1 {:?} pts {:?}",
                            t, i, m.subshape1, kind(self.shapes[i].as_ref(), m.subshape1), b, m.subshape2,
                            kind(geometry.shape(b).as_ref(), m.subshape2), m.local_n1.as_slice(),
                            m.points.iter().map(|p| (p.dist, p.local_p1.coords.as_slice().to_vec())).collect::<Vec<_>>()
                        );
                    }
                    // A degenerate (zero) manifold normal from GJK at exact
                    // touching must never become a NaN row; drop it cold.
                    let Some(normal) =
                        (f.rotation * (local.rotation * m.local_n1).cast::<f64>()).try_normalize(0.)
                    else {
                        for pt in m.points.iter_mut() {
                            pt.data = V::zeros();
                        }
                        continue;
                    };
                    for (pi, pt) in m.points.iter_mut().enumerate() {
                        pair.gap = pair.gap.min(f64::from(pt.dist));
                        let speculative = pt.dist > 0.005;
                        // 0.6.12 unified band law (LEGOPHYS_ARM_SPECULATIVE_CLIFF=1 restores
                        // the old cut): every row within the prediction obeys the same law,
                        // a positive gap may close (approach = gap/dt) but never pull, the
                        // friction/torsion caps are the row's own load, and warm impulses are
                        // kept. The old 5 um cut zeroed warm impulse + friction of a LOADED
                        // jaw row whose frozen gap crept past 5 um (3001 step lift at 2.2 N:
                        // both jaw loads 2.2 N -> 0.008 N in one tick, brick dropped).
                        let unified = !self.legacy && !arm_speculative_cliff() && !(unified_part() & 16 != 0 && b == 0);
                        if speculative && !unified {
                            #[cfg(test)]
                            let retained = if normal_block::project_warm_enabled() {
                                normal_block::projected_warm(normal,pt.data)
                            } else { V::zeros() };
                            #[cfg(not(test))]
                            let retained = V::zeros();
                            pt.data = retained;
                            if self.legacy {
                                continue;
                            }
                        } else if !speculative {
                            self.contacts.push((i, b, pt.dist as f64));
                        }
                        if speculative && unified && unified_part() & 1 != 0 {
                            pt.data = V::zeros();
                        }
                        if -f64::from(pt.dist) > self.depth {
                            self.depth = -f64::from(pt.dist);
                            self.worst = (i, b, m.subshape1, t);
                        }
                        let point = f * (local * pt.local_p1).cast::<f64>();
                        let arm = point - p * geometry.center(b);
                        let (linear, angular) = jacobians(&frames, i, point.coords * 0.001);
                        let jac = linear * 1000.;
                        let approach_speed = if unified && !(unified_part() & 8 != 0 && !speculative) {
                            f64::from(pt.dist).max(0.) / dt
                        } else if speculative {
                            f64::from(pt.dist) / dt
                        } else {
                            0.
                        };
                        if speculative
                            && normal.dot(&(jac * self.dq - bodies[b].speed(arm))) + 5.
                                < approach_speed
                        {
                            // Separating faster than the gap can close: no row this tick.
                            pt.data = V::zeros();
                            continue;
                        }
                        let response = jac * inv * (BRICK_KG * 1e-6);
                        let k = bodies[b].response(arm) + jac * response.transpose();
                        self.rows.push(Row {
                            approach_speed,
                            angular,
                            spin_response: angular * inv * (BRICK_KG * 1e-6),
                            torque: V::zeros(),
                            gap: f64::from(pt.dist),
                            slot: (i, b, mi, pi),
                            normal,
                            arm,
                            jac,
                            response,
                            k,
                            impulse: pt.data,
                            mu: self.model.contact_friction(i),
                        });
                        if crate::impulse_ledger::active() {
                            crate::impulse_ledger::arm_template(self.rows.len()-1, crate::impulse_ledger::ArmTemplate {
                                producer: "arm_body_native_solver",
                                a: crate::impulse_ledger::Endpoint::arm(i, Some(m.subshape1), self.shapes[i].as_compound().is_some()),
                                b: crate::impulse_ledger::Endpoint::body(b, Some(m.subshape2), geometry.shape(b).as_compound().is_some()),
                                point_mm: point.coords, arms_mm: [point.coords-f.translation.vector, arm],
                                normal, gap_mm: f64::from(pt.dist), speculative,
                            });
                        }
                        self.dq -= response.transpose() * pt.data;
                        bodies[b].apply(arm, pt.data);
                    }
                }
            }
        }
        if let Some(driver) = &mut self.external {
            driver.self_contacts.clear();
            for i in 0..6 {
                for j in 0..i {
                    if !links[i].intersects(&links[j]) {
                        continue;
                    }
                    let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
                    crate::guarded::manifolds(
                        &DefaultQueryDispatcher,
                        &frames[i].inv_mul(&frames[j]).cast(),
                        self.shapes[i].as_ref(),
                        self.shapes[j].as_ref(),
                        0.01,
                        &mut manifolds,
                        &mut None,
                    );
                    for m in manifolds {
                        if !driver.allowed.contains(&(i, j, m.subshape1, m.subshape2)) {
                            continue;
                        }
                        let local = m.subshape_pos1.unwrap_or_default();
                        let Some(normal) = (frames[i].rotation
                            * (local.rotation * m.local_n1).cast::<f64>())
                        .try_normalize(0.) else {
                            continue;
                        };
                        for p in m.points {
                            if p.dist > 0.005 {
                                continue;
                            }
                            let point =
                                (frames[i] * (local * p.local_p1).cast::<f64>()).coords * 0.001;
                            let (vi, wi) = jacobians(&frames, i, point);
                            let (vj, wj) = jacobians(&frames, j, point);
                            let jac = (vi - vj) * 1000.;
                            let response = jac * inv * (BRICK_KG * 1e-6);
                            let k = jac * response.transpose();
                            driver.self_contacts.push((i, j, p.dist as f64));
                            if normal.dot(&(k * normal)) <= 1e-14 {
                                continue;
                            }
                            // The relative link Jacobian already accounts for both
                            // sides; the static endpoint contributes zero velocity.
                            self.rows.push(Row {
                                slot: (6 + i, 0, 0, 0),
                                arm: V::zeros(),
                                normal,
                                jac,
                                response,
                                k,
                                angular: wi - wj,
                                spin_response: Jacobian::zeros(),
                                torque: V::zeros(),
                                approach_speed: 0.,
                                gap: f64::from(p.dist),
                                impulse: V::zeros(),
                                mu: 1.,
                            });
                            if crate::impulse_ledger::active() {
                                let point_mm = (frames[i]*(local*p.local_p1).cast::<f64>()).coords;
                                crate::impulse_ledger::arm_template(self.rows.len()-1, crate::impulse_ledger::ArmTemplate {
                                    producer: "arm_self_native_solver",
                                    a: crate::impulse_ledger::Endpoint::arm(i, Some(m.subshape1), self.shapes[i].as_compound().is_some()),
                                    b: crate::impulse_ledger::Endpoint::arm(j, Some(m.subshape2), self.shapes[j].as_compound().is_some()),
                                    point_mm, arms_mm: [point_mm-frames[i].translation.vector, point_mm-frames[j].translation.vector],
                                    normal, gap_mm: f64::from(p.dist), speculative: false,
                                });
                            }
                        }
                    }
                }
            }
        }
        #[cfg(all(test, feature="python"))]
        self.passive_stage(stage::Event::AfterWarm,Some(poses),bodies,&(t,dt));
    }
    pub(crate) fn audit(&self, step: usize, stage: &str) {
        for (&(i, b), pair) in &self.cache {
            if b == self.target && i >= 4 {
                pile::audit_pair(stage, step, i, b, &pair.manifolds);
            }
        }
    }
    /// Boxes around the links that they do not leave within `dt`, `margin` (mm) wider than their present speeds say.
    pub fn reach(&self, margin: f64, dt: f64) -> [rapier3d::parry::bounding_volume::Aabb; 6] {
        const LENGTH: f64 = 600.; // No point of the arm is farther (mm) from any of its joints.
        let frames = self.frames();
        let travel = self.dq.iter().map(|w| w.abs()).sum::<f64>() * LENGTH * dt;
        std::array::from_fn(|i| self.shapes[i].compute_aabb(&frames[i].cast()).loosened((margin + travel) as f32))
    }
    pub fn mark_dynamic_contacts(&self, touched: &mut [bool]) {
        for row in &self.rows {
            if row.slot.1 != 0 {
                touched[row.slot.1] = true;
            }
        }
    }
    pub(crate) fn audit_slip(&self, step: usize, bodies: &[Body], residual: f64) {
        for row in &self.rows {
            let (link, b, _, _) = row.slot;
            if b != self.target || row.approach_speed > 0. {
                continue;
            }
            let n = row.normal;
            let load = n.dot(&row.impulse);
            if load < 1e-6 {
                continue;
            }
            let relative = bodies[b].speed(row.arm) - row.jac * self.dq;
            let spin = bodies[b].spin - row.angular * self.dq;
            let tangent = |x: V| (x - n * x.dot(&n)).norm();
            println!(
                "sliding {step} {link} {residual} {load} {} {} {} {} {} {}",
                tangent(row.impulse) / load,
                tangent(relative),
                relative.dot(&n),
                tangent(row.torque) / (row_sweep::roll_mm() * load),
                row.torque.dot(&n).abs() / (5. * load),
                spin.norm()
            );
        }
    }
    /// Impulse and torque of every row, in order.
    /// For the direct solver: the joints' speeds, their inverse mass (per impulse in the solver's unit), and the rows.
    pub fn direct(&self) -> (Q, super::dynamics::Mass, Vec<Touch>) {
        let rows = self.rows.iter().map(|r| Touch {
            link: r.slot.0,
            gap: r.gap,
            body: r.slot.1,
            turns: (!self.legacy && r.slot.0 >= 4 && r.slot.1 != 0).then(row_sweep::roll_mm),
            arm: r.arm,
            normal: r.normal,
            approach: r.approach_speed,
            mu: r.mu,
            jac: r.jac,
            angular: r.angular,
            impulse: r.impulse,
            torque: r.torque,
        });
        (self.dq, self.inverse * (BRICK_KG * 1e-6), rows.collect())
    }
    /// Take its answer.
    pub fn take_direct(&mut self, dq: Q, impulses: impl Iterator<Item = (V, V)>) {
        self.dq = dq;
        for (r, (impulse, torque)) in self.rows.iter_mut().zip(impulses) {
            r.impulse = impulse;
            r.torque = torque;
        }
    }
    pub fn impulses(&self, out: &mut Vec<V>) {
        out.clear();
        out.extend(self.rows.iter().flat_map(|r| [r.impulse, r.torque]));
    }
    /// Add to them (same order) and to the speeds they cause. The laws are not applied: a sweep must follow.
    pub fn nudge(&mut self, by: &[V], bodies: &mut [Body]) {
        for (r, by) in self.rows.iter_mut().zip(by.chunks_exact(2)) {
            let b = &mut bodies[r.slot.1];
            if by[0] != V::zeros() {
                b.apply(r.arm, by[0]);
                self.dq -= r.response.transpose() * by[0];
                r.impulse += by[0];
            }
            if by[1] != V::zeros() {
                b.spin += b.inverse_inertia * by[1];
                self.dq -= r.spin_response.transpose() * by[1];
                r.torque += by[1];
            }
        }
    }
    pub fn sweep(&mut self, bodies: &mut [Body]) -> f64 {
        #[cfg(all(test, feature="python"))]
        self.passive_stage(stage::Event::ArmSweepBegin,None,bodies,&());
        let _s = crate::narrow_profile::Span::new(crate::narrow_profile::ARM_SWEEP);
        let residual=row_sweep::sweep(&mut self.rows,&mut self.dq,bodies,self.paired,self.legacy);
        #[cfg(all(test, feature="python"))]
        self.passive_stage(stage::Event::ArmSweepEnd{max_update_squared:residual},None,bodies,&());
        residual
    }
    // Check the new geometry, not just linearized constraints from the old
    // manifolds: different faces can become active during a single step.
    pub fn project_updated_geometry(
        &mut self,
        poses: &mut [Pose],
        bodies: &mut [Body],
        changed: &mut [bool],
        geometry: &pile::Geometry,
    ) {
        if self.cache.is_empty() {
            return;
        }
        for pass in 0..8 {
            let frames = self.frames();
            let mut deepest = 0.03;
            let mut row = None;
            for (&(i, b), pair) in &self.cache {
                let shape = geometry.shape(b);
                let local = frames[i].inv_mul(&poses[b]);
                // The distance can decrease by at most the swept distance of
                // the furthest vertex in the link's local frame.
                let delta = pair.start.inv_mul(&local);
                let aabb = shape.compute_local_aabb();
                let radius = f64::from(aabb.mins.coords.abs().sup(&aabb.maxs.coords.abs()).norm());
                if delta.translation.vector.norm() + radius * delta.rotation.angle()
                    < pair.gap + deepest - 0.001
                {
                    continue;
                }
                if let Some((depth, axis, position)) = deepest_contact_with_annuli(
                    &self.shapes[i],
                    shape,
                    &crate::collision::SOLID,
                    geometry.annuli(b),
                    &local,
                ) {
                    if depth > deepest {
                        deepest = depth;
                        let point = frames[i] * position;
                        let normal = frames[i].rotation * axis;
                        let j = jacobians(&frames, i, point.coords * 0.001).0 * 1000.;
                        row = Some((
                            j.transpose() * normal,
                            b,
                            point - poses[b] * geometry.center(b),
                            normal,
                            i,
                            point.coords,
                        ));
                    }
                }
            }
            let Some((n, b, arm, normal, link, point)) = row else {
                break;
            };
            let direction = self
                .model
                .dynamics(&frames, self.dq)
                .0
                .try_inverse()
                .unwrap()
                * n;
            let scale = n.dot(&direction);
            if scale < 1e-12 {
                break;
            }
            // If an arm-only projection cannot clear a wedged part, distribute
            // the correction over both sides and revisit its support contacts.
            // Momentum-conserving (coupled_geometric, default): always split
            // over both sides for a dynamic body; the arm-only first passes are
            // the old law (LEGOPHYS_NO_ARM_COUPLED_GEOMETRIC=1).
            let coupled = (pass >= 4 || coupled_geometric()) && b != 0;
            let body_response = normal.dot(&(bodies[b].response(arm) * normal));
            let arm_response = scale * BRICK_KG * 1e-6;
            let fraction = if coupled {
                arm_response / (body_response + arm_response)
            } else {
                1.
            };
            let overlap = deepest - 0.005;
            let closing = (n.dot(&self.dq) - normal.dot(&bodies[b].speed(arm))).max(0.);
            let before_q = self.q;
            let before_dq = self.dq;
            #[cfg(all(test, feature="python"))]
            self.passive_stage(stage::Event::ArmRepairBegin,Some(poses),bodies,&(pass,b,&normal,&point,deepest,overlap,closing,coupled,&direction,scale,fraction));
            self.q -= direction * (fraction * overlap / scale);
            self.dq -= direction * (fraction * closing / scale);
            if crate::impulse_ledger::active() {
                crate::impulse_ledger::joint_change("arm_postintegration_geometric_stabilization",
                    Some(crate::impulse_ledger::Endpoint::arm(link, None, self.shapes[link].as_compound().is_some())),
                    Some(crate::impulse_ledger::Endpoint::body(b, None, geometry.shape(b).as_compound().is_some())),
                    None, (self.q-before_q).into(), (self.dq-before_dq).into(), coupled);
            }
            if coupled {
                let shift = normal * (overlap / (body_response + arm_response));
                let center = geometry.center(b);
                let com = poses[b] * center + shift * bodies[b].inverse_mass;
                poses[b].rotation =
                    UnitQuaternion::from_scaled_axis(bodies[b].inverse_inertia * arm.cross(&shift))
                        * poses[b].rotation;
                poses[b].translation.vector = com.coords - poses[b].rotation * center.coords;
                bodies[b].apply(arm, normal * (closing / (body_response + arm_response)));
                if crate::impulse_ledger::active() {
                    let mut body = crate::impulse_ledger::Endpoint::body(b, None, geometry.shape(b).as_compound().is_some());
                    body.moment_reference = "com_at_constraint_evaluation_before_geometric_correction";
                    crate::impulse_ledger::pose("arm_coupled_body_geometric_correction",
                        crate::impulse_ledger::Endpoint::body(b, None, false),
                        shift*bodies[b].inverse_mass, bodies[b].inverse_inertia*arm.cross(&shift));
                    crate::impulse_ledger::pair("arm_coupled_body_velocity_repair", "velocity_repair",
                        crate::impulse_ledger::Endpoint::arm(link, None, self.shapes[link].as_compound().is_some()),
                        body, point, [point-frames[link].translation.vector, arm], normal, -deepest, false,
                        normal*(closing/(body_response+arm_response)), V::zeros());
                }
                changed[b] = true;
            }
            for i in 0..6 {
                let [lo, hi] = self.model.limits[i];
                let before = self.q[i];
                self.q[i] = self.q[i].clamp(lo, hi);
                if crate::impulse_ledger::active() && self.q[i] != before {
                    let mut delta = [0.;6];
                    delta[i] = self.q[i]-before;
                    crate::impulse_ledger::joint_change("arm_postprojection_joint_limit_position_clamp",
                        None, None, Some(i), delta, [0.;6], false);
                }
            }
            #[cfg(all(test, feature="python"))]
            self.passive_stage(stage::Event::ArmRepairEnd,Some(poses),bodies,&(pass,b,&before_q,&before_dq));
        }
    }
    pub fn integrate(&mut self, dt: f64, bodies: &mut [Body], corrections: &[V], project: bool) {
        // Solve the linearized end-of-step nonpenetration inequalities
        // against the pile's predicted positions, in the arm inertia metric.
        let mut shift = Q::zeros();
        if project {
            for _ in 0..24 {
                let mut violation = 0f64;
                // No post-solve velocity stage (coordinator, s63): the former arm-only projection and its
                // momentum-conserving replacement (488e89b) corrected velocities outside the contact solve
                // (F4 class) and pumped the saturated jaw squeeze. Touching opposing jaw rows are solved
                // exactly in the sweep instead (row_sweep: 2x2 normal block). Only the position projection remains.
                for (row_index, row) in self.rows.iter().enumerate() {
                    let b = row.slot.1;
                    let direction = row.response.transpose() * row.normal;
                    let effective = row.normal.dot(&(row.jac * direction));
                    if effective <= 1e-14 {
                        continue;
                    }
                    let predicted = (bodies[b].speed(row.arm) - row.jac * self.dq) * dt
                        + if b == 0 { V::zeros() } else { corrections[b] };
                    let excess = -row.gap - 0.005 - row.normal.dot(&(predicted - row.jac * shift));
                    if excess <= 1e-6 {
                        continue;
                    }
                    #[cfg(all(test, feature="python"))]
                    let passive_before_shift=stage::capture(||shift);
                    shift -= direction * (excess / effective);
                    if crate::env_flag!("LEGOPHYS_DIAG_ARM_SHIFT") && (direction * (excess / effective)).amax() > 0.05 {
                        eprintln!("ARM_SHIFT row {row_index} slot {:?} gap {:.4} excess {:.4} effective {:.3e} normal {:?} \
                                   |dir| {:.3e} step {:?}", row.slot, row.gap, excess, effective, row.normal.as_slice(),
                                  direction.norm(), (direction * (excess / effective)).as_slice());
                    }
                    #[cfg(all(test, feature="python"))]
                    stage::record(stage::Event::LinearPosition,||(&passive_before_shift,&shift,row_index,excess,effective,&direction));
                    violation = violation.max(excess);
                }
                if violation < 1e-5 {
                    break;
                }
            }
        }
        for (row_index, r) in self.rows.iter().enumerate() {
            if crate::impulse_ledger::active() {
                crate::impulse_ledger::arm_final(row_index, r.impulse, r.torque);
            }
            let (i, b, m, p) = r.slot;
            if let Some(driver) = &mut self.external {
                if i == 5 {
                    let factor = BRICK_KG * 1e-6 / dt;
                    let j = r.jac.column(5);
                    let normal = r.normal * r.normal.dot(&r.impulse);
                    driver.balance[4] -= factor * j.dot(&normal);
                    driver.balance[5] -= factor * j.dot(&(r.impulse - normal));
                    driver.balance[6] -= factor * r.angular.column(5).dot(&r.torque);
                    driver.balance[7] += factor * 1000. * r.impulse.dot(&r.normal);
                    driver.balance[8] +=
                        factor * 1000. * r.impulse.dot(&r.normal) * j.dot(&r.normal).abs();
                }
            }
            if i >= 6 {
                continue;
            }
            self.cache.get_mut(&(i, b)).unwrap().manifolds[m].points[p].data = r.impulse;
        }
        if crate::impulse_ledger::active() {
            crate::impulse_ledger::arm_finish_pass(self.rows.len());
        }
        for i in 0..6 {
            let [lo, hi] = self.model.limits[i];
            let before_q = self.q[i];
            let before_dq = self.dq[i];
            let next = super::dynamics::coordinate_drift(self.q[i], self.dq[i], dt, shift[i]);
            self.q[i] = next.clamp(lo, hi);
            if next != self.q[i] {
                self.dq[i] = 0.;
            }
            #[cfg(all(test, feature="python"))]
            stage::record(stage::Event::JointIntegrate{joint:i},||(i,before_q,before_dq,self.q[i],self.dq[i],next,shift[i],lo,hi,dt));
            if crate::impulse_ledger::active() {
                let delta_q = self.q[i]-(before_q+dt*before_dq);
                let delta_dq = self.dq[i]-before_dq;
                if delta_q != 0. || delta_dq != 0. {
                    let mut q = [0.;6];
                    let mut dq = [0.;6];
                    q[i] = delta_q;
                    dq[i] = delta_dq;
                    crate::impulse_ledger::joint_change("arm_joint_position_correction_or_limit",
                        None, None, Some(i), q, dq, false);
                }
            }
        }
    }
}
