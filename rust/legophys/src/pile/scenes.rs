//! Small scenes with a known answer, taken through the step: slopes at the friction angle, tipping over an edge, a drop,
//! a wall, rolling.
use super::*;
use crate::collision::{Annuli, SOLID};

const DT: f64 = 0.002;

/// One piece above a table whose top is at height 0.
struct Scene {
    table: SharedShape,
    static_friction: Vec<f64>,
    parts: Vec<Part>,
    poses: Vec<Isometry3<f64>>,
    bodies: Vec<Body>,
    memory: realtime::Memory,
    gravity: V,
    ticks: usize,
}

impl Scene {
    fn new(shape: SharedShape, annuli: Annuli, friction: f64, rolling_resistance: f64, at: [f64; 3], slope: f64) -> Self {
        let mass = shape.mass_properties(1.);
        let inverse_inertia = (mass.reconstruct_inverse_inertia_matrix() * mass.mass()).cast::<f64>();
        let still = |inverse_mass, inverse_inertia| Body { velocity: V::zeros(), spin: V::zeros(), inverse_mass, inverse_inertia };
        Scene {
            table: SharedShape::cuboid(2000., 2000., 10.),
            static_friction: vec![],
            parts: vec![Part { shape, annuli, center: mass.local_com.cast(), inverse_inertia, friction, rolling_resistance, narrow_geometry: Default::default() }],
            poses: vec![Isometry3::translation(0., 0., -10.), Isometry3::translation(at[0], at[1], at[2])],
            bodies: vec![still(0., M::zeros()), still(1., inverse_inertia)],
            memory: Default::default(),
            gravity: down(slope),
            ticks: 0,
        }
    }

    fn geometry(&self) -> Geometry<'_> {
        Geometry {
            table: &self.table,
            shape: &self.parts[0].shape,
            annuli: &SOLID,
            center: rapier3d::na::Point3::origin(),
            inertia: M::zeros(),
            parts: &self.parts,
            static_friction: &self.static_friction,
            table_annuli: &SOLID,
            static_parts: None,
        }
    }

    fn step(&mut self) {
        let (mut poses, mut bodies, mut memory) = (std::mem::take(&mut self.poses), std::mem::take(&mut self.bodies), std::mem::take(&mut self.memory));
        realtime::tick(&self.geometry(), &mut poses, &mut bodies, &mut memory, DT, self.gravity, None, self.ticks as f64 * DT);
        (self.poses, self.bodies, self.memory) = (poses, bodies, memory);
        self.ticks += 1;
    }

    fn after(mut self, ticks: usize) -> Self {
        (0..ticks).for_each(|_| self.step());
        self
    }

    fn at(&self) -> V {
        self.poses[1].translation.vector
    }

    /// Per unit of mass, mm^2/s^2.
    fn energy(&self) -> f64 {
        let b = &self.bodies[1];
        0.5 * (b.velocity.norm_squared() + b.spin.dot(&(b.inverse_inertia.try_inverse().unwrap() * b.spin))) - self.gravity.dot(&self.at())
    }
}

/// Gravity as on a table tilted by `slope` (radians), downhill along x.
fn down(slope: f64) -> V {
    9810. * V::new(slope.sin(), 0., -slope.cos())
}

fn block(at: [f64; 3], slope: f64) -> Scene {
    Scene::new(SharedShape::cuboid(16., 8., 5.), Annuli::new(), 1., 0., at, slope)
}

#[test]
fn a_block_stays_below_the_friction_angle_and_slides_above() {
    let stuck = block([0., 0., 5.], 40f64.to_radians()).after(200).at().x;
    let sliding = block([0., 0., 5.], 50f64.to_radians()).after(200).at().x;
    assert!(stuck.abs() < 0.01, "stuck {stuck}");
    // Friction 1: g (sin - cos) downhill.
    let free = 0.5 * 9810. * (50f64.to_radians().sin() - 50f64.to_radians().cos()) * (200. * DT).powi(2);
    assert!((sliding / free - 1.).abs() < 0.05, "slid {sliding}, should be {free}");
    // What has stood holds on to nothing: tilted further it slides like the other. (Before it sleeps, after 100 ticks: in a
    // world gravity never turns, so nothing looks for that.)
    let mut scene = block([0., 0., 5.], 40f64.to_radians()).after(90);
    let stood = scene.at().x;
    scene.gravity = down(50f64.to_radians());
    let released = scene.after(200).at().x;
    assert!(stood.abs() < 0.01 && (released / free - 1.).abs() < 0.05, "stood {stood}, then slid {released}, should be {free}");
}

#[test]
fn a_block_tips_over_the_edge_only_when_its_middle_is_past_it() {
    let turned = |x: f64| {
        let mut scene = block([x, 0., 5.], 0.);
        scene.table = SharedShape::cuboid(100., 100., 10.);
        scene.after(40).poses[1].rotation.angle()
    };
    let (inside, outside) = (turned(96.), turned(104.));
    assert!(inside < 0.01 && outside > 0.5, "inside {inside}, outside {outside}");
}

#[test]
fn a_dropped_block_gains_no_energy_and_comes_to_rest() {
    let mut scene = block([0., 0., 50.], 0.);
    let start = scene.energy();
    let mut most = start;
    for _ in 0..500 {
        scene.step();
        most = most.max(scene.energy());
    }
    assert!(most <= start * (1. + 1e-9), "energy {most} of {start}");
    assert!((scene.at().z - 5.).abs() < 0.01, "rests at {}", scene.at().z);
}

#[test]
fn a_block_on_a_steep_slope_rests_against_a_wall() {
    let slope = 60f64.to_radians();
    let start = || Scene::new(SharedShape::cuboid(8., 8., 5.), Annuli::new(), 1., 0., [0., 0., 5.], slope);
    assert!(start().after(1500).at().x > 100., "without the wall it slides");
    let mut scene = start();
    let wall = Isometry3::translation(8. + 2. + 0.001, 0., 10.);
    scene.table = SharedShape::compound(vec![
        (Isometry3::identity(), SharedShape::cuboid(1000., 1000., 10.)),
        (scene.poses[0].inv_mul(&wall).cast(), SharedShape::cuboid(2., 20., 10.)),
    ]);
    scene.static_friction = vec![1.];
    let scene = scene.after(500);
    let early = scene.at().x;
    let late = scene.after(1000).at().x;
    assert!(late > -0.05 && late < 0.011, "rests at {late}");
    assert!((late - early).abs() < 1e-3, "crept {}", late - early);
}

#[test]
fn what_starts_inside_the_table_is_taken_out_without_gaining_speed() {
    let scene = block([3., 0., 3.], 0.);
    let (mut poses, mut bodies) = (scene.poses.clone(), block([0.; 3], 0.).bodies);
    bodies[1].velocity = V::new(7., 0., 0.);
    let found = realtime::part_overlaps(&scene.geometry(), &mut poses, &mut bodies, DT, 0.1);
    assert!(found.len() == 1 && found[0].0 == 0 && found[0].1 == 1 && (found[0].2 - 2.).abs() < 1e-3, "{found:?}");
    let at = poses[1].translation.vector;
    assert!(at.z > 4.9 && at.z < 5.01 && (at.x - 3.).abs() < 1e-3, "{at:?}");
    assert!(bodies[1].velocity == V::new(7., 0., 0.) && bodies[1].spin == V::zeros());
}

#[test]
fn rolling_resistance_stops_rolling_but_not_on_slopes() {
    let (r, resistance) = (7.6f64, 0.01);
    let roller = |annuli: Annuli, resistance: f64, slope: f64, speed: f64| {
        let shape = SharedShape::compound(vec![(Isometry3::identity(), SharedShape::cylinder(16.4, r as f32))]);
        let mut scene = Scene::new(shape, annuli, 1., resistance, [0., 0., r - 0.001], slope);
        (scene.bodies[1].velocity.x, scene.bodies[1].spin.y) = (speed, speed / r);
        scene
    };
    // A full cylinder has 3/2 of the energy of its middle's motion; the resistance takes load times length per radian.
    let speed = 66.5;
    let far = 0.75 * speed * speed * r / (resistance * 9810.);
    let scene = roller(Annuli::new(), resistance, 0., speed).after(6000);
    let (went, left) = (scene.at().x, scene.bodies[1].velocity.norm());
    assert!(left < 0.1 && (went / far - 1.).abs() < 0.25, "rolled {went} mm, should be {far}; still {left} mm/s");
    let free = roller(Annuli::new(), 0., 0., speed).after(1000).bodies[1].velocity.x;
    assert!(free > 0.95 * speed, "without resistance it keeps {free} of {speed} mm/s");
    // On a slope of 5 degrees both roll: g sin / (1 + k), k 1/2 for the full cylinder and nearly 1 for the thin tube. Its
    // mass here is still that of the full one.
    let slope = 5f64.to_radians();
    let far = 0.5 * 9810. * slope.sin() / 1.5 * (500. * DT).powi(2);
    for annuli in [Annuli::new(), Annuli::from([(0, 6.8f32)])] {
        let went = roller(annuli, resistance, slope, 0.).after(500).at().x;
        assert!((went / far - 1.).abs() < 0.1, "rolled {went} mm down, should be {far}");
    }
}
