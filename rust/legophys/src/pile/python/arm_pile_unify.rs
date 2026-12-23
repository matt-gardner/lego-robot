//! Arm worlds (from_compiled) simulate catalog parts with the production pile physics (pile.rs `unified`): substeps,
//! residual-stopped sweep budget, rolling-resistance rows, CC1, no robot-only pile repair. LEGOPHYS_ARM_PILE_LEGACY=1
//! restores the old robot pile path (A/B only; not exercised here because the switch is process-wide).
use super::*;

fn arm_world() -> (World, String) {
    pyo3::prepare_freethreaded_python();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fasttests/fixtures/stack_place_3003_press.json");
    let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let w = scene::load(fx["compiled"]["xml"].as_str().unwrap(), fx["compiled"]["description"].as_str().unwrap()).unwrap();
    (w, fx["parts"][0]["manifest"].to_string())
}

fn bar() -> String {
    serde_json::json!({"schema":"rust-catalog-part-v1","schema_version":1,"part_id":"unify_bar",
        "units":{"length":"m","mass":"kg","inertia":"kg*m^2"},
        "frame":{"up":"+Z","handedness":"right","metres_per_ldu":0.0004,"ldraw_to_body":[[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]},
        "inertial":{"mass_kg":0.0002,"center_of_mass_m":[0.,0.,0.],"principal_axes_wxyz":[1.,0.,0.,0.],
            "diagonal_kg_m2":[1e-8,1e-8,2.6e-10],"model":"test_explicit_not_geometry_derived"},
        "material":{"density_kg_m3":1050.,"friction":0.5,"measured":false},
        "shapes":[{"kind":"cylinder","pose":{"xyz":[0.,0.,0.],"quat":[1.,0.,0.,0.]},"radius_m":0.0016,"half_length_m":0.012}],
        "provenance":{"test":"arm pile unify"}}).to_string()
}

#[test]
fn arm_world_bar_stops_rolling_like_a_catalog_world() {
    // A bar lying on the table (axis along x) given 20 rad/s of roll: catalog piles stop it with rolling-resistance
    // rows. The old robot pile path built none, so the bar kept rolling (perf: 2705 rod creep in arm worlds).
    let (mut w, _) = arm_world();
    let q = [std::f64::consts::FRAC_1_SQRT_2, 0., std::f64::consts::FRAC_1_SQRT_2, 0.];  // cylinder +z -> +x
    w.add_catalog_part(&bar(), [0.25, 0.15, -0.003 + 0.0016], q).unwrap();
    let goal = w.joints().unwrap();
    w.control(goal).unwrap();
    w.step(200).unwrap();
    let b = w.bodies.len() - 1;
    w.bodies[b].spin = V::new(20., 0., 0.);
    w.bodies[b].velocity = V::new(0., -20. * 1.6, 0.);   // rolling without slip (mm/s)
    let y0 = w.poses[b].translation.y;
    w.step(4000).unwrap();                                // 2 s at 0.5 ms
    let y1 = w.poses[b].translation.y;
    let spin = w.bodies[b].spin.norm();
    assert!(spin < 0.05, "bar still rolling at {spin} rad/s after 2 s");
    assert!((y1 - y0).abs() < 20., "bar rolled {} mm", (y1 - y0).abs());
}

#[test]
fn arm_world_stack_holds_at_2ms_with_the_arm_parked() {
    // Three 3003s stacked beside the parked arm at dt = 2 ms (the catalog production step). The old robot pile path
    // (one 24-sweep solve per tick, no substeps) could not hold a 97-part pile at 2 ms (perf: collapse, 43 mm).
    let (mut w, brick) = arm_world();
    w.dt = 0.002;
    let z0 = 0.00661;
    for k in 0..3 {
        w.add_catalog_part(&brick, [0.25, -0.15, z0 + 0.0096 * k as f64], [1., 0., 0., 0.]).unwrap();
    }
    let goal = w.joints().unwrap();
    w.control(goal).unwrap();
    w.step(500).unwrap();                                 // the measured servo sags under gravity: settle first
    let goal = w.joints().unwrap();                       // "not disturbed" = stays at its settled pose
    let p0: Vec<_> = w.poses.iter().map(|p| p.translation.vector).collect();
    w.step(1500).unwrap();                                // 3 s
    let worst = w.poses.iter().zip(&p0).skip(1).map(|(p, q)| (p.translation.vector - q).norm()).fold(0., f64::max);
    assert!(worst < 0.1, "stack moved {worst} mm in 3 s at 2 ms");
    assert!(w.joints().unwrap().iter().zip(goal).all(|(a, b)| (a - b).abs() < 0.01), "arm drifted");
}

#[test]
fn jaw_loads_report_the_real_squeeze_at_2ms() {
    // The rows' impulses act over one solver substep, not the whole tick: dividing by the tick read a quarter of the
    // force. Two independent references: the moving jaw's own load sum inside the arm solver (balance[7]), and the
    // squeeze at a tick of 0.5 ms, which the servo torque sets whatever the tick is (36.5 N in the grasp fixture).
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fasttests/fixtures/grasp_3003_0p2_0p05.json");
    let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for dt in [0.002, 0.0005] {
        let mut w = scene::load(fx["compiled"]["xml"].as_str().unwrap(), fx["compiled"]["description"].as_str().unwrap()).unwrap();
        w.dt = dt;
        let part = &fx["parts"][0];
        let xyz: [f64; 3] = serde_json::from_value(part["xyz"].clone()).unwrap();
        let wxyz: [f64; 4] = serde_json::from_value(part["wxyz"].clone()).unwrap();
        let body = w.add_catalog_part(&part["manifest"].to_string(), xyz, wxyz).unwrap();
        for stage in &fx["schedule"].as_array().unwrap()[..5] {
            let goal: [f64; 6] = serde_json::from_value(stage[0].clone()).unwrap();
            w.control(goal).unwrap();
            w.step((stage[1].as_f64().unwrap() * 0.0005 / dt).round() as usize).unwrap();
        }
        // At 2 ms the grip on a 1.4 g brick chatters (0 to 68 N from tick to tick), so the squeeze is a time average.
        let (ticks, mut mean) = (200, [0f64; 2]);
        for _ in 0..ticks {
            w.step(1).unwrap();
            let loads = w.jaw_loads(body).unwrap();
            let moving = w.robot.as_ref().unwrap().external.as_ref().unwrap().balance[7];
            assert!((loads[1] - moving).abs() < 1e-3 * moving + 1e-3, "dt {dt}: moving jaw reads {} N, solver applied {moving} N", loads[1]);
            for (m, load) in mean.iter_mut().zip(loads) {
                *m += load / ticks as f64;
            }
        }
        for load in mean {
            assert!((load / 36.5 - 1.).abs() < 0.1, "dt {dt}: mean jaw loads {mean:?} N, expected about 36.5");
        }
    }
}

#[test]
fn servo_firmware_target_rate_limit_and_dead_zone() {
    // Measured STS3215 servo (robot/apply_servo_params.py, fixtures re-baked): the firmware's P loop tracks an
    // internal target that moves toward the commanded goal at <= 4.92 rad/s (BAM q_target_smooth), and gives no
    // position torque inside its 2.3 mrad dead zone (Cornier). Before: the goal acted instantly, no dead zone.
    let (mut w, _) = arm_world();
    let q0 = w.joints().unwrap();
    w.control(q0).unwrap();
    w.step(200).unwrap();
    let dt = w.dt;
    let base = w.robot.as_ref().unwrap().external.as_ref().unwrap().smooth_goal.expect("internal target");
    let mut goal = q0;
    goal[0] += 1.0;
    w.control(goal).unwrap();
    w.step(50).unwrap();
    let s = w.robot.as_ref().unwrap().external.as_ref().unwrap().smooth_goal.unwrap();
    let moved = s[0] - base[0];
    assert!((moved - 4.92 * dt * 50.).abs() < 1e-9, "internal target moved {moved} rad in {} s", dt * 50.);
    // Dead zone on the gripper (motor torque of joint 5 is exported in driver.balance[2]): an error inside 2.3 mrad
    // gives only the damping term, just outside gives kp * error.
    let mut w = arm_world().0;
    let q = w.joints().unwrap();
    w.control(q).unwrap();
    w.step(500).unwrap();
    let motor = |w: &mut World, off: f64| {
        let mut g = w.joints().unwrap();
        g[5] += off;
        let s = w.robot.as_mut().unwrap().external.as_mut().unwrap();
        s.smooth_goal = Some(g.into());            // target already there: isolate the dead zone from the slew
        w.control(g).unwrap();
        w.step(1).unwrap();
        let b = w.robot.as_ref().unwrap().external.as_ref().unwrap().balance;
        (b[2], b[1])
    };
    let (inside, dq_in) = motor(&mut w, 0.0020);
    assert!((inside + 1.66 * dq_in).abs() < 1e-9, "inside the dead zone: motor {inside} vs -kv dq {}", -1.66 * dq_in);
    let (outside, dq_out) = motor(&mut w, 0.0040);
    assert!(outside > 16. * 0.0040 * 0.8 - 1.66 * dq_out.abs(), "outside the dead zone: motor {outside}");
}

#[test]
fn gravity_feedforward_rests_inside_the_friction_band() {
    // Controller gravity feedforward (World.arm_gravity_torque): commanding q* + G(q*)/kp must leave every joint at
    // rest inside the servo's static-friction band around q*: |q - q*| <= (f + |G(q) - G(q*)|)/kp (the stuck
    // condition |kp (q_cmd - q) - G(q)| <= f, evaluated with G at the actual rest pose). Free poses (no contact).
    // Control: without FF the loaded shoulder rests outside the band (so the test sees a missing or wrong FF).
    let poses: [[f64; 6]; 3] = [[-0.293, -0.212, 0.361, 1.422, 1.327, 0.881], [-0.293, -0.082, 0.609, 1.044, 1.327, 0.881],
                                [0.3, -0.5, 0.6, 0.9, 0.0, 0.2]];
    for qs in poses {
        for ff in [true, false] {
            let (mut w, _) = arm_world();
            let robot = w.robot.as_ref().unwrap();
            let (g0, kp, band) = (robot.gravity_torque(qs), robot.servo_kp(), robot.servo_friction_band());
            let f = band * kp;
            let mut cmd = qs;
            if ff {
                for j in 0..5 { cmd[j] += g0[j] / kp; }
            }
            w.control(cmd).unwrap();
            w.step((3.0 / w.dt).round() as usize).unwrap();
            let q = w.joints().unwrap();
            let g1 = w.robot.as_ref().unwrap().gravity_torque(q);
            for j in 0..5 {
                let bound = (f + (g1[j] - g0[j]).abs()) / kp + 1e-6;
                if ff {
                    assert!((q[j] - qs[j]).abs() <= bound, "FF pose {qs:?} joint {j}: |q - q*| {:.4} > {:.4} rad", (q[j] - qs[j]).abs(), bound);
                }
            }
            if !ff {
                assert!((q[1] - qs[1]).abs() > band, "no-FF control: the shoulder should sag outside the band at {qs:?}");
            }
        }
    }
}

#[test]
fn arm_world_cc1_redo_keeps_the_arm_state_consistent() {
    // A brick thrown fast across the table near the parked arm triggers CC1 redos; the arm must come out of every
    // redo exactly as from a single pass (its pre-step state is restored), so it stays at its goal.
    let (mut w, brick) = arm_world();
    w.add_catalog_part(&brick, [0.22, 0.2, 0.00661], [1., 0., 0., 0.]).unwrap();
    w.add_catalog_part(&brick, [0.22, 0.12, 0.00661], [1., 0., 0., 0.]).unwrap();
    let goal = w.joints().unwrap();
    w.control(goal).unwrap();
    w.step(500).unwrap();                                 // the measured servo sags under gravity: settle first
    let goal = w.joints().unwrap();
    let n = w.bodies.len();
    w.bodies[n - 1].velocity = V::new(0., 3000., 0.);     // 3 m/s straight at the other brick
    w.step(600).unwrap();
    assert!(w.poses.iter().all(|p| p.translation.vector.iter().all(|x| x.is_finite())));
    assert!(w.poses[n - 1].translation.z > -5., "brick fell through the table");
    assert!(w.joints().unwrap().iter().zip(goal).all(|(a, b)| (a - b).abs() < 0.01), "arm disturbed by a redo");
}

#[test]
fn ledger_keeps_only_the_kept_attempt_of_a_cc1_redo() {
    // Same throw as above with the impulse ledger on. A CC1 redo restores poses, velocities, warm starts and the
    // arm, and must also rewind the ledger: every tick's records must explain the body's velocity change exactly
    //   m (v_end - v_start) = sum of its row impulses + m g dt,
    // with one body_velocities record per (body, substep, stage). Before the rewind, a redo tick carried both
    // attempts' rows (double impulses, duplicate substep records).
    let (mut w, brick) = arm_world();
    // struck brick at y 0.2 with a third brick 0.4 mm behind it: the struck brick's post-impact band reaches a
    // neighbour its pre-impact band did not, which is what CC1 redoes.
    w.add_catalog_part(&brick, [0.22, 0.2, 0.00661], [1., 0., 0., 0.]).unwrap();
    w.add_catalog_part(&brick, [0.22, 0.2162, 0.00661], [1., 0., 0., 0.]).unwrap();
    w.add_catalog_part(&brick, [0.22, 0.12, 0.00661], [1., 0., 0., 0.]).unwrap();
    let goal = w.joints().unwrap();
    w.control(goal).unwrap();
    let n = w.bodies.len();
    w.bodies[n - 1].velocity = V::new(0., 3000., 0.);
    w.impulse_observer.configure_substeps(true, true);
    let (mut redos, mut loaded) = (0usize, 0usize);
    let scale = crate::arm::coupled::BRICK_KG * 1e-3;   // ledger N s per reference-mass mm/s
    for tick in 0..300 {
        let v0: Vec<V> = w.bodies.iter().map(|b| b.velocity).collect();
        w.step(1).unwrap();
        let led = w.impulse_observer.last.clone().expect("ledger recorded");
        redos += led.discarded_attempts;
        let mut seen = std::collections::HashSet::new();
        for b in &led.body_velocities {
            assert!(seen.insert((b.body_id, b.substep, b.stage)), "tick {tick}: duplicate velocity record {:?}", (b.body_id, b.substep, b.stage));
        }
        for i in [n - 3, n - 2, n - 1] {
            let mut j = V::zeros();
            for p in &led.pairs {
                if p.b.body_id == Some(i) && p.b.kind == "pile" { j += V::from(p.impulse_on_b_world_ns); }
                if p.a.body_id == Some(i) && p.a.kind == "pile" { j -= V::from(p.impulse_on_b_world_ns); }
            }
            if j.norm() > 0. { loaded += 1; }
            let m = 1. / w.bodies[i].inverse_mass;
            let dv = w.bodies[i].velocity - v0[i] - V::new(0., 0., -9810.) * w.dt;
            let resid = dv * m - j / scale;
            let bound = 1e-9 * (dv.norm() * m + j.norm() / scale + 1.);
            assert!(resid.norm() <= bound, "tick {tick} body {i}: m dv - sum J = {resid:?} (redo={})", led.discarded_attempts);
        }
    }
    assert!(redos > 0, "the throw must trigger a CC1 redo");
    assert!(loaded > 0);
}

#[test]
fn held_brick_velocity_changes_only_in_the_solve() {
    // A 3003 held in the jaws (stack_place fixture: approach, close, settle, lift). The arm used to run a post-solve
    // velocity stabilization (integrate, after each substep's solve) that put an equal and opposite impulse on the held
    // body, outside the contact solve: it was ledgered only as a joint change, so the held body's velocity changed
    // between windows with no row (s63: ~0.39 uN s per substep; W_arm off by mJ), and it pumped the saturated jaw
    // squeeze (s63 energy injection). It is removed: per substep the held body's velocity changes only inside the solve
    // window, m (v_post_solve - v_pre_solve) = solver rows, and not at all across integrate
    // (pre_stabilize -> post_stabilize), with no "stabilization" rows; the whole tick closes on rows + gravity.
    pyo3::prepare_freethreaded_python();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fasttests/fixtures/stack_place_3003_press.json");
    let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut w = scene::load(fx["compiled"]["xml"].as_str().unwrap(), fx["compiled"]["description"].as_str().unwrap()).unwrap();
    for p in fx["parts"].as_array().unwrap() {
        let xyz: Vec<f64> = serde_json::from_value(p["xyz"].clone()).unwrap();
        let q: Vec<f64> = serde_json::from_value(p["wxyz"].clone()).unwrap();
        w.add_catalog_part(&p["manifest"].to_string(), [xyz[0], xyz[1], xyz[2]], [q[0], q[1], q[2], q[3]]).unwrap();
    }
    let held = w.bodies.len() - 2;                       // first fixture part (the one picked)
    let schedule = fx["schedule"].as_array().unwrap();
    for seg in &schedule[..5] {                          // approach .. close .. settle
        let goal: Vec<f64> = serde_json::from_value(seg[0].clone()).unwrap();
        w.control([goal[0], goal[1], goal[2], goal[3], goal[4], goal[5]]).unwrap();
        w.step(seg[1].as_u64().unwrap() as usize).unwrap();
    }
    let lift: Vec<f64> = serde_json::from_value(schedule[5][0].clone()).unwrap();
    w.control([lift[0], lift[1], lift[2], lift[3], lift[4], lift[5]]).unwrap();
    w.step(1000).unwrap();
    assert!(w.poses[held].translation.z > 6.61 + 5., "fixture brick must be lifted in the jaws");
    w.impulse_observer.configure_substeps(true, true);
    let scale = crate::arm::coupled::BRICK_KG * 1e-3;    // ledger N s per reference-mass mm/s
    let m = 1. / w.bodies[held].inverse_mass;
    let mut loaded = 0usize;
    for tick in 0..200 {
        let v0 = w.bodies[held].velocity;
        w.step(1).unwrap();
        let led = w.impulse_observer.last.clone().expect("ledger recorded");
        let vel = |s: usize, stage: &str| led.body_velocities.iter()
            .find(|b| b.body_id == held && b.substep == Some(s) && b.stage == stage)
            .map(|b| V::from(b.velocity_world_mps) * 1000.);
        let on_held = |p: &crate::impulse_ledger::PairImpulse| -> V {
            let j = V::from(p.impulse_on_b_world_ns) / scale;
            if p.b.body_id == Some(held) && p.b.kind == "pile" { j } else if p.a.body_id == Some(held) && p.a.kind == "pile" { -j } else { V::zeros() }
        };
        assert!(led.pairs.iter().all(|p| p.phase != "stabilization"), "tick {tick}: no post-solve stabilization rows");
        for s in 0..led.substeps {
            let (Some(a), Some(b)) = (vel(s, "pre_solve"), vel(s, "post_solve")) else { panic!("tick {tick} s{s}: missing solve window") };
            let rows: V = led.pairs.iter().filter(|p| p.substep == Some(s)).map(|p| on_held(p)).sum();
            if rows.norm() > 0. { loaded += 1; }
            let resid = (b - a) * m - rows;
            assert!(resid.norm() <= 1e-9 * ((b - a).norm() * m + rows.norm() + 1.), "tick {tick} s{s}: m dv - sum J = {resid:?}");
            let (Some(c), Some(d)) = (vel(s, "pre_stabilize"), vel(s, "post_stabilize")) else { panic!("tick {tick} s{s}: missing integrate window") };
            assert!(c == b && d == c, "tick {tick} s{s}: held body velocity changed outside the solve ({:?} -> {:?})", b, d);
        }
        let all: V = led.pairs.iter().map(|p| on_held(p)).sum();
        let dv = w.bodies[held].velocity - v0 - V::new(0., 0., -9810.) * w.dt;
        let resid = dv * m - all;
        assert!(resid.norm() <= 1e-9 * (dv.norm() * m + all.norm() + 1.), "tick {tick}: m dv - sum J = {resid:?}");
    }
    assert!(loaded > 0, "the held brick must be loaded by the jaws");
}
