"""s63/s62 pick-place regression (Matt via coordinator: the s63 video shows a 1.44 g 3003 climbing 14.6 mm out of a
1.47 N.m grip and flipping 180 deg during transport; energy ledger +422 uJ system excess).

Fixture: the recorded commanded joint vectors q* per 2 ms tick (pp_record cmd_log, harness pick-survey @c00cdbe,
fillet-servo b14e784 run) replayed open loop through pile_pick.control (gravity feed-forward), on the fixed sparse
production pile seed_00063 / seed_00062 (piles-rust-v13s-0616-sparse-reach, pile.json final poses, sha-checked
manifests) with robot file 6d84c235 (fixtures/robot-b14e784-6d84c235.json). Replaying the cmd log reproduces the
recorded run with 0.0 mm deviation on the recording wheel. Each arm dt has its own NATIVE recording (2 ms: the original
fillet-servo failure run; 0.5 ms: live-harness recording on B's exact-release xr2 wheel), see make_pick_fixtures.py.

Gates (coordinator):
  system_excess over transport (WorkEnergy: sum dE - sum W_arm)   <= +1 uJ
  target COM climb in the grasp-site frame, transport+place          <= 0.5 mm
  target rotation relative to the grasp-site frame, transport+place  <= 5 deg
  placed: final xy within 10 mm of the goal, bottom within 1 mm of the table, tilt from the pre-pick up-axis <= 5 deg
Detection proof: A2's rolling-extent wheel with LEGOPHYS_ARM_ROLL_LEGACY=1 LEGOPHYS_ARM_TWIST_LEGACY=1 (= the old
0.5 mm arm rolling + 5 mm arm torsion) gives s63 +421.7 uJ, 14.4 mm climb, 180 deg flip -> FAIL."""
import importlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PP = os.path.join(HERE, "..", "grasp", "pile_pick")
ROOT = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13s-0616-sparse-reach/batch_41-80"
CASES = {"s63": dict(pile=f"{ROOT}/seed_00063/pile_0001"), "s62": dict(pile=f"{ROOT}/seed_00062/pile_0001")}
ROBOT = os.path.join(HERE, "fixtures", "robot-b14e784-6d84c235.json")


def _fixture(case, arm_dt):
    """Native fixture for the arm dt: 2 ms -> pick_<case>_cmd.npz, 0.5 ms -> pick_<case>_cmd_0p5ms.npz."""
    return f"pick_{case}_cmd.npz" if abs(arm_dt - 0.002) < 1e-9 else f"pick_{case}_cmd_0p5ms.npz"


def _rot_deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))))


def run(case, arm_dt):
    c = CASES[case]
    os.environ["PILE"] = c["pile"]; os.environ["ROBOT_FILE"] = ROBOT; os.environ["ARM_DT"] = str(arm_dt)
    for p in (PP, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pile_pick
    importlib.reload(pile_pick)
    from work_energy_window import WorkEnergy
    fx = np.load(os.path.join(HERE, "fixtures", _fixture(case, arm_dt)), allow_pickle=True)
    cmd, ph = fx["cmd"], [str(x) for x in fx["tick_phase"]]
    T, goal = int(fx["target"]), np.asarray(fx["goal_xy"], float)
    w, robot, pile, texts, rim = pile_pick.build()
    cmd_dt = float(fx["cmd_dt"]) if "cmd_dt" in fx.files else 0.002
    sub = max(1, round(cmd_dt / w.dt))
    assert abs(sub * w.dt - cmd_dt) < 1e-12, (cmd_dt, w.dt)
    man = json.loads(texts[T]); cb = np.asarray(man["inertial"]["center_of_mass_m"])
    locs = pile_pick.shape_points(texts[T])
    R_pre = pile_pick.quat_rot(np.asarray(w.poses()[T][3:]))
    acc = WorkEnergy(w, substeps=False)   # untagged consumer, pinned: see physics-a note in WorkEnergy.__init__
    rel0 = Rrel0 = None; climb = 0.0; rot = 0.0
    for i, q in enumerate(cmd):
        pile_pick.control(w, q)
        on = ph[i] == "transport"
        for _ in range(sub):
            if on:
                acc.pre(w); w.step(1); acc.post(w)
            else:
                w.step(1)
        if ph[i] in ("transport", "place"):
            sp = robot.site_pose(w, "grasp", list(map(float, w.joints()))); Rs = pile_pick.quat_rot(np.asarray(sp[3:]))
            B = np.asarray(w.poses()[T]); Rb = pile_pick.quat_rot(B[3:])
            rel = (B[:3] + Rb @ cb - np.asarray(sp[:3])) @ Rs; Rrel = Rs.T @ Rb
            if rel0 is None:
                rel0, Rrel0 = rel, Rrel
            climb = max(climb, float(rel[2] - rel0[2])); rot = max(rot, _rot_deg(Rrel0, Rrel))
    rep = acc.report()
    B = np.asarray(w.poses()[T]); Rb = pile_pick.quat_rot(B[3:])
    xy = float(np.linalg.norm(B[:2] - goal) * 1e3)
    bottom = float((locs @ Rb.T)[:, 2].min() + B[2] - pile_pick.TABLE_Z) * 1e3
    k = int(np.argmax(np.abs(R_pre[2]))); up_now = Rb[:, k] * np.sign(R_pre[2, k])
    tilt = float(np.degrees(np.arccos(np.clip(up_now[2], -1, 1))))
    placed = xy <= 10 and abs(bottom) <= 1.0 and tilt <= 5
    ex = float(rep["system_excess_uJ"])
    ok = ex <= 1.0 and climb * 1e3 <= 0.5 and rot <= 5 and placed
    import legophys
    return dict(passed=bool(ok), metric=ex, limit=1.0, unit="uJ system excess over transport (+ climb/rotation/placed gates)",
                details=dict(case=case, arm_dt=w.dt, com_climb_mm=climb * 1e3, jaw_rotation_deg=rot, placed=bool(placed),
                             final_xy_mm=xy, final_bottom_above_table_mm=bottom, final_tilt_deg=tilt,
                             E_integrator_uJ=rep["decomposition_uJ"].get("E_integrator", rep["decomposition_uJ"].get("E_rest_gravity_kick")), PE_integrator_uJ=rep["decomposition_uJ"].get("PE_integrator"), W_arm_uJ=rep["W_arm_uJ"], dE_uJ=rep["dE_uJ"],
                             W_proj_uJ=rep["W_proj_total_uJ"], decomposition_uJ=rep["decomposition_uJ"],
                             report={k: v for k, v in rep.items() if k != "decomposition_uJ"},
                             config=getattr(legophys, "CONFIG", None),
                             env={k: v for k, v in os.environ.items() if k.startswith("LEGOPHYS_")}))


if __name__ == "__main__":
    r = run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.002)
    print(json.dumps(r))
