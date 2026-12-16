"""One-command arm/grasp regression: every arm correctness baseline, one before/after table.

    PYTHONPATH=src python rust/legophys/grasp/arm_regression.py --python VENV_PY [--env K=V ...] --out DIR
        [--baseline DIR/report.json] [--only name,name]

Each case runs in its own subprocess (the given interpreter = the wheel under test). Cases needing
World.add_static_box report SKIP on wheels without it. Pass criteria are analytic (friction-hold law,
e=0 pusher bound, seating geometry) or invariant (penetration <= 0.05 mm). Writes report.json and
report.md; with --baseline, adds the baseline metric and FIXED/REGRESSED.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GS = str(HERE / "grasp_stress.py")
PILE = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v4-064f3f2/pile_0001"
KP, LEVER = 998.22, 2.94 / 36.5


def gs(*args):
    return [GS, "--hold-s", "1", *args]


def g(r, *path, default=None):
    for p in path:
        if not isinstance(r, dict) or p not in r:
            return default
        r = r[p]
    return r


def slip_lift(r):
    return (g(r, "slip_per_phase_max_m", "lift", default=float("nan"))) * 1e3


# name: (argv builder(out, ctx), metric(r) -> (value, unit), pass(value, r), description)
CASES = {
    "friction_hold_3003_0p2": (lambda o, c: gs("--xy", "0.2", "0.05", "--out", o), lambda r: slip_lift(r), lambda v, r: v <= 0.1,
                               "mm lift slip; analytic friction-hold (margin >1000x) => 0; gate 0.1 mm"),
    "friction_hold_3003_0p18": (lambda o, c: gs("--xy", "0.18", "0.05", "--out", o), lambda r: slip_lift(r), lambda v, r: v <= 0.1,
                                "mm lift slip; gate 0.1 mm"),
    "slow_lift_control_3003": (lambda o, c: gs("--xy", "0.2", "0.05", "--lift-s", "2", "--out", o), lambda r: slip_lift(r),
                               lambda v, r: v <= 0.01, "mm lift slip, 2 s ramp control; gate 0.01 mm"),
    "drop_3001_1N": (lambda o, c: gs("--part", "3001", "--yaw-deg", "90", "--close", str(c["q3001"] - 1.0 * LEVER / KP), "--out", o),
                     lambda r: slip_lift(r), lambda v, r: v <= 0.1 and (g(r, "lift_m", default=0) or 0) >= 0.055,
                     "mm lift slip at ~1 N grip goal (2.6 N friction vs 0.023 N weight); gate lift>=55 mm and slip<=0.1 mm"),
    "place_100mm_s": (lambda o, c: gs("--xy", "0.2", "0.05", "--transport-mm", "80", "--transport-speed-mm-s", "100", "--out", o),
                      lambda r: g(r, "place", "xy_error_mm", default=float("nan")),
                      lambda v, r: v <= 2. and g(r, "place", "tilt_deg", default=99) <= 1.
                      and g(r, "place_max_lateral_excursion_mm", default=99) <= 2.,
                      "mm placement xy error after 80 mm transport at 100 mm/s (Cartesian 2 mm IK descent); gate <=2 mm, tilt <=1 deg, max lateral excursion during place <=2 mm"),
    "stack_place_3003_press50N": (lambda o, c: gs("--xy", "0.2", "0.05", "--transport-mm", "-60", "--transport-speed-mm-s", "100", "--stack",
                                                   "--place-correct", "--place-press", "--out", o),
                                  lambda r: g(r, "stack", "support_drift_mm", default=float("nan")),
                                  lambda v, r: v <= 0.1,
                                  "STRESS: mm support displacement when the servo keeps pressing to seat depth (~50 N, top cannot seat); gate 0.1 mm (B engine defect)"),
    "stack_place_3003": (lambda o, c: gs("--xy", "0.2", "0.05", "--transport-mm", "-60", "--transport-speed-mm-s", "100", "--stack",
                                          "--place-correct", "--out", o),
                         lambda r: g(r, "stack", "support_drift_mm", default=float("nan")),
                         lambda v, r: v <= 0.1 and g(r, "stack", "xy_offset_mm", default=99) <= 2 and g(r, "stack", "rel_tilt_deg", default=99) <= 1
                         and (abs(g(r, "stack", "seat_z_error_mm", default=99)) <= 0.5 or abs(g(r, "stack", "seat_z_error_mm", default=99) - 1.6) <= 0.5),
                         "mm support displacement; gate <=0.1 mm and top seated OR resting on studs (dz 0 or +1.6 mm +-0.5), xy<=2 mm, tilt<=1 deg; no clutch"),
    "rim_127_penetration": (lambda o, c: gs("--part", "127", "--xy", "0.2", "0.05", "--lift-dz", "0.03", "--grip-dz", "-0.01",
                                             "--settle-s", "1", "--out", o),
                            lambda r: (g(r, "arm_depth_max_m", default=float("nan"))) * 1e3, lambda v, r: v <= 0.05,
                            "mm max arm penetration, jaws onto annular rim; invariant gate 0.05 mm"),
    "lean45_3003": (lambda o, c: gs("--part", "3003", "--tilt-deg", "45", "--lean-box", "--settle-s", "1", "--xy", "0.2", "0.05",
                                     "--out", o),
                    lambda r: slip_lift(r), lambda v, r: v <= 1.0 and (g(r, "lift_m", default=0) or 0) >= 0.05,
                    "mm lift slip, part leaning on a static box (SKIP without add_static_box); gate lift>=50 mm, slip<=1 mm"),
    "pile_pick_top": (lambda o, c: gs("--pile", PILE, "--xy", "0.23", "0.01", "--settle-s", "0.5", "--out", o),
                      lambda r: slip_lift(r),
                      lambda v, r: v <= 0.2 and (g(r, "lift_m", default=0) or 0) >= 0.055
                      and min(g(r, "jaw_loads_after_lift", default=[0, 0]) or [0]) > 0,
                      "mm lift slip, highest part of a settling 30-part pile; gate lift>=55 mm, slip<=0.2 mm (suite's MuJoCo-derived step-lift gate), both jaws loaded"),
    "push_pile_20mm_s": (lambda o, c: [str(HERE / "push_pile.py"), PILE, "--max-parts", "30", "--speed-mm-s", "20", "--out", o],
                         lambda r: g(r, "part_horizontal_speed_max_m_s", default=float("nan")),
                         lambda v, r: v <= 0.1 and not g(r, "parts_lost", default=[1]) and g(r, "arm_depth_max_mm", default=9) <= 0.05,
                         "m/s max horizontal part speed; e=0 pusher bound 2x20 mm/s, gate 0.1 m/s; no lost parts; arm depth<=0.05 mm"),
    "obstacle_wall_100mm_s": (lambda o, c: [str(HERE / "obstacle.py"), "--speed-mm-s", "100", "--out", o],
                              lambda r: g(r, "arm_depth_max_mm", default=float("nan")),
                              lambda v, r: v <= 0.05 and not g(r, "tunneled", default=True) and g(r, "finite", default=False)
                              and g(r, "brick_drift_mm", default=9) <= 0.01,
                              "mm arm penetration into a static wall (SKIP without add_static_box); no tunnel, finite, brick behind untouched"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--only")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **dict(e.split("=", 1) for e in a.env))
    env["PYTHONPATH"] = str(HERE.parents[2] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    ctx = {}
    names = a.only.split(",") if a.only else list(CASES)
    if "drop_3001_1N" in names:
        f = out / "_q3001.json"
        subprocess.run([a.python, GS, "--part", "3001", "--yaw-deg", "90", "--hold-s", "0.2", "--out", str(f)], env=env,
                       capture_output=True, text=True)
        ctx["q3001"] = json.loads(f.read_text()).get("gripper_q_after_close", 0.)
    base = {r["case"]: r for r in json.loads(Path(a.baseline).read_text())["rows"]} if a.baseline else {}
    rows = []
    for n in names:
        argv, metric, ok, desc = CASES[n]
        f = out / f"{n}.json"
        t0 = time.time()
        p = subprocess.run([a.python, *argv(str(f), ctx)], env=env, capture_output=True, text=True)
        row = {"case": n, "desc": desc, "wall_s": round(time.time() - t0, 1)}
        try:
            r = json.loads(f.read_text())
            row["value"] = metric(r)
            row["status"] = "PASS" if ok(row["value"], r) else "FAIL"
        except Exception as e:
            tail = (p.stderr or "")[-300:]
            row.update(value=None, status="SKIP" if "add_static_box" in tail else "ERROR", error=tail or repr(e))
        if n in base:
            b = base[n]
            row["baseline_value"], row["baseline_status"] = b.get("value"), b.get("status")
            row["change"] = ("FIXED" if b.get("status") == "FAIL" and row["status"] == "PASS" else
                             "REGRESSED" if b.get("status") == "PASS" and row["status"] == "FAIL" else "")
        rows.append(row)
        print(json.dumps(row), flush=True)
    meta = {"python": a.python, "env": a.env, "population": f"{len(rows)} fixed arm/grasp scenes (deterministic; one run each)"}
    (out / "report.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    md = ["| case | status | value | baseline | change | criterion |", "|---|---|---|---|---|---|"]
    for r in rows:
        fmt = lambda v: "-" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)
        md.append(f"| {r['case']} | {r['status']} | {fmt(r.get('value'))} | {fmt(r.get('baseline_value'))} "
                  f"{r.get('baseline_status', '')} | {r.get('change', '')} | {r['desc']} |")
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
