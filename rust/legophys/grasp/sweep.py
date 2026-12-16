"""Grasp sweep baseline: parts x grip force x lift mode (step / 2 s ramp). ENGINE PROBE.

    LEGOPHYS_SERVO_IMPLICIT=1 PYTHONPATH=src python rust/legophys/grasp/sweep.py OUTDIR

Grip force is set by the gripper goal overshoot past the contact angle measured in a max-squeeze run:
close = q_contact - F * LEVER / kp  (kp 998.22, LEVER = 36.5 N / 2.94 Nm => 0.0805 m measured). jaw_loads
reports the realized force; the table lists it.
"""
import json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KP, LEVER = 998.22, 2.94 / 36.5
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rows = []


def run(tag, args):
    f = out / f"{tag}.json"
    subprocess.run([sys.executable, str(HERE / "grasp_stress.py"), "--hold-s", "3", "--out", str(f), *args],
                   capture_output=True, text=True)
    try:
        return json.loads(f.read_text())
    except Exception:
        return {"status": "error"}


for part, yaw in (("3005", 0), ("3003", 0), ("3001", 90)):
    base = run(f"{part}_max", ["--part", part, "--yaw-deg", str(yaw)])
    qc = base.get("gripper_q_after_close")
    for grip in (0.5, 1, 2, 5, None):
        for lift in (0, 2):
            close = -0.17453 if grip is None else qc - grip * LEVER / KP if qc is not None else None
            if close is None:
                continue
            tag = f"{part}_g{grip or 'max'}_l{lift}"
            r = run(tag, ["--part", part, "--yaw-deg", str(yaw), "--close", str(close), "--lift-s", str(lift)])
            row = {"part": part, "grip_goal_N": grip or "max", "lift_s": lift, "status": r.get("status"),
                   "jaw_N": r.get("jaw_loads_after_lift"), "lift_mm": (r.get("lift_m") or 0) * 1e3,
                   "slip_lift_um": (r.get("slip_per_phase_max_m") or {}).get("lift", 0) * 1e6,
                   "hold_slip_um": (r.get("hold_slip_m") or 0) * 1e6, "depth_um": (r.get("arm_depth_max_m") or 0) * 1e6}
            rows.append(row)
            print(json.dumps(row), flush=True)
(out / "sweep.json").write_text(json.dumps(rows, indent=1))
