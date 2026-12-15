#!/usr/bin/env python3
"""Read-only ledger audit. Standard library only, imports NO dynamics engine.
Writes a NEW receipt; never modifies raw baseline, spec or frozen driver.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(v) for v in Path(path).read_text().splitlines()]


def finite(v):
    if isinstance(v, dict):
        return all(finite(x) for x in v.values())
    if isinstance(v, list):
        return all(finite(x) for x in v)
    return not isinstance(v, float) or math.isfinite(v)


def maximum_delta(a, b, key):
    return max(abs(x-y) for r, s in zip(a, b) for x, y in zip(r[key], s[key]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    spec, start, complete = read(a.spec), read(a.baseline/"STARTED.json"), read(a.baseline/"COMPLETE.json")
    assert sha(a.spec) == start["spec_sha256"]
    assert sha(start["binary"]) == start["binary_sha256"]
    assert sha(start["robot_xml"]) == start["robot_xml_sha256"] == spec["robot_source_sha256"]
    for path, digest in start["versions"]["package_files"].items():
        assert sha(path) == digest
    assert complete["status"] == "complete" and not (a.baseline/"STOPPED.json").exists()
    assert len(complete["cases"]) == 6 and complete["first_adequate_reference_failure"] is None
    native = rows(a.baseline/"rust-states.jsonl")
    assert finite(native) and finite(complete)
    details = []
    rust_count, mj_count = 0, 0
    for c, result in zip(spec["cases"], complete["cases"]):
        cid, n = c["id"], c["steps"]
        assert result == read(a.baseline/f"outcome-case{cid}.json")
        raw = [r for r in native if r["case"] == cid]
        state = [r for r in raw if "step" in r]
        ref = rows(a.baseline/f"mujoco-case{cid}.jsonl")
        assert finite(ref) and [r["step"] for r in ref] == list(range(n+1))
        assert raw[0]["event"] == "begin" and raw[0]["declared_steps"] == n
        assert raw[0]["rust_steps"] == (0 if cid == 4 else n)
        assert result["mujoco_steps"] == n
        mj_count += n
        if cid == 4:
            assert len(raw) == 2 and raw[1]["event"] == "gap" and not state
            assert result["rust_steps"] == 0 and result["rust_parity"] == "not assessable"
        else:
            assert [r["step"] for r in state] == list(range(n+1))
            assert raw[-1]["event"] == "complete" and raw[-1]["steps"] == n
            assert result["rust_steps"] == n
            rust_count += n
        metrics, bounds = result["adequacy_errors"], result["adequacy_bounds"]
        checks = all(v <= bounds[k] for k, v in metrics.items())
        assert (result["reference_adequacy"] == "adequate") == checks
        if cid != 6:
            assert all(r["contacts"] == 0 for r in ref)
        if result["reference_adequacy"] != "adequate":
            assert result["rust_parity"] == "not assessable"
        if result["rust_parity"] == "pass":
            assert state and all(v <= result["parity_bounds"][k] for k, v in result["parity_errors"].items())
        record = dict(case=cid, rust_observations=len(state), mujoco_observations=len(ref),
                      reference_adequacy=result["reference_adequacy"], rust_parity=result["rust_parity"])
        if cid in (1, 2):
            dp, dv = maximum_delta(state, ref, "p"), maximum_delta(state, ref, "v")
            assert dp == result["parity_errors"]["position_m"] and dv == result["parity_errors"]["velocity_m_s"]
            record["independently_recomputed_parity"] = dict(position_m=dp, velocity_m_s=dv)
        if cid == 5:
            r = spec["robot"]
            actual_algebra_error = max(abs(row["applied_motor_Nm"][i]-(c["command_Nm"][i]-r["damping_Nm_s_per_rad"]*row["pre_dq"][i])) for row in state[1:] for i in range(6))
            assert actual_algebra_error < 1e-12
            # The Rust producing-site check verifies logged predicted motor equals ACTUAL motor.
            peak = max(abs(x) for row in state[1:] for x in row["applied_motor_Nm"])
            assert peak < r["torque_limit_Nm"]
            assert all(row["contact_rows"] == 0 for row in state[1:])
            margin = min(min(q-lo, hi-q) for row in state for q, (lo, hi) in zip(row["q"], r["limits_rad"]))
            assert margin > 1e-6
            errors = dict(angle_rad=maximum_delta(state, ref, "q"), angular_velocity_rad_s=maximum_delta(state, ref, "dq"), applied_torque_Nm=maximum_delta(state[1:], ref[1:], "applied_motor_Nm"))
            assert errors == result["parity_errors"]
            record.update(independently_recomputed_parity=errors, actual_motor_algebra_error_Nm=actual_algebra_error, peak_motor_Nm=peak, native_minimum_limit_margin_rad=margin)
        if cid == 6:
            dt, radius, mass = spec["dt_s"], spec["body"]["sphere_radius_m"], spec["body"]["mass_kg"]
            moment = spec["body"]["sphere_tensor_kg_m2"][1][1]
            def analytic_errors(data):
                return dict(velocity_m_s=max(abs(row["v"][0]-(2-9.81*row["step"]*dt)) for row in data),
                            angular_velocity_rad_s=max(abs(row["w"][1]-mass*9.81*radius/moment*row["step"]*dt) for row in data),
                            horizontal_position_m=max(abs(row["p"][0]-(2*row["step"]*dt-.5*9.81*(row["step"]*dt)**2)) for row in data),
                            normal_momentum_error_kg_m_s=max(abs(mass*row["v"][2]) for row in data),
                            height_error_m=max(abs(row["p"][2]-radius) for row in data))
            measured = analytic_errors(ref)
            assert all(abs(measured[k]-metrics[k]) < 1e-14 for k in metrics)
            record.update(reference_analytic_errors=measured, native_analytic_observations_NOT_a_parity_pass=analytic_errors(state),
                          native_min_surface_slip_m_s=min(row["v"][0]-radius*row["w"][1] for row in state),
                          reference_contact_observations=sum(row["contacts"] > 0 for row in ref),
                          reference_step2=ref[2])
        details.append(record)
    assert rust_count == 370 == start["declared_rust_steps"]
    assert mj_count == 570 == start["declared_mujoco_steps"]
    receipt = dict(status="PASS_READ_ONLY_LEDGER_AUDIT", new_engine_steps=0, engines_imported=0,
                   spec_sha256=sha(a.spec), raw_sha256=sha(a.baseline/"rust-states.jsonl"), complete_sha256=sha(a.baseline/"COMPLETE.json"),
                   rust_steps=rust_count, mujoco_steps=mj_count, all_six_outcomes=details,
                   warning="No ADEQUATE-reference parity failure exists. Four passes, one Rust adapter GAP and one unsuitable-reference NOT ASSESSABLE; original grasp-slip RED preserved.")
    with a.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False); f.write("\n")
    print(json.dumps(dict(status=receipt["status"], rust_steps=rust_count, mujoco_steps=mj_count, new_engine_steps=0)))


if __name__ == "__main__":
    main()
