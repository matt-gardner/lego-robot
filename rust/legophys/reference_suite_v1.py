#!/usr/bin/env python3
"""Isolated headless comparison only. Never imported by production runtime.
prepare: compile/setup/schema only, ZERO integration. run: exclusive one-shot receipt.
No retries, sweeps, renderer, native World serialization, or production fallback.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def nums(x):
    return " ".join(format(float(v), ".17g") for v in x)


def inertia(parent, mass, com, tensor):
    t = np.asarray(tensor)
    ET.SubElement(parent, "inertial", mass=str(mass), pos=nums(com),
                  fullinertia=nums([t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[0, 2], t[1, 2]]))


def model_xml(s, c):
    root = ET.Element("mujoco", model=f"isolated_reference_case_{c['id']}")
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false", fusestatic="false")
    option = ET.SubElement(root, "option", timestep=str(s["dt_s"]),
                           gravity=nums(c["gravity_m_s2"]), integrator="Euler",
                           cone="elliptic", solver="Newton", iterations="100", tolerance="1e-12")
    ET.SubElement(option, "flag", eulerdamp="disable")
    world = ET.SubElement(root, "worldbody")
    cid = c["id"]
    if cid in (1, 2, 3, 6):
        if cid in (1, 2, 3, 6):
            # Native finite backing slab, identical extents/top; NOT an infinite plane mismatch.
            ET.SubElement(world, "geom", type="box", size="1 1 .01", pos="0 0 -.01",
                          friction="1 0 0", condim="3", solref=".004 1", solimp=".9 .95 .001 .5 2")
        body = ET.SubElement(world, "body", name="body", pos=f"0 0 {c['z0_m']}")
        ET.SubElement(body, "freejoint")
        tensor = s["body"]["sphere_tensor_kg_m2" if cid == 6 else "box_tensor_kg_m2"]
        inertia(body, s["body"]["mass_kg"], [0, 0, 0], tensor)
        attrs = dict(type="sphere", size=str(s["body"]["sphere_radius_m"])) if cid == 6 else dict(type="box", size=nums(s["body"]["box_half_m"]))
        ET.SubElement(body, "geom", **attrs, friction="1 0 0", condim="3",
                      solref=".004 1", solimp=".9 .95 .001 .5 2")
    elif cid == 4:
        h = s["hinge"]
        body = ET.SubElement(world, "body", name="pendulum")
        inertia(body, h["mass_kg"], h["com_m"], h["tensor_kg_m2"])
        ET.SubElement(body, "joint", type="hinge", axis="0 1 0", limited="false",
                      armature="0", damping="0", frictionloss="0")
        ET.SubElement(body, "geom", type="box", pos=nums(h["com_m"]), size=nums(h["box_half_m"]), contype="0", conaffinity="0")
    elif cid == 5:
        ET.SubElement(world, "geom", type="box", size="1 1 .01", pos="0 0 -10", friction="1 0 0", condim="3")
        r = s["robot"]
        parent = world
        for i, link in enumerate(r["links"]):
            parent = ET.SubElement(parent, "body", name=f"link{i}", pos=nums(link["pos_m"]), quat=nums(link["quat_wxyz"]))
            inertia(parent, link["mass_kg"], link["com_m"], link["tensor_kg_m2"])
            ET.SubElement(parent, "joint", name=f"j{i}", type="hinge", axis="0 0 1",
                          limited="true", range=nums(r["limits_rad"][i]),
                          armature=str(r["armature_kg_m2"]), damping=str(r["damping_Nm_s_per_rad"]), frictionloss="0")
            # Contact masks remain enabled. Verify no contact; do not hide accidental overlap.
            ET.SubElement(parent, "geom", type="sphere", size=str(r["proxy_sphere_radius_m"]))
    return ET.tostring(root, encoding="unicode")


def schema(s):
    assert s["schema"] == "legophys-external-reference-v1"
    assert s["dt_s"] == .002 and [c["id"] for c in s["cases"]] == list(range(1, 7))
    assert all(0 < c["steps"] <= 1000 for c in s["cases"])
    assert sum(c["steps"] for c in s["cases"]) <= 6000
    assert s["robot"]["frictionloss_Nm"] == 0
    for tensor in [s["body"]["box_tensor_kg_m2"], s["body"]["sphere_tensor_kg_m2"], s["hinge"]["tensor_kg_m2"]] + [l["tensor_kg_m2"] for l in s["robot"]["links"]]:
        t = np.array(tensor)
        assert np.isfinite(t).all() and np.max(np.abs(t - t.T)) < 1e-16
        assert np.linalg.eigvalsh(t).min() > 0


def qrot(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def physical_robot(s, q, dq):
    """Independent SI geometric Jacobian energy and gravity, no Rust/MJ dynamics."""
    r = s["robot"]
    origin = np.zeros(3)
    rot = np.eye(3)
    origins, axes = [], []
    mass = np.eye(6) * r["armature_kg_m2"]
    potential = 0.
    gravity_bias = np.zeros(6)
    for i, link in enumerate(r["links"]):
        origin = origin + rot @ np.array(link["pos_m"])
        rot = rot @ qrot(link["quat_wxyz"]) @ Rotation.from_rotvec([0, 0, q[i]]).as_matrix()
        origins.append(origin.copy())
        axes.append(rot[:, 2].copy())
        com = origin + rot @ np.array(link["com_m"])
        jv, jw = np.zeros((3, 6)), np.zeros((3, 6))
        for j in range(i + 1):
            jw[:, j] = axes[j]
            jv[:, j] = np.cross(axes[j], com - origins[j])
        m = link["mass_kg"]
        tensor = rot @ np.array(link["tensor_kg_m2"]) @ rot.T
        mass += m * jv.T @ jv + jw.T @ tensor @ jw
        gravity_bias += jv.T @ np.array([0, 0, m * 9.81])
        potential += m * 9.81 * com[2]
    energy = .5 * np.asarray(dq) @ mass @ np.asarray(dq) + potential
    return mass, gravity_bias, energy


def robot_proxy_clearance(s, q):
    origin, rot = np.zeros(3), np.eye(3)
    origins = []
    for i, link in enumerate(s["robot"]["links"]):
        origin = origin + rot @ np.array(link["pos_m"])
        rot = rot @ qrot(link["quat_wxyz"]) @ Rotation.from_rotvec([0, 0, q[i]]).as_matrix()
        origins.append(origin.copy())
    radius = s["robot"]["proxy_sphere_radius_m"]
    return min([np.linalg.norm(a-b)-2*radius for i, a in enumerate(origins) for b in origins[:i]] + [a[2]+10-.01-radius for a in origins])


def setup(s, c):
    xml = model_xml(s, c)
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    if c["id"] in (1, 2, 3, 6):
        d.qvel[:3] = c["v0_m_s"]
    elif c["id"] == 4:
        d.qpos[0] = c["q0_rad"]
        d.qvel[0] = 0
    else:
        d.qpos[:] = c["q0_rad"]
        d.qvel[:] = 0
    return xml, m, d


def properties_check(s, c, m):
    """Compiled-property comparison only; never runs a dynamics step."""
    cid = c["id"]
    links = s["robot"]["links"] if cid == 5 else [dict(mass_kg=s["hinge"]["mass_kg"], com_m=s["hinge"]["com_m"], tensor_kg_m2=s["hinge"]["tensor_kg_m2"])] if cid == 4 else [dict(mass_kg=s["body"]["mass_kg"], com_m=[0, 0, 0], tensor_kg_m2=s["body"]["sphere_tensor_kg_m2" if cid == 6 else "box_tensor_kg_m2"])]
    errors = []
    for i, l in enumerate(links, 1):
        rot = qrot(m.body_iquat[i])
        tensor = rot @ np.diag(m.body_inertia[i]) @ rot.T
        err = dict(mass_kg=abs(m.body_mass[i]-l["mass_kg"]),
                   com_m=float(np.max(np.abs(m.body_ipos[i]-l["com_m"]))),
                   tensor_kg_m2=float(np.max(np.abs(tensor-np.array(l["tensor_kg_m2"])))))
        assert err["mass_kg"] < 1e-12 and err["com_m"] < 1e-12 and err["tensor_kg_m2"] < 1e-12, err
        errors.append(err)
    if cid == 5:
        assert np.max(np.abs(m.dof_armature-s["robot"]["armature_kg_m2"])) < 1e-14
        assert np.max(np.abs(m.dof_damping-s["robot"]["damping_Nm_s_per_rad"])) < 1e-14
        assert np.max(np.abs(m.dof_frictionloss)) == 0
        assert np.max(np.abs(m.jnt_range-s["robot"]["limits_rad"])) < 1e-14
    return errors


def observation(c, d, k, extra=None):
    v = dict(case=c["id"], step=k, contacts=int(d.ncon))
    if c["id"] in (1, 2, 3, 6):
        v.update(p=d.qpos[:3].tolist(), quat=d.qpos[3:7].tolist(), v=d.qvel[:3].tolist(), w=d.qvel[3:6].tolist())
    else:
        v.update(q=d.qpos.tolist(), dq=d.qvel.tolist())
    if extra:
        v.update(extra)
    return v


def run_mujoco(s, c, out):
    xml, m, d = setup(s, c)
    properties = properties_check(s, c, m)
    cid = c["id"]
    extras = {}
    if cid == 5:
        d.qfrc_applied[:] = c["command_Nm"]
    mj.mj_forward(m, d)
    if cid == 5:
        dense = np.zeros((6, 6))
        mj.mj_fullM(m, d, dense)
        physical_mass, physical_bias, _ = physical_robot(s, d.qpos, d.qvel)
        extras = dict(initial_mass_error_kg_m2=float(np.max(np.abs(dense-physical_mass))),
                      initial_gravity_bias_error_Nm=float(np.max(np.abs(d.qfrc_bias-physical_bias))),
                      initial_acceleration_error_rad_s2=float(np.max(np.abs(d.qacc-np.linalg.solve(physical_mass, np.array(c["command_Nm"])-physical_bias)))))
    rows = [observation(c, d, 0)]
    with (out / f"mujoco-case{cid}.jsonl").open("x") as f:
        f.write(json.dumps(rows[0], allow_nan=False)+"\n")
        for k in range(c["steps"]):
            applied = None
            if cid in (1, 2, 3, 6):
                d.xfrc_applied[1, :3] = c["force_N"]
                d.xfrc_applied[1, 3:] = [0, 0, c["torque_z_Nm"]]
            elif cid == 5:
                before = d.qvel.copy()
                u = np.array(c["command_Nm"])
                applied = np.clip(u-s["robot"]["damping_Nm_s_per_rad"]*before,
                                  -s["robot"]["torque_limit_Nm"], s["robot"]["torque_limit_Nm"])
                # Saturation must not occur in this authored open-loop fixture.
                assert np.max(np.abs(u-s["robot"]["damping_Nm_s_per_rad"]*before)) < s["robot"]["torque_limit_Nm"]
                d.qfrc_applied[:] = u
                assert np.max(np.abs(d.qfrc_applied+d.qfrc_passive-applied)) < 1e-12, "MJ total motor+damping torque mismatch"
            mj.mj_step(m, d)
            # Refresh derived contacts/diagnostics at the integrated pose. No integration here.
            mj.mj_forward(m, d)
            assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
            row = observation(c, d, k+1, dict(applied_motor_Nm=applied.tolist(), pre_dq=before.tolist()) if applied is not None else None)
            rows.append(row)
            f.write(json.dumps(row, allow_nan=False)+"\n")
            f.flush()
        warnings = {str(i): int(w.number) for i, w in enumerate(d.warning) if w.number}
    return rows, dict(properties=properties, warnings=warnings, **extras)


def maximum(rows, key):
    return np.array([r[key] for r in rows])


def bound(errors, tolerances):
    return all(v <= tolerances[k] for k, v in errors.items())


def evaluate(s, c, rust, ref, checks):
    cid = c["id"]
    dt = s["dt_s"]
    t = np.arange(len(ref))*dt
    tol = c["adequacy_bounds"]
    metrics = {}
    if cid in (1, 2):
        a = np.array(c["gravity_m_s2"])+np.array(c["force_N"])/s["body"]["mass_kg"]
        p0 = np.array([0, 0, c["z0_m"]])
        v0 = np.array(c["v0_m_s"])
        p = p0+t[:, None]*v0+.5*t[:, None]**2*a
        v = v0+t[:, None]*a
        metrics = dict(position_m=float(np.max(np.abs(maximum(ref, "p")-p))),
                       velocity_m_s=float(np.max(np.abs(maximum(ref, "v")-v))),
                       acceleration_m_s2=float(np.max(np.abs(np.diff(maximum(ref, "v"), axis=0)/dt-a))))
    elif cid == 3:
        alpha = c["torque_z_Nm"]/s["body"]["box_tensor_kg_m2"][2][2]
        w = maximum(ref, "w")[:, 2]
        angle = np.array([Rotation.from_quat([r["quat"][1], r["quat"][2], r["quat"][3], r["quat"][0]]).as_rotvec()[2] for r in ref])
        metrics = dict(angle_rad=float(np.max(np.abs(angle-.5*alpha*t*t))),
                       angular_velocity_rad_s=float(np.max(np.abs(w-alpha*t))),
                       angular_acceleration_rad_s2=float(np.max(np.abs(np.diff(w)/dt-alpha))))
    elif cid == 4:
        h = s["hinge"]
        length = -h["com_m"][2]
        moment = h["tensor_kg_m2"][1][1]+h["mass_kg"]*length**2
        factor = h["mass_kg"]*9.81*length
        sol = solve_ivp(lambda t, y: [y[1], -factor/moment*math.sin(y[0])], [0, t[-1]], [c["q0_rad"], 0], method="DOP853", t_eval=t, rtol=1e-12, atol=1e-13)
        assert sol.success
        q, dq = maximum(ref, "q")[:, 0], maximum(ref, "dq")[:, 0]
        energy = .5*moment*dq*dq+factor*(1-np.cos(q))
        metrics = dict(angle_rad=float(np.max(np.abs(q-sol.y[0]))),
                       angular_velocity_rad_s=float(np.max(np.abs(dq-sol.y[1]))),
                       relative_energy=float(np.max(np.abs(energy-energy[0]))/energy[0]))
        checks["independent_ode_nfev"] = sol.nfev
    elif cid == 5:
        q, dq = maximum(ref, "q"), maximum(ref, "dq")
        energies = np.array([physical_robot(s, a, b)[2] for a, b in zip(q, dq)])
        power = dq @ np.array(c["command_Nm"])-s["robot"]["damping_Nm_s_per_rad"]*np.sum(dq*dq, axis=1)
        work = np.concatenate(([0.], np.cumsum((power[1:]+power[:-1])*.5*dt)))
        metrics = {k: checks[k] for k in ("initial_mass_error_kg_m2", "initial_gravity_bias_error_Nm", "initial_acceleration_error_rad_s2")}
        metrics["energy_work_error_J"] = float(np.max(np.abs(energies-energies[0]-work)))
        checks["minimum_joint_limit_margin_rad"] = float(min(np.min(q-np.array(s["robot"]["limits_rad"])[:, 0]), np.min(np.array(s["robot"]["limits_rad"])[:, 1]-q)))
        checks["minimum_geometric_proxy_clearance_m"] = float(min(robot_proxy_clearance(s, a) for a in q))
        checks["rust_minimum_geometric_proxy_clearance_m"] = float(min(robot_proxy_clearance(s, a) for a in maximum(rust, "q")))
    else:
        radius = s["body"]["sphere_radius_m"]
        mass = s["body"]["mass_kg"]
        moment = s["body"]["sphere_tensor_kg_m2"][1][1]
        expected_v = c["v0_m_s"][0]-9.81*t
        expected_w = mass*9.81*radius/moment*t
        v, w, p = maximum(ref, "v"), maximum(ref, "w"), maximum(ref, "p")
        metrics = dict(velocity_m_s=float(np.max(np.abs(v[:, 0]-expected_v))),
                       angular_velocity_rad_s=float(np.max(np.abs(w[:, 1]-expected_w))),
                       horizontal_position_m=float(np.max(np.abs(p[:, 0]-(c["v0_m_s"][0]*t-.5*9.81*t*t)))),
                       normal_momentum_error_kg_m_s=float(np.max(np.abs(mass*v[:, 2]))),
                       height_error_m=float(np.max(np.abs(p[:, 2]-radius))))
        checks["min_surface_slip_m_s"] = float(np.min(v[:, 0]-radius*w[:, 1]))
        checks["min_com_speed_m_s"] = float(np.min(v[:, 0]))
    no_contact = cid == 6 or all(r["contacts"] == 0 for r in ref)
    adequate = bound(metrics, tol) and no_contact and not checks["warnings"]
    if cid == 5:
        adequate &= checks["minimum_joint_limit_margin_rad"] > 1e-6 and checks["minimum_geometric_proxy_clearance_m"] > 1e-5
    if cid == 6:
        adequate &= checks["min_surface_slip_m_s"] > .5 and checks["min_com_speed_m_s"] > 1.5
    parity_metrics = {}
    if rust:
        if cid in (1, 2):
            parity_metrics = dict(position_m=float(np.max(np.abs(maximum(rust, "p")-maximum(ref, "p")))), velocity_m_s=float(np.max(np.abs(maximum(rust, "v")-maximum(ref, "v")))))
        elif cid == 3:
            angles = []
            for a, b in zip(rust, ref):
                ar = Rotation.from_quat(np.array(a["quat"])[[1, 2, 3, 0]])
                br = Rotation.from_quat(np.array(b["quat"])[[1, 2, 3, 0]])
                angles.append((ar*br.inv()).magnitude())
            parity_metrics = dict(angle_rad=float(max(angles)), angular_velocity_rad_s=float(np.max(np.abs(maximum(rust, "w")-maximum(ref, "w")))))
        elif cid == 5:
            parity_metrics = dict(angle_rad=float(np.max(np.abs(maximum(rust, "q")-maximum(ref, "q")))), angular_velocity_rad_s=float(np.max(np.abs(maximum(rust, "dq")-maximum(ref, "dq")))), applied_torque_Nm=float(np.max(np.abs(maximum(rust[1:], "applied_motor_Nm")-maximum(ref[1:], "applied_motor_Nm")))))
        else:
            parity_metrics = dict(position_m=float(np.max(np.abs(maximum(rust, "p")-maximum(ref, "p")))), velocity_m_s=float(np.max(np.abs(maximum(rust, "v")-maximum(ref, "v")))), angular_velocity_rad_s=float(np.max(np.abs(maximum(rust, "w")-maximum(ref, "w")))))
    result = dict(case=cid, name=c["name"], reference_adequacy="adequate" if adequate else "unsuitable",
                  adequacy_errors=metrics, adequacy_bounds=tol, independent_checks=checks,
                  rust_parity="not assessable" if not adequate or not rust else "pass" if bound(parity_metrics, c["parity_bounds"]) else "fail",
                  parity_errors=parity_metrics, parity_bounds=c["parity_bounds"], rust_steps=c["steps"] if rust else 0, mujoco_steps=c["steps"])
    if cid == 4:
        result["coverage_gap"] = "Actual Arm::load requires six hinges. Single-hinge adapter absent; no fake embedding."
    if cid == 5:
        result["coverage_gap"] = "Authored controlled six-joint dynamics; dry friction excluded in both fixtures. Canonical .052 Nm frictionloss unsupported by Rust; NOT canonical SO101 qualification."
    return result


def pins():
    package = Path(mj.__file__).parent
    paths = [Path(mj.__file__)] + sorted(package.glob("libmujoco.so*")) + sorted(package.glob("_functions*.so"))
    return dict(python=sys.version, python_executable=sys.executable, python_binary_sha256=digest(Path(sys.executable).resolve()), mujoco=mj.__version__,
                numpy=np.__version__, scipy=scipy.__version__, package_files={str(p): digest(p) for p in paths})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "pure"])
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--binary-sha256")
    p.add_argument("--robot-xml", type=Path)
    args = p.parse_args()
    s = json.loads(args.spec.read_text())
    schema(s)
    if args.mode == "pure":
        # Analytical identity tests and outcome grading, no MuJoCo dynamics.
        assert not bound({"a": 1.01}, {"a": 1})
        assert bound({"a": 1}, {"a": 1})
        m, g, e = physical_robot(s, np.array(s["cases"][4]["q0_rad"]), np.zeros(6))
        assert np.linalg.eigvalsh(m).min() >= s["robot"]["armature_kg_m2"]-1e-14
        assert np.isfinite(g).all() and math.isfinite(e)
        for bad in ["schema", "dt_s"]:
            b = dict(s); b[bad] = None
            try:
                schema(b)
            except AssertionError:
                pass
            else:
                raise AssertionError("schema negative accepted")
        c = s["cases"][0]
        ref = []
        for k in range(c["steps"]+1):
            t = k*s["dt_s"]
            ref.append(dict(p=[0, 0, c["z0_m"]-.5*9.81*t*t], v=[0, 0, -9.81*t+.1], contacts=0))
        unsuitable = evaluate(s, c, ref, ref, dict(warnings={}))
        assert unsuitable["reference_adequacy"] == "unsuitable" and unsuitable["rust_parity"] == "not assessable"
        print("PURE PASS: bounds, tensor/SPD, independent energy/gravity, malformed schema, unsuitable-reference cannot RustPASS; ZERO engine integration")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        checks = []
        for c in s["cases"]:
            xml, m, d = setup(s, c)
            with (args.out/f"case{c['id']}.xml").open("x") as f:
                f.write(xml+"\n")
            checks.append(dict(case=c["id"], nq=m.nq, nv=m.nv, properties=properties_check(s, c, m)))
        save(args.out/"setup.json", dict(versions=pins(), setup=checks, integration_steps=0, spec_sha256=digest(args.spec)))
        print("SETUP PASS: six compiled fixtures/properties; ZERO integration")
        return
    # Exclusive durable marker makes uncertain delivery non-repeatable, even on failure.
    start = dict(status="started", spec_sha256=digest(args.spec), versions=pins(),
                 binary=str(args.binary), binary_sha256=digest(args.binary),
                 robot_xml=str(args.robot_xml), robot_xml_sha256=digest(args.robot_xml),
                 declared_mujoco_steps=sum(c["steps"] for c in s["cases"]),
                 declared_rust_steps=sum(c["steps"] for c in s["cases"] if c["id"] != 4))
    assert start["binary_sha256"] == args.binary_sha256
    assert start["robot_xml_sha256"] == s["robot_source_sha256"]
    assert mj.__version__ == s["mujoco_version"]
    save(args.out/"STARTED.json", start)
    results = []
    begun = time.monotonic()
    try:
        env = dict(os.environ, LEGOPHYS_REFERENCE_OUTPUT=str(args.out), LEGOPHYS_REFERENCE_SPEC=str(args.spec.resolve()), LEGOPHYS_REFERENCE_ROBOT_XML=str(args.robot_xml.resolve()))
        with (args.out/"rust-command.log").open("x") as f:
            command = [str(args.binary), "--exact", "pile::reference_suite::reference_suite_frozen_baseline", "--ignored", "--nocapture", "--test-threads=1"]
            save(args.out/"rust-command.json", command)
            subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=120)
        rust_all = [json.loads(line) for line in (args.out/"rust-states.jsonl").read_text().splitlines()]
        for c in s["cases"]:
            cid = c["id"]
            rust = [r for r in rust_all if r["case"] == cid and "step" in r]
            assert len(rust) == (0 if cid == 4 else c["steps"]+1)
            ref, checks = run_mujoco(s, c, args.out)
            result = evaluate(s, c, rust, ref, checks)
            results.append(result)
            save(args.out/f"outcome-case{cid}.json", result)
            print(f"case {cid}: reference={result['reference_adequacy']}, Rust={result['rust_parity']}", flush=True)
        save(args.out/"COMPLETE.json", dict(status="complete", elapsed_s=time.monotonic()-begun, cases=results,
             original_grasp_slip="RED preserved; engine NOT fully qualified", first_adequate_reference_failure=next((r["case"] for r in results if r["reference_adequacy"] == "adequate" and r["rust_parity"] == "fail"), None)))
    except BaseException:
        save(args.out/"STOPPED.json", dict(status="stopped_no_retry", elapsed_s=time.monotonic()-begun, completed_outcomes=results, error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
