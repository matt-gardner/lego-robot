"""Compare repeated-part piles with unchanged production drop/contact physics."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from so101.benchmark_pile_physics import pose_drift
from so101.lego_scene import capture_scene_state, settle_data
from so101.pile_pool import atomic_json
from so101.pile_task_generator import TABLE_Z, drop_pieces_airborne


def pile_xml(template: str, count: int) -> str:
    if count <= 0:
        raise ValueError("Piece count must be positive")
    source = ET.fromstring(template)
    root = ET.fromstring("""<mujoco><compiler angle="radian" autolimits="true"/>
    <size memory="1G"/><option timestep=".001" integrator="implicitfast" jacobian="sparse"/>
    <visual><global offwidth="1024" offheight="768"/></visual><worldbody/></mujoco>""")
    root.insert(2, copy.deepcopy(source.find("asset")))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="table", type="plane", size=".4 .4 .01",
                  pos=f"0 0 {TABLE_Z}", rgba=".6 .58 .54 1", friction="1 .005 .0001",
                  solref=".002 1", solimp=".99 .999 .0001 .5 2")
    palette = (".8 .1 .08 1", ".04 .35 .75 1", ".95 .7 .06 1", ".04 .5 .25 1")
    for index in range(count):
        body = copy.deepcopy(source.find("worldbody/body"))
        name = f"object_{index:05d}"
        body.set("name", name)
        body.set("pos", f"{10 + index} 0 1")
        for node in body.iter():
            if node is not body and node.get("name"):
                node.set("name", name + "__" + node.get("name"))
            if (node.tag == "geom" and node.get("contype") == "0"
                    and node.get("conaffinity") == "0"):
                node.set("rgba", palette[index % len(palette)])
        world.append(body)
    return ET.tostring(root, encoding="unicode")


def seating_check(template: str) -> dict:
    from so101.layered_collision import section_polygons

    mesh = ET.fromstring(template).find("asset/mesh[@name='visual_0']")
    if mesh is None or mesh.get("file"):
        raise ValueError("Expected the inline 3001 visual surface")
    vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
    faces = np.fromstring(mesh.get("face"), sep=" ", dtype=int).reshape(-1, 3)
    levels = np.unique(vertices[:, 2])
    if len(levels) < 2:
        raise ValueError("Expected a nonzero-height upper stud layer")
    profiles = section_polygons(vertices[faces], float(np.mean(levels[-2:])))
    stud = min(profiles, key=lambda p: p.centroid.x**2 + p.centroid.y**2)
    if stud.interiors or abs(stud.area - stud.convex_hull.area) > 1e-14:
        raise ValueError("Expected a convex stud in the 3001 uppermost visual layer")
    outline = np.asarray(stud.exterior.coords)[:-1] - [stud.centroid.x, stud.centroid.y]
    height = float(levels[-1] - levels[-2])
    stud_points = np.concatenate([
        np.column_stack((outline, np.full(len(outline), z))) for z in (-height / 2, height / 2)])
    results = []
    for radius, shape in ((.0023, "cylinder"), (.0024, "cylinder"),
                          (float(np.max(np.linalg.norm(outline, axis=1))), "source-stud")):
        source = ET.fromstring(template)
        root = ET.fromstring("""<mujoco><compiler angle="radian"/><option timestep=".001"
        integrator="implicitfast"/><worldbody/><actuator/></mujoco>""")
        root.insert(1, copy.deepcopy(source.find("asset")))
        body = copy.deepcopy(source.find("worldbody/body"))
        body.set("pos", "0 0 0")
        body.set("quat", "1 0 0 0")
        for joint in list(body.findall("freejoint")):
            body.remove(joint)
        world = root.find("worldbody")
        world.append(body)
        probe = ET.SubElement(world, "body", name="seating_probe", pos="0 0 -.012")
        ET.SubElement(probe, "joint", name="probe_z", type="slide", axis="0 0 1")
        probe_geometry = {"type": "cylinder", "size": f"{radius} .0008"}
        if shape == "source-stud":
            ET.SubElement(root.find("asset"), "mesh", name="probe_mesh",
                          vertex=" ".join(f"{value:.12g}" for value in stud_points.flat))
            probe_geometry = {"type": "mesh", "mesh": "probe_mesh"}
        ET.SubElement(probe, "geom", name="probe_geom", **probe_geometry,
                      mass=".001", friction=".5 .005 .0001",
                      solref=".005 1", solimp=".9 .95 .001 .5 2")
        ET.SubElement(root.find("actuator"), "position", joint="probe_z", kp="1000", kv="1",
                      forcerange="-.05 .05", ctrlrange="0 .0105")
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        maximum_penetration = 0.
        maximum_force = 0.
        for step in range(1500):
            data.ctrl[0] = .0095 * min(1., (step + 1) / 1000)
            mujoco.mj_step(model, data)
            maximum_penetration = max(maximum_penetration,
                                      max(0., -float(np.min(data.contact.dist, initial=0.))))
            maximum_force = max(maximum_force, abs(float(data.actuator_force[0])))
            if any(warning.number for warning in data.warning):
                raise RuntimeError("MuJoCo warning during stud seating check")
        final = float(data.qpos[0])
        data.qpos[0] = .0115
        mujoco.mj_forward(model, data)
        results.append({
            "probe_radius_m": radius, "probe_shape": shape,
            "probe_height_m": height if shape == "source-stud" else .0016,
            "tube_center_local_xy_m": [0., 0.],
            "target_translation_m": .0095, "final_translation_m": final,
            "target_error_m": .0095 - final, "maximum_penetration_m": maximum_penetration,
            "maximum_actuator_force_n": maximum_force,
            "seated_within_0_2mm": abs(final - .0095) < .0002,
            "roof_blocks_overtravel": bool(data.ncon),
        })
    return {"scope": "3001 central underside tube; clearance cylinders and original polygonal stud; not clutch qualification",
            "runs": results}


def render(model: mujoco.MjModel, data: mujoco.MjData, output: Path) -> None:
    from PIL import Image

    model.stat.extent = .3  # Inactive bodies started far away; their extent clips this close camera.
    model.vis.global_.offwidth, model.vis.global_.offheight = 1024, 768
    model.vis.headlight.ambient[:] = .4
    model.vis.headlight.diffuse[:] = .7
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, TABLE_Z + .025]
    camera.distance, camera.azimuth, camera.elevation = .36, 135, -40
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    with mujoco.Renderer(model, height=768, width=1024) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=options)
        image = renderer.render()
        if not np.any(image):
            raise RuntimeError("Pile render is entirely black")
        Image.fromarray(image).save(output)


def run(template: Path, output: Path, *, count: int = 100, seed: int = 20261213,
        replay: Path | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    source = template.read_text()
    xml = pile_xml(source, count)
    model = mujoco.MjModel.from_xml_string(xml)
    plan = {"seed": seed, "sequence": 0, "scene_id": f"solid-brick-{seed}-{count}",
            "catalog_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "objects": [{"instance_id": f"object_{index:05d}", "part_id": "3001"}
                        for index in range(count)]}
    sim = SimpleNamespace(model=model, data=mujoco.MjData(model), xml=xml, plan=plan,
                          scene_origin=np.array([0., 0., TABLE_Z]))
    events = None
    if replay is not None:
        saved = json.loads(replay.read_text())
        if saved["seed"] != seed or saved["count"] != count:
            raise ValueError("Replay seed/count does not match the pile")
        events = saved["events"]
    receipt = {"template": str(template.resolve()), "template_sha256": plan["catalog_sha256"],
               "pid": os.getpid(), "count": count, "seed": seed, "status": "dropping",
               "mujoco_version": mujoco.__version__,
               "drop_replay": str(replay.resolve()) if replay else None}
    atomic_json(output / "status.json", receipt)
    original_step = mujoco.mj_step
    phase = "drop"
    metrics = {}
    last_progress = time.monotonic()

    def step(model, data, *args, **kwargs):
        nonlocal last_progress
        started = time.perf_counter()
        result = original_step(model, data, *args, **kwargs)
        elapsed = time.perf_counter() - started
        stats = metrics.setdefault(phase, {"native_step_wall_seconds": 0., "steps": 0,
                                          "maximum_contacts": 0, "maximum_penetration_m": 0.})
        stats["native_step_wall_seconds"] += elapsed
        stats["steps"] += 1
        stats["maximum_contacts"] = max(stats["maximum_contacts"], int(data.ncon))
        stats["maximum_penetration_m"] = max(
            stats["maximum_penetration_m"], max(0., -float(np.min(data.contact.dist, initial=0.))))
        if not np.isfinite(data.qpos).all() or np.any(data.warning.number):
            raise RuntimeError(f"Non-finite physics or MuJoCo warning during {phase}")
        if time.monotonic() - last_progress > 30:
            receipt.update(simulation_seconds=float(data.time), metrics=metrics)
            atomic_json(output / "status.json", receipt)
            last_progress = time.monotonic()
        return result

    def save_state(name, status):
        mujoco.mj_saveModel(sim.model, str(output / f"{name}.mjb"))
        atomic_json(output / f"{name}-state.json",
                    capture_scene_state(sim.model, sim.data, sim.xml, plan, status=status))

    with patch.object(mujoco, "mj_step", step):
        started = time.perf_counter()
        drop_pieces_airborne(sim, replay_events=events)
        receipt["drop_wall_seconds"] = time.perf_counter() - started
        (output / "model.xml").write_text(sim.xml)
        atomic_json(output / "drops.json", {"seed": seed, "count": count,
                                          "events": plan["airborne_spawn_events"]})
        save_state("post-drop", "post-drop")
        phase = "settle"
        receipt["status"] = "settling"
        atomic_json(output / "status.json", receipt)
        started = time.perf_counter()
        try:
            _, _, settled = settle_data(
                sim.model, sim.data, sim.xml, plan, stationary_seconds=1.,
                velocity_tolerance=.001, stationarity_metric="displacement-v3",
                final_contact_only=True, contact_limit_m=.002,
                final_shift_allowance=max(3, count // 10), final_shift_limit_m=.005,
                final_extension_seconds=2., final_extension_count=3)
        except ValueError as error:
            if not str(error).startswith((
                    "Catalog scene did not settle before physics timeout:",
                    "Settled scene contact penetration exceeded limit:",
                    "MuJoCo emitted a warning while settling catalog scene",
                    "Non-finite catalog scene physics")):
                raise
            receipt.update(settle_status="rejected", settle_reason=str(error))
        else:
            receipt.update(settle_status="settled", stationarity=settled["stationarity"])
        receipt["settle_wall_seconds"] = time.perf_counter() - started
        save_state("settled", receipt["settle_status"])
        phase = "hold"
        receipt["status"] = "holding"
        atomic_json(output / "status.json", receipt)
        initial = sim.data.qpos.reshape(count, 7).copy()
        maximum_translation, maximum_rotation = np.zeros(count), np.zeros(count)
        trace = []
        start_time = float(sim.data.time)
        started = time.perf_counter()
        next_sample = start_time
        while sim.data.time - start_time < 10:
            mujoco.mj_step(sim.model, sim.data)
            if sim.data.time >= next_sample or sim.data.time - start_time >= 10:
                translation, rotation = pose_drift(initial, sim.data.qpos.reshape(count, 7))
                maximum_translation = np.maximum(maximum_translation, translation)
                maximum_rotation = np.maximum(maximum_rotation, rotation)
                trace.append({"seconds": float(sim.data.time - start_time),
                              "maximum_translation_m": float(max(translation)),
                              "maximum_rotation_rad": float(max(rotation)),
                              "contacts": int(sim.data.ncon)})
                next_sample = float(sim.data.time) + .05
        receipt["hold_wall_seconds"] = time.perf_counter() - started
        save_state("held", "hold-complete")
    receipt.update(
        status="physics-complete-render-pending", metrics=metrics, trace=trace,
        collision_geoms=int(np.count_nonzero(sim.model.geom_contype | sim.model.geom_conaffinity)),
        pieces=[{"instance_id": f"object_{i:05d}", "maximum_translation_m": float(maximum_translation[i]),
                 "maximum_rotation_rad": float(maximum_rotation[i])} for i in range(count)],
        translation_quantiles_m={str(q): float(np.quantile(maximum_translation, q))
                                 for q in (.5, .9, .95, 1.)},
        rotation_quantiles_rad={str(q): float(np.quantile(maximum_rotation, q))
                                for q in (.5, .9, .95, 1.)})
    atomic_json(output / "result.json", receipt)
    render(sim.model, sim.data, output / "pile.png")
    receipt["status"] = "complete"
    atomic_json(output / "result.json", receipt)
    atomic_json(output / "status.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--drop-events", type=Path)
    parser.add_argument("--seating-only", action="store_true")
    args = parser.parse_args()
    if args.seating_only:
        if args.output.exists():
            parser.error("Output exists; use a new versioned path")
        atomic_json(args.output, seating_check(args.template.read_text()))
    else:
        run(args.template, args.output, count=args.count, seed=args.seed, replay=args.drop_events)


if __name__ == "__main__":
    main()
