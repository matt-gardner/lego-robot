"""Independent support bounds for the primitive spike and full-rate hold audit."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from legophys import World

from demo import MODEL, TAPE, certify_batch, live_clearance


def rotation(q):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, q)
    return result.reshape(3, 3)


def feature_bound(poses):
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    a, b = [rotation(p[3:]) for p in poses]
    center = poses[0, :3] + a @ model.geom_pos[8]
    box = poses[1, :3] + b @ model.geom_pos[2]
    axes = b @ rotation(model.geom_quat[2])
    axis = a[:, 2]
    radius, half = model.geom_size[8, :2]
    assert model.geom(8).name == "cylinder_1" and model.geom(2).name == "box_3"

    # Every tested direction is an upper bound on minimum translation
    # depth; even one positive gap certifies disjoint material.
    def gap(n):
        axial = abs(n @ axis)
        extent = half*axial + radius*np.sqrt(np.maximum(0, 1-axial**2))
        return np.abs(n @ (box-center)) - np.abs(n @ axes) @ model.geom_size[2] - extent

    angle = np.arange(65536) * (2*np.pi/65536)
    best = -np.inf
    for basis in (a, axes):
        for i in range(3):
            directions = (np.cos(angle)[:, None]*basis[:, i] +
                          np.sin(angle)[:, None]*basis[:, (i+1) % 3])
            best = max(best, gap(directions).max())
    return best*1000


def check_insertion(p):
    assert np.isnan(p[499, 40]).all()
    wall, tube = p[500, [38, 40]]
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    box_id = model.geom("box_2").id
    tube_id = model.geom("tube_1").id
    # Test a point strictly in the annular material, not the outer hull.
    point = np.array([10.64745201, 0.91159083, -6.8])
    local = point - model.geom_pos[tube_id]*1000
    radial = np.linalg.norm(local[:2])
    outer, half = model.geom_size[tube_id, :2]*1000
    inner = model.geom_user[tube_id, 0]*1000
    tube_clearance = min(radial-inner, outer-radial, half-abs(local[2]))
    xyz = (tube[:3]-wall[:3])*1000 + rotation(tube[3:]) @ point
    box = rotation(model.geom_quat[box_id]).T @ (
        rotation(wall[3:]).T @ xyz - model.geom_pos[box_id]*1000)
    wall_clearance = np.min(model.geom_size[box_id]*1000 - np.abs(box))
    print("insertion interior margins mm", tube_clearance, wall_clearance)
    assert tube_clearance > 0.399 and wall_clearance > 0.799


def audit(folder):
    trace = np.load(folder / "poses.npz")
    p = trace["xyz_m_wxyz"]
    t = trace["time_s"]
    mixed = p.shape[1] == 20
    rate = 2000 if mixed else 500
    assert p.shape == (9*rate+1, 20 if mixed else 100, 7)
    np.testing.assert_allclose(t, np.arange(len(p))/rate, atol=1e-12, rtol=0)
    hold = p[round(5.4*rate):]
    assert np.isfinite(hold).all()
    chord = np.minimum(np.linalg.norm(hold[:, :, 3:]-hold[0, :, 3:], axis=2),
                       np.linalg.norm(hold[:, :, 3:]+hold[0, :, 3:], axis=2))
    print("hold", hold.shape, "changed float bits", np.count_nonzero(
        hold.view(np.uint64) != hold[0].view(np.uint64)), "max rotation rad",
        4*np.arcsin(chord.max()/2))
    if mixed:
        assert np.isfinite(p).all() and (p[0, :, 2]-hold[0, :, 2]).min() > 0.04
        return
    meta = json.loads((folder / "demo.json").read_text())
    if meta.get("version") == 3:
        model = mujoco.MjModel.from_xml_path(str(MODEL))
        world = World.primitive_3001()
        previous = 0
        for event, saved in zip(json.loads(TAPE.read_text())["events"], meta["spawns"], strict=True):
            step = round(event["simulation_time_s"]*rate)
            assert step == saved["tick"]
            world.step(step-previous)
            old = world.poses()
            placements = event["placements"]
            live_clearance(old, placements)
            assert certify_batch(model, old, placements) > 0
            for item, original in zip(placements, saved["placements"], strict=True):
                assert item["position_m"] == original["xyz_m"] and item["quaternion"] == original["wxyz"]
            world.add_event(json.dumps(placements))
            np.testing.assert_array_equal(world.poses(), p[step, :event["count"]])
            world.step(1)
            assert all(gap >= 0 for _, b, gap in world.contacts() if b > len(old))
            previous = step+1
        world.step(len(p)-1-previous)
        np.testing.assert_array_equal(world.poses(), p[-1])
        print("certified and replayed all 100 insertions and final poses")
        return
    check_insertion(p)
    tick = 1466
    world = World.primitive_3001()
    previous = 0
    for e in json.loads(TAPE.read_text())["events"]:
        step = round(e["simulation_time_s"]*rate)
        world.step(step-previous)
        previous = step
        world.add_event(json.dumps(e["placements"]))
    world.step(tick-previous)
    np.testing.assert_array_equal(world.poses(), p[tick])
    world.step(1)
    pair = p[tick, [5, 15]]
    cold = World.primitive_3001()
    for row in pair:
        cold.add(row[:3], row[3:])
    cold.step(1)
    warm_feature = world.deepest_feature(6, 16)
    cold_feature = cold.deepest_feature(1, 2)
    print("warm", warm_feature, "cold", cold_feature)
    bound = feature_bound(pair)
    print("stud/box separating gap lower bound mm", bound)
    assert bound > -0.001
    assert warm_feature[:2] == cold_feature[:2] == (9, 4)
    assert abs(warm_feature[2] - cold_feature[2]) < 1e-8
    assert -1e-5 < warm_feature[2] < 0
    print("poses", pair.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
