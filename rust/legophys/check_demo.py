"""Independent support bounds for the primitive spike and full-rate hold audit."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from legophys import World

from demo import MODEL, TAPE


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
