"""Installed-wheel settlement lifecycle and noninterference checks (no sleep/freeze)."""
import argparse
import itertools
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from legophys import World
from legophys.mjcf_scene import load
from check_api import state


def supported_world():
    # 10 mm cube resting on the benchmark table at z=-3 mm.
    w = World([list(itertools.product([-.005, .005], repeat=3))])
    w.add([0, 0, .002], [1, 0, 0, 0])
    return w


def check():
    w = supported_world()
    assert w.settlement()['status'] == 'disabled'
    shadow = World.restore(w.save())
    w.configure_settlement(.007, 1e-4)
    config = w.settlement()
    assert config['required_ticks'] == 4 and config['required_s'] >= .007
    w.step(0)
    assert w.settlement() == config
    w.step(3)
    assert w.settlement()['status'] == 'insufficient_time'
    w.step(1)
    shadow.step(4)
    assert state(w) == state(shadow)
    full = w.settlement()
    assert full['settled'] and full['complete'] and full['finite'], full
    before = w.save()
    for _ in range(3):
        assert w.settlement() == full  # No reads can manufacture time or motion.
        envelope = w.settlement(criterion='envelope')
        assert envelope['criterion'] == 'envelope' and envelope['envelope_settled']
        assert envelope['path_status'] == full['path_status']
        assert envelope['observed_poses'] == envelope['observed_ticks'] + 1
        assert envelope['worst_envelope_m'] <= envelope['max_motion_m']
    try:
        w.settlement(criterion='endpoint')
    except ValueError:
        pass
    else:
        raise AssertionError('unsupported criterion silently accepted')
    assert before == w.save()
    for window, limit in [(0, 1e-4), (-1, 1e-4), (float('nan'), 1e-4),
                           (1, float('inf')), (1, -1), (1e20, 1e-4)]:
        try:
            w.configure_settlement(window, limit)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid configuration accepted')
        assert w.settlement() == full and w.save() == before
    for invalid in (b'not snapshot', before[:10], b'LEGOPHYS\x00\x02' + before[10:],
                    b'LEGOPHYS\x00\x03' + before[10:], b'LEGOPHYS\x00\x04' + before[10:]):
        try:
            w.reset(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid/incompatible reset accepted')
        assert w.settlement() == full and w.save() == before
    restored = World.restore(before)
    assert (restored.poses(), restored.velocities(), restored.tick) == (w.poses(), w.velocities(), w.tick)
    assert not restored.contacts()  # What the last tick found is not saved.
    assert restored.settlement()['last_invalidation'] == 'restore'
    assert restored.settlement()['observed_ticks'] == 0 and not restored.settlement()['settled']
    epoch = w.settlement()['epoch']
    w.reset(before)
    assert w.settlement()['epoch'] > epoch
    assert w.settlement()['last_invalidation'] == 'reset'
    assert w.settlement()['observed_ticks'] == 0 and not w.settlement()['settled']
    w.step(4)
    restored.step(4)
    assert state(restored) == state(w)
    assert w.settlement()['settled']
    epoch = w.settlement()['epoch']
    w.add([.1, 0, .002], [1, 0, 0, 0])
    spawned = w.settlement()
    assert spawned['epoch'] > epoch and spawned['body_count'] == 2
    assert spawned['last_invalidation'] == 'spawn' and spawned['observed_ticks'] == 0
    assert not spawned['settled']
    w.step(1000)
    assert w.settlement()['observed_ticks'] == 4  # Bounded by window, not runtime.
    assert w.settlement()['settled']
    w.clear_settlement()
    assert not w.settlement()['settled'] and w.settlement()['last_invalidation'] == 'cleared'
    assert w.settlement()['observed_ticks'] == 0
    empty = World.primitive_3001()
    empty.configure_settlement(.002)
    empty.step(1)
    assert empty.settlement()['status'] == 'empty_world'
    print('Settlement API: full actual-dt window, read-only diagnostics, bounded storage, '
          'fail-atomic config/reset, incompatible snapshot, spawn/reset/restore clearing, '
          'and exact physical noninterference passed')


def check_radii(path, assets, qpos, report):
    """Check transformed collider samples about the same tracked body/link origin.

    Mesh vertices and all box corners are exhaustive; curved primitives use
    directional samples. Rust separately verifies the enclosing compound AABB.
    """
    tree = ET.parse(path)
    tree.find('compiler').set('meshdir', str(assets))
    model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_forward(model, data)  # Mapping only, never dynamics.
    directions = np.array(list(itertools.product([-1., 0., 1.], repeat=3)))
    directions = directions[np.linalg.norm(directions, axis=1) > 0]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    fixed_children = samples = 0
    for body in report['bodies']:
        owner = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body['name'])
        assert owner > 0
        for g in np.flatnonzero(((model.geom_contype | model.geom_conaffinity) != 0)
                                & (model.body_weldid[model.geom_bodyid] == owner)):
            kind, size = model.geom_type[g], model.geom_size[g]
            if kind == mj.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start = model.mesh_vertadr[mesh]
                points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                points = np.array(list(itertools.product([-1., 1.], repeat=3))) * size
            elif kind == mj.mjtGeom.mjGEOM_SPHERE:
                points = directions * size[0]
            elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
                points = np.concatenate([directions * size[0] + [0, 0, z]
                                         for z in (-size[1], size[1])])
            elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
                angle = np.arange(64) * (2*np.pi/64)
                points = np.array([[size[0]*np.cos(a), size[0]*np.sin(a), z]
                                   for a in angle for z in (-size[1], size[1])])
            else:
                raise AssertionError(f'unchecked collider kind {kind}')
            relative = points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - data.xpos[owner]
            assert np.linalg.norm(relative, axis=1).max() <= body['radius_m'] + 1e-8, body
            samples += len(points)
            fixed_children += int(model.geom_bodyid[g] != owner)
    assert samples > 0 and fixed_children > 0
    print(f'Collision radii: {samples} transformed samples, including {fixed_children} fixed-child colliders passed')


def mixed(trace_path):
    trace = json.loads(trace_path.read_text())
    collection = trace_path.parents[2]
    path = collection / 'families' / Path(trace['entry']['root']).name / 'model.xml'
    assets = collection.parents[1] / 'assets/robot-model/assets'
    w, names, _, _ = load(path, assets, trace['rows'][0]['pre_qpos'])
    shadow = World.restore(w.save())
    w.configure_settlement(.0011)
    report = w.settlement()
    assert report['required_ticks'] == 3 and report['required_s'] >= .0011
    assert report['body_count'] == len(names) + 6
    assert [b['name'] for b in report['bodies'][:len(names)]] == names
    assert [b['id'] for b in report['bodies'][:len(names)]] == list(range(1, len(names)+1))
    assert [b['name'] for b in report['bodies'][len(names):]] == w.mapping()['link_names']
    assert [b['id'] for b in report['bodies'][len(names):]] == list(range(6))
    assert all(b['radius_m'] > 0 and b['finite'] for b in report['bodies'])
    assert all(b['kind'] == 'arm_link' for b in report['bodies'][len(names):])
    check_radii(path, assets, trace['rows'][0]['pre_qpos'], report)
    for count in (2, 1, 10):
        w.step(count)
        shadow.step(count)
        assert state(w) == state(shadow)
    assert w.settlement()['complete'] and w.settlement()['observed_ticks'] == 3
    print('Mixed-scene settlement: all free bodies and six links, stable identity/radius, '
          '0.5ms tick coverage and unchanged physical continuation passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', nargs='?', type=Path)
    args = parser.parse_args()
    check()
    if args.trace:
        mixed(args.trace.resolve())
