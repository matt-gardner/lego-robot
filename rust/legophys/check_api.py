"""Focused installed-wheel contract checks; optional canonical accepted trace fixture."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from legophys import World
from legophys.mjcf_scene import load


def state(w):
    return (w.dt, w.tick, w.time, w.mapping(), w.poses(), w.velocities(), w.joints(),
            w.joint_velocities(), w.arm_poses(), w.arm_velocities(), w.contacts(),
            w.arm_contacts(), w.self_contacts(), w.current_contacts(),
            w.current_arm_contacts(), w.current_self_contacts(),
            [w.jaw_loads(i) for i in range(1, len(w.poses()) + 1)], w.jaw_balance())


def continuation(w):
    snapshot = w.save()
    initial = state(w)
    for invalid in (b'not a snapshot', snapshot[:10]):
        try:
            w.reset(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid reset accepted')
        assert state(w) == initial and w.save() == snapshot  # Fail-atomic.
    copy = World.restore(snapshot)
    assert initial == state(copy)
    probe = World.primitive_3001()
    probe.reset(snapshot)  # Also restores a compiled world's nonbenchmark dt.
    assert state(probe) == initial
    # Cold queries must not change serialized state or warm-start caches.
    assert snapshot == w.save()
    for count in (1, 3, 10):
        assert w.step(count) == copy.step(count)
        assert state(w) == state(copy)
    expected = state(w)
    w.reset(snapshot)
    assert state(w) == initial
    w.step(14)
    assert state(w) == expected


def primitive():
    w = World.primitive_3001()
    assert w.dt == 0.002 and w.tick == 0 and w.time == 0
    assert w.add([0, 0, 1], [1, 0, 0, 0]) == 1
    assert w.mapping()['body_ids'] == [1]
    assert w.velocities() == [[0] * 6] and not w.current_contacts()
    w.step(1)
    np.testing.assert_allclose(w.velocities()[0], [0, 0, -9.81*w.dt, 0, 0, 0], atol=1e-14)
    assert w.tick == 1 and w.time == w.dt
    continuation(w)
    w = World.primitive_3001()
    w.add([0, 0, 0], [1, 0, 0, 0])
    assert not w.contacts()  # No solver query yet.
    assert any(a == 0 and b == 1 and gap < 0 for a, b, gap in w.current_contacts())
    try:
        World.restore(b'not a snapshot')
    except ValueError:
        pass
    else:
        raise AssertionError('unversioned snapshot accepted')
    print('Primitive SI velocity, tick, cold contact and reset contract passed')


def compiled(trace_path):
    trace = json.loads(trace_path.read_text())
    collection = trace_path.parents[2]
    source = collection / 'families' / Path(trace['entry']['root']).name / 'model.xml'
    assets = collection.parents[1] / 'assets/robot-model/assets'
    q = trace['rows'][0]['pre_qpos']
    # Any accidental use of the old dynamics is a test failure.
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        w, names, radii, dt = load(source, assets, q)
        assert w.dt == dt == 0.0005
        mapping = w.mapping()
        assert mapping['body_names'] == names and mapping['body_ids'] == list(range(1, 21))
        assert mapping['qpos_offsets'] == list(range(6, len(q), 7))
        assert mapping['joint_names'] == ['shoulder_pan', 'shoulder_lift', 'elbow_flex',
                                           'wrist_flex', 'wrist_roll', 'gripper']
        assert mapping['link_names'] == ['shoulder', 'upper_arm', 'lower_arm', 'wrist',
                                         'gripper', 'moving_jaw_so101_v1']
        for pose, offset in zip(w.poses(), mapping['qpos_offsets'], strict=True):
            np.testing.assert_allclose(pose, q[offset:offset+7], atol=1e-12)
        assert w.joint_velocities() == [0] * 6
        goal = list(w.joints())
        goal[0] += 0.01
        w.control(goal)
        w.step(1)
        assert w.joint_velocities()[0] > 0  # Radians, positive signed motion.
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, np.asarray(w.arm_poses()[0][3:]))
        np.testing.assert_allclose(w.arm_velocities()[0][3:],
                                   rotation.reshape(3, 3)[:, 2] * w.joint_velocities()[0], atol=1e-12)
        continuation(w)
        w.step(185)
        assert w.tick == 200 and w.time == 0.1  # 10 Hz trainer interval.
        assert np.isfinite(radii).all() and len(radii) == len(names)
        # Recompile exactly the returned post-step poses without advancing it:
        # current queries must agree with this cold, zero-tick geometry world.
        post_q = list(q)
        post_q[:6] = w.joints()
        for pose, offset in zip(w.poses(), mapping['qpos_offsets'], strict=True):
            post_q[offset:offset+7] = pose
        cold, _, _, _ = load(source, assets, post_q)
        assert cold.tick == 0 and not cold.contacts() and not cold.arm_contacts()
        for method in ('current_contacts', 'current_arm_contacts', 'current_self_contacts'):
            a = {(i, j): d for i, j, d in getattr(w, method)() if d < -1e-8}
            b = {(i, j): d for i, j, d in getattr(cold, method)() if d < -1e-8}
            assert a.keys() == b.keys(), (method, a, b)
            np.testing.assert_allclose(list(a.values()), list(b.values()), atol=1e-8, rtol=0)
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'model.xml'
        for mode in ('mask', 'shape', 'pair', 'gravity', 'tube', 'actuator'):
            tree = ET.parse(source)
            if mode == 'mask':
                geom = tree.find(".//geom[@name='brick_11__collision_0']")
                geom.set('contype', '8')
                geom.set('conaffinity', '8')
            elif mode == 'shape':
                geom = tree.find(".//geom[@name='brick_11__collision_0']")
                geom.attrib.pop('mesh', None)
                geom.set('type', 'ellipsoid')
                geom.set('size', '.01 .01 .01')
            elif mode == 'pair':
                ET.SubElement(ET.SubElement(tree.getroot(), 'contact'), 'pair',
                              geom1='fixed_jaw_box4', geom2='moving_jaw_box2')
            elif mode == 'actuator':
                tree.find('actuator/position').set('kp', '12')
            elif mode == 'tube':
                geom = tree.find(".//geom[@name='brick_11__collision_0']")
                geom.set('user', '.001')
            else:
                tree.find('option').set('gravity', '0 0 -1')
            tree.write(path)
            try:
                load(path, assets, q)
            except ValueError:
                pass
            else:
                raise AssertionError(f'unsupported {mode} accepted')
    print('Mixed mapping, 200-tick/10Hz control, signed velocities, continuation and rejection checks passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', nargs='?', type=Path)
    args = parser.parse_args()
    primitive()
    if args.trace:
        compiled(args.trace.resolve())
