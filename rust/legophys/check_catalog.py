"""Installed-wheel SI catalog admission, mass/geometry fidelity and drop checks."""
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import platform

import numpy as np
from legophys import World
import legophys._native as native


def manifest():
    return dict(schema='rust-catalog-part-v1', schema_version=1, part_id='synthetic-box',
                units=dict(length='m', mass='kg', inertia='kg*m^2'),
                frame=dict(up='+Z', handedness='right', metres_per_ldu=.0004,
                           ldraw_to_body=[[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
                inertial=dict(mass_kg=.004, center_of_mass_m=[0, 0, 0],
                              principal_axes_wxyz=[1, 0, 0, 0],
                              diagonal_kg_m2=[1e-7, 1.5e-7, 2e-7], model='synthetic_not_measured'),
                material=dict(density_kg_m3=1050, friction=.5, measured=False),
                shapes=[dict(kind='box', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                             half_extents_m=[.005, .005, .005])],
                provenance=dict(source='synthetic fixture; not a material-accuracy claim'))


def encoded(m):
    return json.dumps(m)


def check():
    m = manifest()
    m['inertial']['center_of_mass_m'] = [.001, -.001, .002]
    angle = .4
    m['inertial']['principal_axes_wxyz'] = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
    w = World.from_catalog_part(encoded(m), xyz=[0, 0, 1])
    assert w.mapping()['body_names'] == ['synthetic-box#1'] and w.mapping()['body_ids'] == [1]
    assert not w.joints() and not w.arm_poses() and w.dt == .002 and w.tick == 0
    props = w.body_mass_properties()[0]
    assert props['mass_kg'] == m['inertial']['mass_kg'] and props['friction'] == .5
    np.testing.assert_allclose(props['center_of_mass_m'], m['inertial']['center_of_mass_m'], atol=1e-16)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    expected = rotation @ np.diag(m['inertial']['diagonal_kg_m2']) @ rotation.T
    np.testing.assert_allclose(props['tensor_kg_m2'], expected, rtol=1e-14, atol=1e-20)
    w.step(1)
    np.testing.assert_allclose(w.velocities()[0], [0, 0, -9.81*w.dt, 0, 0, 0], atol=1e-14)
    assert w.body_mass_properties() == [props]  # Local properties, not pose-dependent world inertia.
    snapshot = w.save()
    restored = World.restore(snapshot)
    assert restored.body_mass_properties() == [props]
    for _ in range(10):
        w.step(1)
        restored.step(1)
        assert w.poses() == restored.poses() and w.velocities() == restored.velocities()

    # Transformed child box bounds must include its local offset and rotation.
    m = manifest()
    m['shapes'][0]['half_extents_m'] = [.01, .006, .004]
    m['inertial']['center_of_mass_m'] = [.03, -.01, .005]
    m['shapes'][0]['pose'] = dict(xyz=[.03, -.01, .005], quat=[np.cos(angle/2), 0, 0, np.sin(angle/2)])
    local = World.from_catalog_part(encoded(m)).body_mass_properties()[0]
    extent = np.abs(rotation) @ [.01, .006, .004]
    np.testing.assert_allclose(local['collision_bounds_m'],
                               [np.array([.03, -.01, .005])-extent,
                                np.array([.03, -.01, .005])+extent], atol=1e-8, rtol=0)
    # Cylinders are explicit SOLIDS with manifest local Z as their axis.
    m['inertial']['center_of_mass_m'] = [0, 0, 0]
    m['shapes'] = [dict(kind='cylinder', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                        radius_m=.003, half_length_m=.007)]
    cylinder = World.from_catalog_part(encoded(m)).body_mass_properties()[0]
    np.testing.assert_allclose(cylinder['collision_bounds_m'],
                               [[-.003, -.003, -.007], [.003, .003, .007]], atol=1e-8, rtol=0)
    m['shapes'][0]['pose']['quat'] = [np.sqrt(.5), 0, np.sqrt(.5), 0]
    cylinder = World.from_catalog_part(encoded(m)).body_mass_properties()[0]
    np.testing.assert_allclose(cylinder['collision_bounds_m'],
                               [[-.007, -.003, -.003], [.007, .003, .003]], atol=1e-8, rtol=0)
    m = manifest()
    m['shapes'] = [dict(kind='convex_hull', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                        vertices_m=list(itertools.product([-.005, .005], repeat=3)))]
    hull = World.from_catalog_part(encoded(m))
    hull.configure_settlement(.25)
    copy_world = World.restore(hull.save())
    hull.step(1000)
    copy_world.step(1000)
    assert hull.poses() == copy_world.poses() and hull.velocities() == copy_world.velocities()
    assert hull.settlement(criterion='envelope')['settled']
    assert abs(hull.poses()[0][2] - .002) < 1e-5, hull.poses()
    detailed = hull.current_contacts_with_methods()
    assert [(a, b, gap) for a, b, gap, method in detailed] == hull.current_contacts()
    assert detailed and all(method == 'f64-static-polyhedral-sat' for a, b, gap, method in detailed)
    initial = hull.body_mass_properties()[0]
    epoch = hull.settlement()['epoch']
    assert hull.add_catalog_part(encoded(m), [.02, 0, .05], [1, 0, 0, 0]) == 2
    assert hull.settlement()['body_count'] == 2 and hull.settlement()['epoch'] > epoch
    assert not hull.settlement()['settled'] and hull.body_mass_properties()[0] == initial

    # All malformed manifests and world poses must reject before mutating state.
    bad = []
    for key, value in [('schema_version', 2), ('schema', 'other'), ('part_id', ''),
                       ('shapes', []), ('provenance', {})]:
        candidate = manifest()
        candidate[key] = value
        bad.append(candidate)
    for section, key, value in [('units', 'length', 'mm'), ('frame', 'up', '+Y'),
                                ('frame', 'metres_per_ldu', 1), ('material', 'friction', -1),
                                ('inertial', 'mass_kg', 0), ('inertial', 'diagonal_kg_m2', [1e-8, 1e-8, 3e-8]),
                                ('inertial', 'principal_axes_wxyz', [2, 0, 0, 0]),
                                ('inertial', 'center_of_mass_m', [float('inf'), 0, 0]),
                                ('inertial', 'center_of_mass_m', [1., 0, 0])]:
        candidate = manifest()
        candidate[section][key] = value
        bad.append(candidate)
    for shape in [dict(kind='annular_tube', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                       radius_m=.003, inner_radius_m=.002, half_length_m=.004),
                  dict(kind='cylinder', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                       radius_m=.003, inner_radius_m=.002, half_length_m=.004),
                  dict(kind='box', pose=dict(xyz=[0, 0, 0], quat=[0, 0, 0, 0]), half_extents_m=[.01]*3),
                  dict(kind='box', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]), half_extents_m=[0, .01, .01]),
                  dict(kind='convex_hull', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                       vertices_m=[[0, 0, 0], [.001, 0, 0], [0, .001, 0], [.001, .001, 0]])]:
        candidate = manifest()
        candidate['shapes'] = [shape]
        bad.append(candidate)
    reserved = manifest()
    reserved['shapes'] = [copy.deepcopy(reserved['shapes'][0]) for _ in range(16)]
    reserved['shapes'][5] = dict(kind='cylinder', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                                 radius_m=.0032, half_length_m=.004)
    # Layout is no longer a hidden material tag: this is explicitly SOLID.
    assert World.from_catalog_part(encoded(reserved)).body_mass_properties()[0]['annular_shapes'] == []
    before = hull.save()
    for candidate in bad:
        try:
            hull.add_catalog_part(encoded(candidate), [.04, 0, .05], [1, 0, 0, 0])
        except ValueError:
            pass
        else:
            raise AssertionError(f'malformed manifest accepted: {candidate}')
        assert hull.save() == before
    for xyz, quat in [([float('nan'), 0, 0], [1, 0, 0, 0]), ([0, 0, 0], [0, 0, 0, 0])]:
        try:
            hull.add_catalog_part(encoded(manifest()), xyz, quat)
        except ValueError:
            pass
        else:
            raise AssertionError('malformed world pose accepted')
        assert hull.save() == before
    benchmark = World.primitive_3001()
    benchmark.add([0, 0, 1], [1, 0, 0, 0])
    try:
        benchmark.add_catalog_part(encoded(manifest()), [0, 0, 0], [1, 0, 0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError('mixed untyped benchmark mass silently reinterpreted')
    print(f'Catalog API: SI mass/COM/rotated inertia/friction, transformed box/cylinder/hull, '
          f'freefall/drop/settlement/continuation, typed append, {len(bad)} fail-atomic malformed cases passed')


def actual(path, xyz=None, window_s=.5, report_path=None):
    text = path.read_text()
    data = json.loads(text)
    world = World.from_catalog_part(text, xyz=xyz)
    initial_pose = world.poses()[0]
    props = world.body_mass_properties()[0]
    np.testing.assert_allclose(props['mass_kg'], data['inertial']['mass_kg'], rtol=1e-14)
    np.testing.assert_allclose(props['center_of_mass_m'], data['inertial']['center_of_mass_m'], atol=1e-15)
    world.configure_settlement(window_s)
    shadow = World.restore(world.save())
    peak = world.step(1500)
    shadow.step(1500)
    assert world.poses() == shadow.poses() and world.velocities() == shadow.velocities()
    assert np.isfinite(world.poses()).all() and np.isfinite(world.velocities()).all()
    report = world.settlement(criterion='envelope')
    result = dict(part_id=data['part_id'], shape_count=len(data['shapes']),
                          initial_pose=initial_pose, final_pose=world.poses()[0], settlement_window_s=window_s,
                          manifest_sha256=hashlib.sha256(text.encode()).hexdigest(),
                          native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                          runtime=f'{platform.system()} {platform.machine()} CPython {platform.python_version()}',
                          ticks=world.tick, dt=world.dt, peak_solve_depth_m=peak,
                          current_contacts=world.current_contacts(),
                          settled=report['settled'], path_status=report['path_status'],
                          envelope_status=report['envelope_status'],
                          worst_path_m=report['worst_path_m'], worst_envelope_m=report['worst_envelope_m'],
                          solver_methods=world.solver_contact_methods() if hasattr(world, 'solver_contact_methods') else None,
                          physical_scope='same-build arm-free 3s one-body drop, not full catalog or grasp certification')
    if report_path:
        report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False))
    assert report['settled'], 'actual catalog part did not meet explicit 0.1mm envelope budget'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', nargs='?', type=Path)
    parser.add_argument('--xyz', nargs=3, type=float, help='explicit initial world origin in metres')
    parser.add_argument('--window-s', type=float, default=.5)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    check()
    if args.manifest:
        actual(args.manifest, args.xyz, args.window_s, args.report)
