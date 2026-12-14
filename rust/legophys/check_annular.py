"""Installed 0.5 explicit-annulus checks; no source-circle promotion or grasp claim."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np
import legophys.mjcf_scene as decoder
from legophys import World, __version__
import legophys._native as native
from check_api import state
from check_catalog import manifest, encoded


def ring(part_id='synthetic-annulus', outer=.005, inner=.003, half=.004):
    m = manifest()
    m['part_id'] = part_id
    m['shapes'] = [dict(kind='annular_tube', axis='+Z', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                        outer_radius_m=outer, inner_radius_m=inner, half_length_m=half)]
    density = m['material']['density_kg_m3']
    mass = density*np.pi*(outer**2-inner**2)*(2*half)
    transverse = mass*(3*(outer**2+inner**2)+(2*half)**2)/12
    axial = mass*(outer**2+inner**2)/2
    m['inertial'].update(mass_kg=float(mass), diagonal_kg_m2=[transverse, transverse, axial],
                         model='synthetic analytic annulus at assumed density; not measured')
    m['provenance'] = dict(source='synthetic analytic fixture; NOT an analytic reinterpretation of faceted LDraw')
    m['engine_min_version'] = '0.5.0'
    return m


def stud():
    m = manifest()
    m['part_id'] = 'synthetic-solid-stud'
    m['shapes'] = [dict(kind='cylinder', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                        radius_m=.001, half_length_m=.001)]
    m['inertial'].update(mass_kg=.0001, diagonal_kg_m2=[1e-10, 1e-10, 1e-10],
                         model='synthetic supplied inertia; not measured')
    return m


def filled(m):
    m = copy.deepcopy(m)
    shape = m['shapes'][0]
    shape['kind'] = 'cylinder'
    shape['radius_m'] = shape.pop('outer_radius_m')
    del shape['inner_radius_m'], shape['axis']
    m['inertial']['model'] = 'filled-bore negative control retaining supplied inertia, not measured'
    return m


def pair(first, second, xyz=(0, 0, 1), second_xyz=(0, 0, 1), second_q=(1, 0, 0, 0), first_q=(1, 0, 0, 0)):
    w = World.from_catalog_part(encoded(first), xyz=xyz, wxyz=first_q)
    assert w.add_catalog_part(encoded(second), second_xyz, second_q) == 2
    return w


def gap(w):
    return next((row[2] for row in w.current_contacts() if row[:2] == (1, 2)), None)


def rotation(q, v):
    q, v = np.asarray(q), np.asarray(v)
    return v + 2*np.cross(q[1:], np.cross(q[1:], v)+q[0]*v)


def multiply(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.r_[a[0]*b[0]-np.dot(a[1:], b[1:]),
                 a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:], b[1:])]


def check(report_path=None):
    assert __version__ in ('0.5.0', '0.6.0')
    m, s = ring(), stud()
    w = pair(m, s)
    props = w.body_mass_properties()[0]
    assert len(props['annular_shapes']) == 1
    declared = props['annular_shapes'][0]
    assert declared['axis'] == '+Z' and declared['leaf_id'] == 0
    np.testing.assert_allclose(declared['pose_xyz_wxyz'], [0, 0, 0, 1, 0, 0, 0], atol=1e-7)
    for key in ('inner_radius_m', 'outer_radius_m', 'half_length_m'):
        assert abs(declared[key]-m['shapes'][0][key]) < 1e-10
    assert abs(props['mass_kg']-m['inertial']['mass_kg']) < 1e-15
    np.testing.assert_allclose(props['tensor_kg_m2'], np.diag(m['inertial']['diagonal_kg_m2']), rtol=1e-14, atol=1e-22)
    assert gap(w) is None
    assert gap(pair(filled(m), s)) is not None  # A filled outer cylinder is not a faithful bore.
    assert w.step(20) == 0
    np.testing.assert_allclose(w.velocities(), [[0, 0, -9.81*w.dt*20, 0, 0, 0]]*2, atol=1e-14)
    assert gap(w) is None  # No invented bore force or impulse during free fall.
    snapshot = w.save()
    assert snapshot.startswith(b'LEGOPHYS\x00'+(b'\x06' if __version__ == '0.6.0' else b'\x05'))
    restored = World.restore(snapshot)
    assert restored.body_mass_properties() == w.body_mass_properties()
    for ticks in (1, 4, 10):
        assert w.step(ticks) == restored.step(ticks)
        assert state(w) == state(restored)
    before = w.save()
    for version in (2, 3, 4):
        try:
            w.reset(b'LEGOPHYS\x00'+bytes([version])+before[10:])
        except ValueError:
            pass
        else:
            raise AssertionError('older snapshot version accepted')
        assert w.save() == before
    inner_gap = gap(pair(m, s, second_xyz=(.0022, 0, 1)))
    outer_gap = gap(pair(m, s, second_xyz=(.0058, 0, 1)))
    rim_gap = gap(pair(m, s, second_xyz=(.004, 0, 1.0048)))
    for value in (inner_gap, outer_gap, rim_gap):
        assert value is not None and abs(value + .0002) < 3e-6, value

    # Compose BOTH the body frame and a child frame, with an arbitrary tube tilt.
    tilted = ring('transformed-annulus')
    child_q = [np.cos(.3), np.sin(.3), 0, 0]
    body_q = [np.cos(.35), 0, 0, np.sin(.35)]
    local = np.array([.013, -.007, .004])
    tilted['shapes'][0]['pose'] = dict(xyz=local.tolist(), quat=child_q)
    tilted['inertial'].update(center_of_mass_m=local.tolist(), principal_axes_wxyz=child_q)
    center = np.array([0, 0, 1])+rotation(body_q, local)
    attitude = multiply(body_q, child_q)
    position = center + rotation(attitude, [.0022, 0, 0])
    transformed = pair(tilted, s, second_xyz=position, second_q=attitude, first_q=body_q)
    assert gap(transformed) is not None and abs(gap(transformed)+.0002) < 3e-6
    wrong = pair(tilted, s, second_xyz=(.0022, 0, 1), first_q=body_q)
    assert gap(wrong) is None  # Forgetting a child transform is not equivalent.
    output = transformed.body_mass_properties()[0]['annular_shapes'][0]['pose_xyz_wxyz']
    np.testing.assert_allclose(output[:3], local, atol=1e-9)
    assert abs(np.dot(output[3:], child_q)) > 1-1e-7

    small = ring('small-annulus', outer=.002, inner=.001, half=.001)
    assert gap(pair(small, m)) is None  # Both bores are honored, not just operand one.
    assert gap(pair(small, filled(m))) is not None
    second_rim = gap(pair(m, m, second_xyz=(0, 0, 1.0078)))
    assert second_rim is not None and abs(second_rim+.0002) < 3e-6

    # Same old count/index/dimensions, no annular tag: MUST remain solid.
    unrelated = manifest()
    unrelated['shapes'] = [dict(kind='box', pose=dict(xyz=[.2+i*.001, 0, 0], quat=[1, 0, 0, 0]),
                                half_extents_m=[.0001]*3) for i in range(16)]
    unrelated['shapes'][5] = dict(kind='cylinder', pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]),
                                   radius_m=.0032, half_length_m=.004)
    unrelated['inertial'].update(center_of_mass_m=[0, 0, 0])
    unrelated_world = pair(unrelated, s)
    assert unrelated_world.body_mass_properties()[0]['annular_shapes'] == []
    assert gap(unrelated_world) is not None
    assert len(World.primitive_3001().body_mass_properties()) == 0
    native_brick = World.primitive_3001()
    native_brick.add([0, 0, 1], [1, 0, 0, 0])
    assert len(native_brick.body_mass_properties()[0]['annular_shapes']) == 3

    bad_count = 0
    before = w.save()
    for key, value in [('axis', '+Y'), ('axis', [0, 0, 1]), ('inner_radius_m', 0),
                       ('inner_radius_m', -.001), ('inner_radius_m', .005),
                       ('inner_radius_m', .006), ('inner_radius_m', float('nan')),
                       ('outer_radius_m', 0), ('half_length_m', 0)]:
        invalid = ring()
        invalid['shapes'][0][key] = value
        try:
            w.add_catalog_part(encoded(invalid), [0, 0, 1], [1, 0, 0, 0])
        except ValueError:
            bad_count += 1
        else:
            raise AssertionError(f'bad annular {key} accepted: {value}')
        assert w.save() == before

    # Validate that the selected annular population actually produces motion
    # evidence, rather than treating an exact-zero late window as self-evident.
    moving = World.from_catalog_part(encoded(m), xyz=[0, 0, 1])
    moving.configure_settlement(.02)
    moving.step(10)
    moving_report = moving.settlement(criterion='envelope')
    assert moving_report['body_count'] == 1 and moving_report['observed_ticks'] == 10
    assert moving_report['complete'] and not moving_report['settled']
    assert moving_report['worst_path_m'] > .001 and moving_report['worst_envelope_m'] > .001
    dropped = World.from_catalog_part(encoded(m), xyz=[0, 0, .05])
    dropped.configure_settlement(.5)
    clone = World.restore(dropped.save())
    peak = dropped.step(1500)
    clone.step(1500)
    assert state(dropped) == state(clone)
    terminal = dropped.current_contacts_with_methods()
    report = dropped.settlement(criterion='envelope')
    weight_balance_ratio = None
    if hasattr(dropped, 'cached_pile_contact_geometry'):
        saved = dropped.save()
        rows = dropped.cached_pile_contact_geometry()
        assert dropped.save() == saved  # Diagnostics cannot mutate warm state.
        assert rows == clone.cached_pile_contact_geometry()
        support = sum(row['solver_impulse_world_ns'][2] for row in rows if row['pair'] == [0, 1])
        expected = m['inertial']['mass_kg']*9.81*dropped.dt
        weight_balance_ratio = support/expected
        assert abs(weight_balance_ratio-1) < .001  # Model self-consistency, NOT a force-sensor/admission certificate.
    assert report['body_count'] == 1 and report['bodies'][0]['id'] == 1
    assert report['bodies'][0]['name'] == 'synthetic-annulus#1' and report['bodies'][0]['radius_m'] > .005
    assert report['finite'] and report['complete'] and report['observed_ticks'] == 250
    assert report['start_tick'] == 1250 and report['end_tick'] == 1500
    # Actual native dynamics, not just cold queries: coaxial annular rims
    # support a second ring, while a smaller ring falls THROUGH a larger bore.
    stacked = pair(m, m, xyz=(0, 0, .005), second_xyz=(0, 0, .017))
    stacked.configure_settlement(.5)
    initial_stack_peak = stacked.step(100)
    stack_clone = World.restore(stacked.save())
    stack_peak = stacked.step(1400)
    stack_clone.step(1400)
    assert state(stacked) == state(stack_clone)
    stack_report = stacked.settlement(criterion='envelope')
    stack_support_error = float(np.max(np.abs(np.asarray(stacked.poses())[:, 2]-[.001, .009])))
    through = pair(m, small, xyz=(0, 0, .0015), second_xyz=(0, 0, .02))
    through.configure_settlement(.5)
    through_peak = through.step(1500)
    through_report = through.settlement(criterion='envelope')
    through_support_error = float(np.max(np.abs(np.asarray(through.poses())[:, 2]-[.001, -.002])))
    through_pair_gap = gap(through)
    result = dict(package_version=__version__, native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  runtime=f'{platform.system()} {platform.machine()} CPython {platform.python_version()}',
                  invalid_annular_cases=bad_count, inner_wall_gap_m=inner_gap, outer_wall_gap_m=outer_gap,
                  rim_gap_m=rim_gap, two_annulus_rim_gap_m=second_rim, annular_metadata_preserved=True,
                  original_16_child_pattern_stays_solid=True, old_snapshot_versions_rejected=[2, 3, 4],
                  drop_ticks=dropped.tick, drop_dt=dropped.dt, peak_solve_depth_m=peak,
                  terminal_contacts=terminal, final_pose=dropped.poses()[0], final_velocity=dropped.velocities()[0],
                  population=report['body_count'], window_start_tick=report['start_tick'], window_end_tick=report['end_tick'],
                  last_solver_weight_balance_ratio=weight_balance_ratio,
                  moving_control_path_m=moving_report['worst_path_m'], moving_control_envelope_m=moving_report['worst_envelope_m'],
                  exact_zero_note='Late bounds reflect returned sampled poses at finite precision, not exact immobility; same selected population fails the freefall control',
                  path_status=report['path_status'], envelope_status=report['envelope_status'],
                  worst_path_m=report['worst_path_m'], worst_envelope_m=report['worst_envelope_m'],
                  stacked_final_poses=stacked.poses(), stacked_worst_envelope_m=stack_report['worst_envelope_m'],
                  stacked_settled=stack_report['settled'], stacked_support_error_m=stack_support_error,
                  stacked_path_m=stack_report['worst_path_m'],
                  stacked_peak_m=max(initial_stack_peak, stack_peak),
                  stacked_peak_after_checkpoint_m=stack_peak, stacked_continuation_ticks=1400,
                  through_bore_final_poses=through.poses(), through_bore_peak_m=through_peak,
                  through_bore_worst_envelope_m=through_report['worst_envelope_m'],
                  through_bore_settled=through_report['settled'], through_bore_pair_gap_m=through_pair_gap,
                  through_bore_support_error_m=through_support_error,
                  scope='synthetic analytic primitives only; finite search, not arbitrary hollow mesh, annular grasp, clutch or catalog member qualification')
    if report_path:
        report_path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, allow_nan=False))
    assert report['settled'], 'Generic annulus did not meet unchanged 0.1mm envelope budget'
    assert abs(dropped.poses()[0][2]-.001) < 1e-5
    assert terminal and all(row[3] == 'native-annular-finite-search' for row in terminal)
    assert stack_report['body_count'] == 2 and stack_report['complete'] and stack_report['settled'], 'Annular stack failed unchanged motion budget; failure report preserved'
    assert stack_support_error < 2e-5
    assert through_report['body_count'] == 2 and through_report['complete'] and through_report['settled']
    assert through_pair_gap is None and through_support_error < 2e-5
    return result


def check_compiled_boundary(trace_path, characterize=False):
    trace = json.loads(trace_path.read_text())
    collection = trace_path.parents[2]
    path = collection/'families'/Path(trace['entry']['root']).name/'model.xml'
    assets = collection.parents[1]/'assets/robot-model/assets'
    captured = {}

    class Capture:
        @staticmethod
        def from_compiled(xml, description):
            captured.update(xml=xml, description=json.loads(description))
            return World.from_compiled(xml, description)

    with patch.object(decoder.mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        with patch.object(decoder, 'World', Capture):
            decoder.load(path, assets, trace['rows'][0]['pre_qpos'])
        accepted = []
        rejected = []
        for mode in ('extra_bore', 'extra_pose_axis', 'native_annulus_kind'):
            description = copy.deepcopy(captured['description'])
            geom = description['objects'][0]['geoms'][0]
            geom.update(kind='cylinder', size=[.005, .004, 0], vertices=[])
            if mode == 'extra_bore':
                geom['inner_radius_m'] = .003
                expected = 'inner_radius_m'
            elif mode == 'extra_pose_axis':
                geom['pose']['axis'] = '+Z'
                expected = 'axis'
            else:
                geom['kind'] = 'annular_tube'
                expected = 'unsupported geometry'
            try:
                World.from_compiled(captured['xml'], json.dumps(description))
            except ValueError as error:
                assert expected in str(error), error
                rejected.append(mode)
            else:
                accepted.append(mode)
                if not characterize:
                    raise AssertionError(f'Unsupported mixed-scene annular semantics silently accepted: {mode}')
    result = dict(accepted=accepted, rejected=rejected,
                  scope='low-level compiled geometry remains non-annular; explicit catalog import is separate')
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path)
    parser.add_argument('--trace', type=Path, help='optional canonical trace for mixed-scene fail-closed boundary checks')
    args = parser.parse_args()
    result = check(args.report)
    if args.trace:
        result['compiled_boundary'] = check_compiled_boundary(args.trace)
        if args.report:
            args.report.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
