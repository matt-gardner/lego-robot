"""Lossless portable numeric constraint replay; not cross-build World snapshots."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys import World
from legophys.mjcf_scene import load

from diagnose_paired_grasp import digest


def decode(value):
    if isinstance(value, str) and value.startswith('f64:'):
        return struct.unpack('>d', bytes.fromhex(value[4:]))[0]
    if isinstance(value, list):
        return [decode(v) for v in value]
    if isinstance(value, dict):
        return {k: decode(v) for k, v in value.items()}
    return value


def matrix(value, rows=3, cols=6):
    return np.array(value).reshape((rows, cols), order='F')


def cross(r):
    x, y, z = r
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def row_metrics(state):
    result = []
    for r in state['rows']:
        b = state['bodies'][r['slot'][1]]
        j, a = matrix(r['jac']), matrix(r['angular'])
        n, impulse, torque = map(np.array, (r['normal'], r['impulse'], r['torque']))
        relative = np.array(b['velocity']) + np.cross(b['spin'], r['arm']) - j @ state['dq']
        spin = np.array(b['spin']) - a @ state['dq']
        load = float(n @ impulse)
        tangent = impulse-n*load
        k = matrix(r['k'], 3, 3)
        kn = float(n @ k @ n)
        next_load = max(0, load-(float(relative @ n)+r['approach_speed'])/kn)
        trial = impulse-(relative+k@n*(next_load-load))/(np.trace(k)-kn)
        trial -= n*float(n@trial)
        speculative = r['approach_speed'] > 0
        norm = float(np.linalg.norm(trial))
        if speculative:
            trial *= 0
        elif norm > next_load:
            trial *= next_load/norm
        next_impulse = n*next_load+trial
        torque_defect = None
        if not speculative and not state['legacy'] and r['slot'][0] >= 4 and r['slot'][1] != 0:
            response = matrix(b['inverse_inertia'], 3, 3)+a@matrix(r['spin_response']).T
            trial_torque = torque-spin/np.trace(response)
            axial = float(trial_torque@n)
            tangent_torque = trial_torque-n*axial
            norm = float(np.linalg.norm(tangent_torque))
            if norm > .5*load:
                tangent_torque *= .5*load/norm
            next_torque = n*np.clip(axial, -5*load, 5*load)+tangent_torque
            torque_defect = float(np.linalg.norm(next_torque-torque))
        result.append(dict(slot=r['slot'], gap_m=r['gap']*.001,
            speculative=speculative, approach_m_s=r['approach_speed']*.001,
            normal=r['normal'], normal_impulse_ns=load*.00267006731413*.001,
            tangent_impulse_ns=(tangent*.00267006731413*.001).tolist(),
            torque_impulse_nms=(torque*.00267006731413*1e-6).tolist(),
            tangent_cone_utilization=float(np.linalg.norm(tangent))/load if load > 0 else None,
            rolling_cone_utilization=float(np.linalg.norm(torque-n*float(n@torque)))/(.5*load) if load > 0 else None,
            twisting_cone_utilization=abs(float(n@torque))/(5*load) if load > 0 else None,
            normal_constraint_velocity_m_s=(float(relative@n)+r['approach_speed'])*.001,
            tangential_speed_m_s=float(np.linalg.norm(relative-n*float(relative@n)))*.001,
            relative_spin_rad_s=spin.tolist(),
            linear_fixed_point_defect_solver_units=float(np.linalg.norm(next_impulse-impulse)),
            angular_fixed_point_defect_solver_units=torque_defect))
    return result


def producer_consistency(state):
    rows = state['rows']
    jac = np.vstack([matrix(r[key]) for r in rows for key in ('jac', 'angular')])
    response = np.vstack([matrix(r[key]) for r in rows for key in ('response', 'spin_response')])
    inverse, _, rank, _ = np.linalg.lstsq(jac, response, rcond=None)
    reciprocal_error = float(np.linalg.norm(jac@inverse-response)/np.linalg.norm(response))
    diagonal_errors = []
    pairs = []
    for r in rows:
        body = state['bodies'][r['slot'][1]]
        expected = np.eye(3)*body['inverse_mass']-cross(r['arm'])@matrix(body['inverse_inertia'], 3, 3)@cross(r['arm'])+matrix(r['jac'])@matrix(r['response']).T
        diagonal_errors.append(float(np.max(np.abs(expected-matrix(r['k'], 3, 3)))))
    for j, b in enumerate(rows):
        if b['slot'][0] != 5 or b['slot'][1] == 0 or b['approach_speed'] != 0:
            continue
        for a in rows[:j]:
            if a['slot'][0] != 4 or a['slot'][1] != b['slot'][1] or a['approach_speed'] != 0:
                continue
            axis = np.array(b['arm'])-a['arm']
            length = np.linalg.norm(axis)
            if length <= 1e-9:
                continue
            axis /= length
            if np.dot(a['normal'], axis) < 1/np.sqrt(2) or -np.dot(b['normal'], axis) < 1/np.sqrt(2):
                continue
            jdir = (matrix(a['jac'])-matrix(b['jac'])).T@axis
            rdir = (matrix(a['response'])-matrix(b['response'])).T@axis
            effective = float(jdir@rdir)
            if effective > 1e-14:
                pairs.append(dict(first=a['slot'], second=b['slot'], effective_arm_inverse_mass=effective))
    return dict(common_arm_jacobian_rank=int(rank),
        common_inverse_mass_reconstruction_relative_error=reciprocal_error,
        reconstructed_arm_inverse_mass_symmetry_error=float(np.max(np.abs(inverse-inverse.T))),
        reconstructed_arm_inverse_mass_eigenvalues=np.linalg.eigvalsh((inverse+inverse.T)*.5).tolist(),
        row_effective_mass_max_component_error=max(diagonal_errors),
        normal_max_unit_error=max(abs(np.linalg.norm(r['normal'])-1) for r in rows),
        active_paired_squeeze_directions=pairs,
        interpretation='Numerical consistency checks, not a certificate of valid material witnesses or nonlinear convergence; no new native solver settings')


def conditioning(state):
    rows = state['rows']
    ids = sorted({r['slot'][1] for r in rows})
    assert ids == [52] and not state['contacts'], (ids, len(state['contacts']))
    size = 6+6*len(ids)
    g, direction_rows, block_map = [], [], []
    for i, r in enumerate(rows):
        n = np.array(r['normal'])
        first = np.eye(3)[np.argmin(np.abs(n))]
        t = np.cross(n, first)
        t /= np.linalg.norm(t)
        basis = np.array([n, t, np.cross(n, t)])
        linear = np.zeros((3, size))
        angular = np.zeros((3, size))
        linear[:, :3] = np.eye(3)
        linear[:, 3:6] = -cross(r['arm'])
        linear[:, -6:] = -matrix(r['jac'])
        angular[:, 3:6] = np.eye(3)
        angular[:, -6:] = -matrix(r['angular'])
        directions = [(basis[0], False)]
        if r['approach_speed'] == 0:
            directions += [(basis[1], False), (basis[2], False)]
            if r['slot'][0] >= 4 and not state['legacy']:
                directions += [(basis[k], True) for k in range(3)]
        for vector, is_angular in directions:
            g.append(vector @ (angular if is_angular else linear))
            direction_rows.append((i, vector, is_angular))
            block_map.append(dict(slot=r['slot'], angular=is_angular, direction=vector.tolist()))
    g = np.array(g)
    k = np.empty((len(g), len(g)))
    for i, (ri, vi, ai) in enumerate(direction_rows):
        a = rows[ri]
        inertia = matrix(state['bodies'][a['slot'][1]]['inverse_inertia'], 3, 3)
        for j, (rj, vj, aj) in enumerate(direction_rows):
            b = rows[rj]
            if ai and aj:
                block = inertia+matrix(a['angular'])@matrix(b['spin_response']).T
            elif ai:
                block = inertia@cross(b['arm'])+matrix(a['angular'])@matrix(b['response']).T
            elif aj:
                block = -cross(a['arm'])@inertia+matrix(a['jac'])@matrix(b['spin_response']).T
            else:
                block = np.eye(3)*state['bodies'][52]['inverse_mass']-cross(a['arm'])@inertia@cross(b['arm'])+matrix(a['jac'])@matrix(b['response']).T
            k[i, j] = vi@block@vj
    diagonal = np.sqrt(np.diag(k))
    h = k/np.outer(diagonal, diagonal)
    eigen = np.linalg.eigvalsh((h+h.T)*.5)
    singular = np.linalg.svd(g/np.linalg.norm(g, axis=1)[:, None], compute_uv=False)
    cutoff = float(eigen[-1]*1e-10)
    positive = eigen[eigen > cutoff]
    return dict(generalized_velocity_columns=size, constraint_directions=len(g),
                direction_map=block_map, row_normalized_jacobian_singular_values=singular.tolist(),
                row_normalized_jacobian_rank=int(np.sum(singular > singular[0]*1e-10)),
                diagonal_normalized_effective_mass_eigenvalues=eigen.tolist(),
                effective_mass_symmetry_error=float(np.max(np.abs(h-h.T))),
                nonzero_eigen_condition=float(eigen[-1]/positive[0]),
                analysis_relative_rank_cutoff=1e-10,
                cutoff_note='diagnostic SVD/eigen classification only; NOT a changed native solver tolerance',
                diagonal_normalization='unit diagonal removes linear/angular native-unit scales; nonzero spectrum, not a global convergence certificate')


def check(log, trace_path, output):
    starts, ends, iterations = {}, {}, {}
    for line in log.read_text().splitlines():
        if line.startswith(('frozen-local-start ', 'frozen-local-end ')):
            tag, step, value = line.split(' ', 2)
            (starts if tag.endswith('start') else ends)[int(step)] = json.loads(value)
        elif line.startswith('solver-iteration '):
            _, step, limit, warm, iteration, residual = line.split()
            if int(step) in (1265, 1266, 1267) and limit == '256':
                iterations.setdefault(int(step), []).append(float(residual))
    assert sorted(starts) == sorted(ends) == [1265, 1266, 1267]
    trace = json.loads(trace_path.read_text())
    collection = trace_path.parents[2]
    xml = collection/'families'/Path(trace['entry']['root']).name/'model.xml'
    assets = collection.parents[1]/'assets/robot-model/assets'
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        template, _, _, _ = load(xml, assets, trace['rows'][0]['pre_qpos'])
        original = template.save()
        rejected = []
        for field, invalid in (('limit', 2048), ('tolerance', 'f64:3f50624dd2f1a9fc'), ('warm_start', True)):
            bad = copy.deepcopy(starts[1266])
            bad[field] = invalid
            try:
                template.replay_frozen_local_constraints(json.dumps(bad))
            except ValueError:
                rejected.append(field)
            else:
                raise AssertionError(f'Altered solver setting accepted: {field}')
            assert template.save() == original
        records = []
        for step, packet in starts.items():
            replay = json.loads(template.replay_frozen_local_constraints(json.dumps(packet)))
            assert replay['end'] == ends[step], f'frozen replay changed numeric end-state at {step}'
            assert template.save() == original
            curve = decode(replay['iterations'])
            assert curve == iterations[step], (step, curve[-1], iterations[step][-1])
            frozen = decode(packet['state'])
            end = decode(ends[step]['state'])
            output.parent.mkdir(parents=True, exist_ok=True)
            packet_path = output.parent/f'frozen-local-{step}.json'
            packet_path.write_text(json.dumps(packet, indent=2)+'\n')
            # All remaining pile bodies are disconnected from these three arm
            # rows. Remove only unreferenced numeric bodies; retain ID0 semantics.
            minimal, minimal_end = copy.deepcopy(packet), copy.deepcopy(ends[step])
            for reduced in (minimal, minimal_end):
                assert not reduced['state']['contacts']
                assert {r['slot'][1] for r in reduced['state']['rows']} == {52}
                reduced['state']['bodies'] = [reduced['state']['bodies'][i] for i in (0, 52)]
                for row in reduced['state']['rows']:
                    row['slot'][1] = 1
            reduced_replay = json.loads(template.replay_frozen_local_constraints(json.dumps(minimal)))
            assert reduced_replay['end'] == minimal_end
            assert reduced_replay['iterations'] == replay['iterations']
            minimal_path = output.parent/f'frozen-minimal-{step}.json'
            minimal_path.write_text(json.dumps(minimal, indent=2)+'\n')
            records.append(dict(step=step, packet=str(packet_path), minimal_packet=str(minimal_path),
                reduced_unreferenced_bodies_exact=True,
                packet_sha256=hashlib.sha256(packet_path.read_bytes()).hexdigest(),
                exact_numeric_replay=True, iterations=len(curve), residual_curve_solver_units=curve,
                before=row_metrics(frozen), after=row_metrics(end), conditioning=conditioning(frozen),
                producer_consistency=producer_consistency(frozen)))
    result = dict(kind='frozen original paired-grasp local solver replay and conditioning',
        native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        schema='legophys-local-constraints-v1', world_snapshot_input=False,
        constraint_packets='explicit numeric bodies/rows/Jacobians/responses/impulses; binary64 hex strings; no geometry/native object archive',
        settings=dict(limit=256, tolerance=1e-6, warm_start=False, changed=False),
        altered_settings_rejected=rejected,
        replay_template_note='fresh compiled arm used only as same-build storage template; every field read by sweep is replaced from numeric packet; template remains byte-unchanged',
        records=records,
        scope='three frozen original local solves only; no altered constraints, cache counterfactual, larger budgets or full-task fix claim')
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({**{k:v for k,v in result.items() if k != 'records'},
        'records': [{k:v for k,v in r.items() if k not in ('before', 'after', 'conditioning', 'producer_consistency', 'residual_curve_solver_units')} for r in records]}))
    return result


def pin_pretransition_snapshot(report_path, output):
    report = json.loads(report_path.read_text())
    actual = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert actual == report['native_sha256'], 'Never load a foreign build snapshot'
    world = World.restore(report_path.with_suffix('.mid.snapshot').read_bytes())
    assert world.tick == report['pick_start_tick']+1000
    world.step(266)
    selected = report['target']
    with np.load(report_path.with_suffix('.npz')) as trace:
        peak = float(trace['native_peak_m'][1265])
    def physical(w, value):
        return digest((w.poses(), w.velocities(), w.arm_poses(), w.joints(), w.joint_velocities(),
                       w.contacts(), w.arm_contacts(), w.jaw_loads(selected), w.pick_state(), value))
    assert world.tick == report['pick_start_tick']+1266
    assert physical(world, peak) == report['per_tick_digests'][1265]
    path = output.parent/'original-pre1266.snapshot'
    path.write_bytes(world.save())
    clone = World.restore(path.read_bytes())
    a, b = world.step(1), clone.step(1)
    assert a == b
    assert physical(world, a) == physical(clone, b) == report['per_tick_digests'][1266]
    return dict(native_sha256=actual, snapshot=str(path), snapshot_tick=report['pick_start_tick']+1266,
                original_per_tick_digest_before=report['per_tick_digests'][1265],
                original_next_tick_exact=True, rule='same exact native hash checked before restoration')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--same-build-report', type=Path)
    args = parser.parse_args()
    result = check(args.log, args.trace, args.output)
    if args.same_build_report:
        result['pretransition_snapshot'] = pin_pretransition_snapshot(args.same_build_report, args.output)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(json.dumps(result['pretransition_snapshot']))
