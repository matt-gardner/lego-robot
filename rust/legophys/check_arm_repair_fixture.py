"""ONE predeclared fresh low-energy 0.5 arm-repair fixture, no sweep/retry.

See ARM_REPAIR_FIXTURE_PLAN.md. Do not adjust this fixture to force coverage.
If no nonzero late repair occurs, report that exact coverage gap and stop.
Only portable qpos/geometry is loaded; all initial velocities are zero.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys.mjcf_scene import load

from check_impulse_ledger import PUBLISHED, signature
from impulse_ledger_checks import balance, digest, physical, rotation
from qualify_impulse_ledger import coverage


NEW_NATIVE = 'aebdbe97a99ee6311a496572d21b34f983d6e38ab5ded613b09f59e5da4a183f'


def run(root, teacher_ledger, mode, baseline, output):
    assert not output.exists(), 'preserve the one attempt; never overwrite/retry it'
    native_sha = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert native_sha == (PUBLISHED if mode == 'reference' else NEW_NATIVE)
    if mode != 'reference':
        assert baseline['native_sha256'] == PUBLISHED
    episode = json.loads((root/'episode-teacher.json').read_text())
    assert hashlib.sha256((root/'model.xml').read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    assets = Path(episode['scene']['assets'][0]['path']).parent
    frames = [json.loads(v) for v in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    portable = next(f['post'] for f in frames if f['post']['tick'] == 30000)
    existing = json.loads(teacher_ledger.read_text())
    assert existing['native_sha256'] == NEW_NATIVE
    rows = next(e['ledger']['pairs'] for e in existing['sampled_events'] if e['tick'] == 30000)
    def selected(link):
        candidates = [r for r in rows if r['producer'] == 'arm_body_native_solver'
                      and r['a']['link_id'] == link and r['b']['body_id'] == 1]
        return max(candidates, key=lambda r: np.dot(r['normal_world'], r['impulse_on_b_world_ns']))
    fixed, moving = selected(4), selected(5)
    q = np.array(portable['joint_positions_rad']+sum(portable['body_poses_xyz_wxyz'], []))
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        kinematic, _, _, _ = load(root/'model.xml', assets, q.tolist())
        arm = np.asarray(kinematic.arm_poses())
        axis = rotation(arm[5, 3:])[:, 2]
        point = np.asarray(moving['application_point_world_m'])
        lever = float(np.dot(moving['normal_world'], np.cross(axis, point-arm[5, :3])))
        assert abs(lever) > 1e-6, 'no bounded geometric closing lever; stop, no search'
        delta = 100e-6/lever
        assert abs(delta) < .02, 'planned rotation is not small; stop, no adjustment'
        translation = -np.asarray(fixed['normal_world'])*50e-6
        q[6:9] += translation
        q[5] += delta
        goal = q[:6].copy()
        goal[5] += np.sign(delta)*200e-6
        inputs = dict(portable_state_tick=30000, body_translation_world_m=translation.tolist(),
                      moving_jaw_normal_lever_m_per_rad=lever, q5_delta_rad=delta,
                      qpos=q.tolist(), control_target_rad=goal.tolist(), ticks=20, dt_s=.0005,
                      source_xml_sha256=episode['scene']['xml_sha256'],
                      source_frames_sha256=hashlib.sha256((root/'full-actual-frames.jsonl').read_bytes()).hexdigest(),
                      normal_selection='largest normal impulse final row at tick30000 for jaw4/5')
        if baseline is not None:
            assert inputs == baseline['inputs']
        w, _, _, _ = load(root/'model.xml', assets, q.tolist())
        assert w.dt == .0005
        assert w.joint_velocities() == [0.]*6
        assert all(v == [0.]*6 for v in w.velocities())
        initial = physical(w)
        initial_contacts = w.current_arm_contacts()
        props = w.body_mass_properties()[0]
        if mode != 'reference':
            w.configure_impulse_ledger(mode == 'on')
        w.control(goal.tolist())
        result = dict(kind='ONE predeclared low-energy fresh arm repair fixture', mode=mode,
                      native_sha256=native_sha, inputs=inputs, initial=initial,
                      initial_arm_contacts=initial_contacts, foreign_snapshot_input=False,
                      velocity_or_internal_state_injection=False, mj_step_forbidden=True,
                      solver_or_force_grade_flag_changes=False, completed=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        hashes, events = [], []
        counts, maxima = collections.Counter(), collections.defaultdict(float)
        for tick in range(20):
            before = physical(w)
            peak = w.step(1)
            h = signature(w, peak)
            hashes.append(h)
            if baseline is not None:
                assert h == baseline['per_tick_digests'][tick]
            velocity = np.asarray(w.velocities()[0])
            orientation = rotation(w.poses()[0][3:])
            inertia = orientation@np.asarray(props['tensor_kg_m2'])@orientation.T
            kinetic = .5*props['mass_kg']*float(velocity[:3]@velocity[:3])+.5*float(velocity[3:]@inertia@velocity[3:])
            maxima['body_kinetic_energy_j'] = max(maxima['body_kinetic_energy_j'], kinetic)
            maxima['body_linear_speed_m_s'] = max(maxima['body_linear_speed_m_s'], float(np.linalg.norm(velocity[:3])))
            maxima['joint_speed_rad_s'] = max(maxima['joint_speed_rad_s'], float(np.max(np.abs(w.joint_velocities()))))
            if mode != 'on':
                continue
            ledger = w.impulse_ledger()['last_native_interval']
            coverage(ledger)
            residual = balance(before, physical(w), props, 1, w.dt, ledger)
            for key in ('linear_unexplained_ns', 'frozen_inertia_angular_unexplained_nms', 'physical_angular_unexplained_nms', 'orientation_transport_nms'):
                maxima[key] = max(maxima[key], float(np.linalg.norm(residual[key])))
            assert np.linalg.norm(residual['linear_unexplained_ns']) < 1e-12
            assert np.linalg.norm(residual['frozen_inertia_angular_unexplained_nms']) < 1e-14
            repairs = []
            for row in ledger['pairs']:
                counts[row['producer']] += 1
                j, c = np.asarray(row['impulse_on_b_world_ns']), np.asarray(row['pure_couple_on_b_world_nms'])
                p = np.asarray(row['application_point_world_m'])
                for key, sign in (('a', -1.), ('b', 1.)):
                    r = p-np.asarray(row['moment_reference_'+key+'_world_m'])
                    expected = np.cross(r, sign*j)+sign*c
                    actual = row['moment_on_'+key+'_about_reference_world_nms']
                    assert np.linalg.norm(expected-actual) < 1e-16
                if row['producer'] == 'arm_coupled_body_velocity_repair':
                    assert row['a']['kind'] == 'arm' and row['a']['body_id'] is None
                    assert row['b']['kind'] == 'pile' and row['b']['body_id'] == 1
                    assert row['b']['moment_reference'] == 'com_at_constraint_evaluation_before_geometric_correction'
                    assert row['pure_couple_on_b_world_nms'] == [0., 0., 0.]
                    counts['arm_repair_nonzero_j'] += int(np.linalg.norm(j) > 0)
                    maxima['arm_repair_impulse_ns'] = max(maxima['arm_repair_impulse_ns'], float(np.linalg.norm(j)))
                    repairs.append(row)
            events.append(dict(tick=w.tick, residual=residual, repairs=repairs,
                               body_velocity_impulses_complete=ledger['body_velocity_impulses_complete'],
                               missing_producers=ledger['missing_producers'],
                               unresolved_subshape_endpoints=ledger['unresolved_subshape_endpoints']))
        result.update(completed=True, per_tick_digests=hashes, public_digest=digest(hashes),
                      producers=dict(counts), maxima=dict(maxima), events=events,
                      nonzero_late_arm_repair_exercised=counts['arm_repair_nonzero_j'] > 0 if mode == 'on' else None,
                      exact_branch_coverage_gap=(counts['arm_repair_nonzero_j'] == 0) if mode == 'on' else None,
                      interpretation='No retries/sweep: absence is an explicit 0.5 branch coverage gap, not inferred historical coverage')
        output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('inputs', 'initial', 'per_tick_digests', 'events')}))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-root', type=Path, required=True)
    parser.add_argument('--teacher-ledger', type=Path, required=True)
    parser.add_argument('--mode', choices=('reference', 'off', 'on'), required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.teacher_root, args.teacher_ledger, args.mode,
        json.loads(args.baseline.read_text()) if args.baseline else None, args.output)
