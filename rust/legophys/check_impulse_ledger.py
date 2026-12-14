"""Checkpoint the observational ledger before wider producer qualification."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys import World
from legophys.mjcf_scene import load

from audit_support_force import balance, digest, physical


def signature(world, peak):
    return digest((physical(world), world.contacts(), world.arm_contacts(),
                   world.support_impulses(1), world.jaw_loads(1), world.jaw_balance(), peak))


def checkpoint(root, baseline_path, output):
    episode = json.loads((root/'episode-teacher.json').read_text())
    baseline = json.loads(baseline_path.read_text())
    initial = episode['initial_state']
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    assert hashlib.sha256((root/'model.xml').read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        def fresh():
            w, _, _, _ = load(root/'model.xml', Path(episode['scene']['assets'][0]['path']).parent, q)
            assert physical(w) == initial
            w.control(initial['joint_positions_rad'])
            return w
        off, on = fresh(), fresh()
        assert not off.impulse_ledger()['enabled']
        saved = on.save()
        on.configure_impulse_ledger()
        assert on.save() == saved  # Observer configuration is not serialized physics.
        assert on.impulse_ledger()['last_native_interval'] is None
        hashes = []
        for tick in range(57):
            before = physical(on)
            p0, p1 = off.step(1), on.step(1)
            assert signature(off, p0) == signature(on, p1) == baseline['per_tick_digests'][tick]
            hashes.append(signature(on, p1))
        after = physical(on)
        last_global = on.impulse_ledger()['last_native_interval']
        last = on.impulse_ledger(1)['last_native_interval']
        assert (last['pre_tick'], last['post_tick'], last['dt_s']) == (56, 57, .0005)
        assert last['dynamic_body_count'] == 1 and last['arm_present']
        assert not last['hardware_validated'] and last['body_velocity_impulses_complete']
        assert last['arm_final_pass_observed'] and last['arm_rows_registered'] == last['arm_rows_final_recorded']
        assert not last['static_reaction_impulses_complete']
        assert not last['physical_angular_conservation_validated']
        assert 'full_arm_generalized_stabilization_impulses_not_derived_from_recorded_dq' in last['missing_producers']
        assert len(last['actuation']) == 1 and last['actuation'][0]['not_a_direct_body_force']
        assert not last['full_arm_momentum_complete'] and last['dropped_records'] == 0
        assert not on.support_impulses(1) and not on.arm_contacts()
        impulse, moment = np.zeros(3), np.zeros(3)
        repair_count = 0
        for row in last['pairs']:
            if row['b']['body_id'] == 1:
                impulse += row['impulse_on_b_world_ns']
                moment += row['moment_on_b_about_reference_world_nms']
            if row['a']['body_id'] == 1:
                impulse -= row['impulse_on_b_world_ns']
                moment += row['moment_on_a_about_reference_world_nms']
            assert row['producer'] == 'pile_postintegration_velocity_repair'
            assert row['a']['kind'] == 'static' and row['b']['kind'] == 'pile'
            assert row['a']['body_id'] == 0 and row['b']['body_id'] == 1
            repair_count += 1
        assert repair_count > 0 and impulse[2] > 1e-4
        props = on.body_mass_properties()[0]
        residuals = balance(before, after, props, on.dt, impulse, moment)
        assert np.linalg.norm(residuals['linear_unexplained_ns']) < 1e-12
        assert np.linalg.norm(residuals['frozen_inertia_angular_unexplained_nms']) < 1e-14
        gravity = np.sum([g['impulse_world_ns'] for g in last['gravity'] if g['body_id']==1], axis=0)
        np.testing.assert_allclose(gravity, residuals['gravity_ns'], rtol=0, atol=1e-20)
        assert on.impulse_ledger(0)['last_native_interval']['gravity'] == []
        assert len(on.impulse_ledger(1)['last_native_interval']['pairs']) == repair_count
        for invalid in (2, 5, 99):
            try:
                on.impulse_ledger(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError('unknown body/arm namespace alias accepted')
        saved = on.save()
        assert on.impulse_ledger()['last_native_interval'] == last_global and on.save() == saved
        on.step(0)
        assert on.impulse_ledger()['last_native_interval'] == last_global
        assert off.step(3) == on.step(3)
        assert physical(off) == physical(on)
        assert (on.impulse_ledger()['last_native_interval']['pre_tick'], on.impulse_ledger()['last_native_interval']['post_tick']) == (59, 60)
        snapshot = on.save()  # EXACT NEW native build only, produced in this call.
        instance, epoch = on.impulse_ledger()['instance_id'], on.impulse_ledger()['epoch']
        clone = World.restore(snapshot)
        assert not clone.impulse_ledger()['enabled'] and clone.impulse_ledger()['last_native_interval'] is None
        assert clone.impulse_ledger()['instance_id'] != instance
        on.reset(snapshot)
        assert on.impulse_ledger()['enabled'] and on.impulse_ledger()['instance_id'] == instance
        assert on.impulse_ledger()['epoch'] > epoch and on.impulse_ledger()['last_native_interval'] is None
        assert physical(on) == physical(clone)
    result = dict(kind='minimal observational SI ledger checkpoint, partial producer scope',
        native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        original_baseline_native=baseline['native_sha256'], exact_original_public_records=57,
        observer_on_off_exact=True, per_tick_digests=hashes,
        late_repair_records=repair_count, observed_body_impulse_ns=impulse.tolist(),
        observed_frozen_inertia_body_angular_impulse_nms=moment.tolist(),
        residuals={k:np.asarray(v).tolist() for k,v in residuals.items()},
        ledger=last, validated_id_failures=[2,5,99], last_native_not_batch=True,
        step0_preserves=True, reset_restore_invalidate=True, derived_configuration_not_serialized=True,
        foreign_snapshot_input=False, hardware_force_validated=False,
        scope='Producing-site body impulses, separate arm/self/actuation/stabilization metadata; full arm generalized momentum/static algorithmic reactions and physical angular conservation explicitly incomplete. No grading/adoption/physics/settings changes.')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('ledger','per_tick_digests')}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checkpoint(args.teacher_root, args.baseline, args.output)
