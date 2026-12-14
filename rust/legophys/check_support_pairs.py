"""Read-only two-body/static action-reaction and ID controls; no force API change."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import legophys._native as native
from legophys import World

from audit_support_force import (ANNULAR_SOLID_CONTROL, ORIGINAL, REFERENCE_KG,
                                 balance, com, digest, physical, stats)
from check_catalog import manifest
from diagnose_paired_grasp import rotation


def check(output, vectors=False):
    native_sha = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert native_sha == (ANNULAR_SOLID_CONTROL if vectors else ORIGINAL)
    lower, upper = manifest(), manifest()
    lower['part_id'], upper['part_id'] = 'lower4g', 'upper8g'
    upper['inertial']['mass_kg'] *= 2
    upper['inertial']['diagonal_kg_m2'] = [v*2 for v in upper['inertial']['diagonal_kg_m2']]
    world = World.from_catalog_part(json.dumps(lower), xyz=[0, 0, .002])
    assert world.add_catalog_part(json.dumps(upper), [.001, -.001, .020], [1, 0, 0, 0]) == 2
    assert world.mapping()['body_ids'] == [1, 2]
    assert world.mapping()['body_names'] == ['lower4g#1', 'upper8g#2']
    assert world.support_impulses(99) == []
    for invalid in (0, 99):
        try:
            world.jaw_loads(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('jaw_loads accepted invalid dynamic body ID')
    props = world.body_mass_properties()
    hashes, supports, events, linear, angular, world_balance = [], [], [], [], [], []
    velocity_history = []
    for tick in range(1500):
        before = physical(world)
        peak = world.step(1)
        after = physical(world)
        saved = world.save() if tick in (0, 1499) else None
        reported = {i:dict(world.support_impulses(i)) for i in (0, 1, 2)}
        for a, pairs in reported.items():
            for b, value in pairs.items():
                assert value == -reported[b][a]
        table_z = sum(reported[0].values())*REFERENCE_KG*.001/world.dt
        lower_z = sum(reported[1].values())*REFERENCE_KG*.001/world.dt
        upper_z = sum(reported[2].values())*REFERENCE_KG*.001/world.dt
        supports.append([table_z, lower_z, upper_z,
                         reported[1].get(2, 0)*REFERENCE_KG*.001/world.dt])
        velocity_history.append(after['body_velocities_m_s_rad_s'])
        if vectors:
            raw = world.cached_pile_contact_geometry()
            impulses, moments, origin_moments = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
            frames = [[0, 0, -.013, 1, 0, 0, 0]]+before['body_poses_xyz_wxyz']
            centers = [np.array([0, 0, -.013])]+[com(p, prop) for p,prop in zip(frames[1:], props, strict=True)]
            for row in raw:
                a, b = row['pair']
                point = np.array(frames[a][:3])+rotation(frames[a][3:])@row['point_body1_m']
                j = np.array(row['solver_impulse_world_ns'])
                for body, sign in ((a, -1), (b, 1)):
                    impulses[body] += sign*j
                    moments[body] += np.cross(point-centers[body], sign*j)
                    origin_moments[body] += np.cross(point, sign*j)
            for body in (0, 1, 2):
                assert abs(impulses[body, 2]-sum(reported[body].values())*REFERENCE_KG*.001) < 1e-15
            values = []
            for body in (1, 2):
                one_before = dict(body_poses_xyz_wxyz=[frames[body]], body_velocities_m_s_rad_s=[before['body_velocities_m_s_rad_s'][body-1]])
                one_after = dict(body_poses_xyz_wxyz=[after['body_poses_xyz_wxyz'][body-1]], body_velocities_m_s_rad_s=[after['body_velocities_m_s_rad_s'][body-1]])
                values.append(balance(one_before, one_after, props[body-1], world.dt, impulses[body], moments[body]))
            linear.append([v['linear_unexplained_ns'] for v in values])
            angular.append([v['frozen_inertia_angular_unexplained_nms'] for v in values])
            world_balance.append([np.linalg.norm(impulses.sum(0)), np.linalg.norm(origin_moments.sum(0))])
            if tick in (0, 40, 100, 1499):
                events.append(dict(tick=world.tick, before=before, after=after, raw_rows=raw,
                    per_body_impulses_ns=impulses.tolist(), per_body_com_moments_nms=moments.tolist(),
                    static_moment_reference_m=centers[0].tolist(), reported=reported))
        if saved is not None:
            assert world.save() == saved
        hashes.append(digest((after, world.contacts(), reported, peak)))
    supports, velocity_history = np.asarray(supports), np.asarray(velocity_history)
    dt = world.dt
    # Compare measured support to actual momentum change, not assumed settlement.
    start_velocity = velocity_history[-251, :, 2]
    end_velocity = velocity_history[-1, :, 2]
    expected = np.array([p['mass_kg']*9.81 for p in props])+np.array([p['mass_kg'] for p in props])*(end_velocity-start_velocity)/(250*dt)
    assert np.max(abs(supports[-250:, 1:3].mean(0)-expected)) < 1e-12
    result = dict(kind='fresh two-body/static support endpoint regression', native_sha256=native_sha,
        vector_observer=vectors, ticks=1500, dt=dt, body_ids=[1, 2], static_id=0,
        part_mass_kg=[p['mass_kg'] for p in props],
        exact_pairwise_signed_reciprocity=True, unknown_positive_support_id_returns_empty=True,
        jaw_invalid_dynamic_ids_rejected=[0, 99], query_snapshot_noninterference_checks=2,
        last250_force_columns='static reaction Z,lower net Z,upper net Z,upper-on-lower pair Z',
        last250_forces_n=stats(supports[-250:]), expected_dynamic_net_forces_from_momentum_n=expected.tolist(),
        public_state_contact_digest=digest(hashes), per_tick_digests=hashes, events=events,
        scope='internal synthetic endpoint/sign/normalization control only; no new API, physics, grader, runtime upgrade, hardware certification or dataset collection; no snapshot input')
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(forces_n=supports, body_velocities=velocity_history)
    if vectors:
        l, m, action = np.asarray(linear), np.asarray(angular), np.asarray(world_balance)
        result['per_body_linear_residual_max_ns'] = np.max(np.linalg.norm(l, axis=2), axis=0).tolist()
        result['per_body_frozen_angular_residual_max_nms'] = np.max(np.linalg.norm(m, axis=2), axis=0).tolist()
        result['global_internal_impulse_origin_moment_roundoff_max'] = action.max(0).tolist()
        result['global_roundoff_columns'] = ['norm(sum J) Ns', 'norm(sum moment_about_world_origin) Nm*s']
        assert np.max(np.linalg.norm(l, axis=2)) < 1e-12
        assert np.max(np.linalg.norm(m, axis=2)) < 1e-14
        arrays.update(linear_residual_ns=l, frozen_angular_residual_nms=m, internal_action_reaction=action)
    np.savez_compressed(output.with_suffix('.npz'), **arrays)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('events','per_tick_digests')}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--vectors', action='store_true')
    args = parser.parse_args()
    check(args.report, args.vectors)
