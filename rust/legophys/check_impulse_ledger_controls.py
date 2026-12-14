"""Fresh 0.5 SI units/signs/action-reaction/lifecycle and real self-link controls."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys import World
from legophys.mjcf_scene import load

import check_mjcf
from check_api import state
from check_catalog import manifest
from check_impulse_ledger import PUBLISHED, signature
from impulse_ledger_checks import balance, digest, net, physical


def controls(mode, baseline):
    reports = []
    for name, ticks in (('freefall', 200), ('table4g', 1500), ('table8g', 1500), ('tilted4g', 1500), ('pair', 1500)):
        m = manifest()
        attitude = [1., 0., 0., 0.]
        if name == 'table8g':
            m['inertial']['mass_kg'] *= 2
            m['inertial']['diagonal_kg_m2'] = [v*2 for v in m['inertial']['diagonal_kg_m2']]
        if name == 'tilted4g':
            axis = np.array([1., 2., 3.])/np.sqrt(14)
            attitude = [float(np.cos(.37)), *(axis*np.sin(.37)).tolist()]
            m['inertial']['center_of_mass_m'] = [.001, -.0005, .001]
            m['shapes'][0]['half_extents_m'] = [.005, .007, .004]
        if name == 'pair':
            lower, upper = manifest(), manifest()
            lower['part_id'], upper['part_id'] = 'lower4g', 'upper8g'
            upper['inertial']['mass_kg'] *= 2
            upper['inertial']['diagonal_kg_m2'] = [v*2 for v in upper['inertial']['diagonal_kg_m2']]
            w = World.from_catalog_part(json.dumps(lower), xyz=[0, 0, .002])
            assert w.add_catalog_part(json.dumps(upper), [.001, -.001, .020], [1, 0, 0, 0]) == 2
        else:
            w = World.from_catalog_part(json.dumps(m), xyz=[0, 0, 1. if name == 'freefall' else .04], wxyz=attitude)
        if mode != 'reference':
            w.configure_impulse_ledger(mode == 'on')
        props = w.body_mass_properties()
        hashes, maxima, forces = [], collections.defaultdict(float), []
        for tick in range(ticks):
            before = physical(w)
            peak = w.step(1)
            h = signature(w, peak)
            hashes.append(h)
            if baseline is not None:
                assert h == baseline['cases'][len(reports)]['per_tick_digests'][tick]
            if mode != 'on':
                continue
            ledger = w.impulse_ledger()['last_native_interval']
            assert ledger['body_velocity_impulses_complete'] and ledger['static_reaction_impulses_complete']
            assert not ledger['arm_present'] and ledger['missing_producers'] == []
            assert not ledger['dropped_records'] and not ledger['physical_angular_conservation_validated']
            forces.append([net(ledger, i)[0][2]/w.dt for i in range(len(props)+1)])
            for i, prop in enumerate(props, 1):
                residual = balance(before, physical(w), prop, i, w.dt, ledger)
                for key in ('linear_unexplained_ns', 'frozen_inertia_angular_unexplained_nms', 'physical_angular_unexplained_nms', 'orientation_transport_nms'):
                    maxima[key] = max(maxima[key], float(np.linalg.norm(residual[key])))
                assert np.linalg.norm(residual['linear_unexplained_ns']) < 1e-12
                assert np.linalg.norm(residual['frozen_inertia_angular_unexplained_nms']) < 1e-14
            for row in ledger['pairs']:
                j = np.asarray(row['impulse_on_b_world_ns'])
                origin_moment = np.asarray(row['moment_on_a_about_reference_world_nms']) + np.cross(row['moment_reference_a_world_m'], -j)
                origin_moment += np.asarray(row['moment_on_b_about_reference_world_nms']) + np.cross(row['moment_reference_b_world_m'], j)
                maxima['internal_origin_moment_nms'] = max(maxima['internal_origin_moment_nms'], float(np.linalg.norm(origin_moment)))
                assert row['a']['kind'] in ('static', 'pile') and row['b']['kind'] == 'pile'
            if name == 'freefall':
                assert ledger['pairs'] == [] and w.velocities()[0][3:] == [0., 0., 0.]
        record = dict(name=name, ticks=ticks, per_tick_digests=hashes, public_digest=digest(hashes), maxima=dict(maxima))
        if mode == 'on':
            late = np.mean(forces[-250:], axis=0)
            expected = np.array([0.]*(len(props)+1) if name == 'freefall' else [-sum(p['mass_kg'] for p in props)*9.81, *[p['mass_kg']*9.81 for p in props]])
            np.testing.assert_allclose(late, expected, rtol=0, atol=1e-10)
            record['late_window_ticks'] = min(250, ticks)
            record['late_signed_static_and_body_forces_z_n'] = late.tolist()
            status = w.impulse_ledger()
            spawn = w.add_catalog_part(json.dumps(manifest()), [.1, 0, .05], [1, 0, 0, 0])
            assert w.impulse_ledger()['epoch'] > status['epoch'] and w.impulse_ledger()['last_native_interval'] is None
            w.step(1)
            spawned = w.impulse_ledger(spawn)['last_native_interval']
            assert spawned['pairs'] == [] and len(spawned['gravity']) == 1
            assert spawned['body_velocity_impulses_complete']
            record['spawn_invalidates_epoch_and_new_body_has_valid_zero_contacts'] = True
        reports.append(record)
    return dict(cases=reports, ticks=sum(v['ticks'] for v in reports))


def self_contact(trace):
    rows, counts = [], []
    class Paired:
        def __init__(self, off, on):
            self.off, self.on = off, on
        def __getattr__(self, name):
            return getattr(self.on, name)
        def step(self, count):
            p0, p1 = self.off.step(count), self.on.step(count)
            assert p0 == p1 and state(self.off) == state(self.on)
            ledger = self.on.impulse_ledger()['last_native_interval']
            assert ledger['body_velocity_impulses_complete']
            assert ledger['arm_rows_registered'] == ledger['arm_rows_final_recorded']
            assert ledger['arm_final_pass_observed'] and not ledger['dropped_records']
            assert not ledger['full_arm_momentum_complete'] and not ledger['static_reaction_impulses_complete']
            own = [r for r in ledger['pairs'] if r['producer'] == 'arm_self_native_solver']
            for row in own:
                assert row['a']['kind'] == row['b']['kind'] == 'arm'
                assert row['a']['body_id'] is None and row['b']['body_id'] is None
                assert {row['a']['link_id'], row['b']['link_id']} == {0, 4}
            rows.extend(own)
            counts.append(len(own))
            return p1
    def loaded(*args, **kwargs):
        off, *mapping = load(*args, **kwargs)
        on, *other = load(*args, **kwargs)
        assert mapping[0] == other[0] and mapping[2] == other[2]
        np.testing.assert_array_equal(mapping[1], other[1])
        on.configure_impulse_ledger()
        return Paired(off, on), *mapping
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        with patch.object(check_mjcf, 'load', loaded):
            check_mjcf.check(trace)
    assert rows and any(np.linalg.norm(r['impulse_on_b_world_ns']) > 0 for r in rows)
    return dict(fresh_paired_intervals=len(counts), real_self_rows=len(rows), interval_self_row_counts=counts,
                exact_on_off_physical_contact_state=True, arm_link0_not_static0=True, example=rows[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('reference', 'off', 'on'), required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--native-sha', required=True)
    parser.add_argument('--self-trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    actual = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert actual == args.native_sha
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if args.mode == 'reference':
        assert actual == PUBLISHED and baseline is None
    else:
        assert baseline is not None and baseline['native_sha256'] == PUBLISHED
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        report = controls(args.mode, baseline)
    if args.self_trace:
        assert args.mode == 'on'
        report['real_self'] = self_contact(args.self_trace.resolve())
    report.update(native_sha256=actual, mode=args.mode, foreign_snapshot_input=False, mj_step_forbidden=True,
                  solver_or_force_grade_flag_changes=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({**{k:v for k,v in report.items() if k != 'cases'},
        'cases': [{k:v for k,v in c.items() if k != 'per_tick_digests'} for c in report['cases']]}))
