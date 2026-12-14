"""Published-0.5 versus observational-off/on qualification, fresh worlds only.

No old snapshots, MuJoCo dynamics fallback, solver/grade/force flag changes or
readout optimization. Generate reference JSON with the EXACT published native,
then run off/on against that reference. Old0.4 records are supplementary only
where the physical fixture and signature actually match (teacher/solid).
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
from legophys import World, __version__
from legophys.mjcf_scene import load

import check_annular
import profile_narrow_replay
from check_impulse_ledger import PUBLISHED, signature
from impulse_ledger_checks import balance, digest, net, physical


def observe(w, mode):
    if mode != 'reference':
        w.configure_impulse_ledger(mode == 'on')
    return w


def coverage(ledger):
    assert ledger['body_velocity_impulses_complete']
    assert ledger['dropped_records'] == ledger['arm_metadata_misses'] == 0
    assert ledger['arm_final_pass_observed']
    assert ledger['arm_rows_registered'] == ledger['arm_rows_final_recorded']
    assert not ledger['full_arm_momentum_complete']
    assert not ledger['static_reaction_impulses_complete']
    assert not ledger['physical_angular_conservation_validated']
    assert not ledger['hardware_validated']


def teacher(root, mode, baseline, old, output):
    episode = json.loads((root/'episode-teacher.json').read_text())
    initial = episode['initial_state']
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    assert hashlib.sha256((root/'model.xml').read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    frames = [json.loads(v) for v in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    hashes, events = [], []
    counts, maxima, arrays = collections.Counter(), collections.defaultdict(float), collections.defaultdict(list)
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        w, _, _, _ = load(root/'model.xml', Path(episode['scene']['assets'][0]['path']).parent, q)
        observe(w, mode)
        props = w.body_mass_properties()[0]
        previous = initial
        for frame in frames:
            assert physical(w) == previous == frame['pre']
            w.control(frame['action']['joint_targets_rad'])
            for expected in frame['diagnostics']['tick_evidence']:
                before = previous
                peak = w.step(1)
                after = physical(w)
                h = signature(w, peak)
                if baseline is not None:
                    assert h == baseline['per_tick_digests'][w.tick-1]
                if old is not None:
                    legacy = digest((after, w.contacts(), w.arm_contacts(), w.support_impulses(1),
                                     w.jaw_loads(1), w.jaw_balance(), peak))
                    assert legacy == old['per_tick_digests'][w.tick-1]
                assert w.jaw_loads(1) == expected['jaw_loads_n']
                hashes.append(h)
                if mode == 'on':
                    ledger = w.impulse_ledger(1)['last_native_interval']
                    coverage(ledger)
                    assert (ledger['pre_tick'], ledger['post_tick'], ledger['dt_s']) == (w.tick-1, w.tick, w.dt)
                    residual = balance(before, after, props, 1, w.dt, ledger)
                    for key in ('linear_unexplained_ns', 'frozen_inertia_angular_unexplained_nms', 'physical_angular_unexplained_nms', 'orientation_transport_nms'):
                        maxima[key] = max(maxima[key], float(np.linalg.norm(residual[key])))
                        arrays[key].append(residual[key])
                    assert np.linalg.norm(residual['linear_unexplained_ns']) < 1e-12
                    assert np.linalg.norm(residual['frozen_inertia_angular_unexplained_nms']) < 1e-14
                    for row in ledger['pairs']:
                        counts[row['producer']] += 1
                    if w.tick in (1, 57, 25633, 30000, 32600):
                        events.append(dict(tick=w.tick, residual=residual, ledger=ledger))
                previous = after
            assert previous == frame['post']
    assert len(hashes) == 32600
    if arrays:
        np.savez_compressed(output.with_suffix('.npz'), **arrays)
    return dict(per_tick_digests=hashes, public_digest=digest(hashes), ticks=len(hashes),
                exact_recorded_pre_post_transitions=len(frames), old_original04_exact=old is not None,
                producers=dict(counts), maxima=dict(maxima), sampled_events=events)


def solid(folder, mode, baseline, old, output):
    original = profile_narrow_replay.load
    def loaded(*args, **kwargs):
        result = original(*args, **kwargs)
        observe(result[0], mode)
        return result
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        with patch.object(profile_narrow_replay, 'load', loaded):
            report = profile_narrow_replay.run(folder, Path('/mnt/dockyard/lego-robot-data'),
                output.with_name(output.stem+'-raw.json'), True)
    if baseline is not None:
        assert report['full_physical_digest'] == baseline['physical_digest']
        assert report['grades_digest'] == baseline['grades_digest']
        for a,b in zip(report['episodes'], baseline['episodes'], strict=True):
            assert a['per_tick_digests'] == b['per_tick_digests']
            assert [v['grade'] for v in a['rows']] == [v['grade'] for v in b['rows']]
            assert a['initial_state_digest'] == b['initial_state_digest']
            assert a['final_state_digest'] == b['final_state_digest']
    if old is not None:
        assert report['full_physical_digest'] == old['full_physical_digest']
        assert report['grades_digest'] == old['grades_digest']
        for a,b in zip(report['episodes'], old['episodes'], strict=True):
            assert a['per_tick_digests'] == b['per_tick_digests']
            assert [v['grade'] for v in a['rows']] == [v['grade'] for v in b['rows']]
    return dict(ticks=2800, exact_grade_dicts=14, physical_digest=report['full_physical_digest'],
                grades_digest=report['grades_digest'], episodes=report['episodes'],
                old_original04_exact=old is not None)


def grasp(fixture, robot, mode, baseline):
    hashes, events = [], []
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        w = observe(World.primitive_3001(), mode)
        for event in json.loads((fixture/'drops.json').read_text())['events']:
            w.step(round(500*event['simulation_time_s'])-w.tick)
            w.add_event(json.dumps(event['placements']))
        assert len(w.poses()) == 100
        w.step(200)
        w.step(1300)
        w.start_pick(str(robot), accessible=True, paired=True)
        target = w.pick_state()[0]
        start_z = w.poses()[target-1][2]
        if baseline is not None:
            assert target == baseline['target']
        props = w.body_mass_properties()[target-1]
        for tick in range(5000):
            selected = mode == 'on' and tick in (0, 599, 950, 999, 1265, 1266, 1267, 1499, 4999)
            if selected:
                before = physical(w)
            peak = w.step(1)
            h = digest((physical(w), w.contacts(), w.arm_contacts(), w.self_contacts(),
                        w.jaw_loads(target), w.jaw_balance(), w.pick_state(), peak))
            hashes.append(h)
            if baseline is not None:
                assert h == baseline['per_tick_digests'][tick]
            if selected:
                ledger = w.impulse_ledger(target)['last_native_interval']
                coverage(ledger)
                residual = balance(before, physical(w), props, target, w.dt, ledger)
                assert np.linalg.norm(residual['linear_unexplained_ns']) < 1e-12
                assert np.linalg.norm(residual['frozen_inertia_angular_unexplained_nms']) < 1e-14
                events.append(dict(pick_step=tick, ledger=ledger, residual=residual))
        grade = dict(lift_m=w.poses()[target-1][2]-start_z, slip_m=w.pick_state()[1], arm_depth_m=w.arm_depth())
        grade['passed'] = grade['lift_m'] >= .060 and grade['slip_m'] < .0001 and grade['arm_depth_m'] < .00005
        if baseline is not None:
            assert grade == baseline['grade']
    return dict(ticks=5000, target=target, grade=grade, per_tick_digests=hashes,
                public_digest=digest(hashes), sampled_events=events,
                unchanged_gate=dict(min_lift_m=.060, max_slip_m=.0001, max_arm_depth_m=.00005),
                not_a_fix_for_original04_target52=True)


def annular(mode, baseline):
    class Observed:
        def __getattr__(self, name):
            original = getattr(World, name)
            def call(*args, **kwargs):
                result = original(*args, **kwargs)
                return observe(result, mode) if isinstance(result, World) else result
            return call
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        with patch.object(check_annular, 'World', Observed()):
            report = check_annular.check()
    comparison = {k:v for k,v in report.items() if k not in ('native_sha256', 'runtime')}
    if baseline is not None:
        # JSON normalizes native contact tuples to arrays in the saved reference.
        assert digest(comparison) == baseline['physical_digest']
    return dict(physical_report=comparison, physical_digest=digest(comparison))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scenario', choices=('teacher', 'solid', 'grasp', 'annular'))
    parser.add_argument('--mode', choices=('reference', 'off', 'on'), required=True)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--robot', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--old-records', type=Path)
    parser.add_argument('--native-sha', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    actual = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert __version__ == '0.5.0' and actual == args.native_sha
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    old = json.loads(args.old_records.read_text()) if args.old_records else None
    if args.mode == 'reference':
        assert actual == PUBLISHED and baseline is None
    else:
        assert baseline is not None and baseline['native_sha256'] == PUBLISHED
        assert baseline['scenario'] == args.scenario
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.scenario == 'teacher':
        result = teacher(args.input, args.mode, baseline, old, args.output)
    elif args.scenario == 'solid':
        result = solid(args.input, args.mode, baseline, old, args.output)
    elif args.scenario == 'grasp':
        result = grasp(args.input, args.robot, args.mode, baseline)
    else:
        result = annular(args.mode, baseline)
    result.update(scenario=args.scenario, mode=args.mode, native_sha256=actual,
                  foreign_snapshot_input=False, mj_step_forbidden=True,
                  physics_settings_force_or_grade_changes=False)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_tick_digests', 'sampled_events', 'episodes', 'physical_report')}), flush=True)
