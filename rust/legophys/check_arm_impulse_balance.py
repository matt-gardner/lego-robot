"""Frozen-operator joint impulse regressions, without full-arm force claims.

Each real interval compares prepare-time M0*(dq_after-dq_before-SUM recorded
correction dq) to motor-bias plus independently reconstructed final contact
J^T impulses/couples. Corrections are subtracted as actual numerical changes,
NOT converted to physical forces/static reactions. Never loads old snapshots.
"""
import argparse
import collections
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys import World
from legophys.mjcf_scene import load

from arm_impulse_balance import contact_generalized_impulse, frozen_arm_balance
from audit_support_force import physical
import diagnose_paired_grasp as grasp_runner


NATIVE = 'cb762ba024264b83b0f49907a7b77d0aa140c0bf6c799a1a9da3032396e988a8'


def synthetic():
    frames = [[j*.1, 0., 0., 1., 0., 0., 0.] for j in range(6)]
    arm = dict(kind='arm', body_id=None, link_id=4)
    pile = dict(kind='pile', body_id=1, link_id=None)
    pair = dict(phase='solver_final', a=arm, b=pile,
                application_point_world_m=[.5, .2, .3],
                impulse_on_b_world_ns=[0., .003, 0.],
                pure_couple_on_b_world_nms=[0., 0., .002])
    expected = np.array([-.0035, -.0032, -.0029, -.0026, -.0023, 0.])
    contact, _ = contact_generalized_impulse(frames, [pair])
    np.testing.assert_allclose(contact, expected, rtol=0, atol=1e-18)
    mass = np.diag(np.arange(1, 7)*.001)
    before = np.array([.2, -.3, .4, -.5, .6, -.7])
    correction = np.array([.01, -.02, .03, -.04, .05, -.06])
    motor, bias = np.arange(6)*.0001, np.arange(6)*.00003
    after = before+np.linalg.solve(mass, motor-bias+expected)+correction
    interval = dict(arm_present=True, arm_final_pass_observed=True,
        arm_rows_registered=1, arm_rows_final_recorded=1, arm_metadata_misses=0,
        dropped_records=0, full_arm_momentum_complete=False,
        static_reaction_impulses_complete=False,
        physical_angular_conservation_validated=False, pairs=[pair],
        joint_changes=[dict(delta_velocity_rad_s=correction.tolist(), not_a_direct_body_force=True)],
        actuation=[dict(dq_before_motor_rad_s=before.tolist(),
                        mass_matrix_row_major_kg_m2=mass.tolist(),
                        motor_generalized_impulse_nms=motor.tolist(),
                        bias_generalized_impulse_nms=bias.tolist())])
    result = frozen_arm_balance(frames, before, after, interval)
    assert result['frozen_operator_residual_norm_nms'] < 1e-17
    negatives = {}
    for name in ('flipped_sign', 'missing_couple', 'double_final', 'missing_correction'):
        bad = deepcopy(interval)
        if name == 'flipped_sign':
            for field in ('impulse_on_b_world_ns', 'pure_couple_on_b_world_nms'):
                bad['pairs'][0][field] = (-np.asarray(bad['pairs'][0][field])).tolist()
        elif name == 'missing_couple':
            bad['pairs'][0]['pure_couple_on_b_world_nms'] = [0., 0., 0.]
        elif name == 'double_final':
            bad['pairs'] *= 2
            bad['arm_rows_registered'] = bad['arm_rows_final_recorded'] = 2
        else:
            bad['joint_changes'] = []
        residual = frozen_arm_balance(frames, before, after, bad)['frozen_operator_residual_norm_nms']
        assert residual > 1e-5, (name, residual)
        negatives[name] = residual
    # An internal pair contributes no virtual work to a shared upstream joint.
    self_pair = deepcopy(pair)
    self_pair.update(a=dict(kind='arm', body_id=None, link_id=0), b=arm)
    internal, _ = contact_generalized_impulse(frames, [self_pair])
    assert internal[0] == 0 and np.linalg.norm(internal[1:]) > 1e-4
    wrong = deepcopy(self_pair)
    wrong['a'] = dict(kind='static', body_id=0, link_id=None)
    aliased, _ = contact_generalized_impulse(frames, [wrong])
    assert abs(aliased[0]) > 1e-4
    negatives['arm_link0_as_static0'] = float(abs(aliased[0]))
    # Global translation of frames and shared application point cannot change Q.
    shifted = np.asarray(frames)
    translation = np.array([17., -23., 11.])
    shifted[:, :3] += translation
    shifted_pair = deepcopy(pair)
    shifted_pair['application_point_world_m'] = (np.array(pair['application_point_world_m'])+translation).tolist()
    translated, _ = contact_generalized_impulse(shifted, [shifted_pair])
    np.testing.assert_allclose(translated, expected, rtol=0, atol=1e-16)
    return dict(result=result, deliberately_corrupted_residuals_nms=negatives,
                upstream_self_virtual_work_zero=True, world_translation_invariant=True)


def teacher(root):
    episode = json.loads((root/'episode-teacher.json').read_text())
    initial = episode['initial_state']
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    frames = [json.loads(v) for v in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    counts = collections.Counter()
    maxima = collections.defaultdict(float)
    events = []
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        w, _, _, _ = load(root/'model.xml', Path(episode['scene']['assets'][0]['path']).parent, q)
        assert physical(w) == initial
        w.configure_impulse_ledger()
        for frame in frames:
            assert physical(w) == frame['pre']
            w.control(frame['action']['joint_targets_rad'])
            for _ in frame['diagnostics']['tick_evidence']:
                before_frames, before_dq = w.arm_poses(), w.joint_velocities()
                w.step(1)
                ledger = w.impulse_ledger()['last_native_interval']
                result = frozen_arm_balance(before_frames, before_dq, w.joint_velocities(), ledger)
                residual = result['frozen_operator_residual_norm_nms']
                assert residual < 1e-12, (w.tick, result)
                maxima['frozen_operator_residual_norm_nms'] = max(maxima['frozen_operator_residual_norm_nms'], residual)
                maxima['contact_generalized_impulse_norm_nms'] = max(maxima['contact_generalized_impulse_norm_nms'], float(np.linalg.norm(result['contact_generalized_impulse_nms'])))
                counts['ticks'] += 1
                counts['final_rows'] += result['final_rows']
                counts['joint_change_records'] += result['joint_change_records']
                counts['nonzero_couple_intervals'] += int(np.linalg.norm(result['couple_generalized_impulse_nms']) > 0)
                if w.tick in (1, 57, 25633, 30000, 32600):
                    events.append(dict(tick=w.tick, balance=result))
            assert physical(w) == frame['post']
    assert counts['ticks'] == 32600 and counts['final_rows'] > 50000
    assert counts['nonzero_couple_intervals'] > 0
    return dict(counts=dict(counts), maxima=dict(maxima), sampled_events=events,
                exact_recorded_pre_post_transitions=len(frames), foreign_snapshot_input=False)


class PickObserver:
    def __init__(self, wrapped, events):
        self.world, self.events = wrapped, events
        self.pick_start = None

    def __getattr__(self, name):
        return getattr(self.world, name)

    def start_pick(self, *args, **kwargs):
        self.world.start_pick(*args, **kwargs)
        self.pick_start = self.world.tick
        self.world.configure_impulse_ledger()

    def step(self, count):
        selected = self.pick_start is not None and count == 1 and self.world.tick-self.pick_start in (0, 599, 624, 899, 949, 950, 999, 1000, 1199, 1265, 1266, 1267, 1499, 4999)
        if selected:
            frames, dq = self.world.arm_poses(), self.world.joint_velocities()
        peak = self.world.step(count)
        if selected:
            ledger = self.world.impulse_ledger()['last_native_interval']
            result = frozen_arm_balance(frames, dq, self.world.joint_velocities(), ledger)
            assert result['frozen_operator_residual_norm_nms'] < 1e-12
            self.events.append(dict(pick_step=self.world.tick-self.pick_start-1,
                balance=result, final_arm_rows=ledger['arm_rows_final_recorded'],
                pair_represented_joint_changes=sum(v['represented_by_pair_impulse'] for v in ledger['joint_changes'])))
        return peak


def grasp(fixture, robot, baseline_path, output):
    baseline = json.loads(baseline_path.read_text())
    events = []
    class Factory:
        @staticmethod
        def primitive_3001():
            return PickObserver(World.primitive_3001(), events)
    with patch.object(grasp_runner, 'World', Factory):
        report = grasp_runner.replay(fixture, robot, output.with_name(output.stem+'-grasp-replay.json'))
    assert report['per_tick_digests'] == baseline['per_tick_digests']
    assert report['target'] == 52 and not report['passed']
    assert report['maximum_slip_m'] == baseline['maximum_slip_m']
    assert len(events) == 14 and any(e['pair_represented_joint_changes'] for e in events)
    assert any(np.linalg.norm(e['balance']['couple_generalized_impulse_nms']) > 0 for e in events)
    return dict(sampled_events=events, exact_original_public_ticks=5000,
                original_target52_failure_preserved=True,
                maximum_slip_m=report['maximum_slip_m'], foreign_snapshot_input=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-root', type=Path)
    parser.add_argument('--grasp-fixture', type=Path)
    parser.add_argument('--robot', type=Path)
    parser.add_argument('--grasp-baseline', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    native_sha = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert native_sha == NATIVE
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(native_sha256=native_sha, synthetic=synthetic(),
                  kind='frozen native generalized arm operator checks, not physical momentum/static reaction validation',
                  native_or_settings_changed=False, completeness_flags_changed=False)
    if args.teacher_root:
        report['teacher'] = teacher(args.teacher_root)
    if args.grasp_fixture:
        if not (args.robot and args.grasp_baseline):
            parser.error('--robot and --grasp-baseline required with --grasp-fixture')
        report['grasp'] = grasp(args.grasp_fixture, args.robot, args.grasp_baseline, args.output)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v if k not in ('teacher', 'grasp') else {a:b for a,b in v.items() if a not in ('sampled_events',)} for k,v in report.items()}))
