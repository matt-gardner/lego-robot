"""Summarize measured force contracts; keep legacy incompleteness explicit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def maximum_norm(a):
    a = np.asarray(a)
    return float(np.max(np.linalg.norm(a, axis=1)))


def check(root, teacher_root, output):
    original = json.loads((root/'teacher-original.json').read_text())
    audit = json.loads((root/'teacher-force-audit.json').read_text())
    assert original['per_tick_digests'] == audit['per_tick_digests']
    assert audit['ticks'] == 32600 and audit['transitions'] == 163
    assert audit['all_pre_post_exact'] and audit['all_tick_jaw_loads_and_z_exact']
    a = np.load(root/'teacher-force-audit.npz')
    assert len(a['jaw_loads_n']) == 32600
    hold, failed, transport = slice(28600, 31000), slice(21000, 22200), slice(31000, 32600)
    assert len(a['jaw_loads_n'][hold]) == 2400 and len(a['jaw_loads_n'][failed]) == 1200
    assert np.all(a['jaw_loads_n'][failed] == 0) and np.all(a['jaw_loads_n'][hold] > 30)
    assert np.all(a['loaded_gap_minmax_m'][hold] > 0) and np.max(a['loaded_gap_minmax_m'][hold]) <= 5e-6
    assert np.all(a['pile_pairs'][hold] == 0) and np.all(a['arm_rows'][hold] == 8)
    assert maximum_norm(a['jaw_recompute_error_n']) < 1e-10
    assert maximum_norm(a['q5_reaction_error_nm']) < 1e-12
    assert np.max(abs(a['q5_raw_channel8_error_nmm'])) < 1e-9
    assert maximum_norm(a['linear_unexplained_ns'][hold]) < 1e-12
    assert maximum_norm(a['frozen_inertia_angular_unexplained_nms'][hold]) < 1e-14
    assert np.max(a['duplicate_slots']) == np.max(a['duplicate_loaded_points']) == 0
    peak = np.max(a['jaw_loads_n'], axis=0)
    peak_ticks = [np.where(a['jaw_loads_n'][:,i] == peak[i])[0]+1 for i in range(2)]
    assert all(v.tolist() == [25633] for v in peak_ticks)
    event = next(e for e in audit['events'] if e['tick'] == 57)
    assert not event['support_impulses'] and not event['rows']
    assert event['momentum']['linear_z_remainder_after_cached_pile_ns'] > 1e-4
    nonzero_z_ticks = (np.where(abs(a['linear_z_remainder_after_cached_pile_ns']) > 1e-12)[0]+1).tolist()
    assert nonzero_z_ticks == [57]
    no_pile = (a['pile_pairs'] == 0) & (np.arange(32600) != 56)
    base_synthetic = json.loads((root/'synthetic-original04.json').read_text())
    synthetic = json.loads((root/'synthetic-force-audit.json').read_text())
    synthetic_summary = []
    synthetic_ticks = 0
    for before, after in zip(base_synthetic['cases'], synthetic['cases'], strict=True):
        assert before['name'] == after['name'] and before['per_tick_digests'] == after['per_tick_digests']
        assert after['complete_population'] == 1 and after['mass_properties']['mass_kg'] > 0
        synthetic_ticks += after['ticks']
        b = np.load(root/('synthetic-force-audit-'+after['name']+'.npz'))
        if after['name'] != 'freefall':
            expected = after['mass_properties']['mass_kg']*9.81
            assert abs(float(np.mean(b['legacy_support_force_z_n'][-250:]))-expected) < 1e-14
        assert maximum_norm(b['linear_unexplained_ns']) < 1e-12
        assert maximum_norm(b['frozen_inertia_angular_unexplained_nms']) < 1e-14
        synthetic_summary.append(dict(name=after['name'], ticks=after['ticks'], mass_kg=after['mass_properties']['mass_kg'],
            late_support_force_z_n=after['last250_window']['legacy_support_force_z_n'],
            linear_residual_max_ns=maximum_norm(b['linear_unexplained_ns']),
            frozen_inertia_angular_residual_max_nms=maximum_norm(b['frozen_inertia_angular_unexplained_nms']),
            physical_angular_residual_max_nms=maximum_norm(b['physical_angular_unexplained_nms']),
            orientation_transport_max_nms=maximum_norm(b['orientation_transport_nms']),
            angular_motion_population=int(np.sum(b['angular_speed_rad_s'] > 1e-8))))
    assert synthetic_ticks == 4700
    held_force = np.mean(a['arm_impulse_ns'][hold], axis=0)/.0005
    held_tangent = np.mean(a['arm_tangent_impulse_ns'][hold], axis=0)/.0005
    result = dict(kind='compact engine support-force audit, no certification/grading change',
        teacher_original_native=original['native_sha256'], teacher_observer_native=audit['native_sha256'],
        synthetic_vector_native=synthetic['native_sha256'],
        exact_teacher_public_state_contact_load_ticks=32600, exact_teacher_pre_post_transitions=163,
        exact_solid04_vs05_control_ticks=synthetic_ticks,
        public_teacher_digest=audit['public_physical_contact_digest'],
        held_population=2400, failed_population=1200, transport_population=1600,
        peaks_n=peak.tolist(), peak_ticks=[v.tolist() for v in peak_ticks],
        held_jaw_loads_n=audit['windows']['23']['jaw_loads_n'],
        failed_jaws_exact_zero=True,
        held_mean_net_arm_force_n=held_force.tolist(), held_mean_tangent_force_n=held_tangent.tolist(),
        weight_n=audit['mass_properties']['mass_kg']*9.81,
        held_loaded_gap_range_m=[float(np.min(a['loaded_gap_minmax_m'][hold])),float(np.max(a['loaded_gap_minmax_m'][hold]))],
        representative_cold_arm_query_at30000=next(e['cold_current_arm_contacts'] for e in audit['events'] if e['tick']==30000),
        max_jaw_normal_reconstruction_error_n=maximum_norm(a['jaw_recompute_error_n']),
        max_q5_reaction_reconstruction_error_nm=maximum_norm(a['q5_reaction_error_nm']),
        raw_jaw_balance_channel8_units='N*mm, NOT N*m; independent pre-FK reconstruction, not source of jaw_loads_N magnitudes',
        raw_channel8_reconstruction_error_nmm=float(np.max(abs(a['q5_raw_channel8_error_nmm']))),
        held_linear_residual_max_ns=maximum_norm(a['linear_unexplained_ns'][hold]),
        held_frozen_inertia_angular_residual_max_nms=maximum_norm(a['frozen_inertia_angular_unexplained_nms'][hold]),
        held_physical_angular_residual_max_nms=maximum_norm(a['physical_angular_unexplained_nms'][hold]),
        no_pile_except_projection_tick_population=int(np.sum(no_pile)),
        no_pile_except57_linear_residual_max_ns=maximum_norm(a['linear_unexplained_ns'][no_pile]),
        no_pile_except57_frozen_angular_residual_max_nms=maximum_norm(a['frozen_inertia_angular_unexplained_nms'][no_pile]),
        cached_z_completeness_counterexample=dict(tick=57, before=event['before'], after=event['after'],
            arm_rows=0, pile_pairs=0,
            inferred_missing_linear_impulse_ns=event['momentum']['linear_unexplained_ns'],
            inferred_missing_frozen_inertia_angular_impulse_nms=event['momentum']['frozen_inertia_angular_unexplained_nms'],
            status='source post-integration velocity projection is unreported by caches; impulse inferred from independent momentum, not an instrumented validated projection ledger'),
        known_cached_z_subtracted_nonroundoff_ticks=nonzero_z_ticks,
        row_slots_unique=True, duplicate_loaded_application_points=0,
        coincident_application_point_tick_count=int(np.sum(a['duplicate_points']>0)),
        coincidence_scope='exact same target/link application point+normal; not a material-duplication proof. Loaded filter matches gap<=100um and normal force>1e-5N.',
        static_arm_rows_population=int(np.sum(a['static_arm_rows']>0)),
        synthetic_controls=synthetic_summary,
        formulas=dict(linear='m*(v_after-v_before) - m*g*dt - J_cached',
            frozen_angular='I_pre*(omega_after-omega_before) - sum((application_point-COM_pre) cross J + tau)',
            physical_angular='I_after*omega_after-I_pre*omega_before - cached angular impulse',
            orientation_transport='(I_after-I_pre)*omega_after; integrator/projection orientation effect, NOT external force',
            pose_increment='COM_after-COM_before-v_POST*dt; mixes position corrections and any post-integration velocity repair, not pure force'),
        evidence_gaps=['pile x/y and moments absent from legacy public scalar', 'arm coverage absent from support_impulses',
            'post-integration velocity-repair impulses and application points unreported',
            'full physical angular-momentum orientation/integration residual must stay separate',
            'joint motor/bias/reaction channels do not include full M(q),arm stabilization or generalized-momentum accounting'],
        hardware_force_validated=False, grading_or_force_thresholds_changed=False, new_native_api=False,
        snapshots_loaded=False, new_teacher_motion_or_collection=False)
    for name in ('qualification-teacher.json','raw-jaw-loads.csv','raw-jaw-load-distributions.json'):
        result[name+'_sha256'] = hashlib.sha256((teacher_root/name).read_bytes()).hexdigest()
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cached_z_completeness_counterexample','synthetic_controls','formulas')}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--teacher-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.root, args.teacher_root, args.output)
