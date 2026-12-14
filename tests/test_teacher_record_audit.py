"""Tape-only analysis preserves extrema, failures and original grades."""
import json
import os
from pathlib import Path

import pytest

from so101.teacher_record_audit import digest, distribution, force_summary, samples


def test_distribution_preserves_zero_extrema_and_first_peak():
    trace=[dict(tick=i+1,time_s=(i+1)*.0005,decision_id=20,transition_index=0,
                jaw_0_n=v,jaw_1_n=-v) for i,v in enumerate([0.,2.,131.7,131.7])]
    result=distribution(trace)
    assert result['samples']==4
    assert result['jaws'][0]['max_n']==131.7
    assert result['jaws'][0]['mean_n']==pytest.approx(66.35)
    assert result['jaws'][0]['first_peak']['tick']==3
    assert result['jaws'][0]['equal_max_samples']==2
    assert result['jaws'][0]['zero_samples']==1
    assert result['jaws'][1]['min_n']==-131.7  # No clipping or absolute value.
    assert result['jaws'][1]['max_n']==0


def test_samples_preserve_decision_and_timestamps():
    rows=[dict(dt_s=.0005,decision_id=17,index=3,diagnostics=dict(tick_evidence=[
        dict(tick=21001,jaw_loads_n=[0,0]),dict(tick=21002,jaw_loads_n=[1,2])]))]
    trace=samples(rows)
    assert len(trace)==2 and trace[0]['time_s']==10.5005
    assert trace[0]['decision_id']==17 and trace[1]['jaw_1_n']==2


def test_actual_rectangular_record_when_requested():
    location=os.environ.get('LEGO_CAMERA_TEACHER_RECTANGULAR')
    if not location:pytest.skip('set LEGO_CAMERA_TEACHER_RECTANGULAR for immutable actual record audit')
    from so101.rust_demonstrations import validate_transition
    root=Path(location)
    load=lambda name:json.loads((root/name).read_text())
    manifest=load('manifest-teacher-rectangular-004.json')
    for name, metadata in manifest['artifacts'].items():
        assert digest(root/name)==metadata['sha256'],name
        assert (root/name).stat().st_mode & 0o004,name
    scene=load('scene.json');episode=load('episode-teacher.json');q=load('qualification-teacher.json')
    assert scene['source_part_id']=='3001' and scene['frozen_family_split']=='train'
    assert scene['family_id']=='cae7734946274b53d568189fa304be73825979568454cef2ca24ef4e34bd19f5'
    assert scene['initial_state']['tick']==0 and not scene['scripted_trajectory_replay']
    rows=[json.loads(line) for line in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    previous=None
    for row in rows:
        validate_transition(row,scene['mapping'],previous);previous=row['post']
    assert len(rows)==163 and rows[-1]['post']['tick']==32600
    assert episode['executed_teacher_decisions']==24 and episode['rejected_requests']==0
    assert episode['preparation_transitions']==15 and episode['graded_task_transitions']==148
    assert {row['decision_id'] for row in rows}==set(range(1,25))
    assert q['hold_scope']['physical_pass'] and q['hold_scope']['metrics']['longest_hold_s']>3.4
    assert q['lift_scope']['reasons']==['unsupported_lift_force_evidence_unavailable']
    assert not q['full_task_success'] and not q['admitted'] and q['failed_first_probe_preserved']
    hold=load('actual-constant-hold-proof.json')
    prior=[r for r in rows if r['decision_id']==22][-1]['action']['joint_targets_rad']
    ticks=[p for r in rows if r['decision_id']==23 for p in r['diagnostics']['tick_evidence']]
    assert len(ticks)==2400 and all(p['native_command_input_rad']==prior for p in ticks)
    assert hold['observer']['settled'] and hold['observer']['end_tick']==31000
    assert hold['observer']['worst_path_m']<3e-8
    transport=load('lateral-transport-evidence.json')
    assert .005<transport['actual_horizontal_distance_m']<.0051
    assert transport['body_relative_fixed_jaw_change_m']<.000001
    assert transport['bilateral_load_estimate_ticks']==1600
    assert not transport['post_transport_constant_hold_executed']
    evidence=load('lift-hold-transport-contact-evidence.json')
    assert evidence['native_ticks_checked_hold_and_transport']==4000
    assert evidence['minimum_exact_cell_table_gap_m_with_0.1um_margin']>.0105
    for key in ['current_pile_static_contacts','nonjaw_or_other_arm_contacts','current_self_contacts','nonzero_cached_raw_support_impulses']:
        assert evidence[key]==[]
    assert not evidence['original_lift_grade_changed']
    trace=samples(rows);assert [s['tick'] for s in trace]==list(range(1,32601))
    computed=force_summary(trace);saved=load('raw-jaw-load-distributions.json')
    assert computed['windows']==saved['windows'] and computed['per_decision']==saved['per_decision']
    assert saved['windows']['failed_probe_017']['jaws'][0]['max_n']==0
    for jaw, peak in zip(saved['windows']['entire_record']['jaws'],[131.72643725384367,131.09312050820589]):
        assert jaw['max_n']==peak and jaw['first_peak']['tick']==25633
        assert jaw['first_peak']['decision_id']==20
    assert saved['windows']['actual_constant_hold_023']['samples']==2400
    audit=load('teacher-observation-audit.json')
    assert audit['observation_count']==25 and audit['initial_images_before_any_motion']
    assert audit['pixel_skill_decisions']==[3,4,5,6,7,9,19]
    assert not audit['post_transport_settlement_measured']
    replay=load('recorded-command-replay.json')
    assert replay['all_pre_post_states_exact'] and replay['transitions']==163
