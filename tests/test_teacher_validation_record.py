"""Audit actual005 independently without new collection or derivative admission."""
import csv
import json
import os
from pathlib import Path

import pytest

from so101.teacher_validation_record import FAMILY,finalize


def test_actual_validation_record_when_requested():
    location=os.environ.get('LEGO_CAMERA_TEACHER_VALIDATION')
    if not location:pytest.skip('set LEGO_CAMERA_TEACHER_VALIDATION for actual005 immutable record audit')
    from so101.rust_camera_teacher import _load
    from so101.rust_curriculum import lineage
    from so101.rust_demonstrations import canonical,digest,family_split,grade_episode,validate_transition
    from so101.teacher_record_audit import distribution,samples
    root=Path(location);load=lambda name:json.loads((root/name).read_text())
    manifest=load('manifest-teacher-validation-005.json')
    for name,info in manifest['artifacts'].items():
        assert digest(root/name)==info['sha256'],name
        assert (root/name).stat().st_mode & 0o004
    freeze=load('family-freeze.json');scene=load('scene.json');episode=load('episode-teacher.json');q=load('qualification-teacher.json')
    assert freeze['family_id']==scene['family_id']==episode['family_id']==FAMILY
    assert freeze['frozen_family_split']=='validation' and freeze['independent_seed']==25
    assert not freeze['world_initialized_at_freeze'] and not freeze['target_placement_sampled_at_freeze']
    assert [entry['seed'] for entry in freeze['traversed_seeds']]==[23,24,25]
    for entry in freeze['traversed_seeds']:
        f=lineage(entry['seed'],freeze['robot_template_sha256'])
        assert f==entry['family_id']
        split=family_split([dict(episode_id='audit',family_id=f)])
        assert entry['split']==('validation' if split['episodes']['validation'] else 'train')
    assert scene['physics']['native_sha256']=='a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'
    assert not scene['scripted_trajectory_replay']
    rows=[json.loads(line) for line in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    assert len(rows)==131 and rows[0]['pre']==scene['initial_state'] and rows[-1]['post']['tick']==26200
    previous=None
    for i,row in enumerate(rows):
        assert row['index']==i
        validate_transition(row,scene['mapping'],previous);previous=row['post']
    assert q['executed_teacher_decisions']==19 and q['rejected_motor_requests']==q['regrasps_executed']==0
    assert q['hold_scope']['physical_pass'] and q['hold_scope']['metrics']['longest_hold_s']>2.7
    assert .010<q['hold_scope']['metrics']['max_lift_m']<.011
    assert q['lift_scope']['reasons']==['unsupported_lift_force_evidence_unavailable']
    assert not q['full_task_success'] and not q['admitted'] and not q['readiness_promoted']
    for name,kind in [('hold_scope','grasp_window'),('lift_scope','lift')]:
        projection={**episode,'task':{**episode['task'],'kind':kind}}
        assert canonical(grade_episode(projection,rows[15:]))==canonical(q[name])
    hold=[r for r in rows if r['decision_id']==19]
    command=[r for r in rows if r['decision_id']==18][-1]['action']['joint_targets_rad']
    points=[p for r in hold for p in r['diagnostics']['tick_evidence']]
    assert len(points)==2400 and all(p['native_command_input_rad']==command for p in points)
    proof=load('actual-constant-hold-proof.json')
    assert proof['observer']['settled'] and proof['observer']['end_tick']==26200
    assert proof['observer']['worst_path_m']<.000004
    assert proof['observer']==q['actual_final_constant_hold_observer']
    trace=samples(rows);forces=load('raw-jaw-load-distributions.json')
    assert len(trace)==26200 and forces['windows']['entire_record']==distribution(trace)
    assert forces['windows']['actual_constant_hold019']==distribution([p for p in trace if p['decision_id']==19])
    for decision in range(1,20):
        assert forces['per_decision'][str(decision)]==distribution([p for p in trace if p['decision_id']==decision])
    with (root/'raw-jaw-loads.csv').open() as stream:csv_rows=list(csv.DictReader(stream))
    assert len(csv_rows)==26200
    for actual,recorded in zip(trace,csv_rows,strict=True):
        for key,value in actual.items():assert float(recorded[key])==value
    audit=load('teacher-observation-audit.json')
    assert audit['observation_count']==20 and audit['initial_images_before_any_motion']
    assert audit['overview_actually_opened_at']==[0,19] and audit['pixel_skill_decisions']==[2,3,4,5,6,8]
    collision=load('initial-side-render-name-collision.json')
    assert collision['native_tick_before']==collision['native_tick_after']==0
    assert not collision['world_reinitialized'] and not collision['safety_preflight_or_motor_request']
    assert (root/'observation-000.png').exists()
    assert load('terminal-stop.json')['no_more_motor_actions']
    with pytest.raises(ValueError,match='previous decision did not safely complete'):_load(root)
    with pytest.raises(FileExistsError):finalize(root)


def test_actual_validation_separate_offline_replay_when_requested():
    location=os.environ.get('LEGO_TEACHER_VALIDATION_REPLAY')
    if not location:pytest.skip('set LEGO_TEACHER_VALIDATION_REPLAY for separate original-build replay evidence')
    report=json.loads((Path(location)/'replay.json').read_text())
    assert report['all_pre_post_states_exact'] and report['transitions']==131
    assert report['all_native_tick_jaw_loads_and_z_exact'] and report['native_tick_samples']==26200
    assert report['actual_hold_observer_numeric_and_status_exact_excluding_epoch']
    assert report['observer_differences']=={'epoch':{'replayed':3,'actual':2}}
    assert not report['actual_hold_observer_exact']  # Do not hide observer registration-epoch difference.
    geometry=report['hold_geometry']
    assert geometry['ticks_checked']==2400
    assert geometry['minimum_exact_transformed_catalog_cell_table_gap_m_with_0_1um_margin']>.0069
    for field in ['current_pile_static_contacts','nonjaw_or_other_arm_contacts','current_self_contacts','nonzero_cached_raw_support_impulses']:
        assert geometry[field]==[]
    assert not report['original_grades_changed'] and report['new_teacher_actions']==0
