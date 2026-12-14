"""Scope inventory guards; no source mutation, physics or training dependencies."""
from copy import deepcopy
import os
from pathlib import Path

import pytest

from so101.teacher_scope_inventory import (
    CORRECTED, NUMERIC, build_inventory, chunk_allowed, corrected_predicate,
    digest, grip_predicate, publish, reference, role_for, validate_inventory,
)


def constant_fixture():
    command=[.1,.2,.3,.4,.5,.6]
    points=[dict(tick=t,jaw_loads_n=[37.,37.],relative_position_m=[0.,0.,0.],
                 relative_quaternion_wxyz=[1.,0.,0.,0.],native_command_input_rad=command.copy())
            for t in range(28601,31001)]
    rows=[dict(pre=dict(tick=28600),post=dict(tick=31000),dt_s=.0005,
               action=dict(joint_targets_rad=command.copy()),diagnostics=dict(tick_evidence=points))]
    observer=dict(settled=True,complete=True,criterion='path',max_motion_m=.0001,
                  worst_path_m=2.8e-8,start_tick=29000,end_tick=31000,observed_ticks=2000)
    return rows,command,observer


def test_constant_window_requires_all_native_commands_not_only_interval_target():
    rows,command,observer=constant_fixture()
    assert corrected_predicate(rows,command,observer,{'passed':True})['passed']
    rows[0]['diagnostics']['tick_evidence'][123]['native_command_input_rad'][2]+=.000001
    result=corrected_predicate(rows,command,observer,{'passed':True})
    assert not result['passed'] and not result['all_six_prior_targets_exact']


@pytest.mark.parametrize('bad', ['missing_tick','missing_native_command','wrong_observer_clock',
                                 'settled_false','path_exceeds_bound','nan_path','grip_false'])
def test_corrected_window_fail_closed(bad):
    rows,command,observer=constant_fixture();grip={'passed':True}
    if bad=='missing_tick':rows[0]['diagnostics']['tick_evidence'].pop(10)
    if bad=='missing_native_command':rows[0]['diagnostics']['tick_evidence'][10].pop('native_command_input_rad')
    if bad=='wrong_observer_clock':observer['end_tick']=32600  # Never substitute post-transport semantics.
    if bad=='settled_false':observer['settled']=False
    if bad=='path_exceeds_bound':observer['worst_path_m']=.000101
    if bad=='nan_path':observer['worst_path_m']=float('nan')
    if bad=='grip_false':grip['passed']=False
    assert not corrected_predicate(rows,command,observer,grip)['passed']


def test_numeric_retention_is_not_constant_command_evidence():
    rows,command,observer=constant_fixture()
    prior=deepcopy(rows[0]['diagnostics']['tick_evidence'][0]);prior['tick']=28600
    rows[0]['diagnostics']['tick_evidence'][123]['native_command_input_rad'][2]+=.01
    grip=grip_predicate(rows,prior,.02,dict(min_jaw_load_n=.00001,max_relative_speed_m_s=.03,max_slip_m=.001))
    assert grip['passed']
    assert not corrected_predicate(rows,command,observer,grip)['passed']


def test_original_reference_hash_and_containment_fail_closed(tmp_path):
    file=tmp_path/'source.json';file.write_text('{}')
    expected=digest(file);file.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='hash mismatch'):reference(tmp_path,file,expected)
    with pytest.raises(ValueError,match='escapes'):reference(tmp_path/'sub',file)


def test_no_unreviewed_decision_role_or_overwritten_revision(tmp_path):
    with pytest.raises(ValueError,match='Unreviewed'):role_for('attempt-004-rectangular-train',25)
    with pytest.raises(FileExistsError):publish(tmp_path/'unused',tmp_path)


@pytest.fixture(scope='module')
def actual_inventory():
    location=os.environ.get('LEGO_TEACHER_SCOPE_SOURCES')
    if not location:pytest.skip('set LEGO_TEACHER_SCOPE_SOURCES for complete actual-source inventory audit')
    return build_inventory(Path(location))


def test_actual_inventory_population_masks_and_lineage(actual_inventory):
    value=actual_inventory
    assert validate_inventory(value)
    assert value['counts']['unique_rows']==445 and value['counts']['unique_decisions']==65
    assert value['counts']['native_ticks']==89000
    assert value['counts']['roles']==dict(approach=114,closure=126,constant_hold=12,
        failed_probe=12,lift=42,numeric_retention_defective_hold=24,prep=45,recovery=62,transport=8)
    assert value['counts']['corrected_constant_hold']==dict(train_candidate_rows=12,
        validation_candidate_rows=0,train_candidate_windows=1,validation_candidate_windows=0,train_candidate_native_ticks=2400)
    assert value['continuous_lineage']['combined_is_alias_not_extra_training_rows']
    assert value['continuous_lineage']['portable_states_exact']
    assert value['continuous_lineage']['combined_prefix_physical_evidence_exact']
    assert not set(value['frozen_family_split']['train']) & set(value['frozen_family_split']['validation'])
    rows=value['rows'];candidate=[r for r in rows if r['scopes'][CORRECTED]['loss_mask']]
    assert [r['source_index'] for r in candidate]==list(range(143,155))
    assert all(r['negative_ancestry']==['attempt-004-rectangular-train:17'] for r in candidate)
    assert all(not r['scopes'][NUMERIC]['loss_mask'] for r in rows)
    for key in ['attempt-002:9','attempt-003-new-family:16']:
        assert value['windows'][key]['numeric_grip_retention']['passed']
        assert value['windows'][key]['command_semantics_defect']
        assert not value['windows'][key]['corrected_constant_hold']['passed']
    assert not value['consumer_readiness']['ready']
    assert value['all_referenced_original_hashes_unchanged']


def test_actual_temporal_boundaries(actual_inventory):
    rows=actual_inventory['rows']
    start=next(i for i,r in enumerate(rows) if r['scopes'][CORRECTED]['loss_mask'])
    assert chunk_allowed(rows,start,1,12)
    assert chunk_allowed(rows,start+3,4,9)
    assert not chunk_allowed(rows,start,4,1)  # Cannot borrow lift022 history.
    assert not chunk_allowed(rows,start,1,13)  # Cannot target transport024.
    assert not chunk_allowed(rows,start+11,1,2)
    assert not chunk_allowed(rows,start,0,1)
    assert not chunk_allowed(rows,start,1,1,scope=NUMERIC)


@pytest.mark.parametrize('bad', ['promote_003','promote_failed','promote_transport','numeric_loss',
                                 'readiness_true','hide_row','duplicate','split_change','role_change','temporal_merge',
                                 'corrupt_window_predicate','erase_failure_ancestry','unknown_scope'])
def test_actual_inventory_negative_mutations(actual_inventory,bad):
    value=deepcopy(actual_inventory)
    rows=value['rows']
    if bad.startswith('promote_'):
        target=next(r for r in rows if (r['segment']=='attempt-003-new-family' if bad=='promote_003'
            else r['role']==('failed_probe' if bad=='promote_failed' else 'transport')))
        target['scopes'][CORRECTED].update(candidate=True,loss_mask=True)
    if bad=='numeric_loss':rows[0]['scopes'][NUMERIC]['loss_mask']=True
    if bad=='readiness_true':value['consumer_readiness']['ready']=True
    if bad=='hide_row':rows.pop(0)
    if bad=='duplicate':rows.append(deepcopy(rows[0]))
    if bad=='split_change':rows[0]['split']='validation'
    if bad=='role_change':rows[0]['role']='constant_hold'
    if bad=='temporal_merge':rows[0]['temporal_group']='attempt-004-rectangular-train:23'
    if bad=='corrupt_window_predicate':value['windows']['attempt-004-rectangular-train:23']['corrected_constant_hold']['passed']=False
    if bad=='erase_failure_ancestry':next(r for r in rows if r['segment']=='attempt-002')['negative_ancestry']=[]
    if bad=='unknown_scope':rows[0]['scopes']['full_grasp']={'loss_mask':True}
    with pytest.raises(ValueError):validate_inventory(value)
